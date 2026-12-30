import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vitest';
import { DEFAULT_MODEL_PRESETS } from '@mavis/config';

const OFFICIAL_MINIMAX_MODELS = DEFAULT_MODEL_PRESETS['en-prod'].provider.minimax!.models!;

import { DatabaseClient } from '../../src/infra/db/client.js';
import { initializeDatabase } from '../../src/infra/db/initialize.js';
import { openBunnyStoreLazily } from '../../src/infra/db/bunny-store-open.js';
import {
  BUNNY_TASK_MODEL_KEY,
  readBunnySetting,
  writeBunnySetting,
} from '../../src/infra/db/bunny-store.js';
import { ThinkingLevel } from '@mavis/protocol';
import {
  createNativeSessionRecordService,
  createProjectRepository,
  createSessionRepository,
  RootSessionInvariantService,
  SessionModelConflictError,
  type SessionRecord,
} from '../../src/service/session-system/index.js';
import { SessionRootApplication } from '../../src/application/session/root-application.js';
import {
  bunnyRootOwnsModelDefaults,
  bunnyRootParticipant,
} from '../../src/application/session/bunny-root-participant.js';
import { createBunnyModelPlans } from '../../src/application/session/bunny-model-plans.js';
import {
  bunnyTaskModel,
  withTaskModelCheck,
} from '../../src/application/session/bunny-task-model-selection.js';
import {
  BUNNY_AGENT_NAME,
  BunnyTaskModelInvalidError,
  hasSavedBunnyTaskModel,
  initializeBunny,
  type BunnyOptions,
} from '../../src/service/bunny/index.js';
import { TaskModelLoginRequiredError } from '../../src/application/session/bunny-task-model-check.js';
import { checkedAssignmentModel } from '../../src/service/assignment/permission/task-preparation.js';
import type { AssignmentOptions } from '../../src/service/assignment/contracts.js';
import {
  createSessionModelRepair,
  modelRefForSelection,
  pinAutomaticTurnModel,
  resolveTurnModelSelection,
} from '../../src/service/turn-system/agent-host/preparation/session-model-selection.js';
import {
  freezeManagedQueueModel,
  resolveRequestedSessionModel,
  type LocalRuntimeConfig,
} from '../../src/service/model-system/index.js';
import { CliService } from '../../src/local/cli-service.js';
import {
  activeRootModelSnapshot,
  repairAutomaticBunnyRootParameters,
  type BunnyRemoteModelDefaults,
} from '../../src/application/session/bunny-model-defaults.js';
import type { PluginServiceLogger } from '../../src/service/plugin-system/index.js';

const cleanup: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  for (const dispose of cleanup.splice(0).reverse()) await dispose();
});

function createLogger(): PluginServiceLogger {
  return {
    debug: vi.fn(),
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  } as unknown as PluginServiceLogger;
}

function officialConfig(overrides: Partial<LocalRuntimeConfig> = {}): LocalRuntimeConfig {
  return {
    defaultModel: 'minimax/MiniMax-M3.1-Flash',
    provider: {
      minimax: {
        name: 'MiniMax',
        options: {
          authMode: 'managed-login',
          baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1',
        },
        models: structuredClone(OFFICIAL_MINIMAX_MODELS),
      },
    },
    ...overrides,
  };
}

async function openHarness(options: {
  dataDir?: string;
  config: LocalRuntimeConfig;
  remote?: BunnyRemoteModelDefaults;
  taskModelCheck?: (model: { providerId?: string; modelId?: string }) => Promise<void>;
}) {
  const dataDir = options.dataDir ?? (await mkdtemp(join(tmpdir(), 'bunny-model-lifecycle-')));
  const ownsDir = !options.dataDir;
  let currentConfig = options.config;
  let currentRemote = options.remote;
  let tick = 10_000;
  const nowMs = () => (tick += 10);
  const logger = createLogger();

  const database = new DatabaseClient({ dataDir });
  await initializeDatabase({ database, dataDir });
  const bunnyStore = openBunnyStoreLazily({ dataDir, nowMs });
  bunnyStore.open();

  const sessions = createSessionRepository({ db: database.db, nowMs });
  const projects = createProjectRepository({ db: database.db, nowMs });
  const agentRootPointers = new Map<string, string>();
  const defaultWorkspace = join(dataDir, 'workspace');
  const records = createNativeSessionRecordService({
    sessionRepository: sessions,
    projectRepository: projects,
    agentDirectory: {
      get: async () => ({ defaultWorkspaceDir: defaultWorkspace }),
    },
    resolveRequestedModel: (model) => resolveRequestedSessionModel(currentConfig, model),
    titlePolicy: { blocks: async () => false },
    artifacts: {
      initialize: async () => undefined,
      delete: async () => undefined,
    },
    facts: { handle: () => undefined },
    defaultWorkspaceDir: () => defaultWorkspace,
    runLocation: {
      resolve: async () => undefined,
    },
    nowMs,
  });

  const invariant = new RootSessionInvariantService({
    sessions,
    agents: {
      get: async (agentName) => ({
        agentName,
        displayName: agentName === BUNNY_AGENT_NAME ? 'Bunny' : agentName,
        rootSessionId: agentRootPointers.get(agentName),
        defaultWorkspaceDir: join(dataDir, 'workspace'),
      }),
      setRootSession: async (agentName, sessionId) => {
        agentRootPointers.set(agentName, sessionId);
        return true;
      },
      clearRootSession: async (agentName, sessionId) => {
        if (agentRootPointers.get(agentName) === sessionId) {
          agentRootPointers.delete(agentName);
          return true;
        }
        return false;
      },
    },
    creation: records,
  });

  const rootApp = new SessionRootApplication({
    invariant,
    resolveAgentWriteTarget: async (ref) => ref,
    requireExactAgentKey: async (ref) => ref,
    turn: { abort: async () => ({ status: 'idle' }) },
    archiveTitle: { generate: () => undefined } as unknown as ConstructorParameters<
      typeof SessionRootApplication
    >[0]['archiveTitle'],
  });

  const publishedEvents: unknown[] = [];
  const publish = (event: unknown) => {
    publishedEvents.push(event);
  };

  rootApp.bindRootParticipant(
    bunnyRootParticipant({
      records,
      modelConfig: () => currentConfig,
      logger,
      publish,
      remote: () => currentRemote,
      hasSavedTaskModel: () => hasSavedBunnyTaskModel(bunnyStore.db),
    }),
  );

  const roots: BunnyOptions['roots'] = {
    hasRoot: async (name) =>
      (
        await sessions.list({
          agentName: name,
          runtime: 'pi-agent',
          sessionType: 'root',
          includeSessionKinds: ['conversation'],
          archived: false,
          includeHidden: true,
        })
      ).length > 0,
    getRootSessionByAgent: (name) => rootApp.getRootSessionByAgent(name),
    replaceRoot: async (name) => {
      const next = await records.createRootSession({ agentName: name });
      return rootApp.replaceRootSessionByAgent(name, next.sessionId, {
        inheritModelPlan: false,
      });
    },
    adoptRoot: (name, sessionId) =>
      rootApp.replaceRootSessionByAgent(name, sessionId, { inheritModelPlan: false }),
  };

  const taskCheck = withTaskModelCheck(
    {
      modelConfig: () => currentConfig,
      ...(options.taskModelCheck ? { taskModelCheck: options.taskModelCheck } : {}),
    },
    logger,
  );

  const bunny = initializeBunny({
    bunnyDb: bunnyStore.db,
    dataDir,
    agents: { requireBuiltin: async () => undefined },
    roots,
    modelPlans: createBunnyModelPlans({
      config: () => currentConfig,
      policy: () => currentRemote,
      activeRoot: async () => {
        if (!(await roots.hasRoot(BUNNY_AGENT_NAME))) return undefined;
        const root = await roots.getRootSessionByAgent(BUNNY_AGENT_NAME);
        return records.requireSession(root.sessionId);
      },
      peekRoot: async () => {
        const active = await sessions.list({
          agentName: BUNNY_AGENT_NAME,
          runtime: 'pi-agent',
          sessionType: 'root',
          includeSessionKinds: ['conversation'],
          archived: false,
          includeHidden: true,
        });
        return [...active].sort((a, b) => b.updatedAtMs - a.updatedAtMs)[0];
      },
      readSavedTaskModel: () => readBunnySetting(bunnyStore.db, BUNNY_TASK_MODEL_KEY),
      records,
      validate: taskCheck.validateTaskModel,
      publish,
      logger,
    }),
    withMemoryLock: (run) => run(),
    resetData: {
      snapshot: async () => ({
        sessions: await sessions.list({ includeHidden: true }),
        assignedSessionIds: new Set<string>(),
        conversationSessionIds: new Set(
          (await sessions.list({ agentName: BUNNY_AGENT_NAME, includeHidden: true })).map(
            (s) => s.sessionId,
          ),
        ),
        data: {},
        counts: {},
      }),
      history: async () => [],
      stopSession: async () => undefined,
      archiveSession: async (sessionId) => {
        await records.mutateSession(sessionId, { archived: true });
      },
      deleteRoutines: async () => undefined,
      backupStore: async (dest) => bunnyStore.backup(dest),
      clear: () => undefined,
      restore: async () => ({ skippedRoutines: [] }),
    },
    logger,
    ...taskCheck,
  });

  const taskModelResolver = bunnyTaskModel(
    bunny,
    { modelConfig: () => currentConfig },
    logger,
    () => currentRemote,
  );

  const repairCapability = {
    ...createSessionModelRepair(records, logger),
    ownsModelDefaults: bunnyRootOwnsModelDefaults,
  };

  const cliService = new CliService({
    applications: {} as never,
    application: {} as never,
    conversation: {} as never,
    bunny,
  });

  const close = async () => {
    bunnyStore.close();
    database.close();
    if (ownsDir) await rm(dataDir, { recursive: true, force: true });
  };
  cleanup.push(close);

  return {
    dataDir,
    database,
    bunnyStore,
    sessions,
    records,
    rootApp,
    bunny,
    cliService,
    logger,
    publishedEvents,
    repairCapability,
    setConfig: (next: LocalRuntimeConfig) => {
      currentConfig = next;
    },
    setRemote: (next: BunnyRemoteModelDefaults | undefined) => {
      currentRemote = next;
    },
    dispatchModelFor: async (caller: SessionRecord) =>
      checkedAssignmentModel(
        {
          taskModel: taskModelResolver,
          ...(options.taskModelCheck ? { checkModel: options.taskModelCheck } : {}),
        } as unknown as AssignmentOptions,
        { callerSessionId: caller.sessionId, goal: 'test', doneWhen: ['done'] } as never,
        caller,
      ),
    closeOnlyDb: () => {
      bunnyStore.close();
      database.close();
    },
  };
}

describe('Bunny model dual-DB lifecycle integration', () => {
  it('reproduces the legacy Flash-coordinator + M4-task state, warns without silent mutation, and fixes it via explicit preset apply without deleting legacy settings', async () => {
    const h = await openHarness({ config: officialConfig() });

    // Seed a pre-existing legacy state with an inverted Flash coordinator + M4 task setting:
    // 1. Legacy Bunny root with Flash medium and NO bunnyModelPlan.
    const legacyRoot = await h.records.createRootSession({ agentName: BUNNY_AGENT_NAME });
    await h.records.mutateSession(legacyRoot.sessionId, {
      effectiveModel: 'minimax/MiniMax-M3.1-Flash',
      effectiveModelVariant: 'thinking',
      effectiveModelThinking: { effort: 'medium' },
      effectiveModelContextWindow: 512000,
    });
    // 2. Legacy bunny_settings row pointing tasks to MiniMax-M4.
    writeBunnySetting(h.bunnyStore.db, BUNNY_TASK_MODEL_KEY, {
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
    });
    // 3. Create an ordinary non-Bunny session to verify zero collateral mutation.
    const ordinarySession = await h.records.createInternalSession({
      agentName: 'mavis',
      sessionType: 'branch',
      sessionKind: 'conversation',
      effectiveModel: 'minimax/MiniMax-M3.1-Flash',
      effectiveModelThinking: { effort: 'low' },
    });

    // Pure read via CliService does NOT mutate the legacy root and surfaces the advisory.
    const beforeCli = await h.cliService.getBunnyModelState();
    expect(beforeCli?.mainSessionId).toBe(legacyRoot.sessionId);
    expect(beforeCli?.modelPresetId).toBeUndefined();
    expect(beforeCli?.effectiveCoordinatorModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      effort: 'medium',
      source: 'session',
    });
    expect(beforeCli?.effectiveTaskModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      effort: 'max',
      source: 'saved_setting',
    });
    expect(beforeCli?.modelAdvisory).toEqual({
      code: 'inverted_coordinator_task_models',
      coordinatorModel: 'minimax/MiniMax-M3.1-Flash',
      taskModel: 'minimax/MiniMax-M4',
      recommendedPresetId: 'balanced',
    });

    // ensure() also keeps the legacy root untouched, and real dispatch runs on M4 max.
    const ensured = await h.bunny.ensure();
    expect(ensured.bunny.mainSessionId).toBe(legacyRoot.sessionId);
    const rootBeforeApply = await h.records.requireSession(legacyRoot.sessionId);
    expect(rootBeforeApply.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(rootBeforeApply.bunnyModelPlan).toBeUndefined();
    expect(await h.dispatchModelFor(rootBeforeApply)).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      thinking: { effort: 'max' },
    });

    // Explicit user action via CliService applies `balanced` directly to the active root.
    const applied = await h.cliService.setBunnyModelPreset(legacyRoot.sessionId, 'balanced');
    expect(applied.modelPresetId).toBe('balanced');
    expect(applied.effectiveCoordinatorModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      effort: 'medium',
      source: 'preset',
    });
    expect(applied.effectiveTaskModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      effort: 'high',
      source: 'preset',
    });
    expect(applied.modelAdvisory).toBeUndefined();

    // Legacy bunny_settings row is preserved (not deleted), while active dispatch now uses Flash high.
    expect(readBunnySetting(h.bunnyStore.db, BUNNY_TASK_MODEL_KEY)).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
    });
    const rootAfterApply = await h.records.requireSession(legacyRoot.sessionId);
    expect(rootAfterApply.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(rootAfterApply.effectiveModelThinking).toEqual({ effort: 'medium' });
    expect(rootAfterApply.bunnyModelPlan).toEqual({
      id: 'balanced',
      task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
    });
    expect(await h.dispatchModelFor(rootAfterApply)).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      thinking: { effort: 'high' },
    });

    // Ordinary non-Bunny session is untouched.
    const ordinaryAfter = await h.records.requireSession(ordinarySession.sessionId);
    expect(ordinaryAfter.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(ordinaryAfter.effectiveModelThinking).toEqual({ effort: 'low' });

    // Stale sessionId is rejected cleanly.
    await expect(h.cliService.setBunnyModelPreset('stale-session-id', 'balanced')).rejects.toThrow(
      'Bunny model settings changed',
    );
  });

  it('preserves automatic provenance across missing-M4 startup, Turn pin protection, catalog arrival, retired repair recovery, and restart', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'bunny-model-provenance-'));
    cleanup.push(() => rm(dir, { recursive: true, force: true }));

    // 1. Start with a catalog that only has a no-effort Flash model (so Bunny root stays empty).
    const noEffortFlash = officialConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: { authMode: 'managed-login', baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1' },
          models: {
            'MiniMax-M3.1-Flash': {
              name: 'M3.1-Flash',
              tool_call: true,
              reasoning: false,
              limit: { context: 512000, output: 128000 },
            },
          },
        },
      },
    });
    const h = await openHarness({ dataDir: dir, config: noEffortFlash });

    const first = await h.bunny.ensure();
    const root1 = await h.records.requireSession(first.bunny.mainSessionId);
    expect(root1.effectiveModel).toBeUndefined();

    // Real first Turn must NOT pin a sourceless default onto Bunny root because ownsModelDefaults is wired.
    const afterBunnyPinAttempt = await pinAutomaticTurnModel({
      input: {
        session: root1 as never,
        sessionModelPin: {},
      },
      config: noEffortFlash,
      agentSelection: undefined,
      repair: h.repairCapability,
      logger: h.logger,
    });
    expect(afterBunnyPinAttempt.session.effectiveModel).toBeUndefined();
    expect((await h.records.requireSession(root1.sessionId)).effectiveModel).toBeUndefined();

    // Non-Bunny ordinary conversation sessions STILL get pinned normally.
    const normalSession = await h.records.createInternalSession({
      agentName: 'mavis',
      sessionType: 'branch',
      sessionKind: 'conversation',
    });
    const afterNormalPin = await pinAutomaticTurnModel({
      input: {
        session: normalSession as never,
        sessionModelPin: {},
      },
      config: noEffortFlash,
      agentSelection: undefined,
      repair: h.repairCapability,
      logger: h.logger,
    });
    expect(afterNormalPin.session.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');

    // 2. Catalog updates to include full MiniMax-M4 + MiniMax-M3.1-Flash -> next ensure upgrades to balanced!
    h.setConfig(officialConfig());
    const upgraded = await h.bunny.ensure();
    expect(upgraded.bunny.modelPresetId).toBe('balanced');
    const root2 = await h.records.requireSession(root1.sessionId);
    expect(root2.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(root2.effectiveModelThinking).toEqual({ effort: 'medium' });
    expect(root2.bunnyModelPlan).toEqual({
      id: 'balanced',
      automatic: true,
      task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
    });

    // 3. System retired-model repair rewrites effectiveModel while preserving bunnyModelPlan.automatic.
    await h.repairCapability.repairSessionModel({
      sessionId: root2.sessionId,
      effectiveModel: 'minimax/MiniMax-M3.1-Flash',
      effectiveModelVariant: null,
      effectiveModelThinking: null,
      replacedFrom: { providerId: 'minimax', modelId: 'MiniMax-M4' },
    });
    const afterRepair = await h.records.requireSession(root2.sessionId);
    expect(afterRepair.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(afterRepair.bunnyModelPlan?.automatic).toBe(true);

    // 4. After restart (reopen both SQLite DBs) with M4 back in catalog, automatic root recovers to balanced.
    h.closeOnlyDb();
    const reopened = await openHarness({ dataDir: dir, config: officialConfig() });
    const recovered = await reopened.bunny.ensure();
    expect(recovered.bunny.mainSessionId).toBe(root1.sessionId);
    expect(recovered.bunny.modelPresetId).toBe('balanced');
    const rootRecovered = await reopened.records.requireSession(root1.sessionId);
    expect(rootRecovered.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(rootRecovered.effectiveModelThinking).toEqual({ effort: 'medium' });
    expect(rootRecovered.bunnyModelPlan?.automatic).toBe(true);
    expect(await reopened.dispatchModelFor(rootRecovered)).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      thinking: { effort: 'high' },
    });
  });

  it('honors explicit null task clearing, manual detach/clear-id, root replacement inheritance, and reset', async () => {
    const h = await openHarness({
      config: officialConfig(),
      remote: {
        defaultTaskModel: { model: 'minimax/MiniMax-M4', effort: 'high' },
      },
    });

    // Explicitly cleared legacy `bunny.taskModel = null` blocks both preset auto-apply and remote defaultTaskModel.
    writeBunnySetting(h.bunnyStore.db, BUNNY_TASK_MODEL_KEY, null);
    const { bunny: state1 } = await h.bunny.ensure();
    const root1 = await h.records.requireSession(state1.mainSessionId);
    expect(root1.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(root1.bunnyModelPlan).toEqual({ automatic: true });
    expect(root1.bunnyModelPlan?.task).toBeUndefined();
    // Dispatch falls back to runtime default (M3.1-Flash max), NOT remote defaultTaskModel (M4).
    expect(await h.dispatchModelFor(root1)).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      thinking: { effort: 'max' },
    });

    // Manual preset apply still works despite legacy `null` row, and clearing preset ID keeps plan.task.
    await h.bunny.setModelPreset(root1.sessionId, 'balanced');
    expect(readBunnySetting(h.bunnyStore.db, BUNNY_TASK_MODEL_KEY)).toBeNull();
    await h.bunny.setModelPreset(root1.sessionId, '');
    const afterClearId = await h.records.requireSession(root1.sessionId);
    expect(afterClearId.bunnyModelPlan).toEqual({
      task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
    });

    // Ordinary root replacement inherits the plan.
    const replacementCandidate = await h.records.createRootSession({ agentName: BUNNY_AGENT_NAME });
    const replacedRoot = await h.rootApp.replaceRootSessionByAgent(
      BUNNY_AGENT_NAME,
      replacementCandidate.sessionId,
    );
    const inherited = await h.records.requireSession(replacedRoot.sessionId);
    expect(inherited.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(inherited.bunnyModelPlan).toEqual(afterClearId.bunnyModelPlan);

    // Reset deletes legacy `bunny.taskModel` and creates a fresh Root following the current policy.
    h.setRemote(undefined);
    const resetResult = await h.bunny.reset();
    expect(readBunnySetting(h.bunnyStore.db, BUNNY_TASK_MODEL_KEY)).toBeUndefined();
    expect(resetResult.bunny.modelPresetId).toBe('balanced');
    const resetRoot = await h.records.requireSession(resetResult.bunny.mainSessionId);
    expect(resetRoot.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(resetRoot.bunnyModelPlan?.automatic).toBe(true);
  });

  it('keeps readModelState strictly side-effect free when no Bunny root exists yet', async () => {
    const h = await openHarness({ config: officialConfig() });

    expect(await h.cliService.getBunnyModelState()).toBeUndefined();
    expect(
      await h.sessions.list({
        agentName: BUNNY_AGENT_NAME,
        sessionType: 'root',
        includeHidden: true,
      }),
    ).toEqual([]);
  });

  it('deduplicates advisory warnings, lets explicit re-apply lock an automatic preset, keeps shadowed legacy rows from freezing automatic plans, and separates login-required save vs dispatch refusal', async () => {
    let requireLogin = true;
    const h = await openHarness({
      config: officialConfig(),
      taskModelCheck: async (model) => {
        if (requireLogin) {
          throw new TaskModelLoginRequiredError(
            `${model.providerId}/${model.modelId}`,
            model.modelId ?? 'MiniMax-M3.1-Flash',
          );
        }
      },
    });

    // 1. Auto-selected balanced root starts with automatic: true.
    const ensured = await h.bunny.ensure();
    const rootId = ensured.bunny.mainSessionId;
    const autoRoot = await h.records.requireSession(rootId);
    expect(autoRoot.bunnyModelPlan?.automatic).toBe(true);

    // A shadowed legacy row in bunny.sqlite must NOT freeze an automatic Root that already owns its own plan.task.
    writeBunnySetting(h.bunnyStore.db, BUNNY_TASK_MODEL_KEY, {
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
    });
    h.setRemote({
      modelPresets: [
        {
          id: 'balanced-v2',
          labels: { en: 'Balanced V2', 'zh-Hans': '均衡V2' },
          coordinator: { model: 'minimax/MiniMax-M4', effort: 'high' },
          task: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high' },
        },
      ],
      defaultModelPresetId: 'balanced-v2',
    });
    const refreshed = await h.bunny.ensure();
    expect(refreshed.bunny.modelPresetId).toBe('balanced-v2');
    expect((await h.records.requireSession(rootId)).effectiveModelThinking).toEqual({
      effort: 'high',
    });

    // 2. Saving a preset while signed out is allowed (TaskModelLoginRequiredError is tolerated on save),
    // and explicitly applying the same preset converts automatic: true -> locked explicit plan.
    await h.bunny.setModelPreset(rootId, 'balanced-v2');
    const lockedRoot = await h.records.requireSession(rootId);
    expect(lockedRoot.bunnyModelPlan?.automatic).toBeUndefined();
    expect(lockedRoot.bunnyModelPlan?.id).toBe('balanced-v2');

    // Actual dispatch while signed out fails with ASSIGNMENT_MODEL_INVALID.
    await expect(h.dispatchModelFor(lockedRoot)).rejects.toMatchObject({
      code: 'ASSIGNMENT_MODEL_INVALID',
    });

    // Once signed in, dispatch succeeds.
    requireLogin = false;
    expect(await h.dispatchModelFor(lockedRoot)).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      thinking: { effort: 'high' },
    });

    // 3. Explicit setTaskModel(undefined) on a root with bunnyModelPlan stores `task: null`, surviving readback.
    await h.bunny.setTaskModel(undefined);
    const clearedPlanRoot = await h.records.requireSession(rootId);
    expect(clearedPlanRoot.bunnyModelPlan).toEqual({ task: null });
    expect(await h.bunny.taskModelState()).toEqual({ stored: true });

    // 4. Advisory warning logs only once across repeated readModelState() calls for the same inverted state.
    h.setRemote(undefined);
    await h.records.mutateSession(rootId, {
      effectiveModel: 'minimax/MiniMax-M3.1-Flash',
      effectiveModelVariant: 'thinking',
      effectiveModelThinking: { effort: 'medium' },
      bunnyModelPlan: { task: { providerId: 'minimax', modelId: 'MiniMax-M4' } },
    });
    const warnMock = h.logger.warn as ReturnType<typeof vi.fn>;
    warnMock.mockClear();
    const read1 = await h.cliService.getBunnyModelState();
    const read2 = await h.cliService.getBunnyModelState();
    expect(read1?.modelAdvisory?.code).toBe('inverted_coordinator_task_models');
    expect(read2?.modelAdvisory?.code).toBe('inverted_coordinator_task_models');
    const advisoryWarnings = warnMock.mock.calls.filter(
      (call) =>
        typeof call[0] === 'object' &&
        call[0] !== null &&
        (call[0] as { event?: string }).event === 'bunny_inverted_model_pairing_detected',
    );
    expect(advisoryWarnings).toHaveLength(1);
  });

  it('keeps pure BYOK users isolated from built-in MiniMax presets across ensure and dispatch', async () => {
    const byokConfig = officialConfig({
      defaultModel: 'custom_provider:my-openai/gpt-5',
      custom_provider: {
        'my-openai': {
          name: 'My OpenAI',
          enabled: true,
          models: {
            'gpt-5': {
              name: 'GPT-5',
              reasoning: true,
              thinking: { effortOptions: ['low', 'medium', 'high'] },
            },
          },
        },
      },
    });
    const h = await openHarness({ config: byokConfig });
    const { bunny } = await h.bunny.ensure();
    expect(bunny.modelPresets).toEqual([]);
    expect(bunny.modelPresetId).toBeUndefined();
    expect(bunny.modelAdvisory).toBeUndefined();
    const root = await h.records.requireSession(bunny.mainSessionId);
    expect(root.effectiveModel).toBe('custom_provider:my-openai/gpt-5');
    expect(root.effectiveModelThinking).toEqual({ effort: 'low' });
    expect(root.bunnyModelPlan).toEqual({ automatic: true });
    expect(await h.dispatchModelFor(root)).toEqual({
      providerId: 'custom_provider:my-openai',
      modelId: 'gpt-5',
      thinking: { effort: 'high' },
    });
    expect(byokConfig.defaultModel).toBe('custom_provider:my-openai/gpt-5');
  });

  it('cleans stale thinking on an auto-bound root when M4 becomes forced_off so enqueue and Turn preparation succeed and auto-recovery works', async () => {
    const h = await openHarness({ config: officialConfig() });

    // 1. Auto-bind balanced on official catalog.
    const { bunny: initial } = await h.bunny.ensure();
    const rootId = initial.mainSessionId;
    expect(initial.modelPresetId).toBe('balanced');

    // 2. Catalog updates MiniMax-M4 to forced_off.
    const forcedOffModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
    forcedOffModels['MiniMax-M4']!.thinking_config = { mode: 'forced_off' };
    const forcedOffConfig = officialConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: {
            authMode: 'managed-login',
            baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1',
          },
          models: forcedOffModels,
        },
      },
    });
    h.setConfig(forcedOffConfig);

    // Read-only preview already reflects cleaned M4 with zero DB mutation.
    const preview = await h.cliService.getBunnyModelState();
    expect(preview?.modelPresetId).toBeUndefined();
    expect(preview?.effectiveCoordinatorModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      source: 'session',
    });
    expect(preview?.effectiveCoordinatorModel?.effort).toBeUndefined();
    expect((await h.records.requireSession(rootId)).effectiveModelThinking).toEqual({
      effort: 'medium',
    });

    // Uncleaned stored row would fail managed queue admission on forced_off.
    const staleRoot = await h.records.requireSession(rootId);
    expect(() => freezeManagedQueueModel(forcedOffConfig, staleRoot)).toThrow(
      'Invalid model reasoning',
    );

    // ensure() -> withBunnyMainEffort persists the cleanup so queue admission & Turn preparation succeed.
    const { bunny: afterEnsure } = await h.bunny.ensure();
    expect(afterEnsure.modelPresetId).toBeUndefined();
    const persistedAfterClean = await h.records.requireSession(rootId);
    expect(persistedAfterClean.effectiveModelVariant ?? null).toBeNull();
    expect(persistedAfterClean.effectiveModelThinking ?? null).toBeNull();
    expect(persistedAfterClean.bunnyModelPlan).toEqual({
      task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
      automatic: true,
    });
    expect(freezeManagedQueueModel(forcedOffConfig, persistedAfterClean)).toMatchObject({
      provider_id: 'minimax',
      model_id: 'MiniMax-M4',
      reasoning: false,
    });
    const turnSelection = await resolveTurnModelSelection({
      config: forcedOffConfig,
      session: persistedAfterClean as never,
      repair: h.repairCapability,
    });
    const modelRef = modelRefForSelection(forcedOffConfig, turnSelection);
    expect(modelRef.thinking_level).toBe(ThinkingLevel.OFF);

    // 3. Once M4 restores forced_on, next ensure() automatically upgrades back to balanced.
    h.setConfig(officialConfig());
    const { bunny: recovered } = await h.bunny.ensure();
    expect(recovered.modelPresetId).toBe('balanced');
    const persistedRecovered = await h.records.requireSession(rootId);
    expect(persistedRecovered.effectiveModelVariant).toBe('thinking');
    expect(persistedRecovered.effectiveModelThinking).toEqual({ effort: 'medium' });
    expect(persistedRecovered.bunnyModelPlan?.automatic).toBe(true);

    // 4. Direct open-chat enqueue cleanup also heals stale parameters before ensure() runs.
    h.setConfig(forcedOffConfig);
    const repairedForQueue = await repairAutomaticBunnyRootParameters(
      h.records,
      forcedOffConfig,
      await h.records.requireSession(rootId),
    );
    expect(freezeManagedQueueModel(forcedOffConfig, repairedForQueue)).toMatchObject({
      provider_id: 'minimax',
      model_id: 'MiniMax-M4',
      reasoning: false,
    });
  });

  it('rejects preset apply without mutating an archived root when a concurrent swapRoot happens during async validation', async () => {
    let validationEntered!: () => void;
    const enteredPromise = new Promise<void>((resolve) => {
      validationEntered = resolve;
    });
    let releaseValidation!: () => void;
    const gatePromise = new Promise<void>((resolve) => {
      releaseValidation = resolve;
    });
    let gateArmed = false;

    const h = await openHarness({
      config: officialConfig(),
      taskModelCheck: async () => {
        if (!gateArmed) return;
        validationEntered();
        await gatePromise;
      },
    });

    // Seed root A on Flash so any unintended mutation to M4 is immediately visible.
    const rootA = await h.records.createRootSession({ agentName: BUNNY_AGENT_NAME });
    await h.records.mutateSession(rootA.sessionId, {
      effectiveModel: 'minimax/MiniMax-M3.1-Flash',
      effectiveModelVariant: 'thinking',
      effectiveModelThinking: { effort: 'low' },
    });
    const beforeSwapA = await h.records.requireSession(rootA.sessionId);

    // Start apply(rootA, 'balanced') and pause inside async validation.
    gateArmed = true;
    const applyPromise = h.cliService.setBunnyModelPreset(rootA.sessionId, 'balanced');
    await enteredPromise;

    // Concurrently swap Bunny root from A -> B (archiving A as a branch).
    const rootB = await h.records.createRootSession({ agentName: BUNNY_AGENT_NAME });
    await h.records.mutateSession(rootB.sessionId, {
      effectiveModel: 'minimax/MiniMax-M3.1-Flash',
      effectiveModelVariant: 'thinking',
      effectiveModelThinking: { effort: 'max' },
    });
    await h.rootApp.replaceRootSessionByAgent(BUNNY_AGENT_NAME, rootB.sessionId, {
      inheritModelPlan: false,
    });

    // Release validation; apply must reject and leave both archived A and active B untouched.
    releaseValidation();
    await expect(applyPromise).rejects.toBeInstanceOf(BunnyTaskModelInvalidError);

    const afterA = await h.records.requireSession(rootA.sessionId);
    expect(afterA.sessionType).toBe('branch');
    expect(afterA.archived).toBe(true);
    expect(afterA.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(afterA.effectiveModelThinking).toEqual({ effort: 'low' });
    expect(afterA.bunnyModelPlan).toBeUndefined();

    const afterB = await h.records.requireSession(rootB.sessionId);
    expect(afterB.sessionType).toBe('root');
    expect(afterB.archived).toBe(false);
    expect(afterB.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(afterB.effectiveModelThinking).toEqual({ effort: 'max' });

    // Atomic SQLite transaction guard also rejects direct writes against archived A.
    await expect(
      h.records.mutateSession(
        rootA.sessionId,
        { effectiveModel: 'minimax/MiniMax-M4' },
        activeRootModelSnapshot(beforeSwapA),
      ),
    ).rejects.toBeInstanceOf(SessionModelConflictError);
    expect((await h.records.requireSession(rootA.sessionId)).effectiveModel).toBe(
      'minimax/MiniMax-M3.1-Flash',
    );
  });

  it('keeps read-only /bunny-model preview 100% aligned with real dispatch after a missing Flash model arrives in the catalog', async () => {
    const m4OnlyConfig = officialConfig({
      defaultModel: 'minimax/MiniMax-M4',
      provider: {
        minimax: {
          name: 'MiniMax',
          options: {
            authMode: 'managed-login',
            baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1',
          },
          model_order: ['MiniMax-M4'],
          models: {
            'MiniMax-M4': structuredClone(OFFICIAL_MINIMAX_MODELS['MiniMax-M4']!),
          },
        },
      },
    });
    const h = await openHarness({ config: m4OnlyConfig });

    // 1. Initial startup without Flash auto-materializes M4 low + automatic: true.
    const { bunny: initial } = await h.bunny.ensure();
    const rootId = initial.mainSessionId;
    expect(initial.modelPresetId).toBeUndefined();
    expect(initial.effectiveCoordinatorModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      effort: 'low',
    });
    expect(initial.effectiveTaskModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      effort: 'max',
      source: 'runtime_default',
    });
    const beforeRefresh = await h.records.requireSession(rootId);
    expect(beforeRefresh.effectiveModelThinking).toEqual({ effort: 'low' });
    expect(beforeRefresh.bunnyModelPlan).toEqual({ automatic: true });

    // 2. Catalog gains MiniMax-M3.1-Flash; balanced is now available.
    h.setConfig(officialConfig({ defaultModel: 'minimax/MiniMax-M4' }));

    // 3. Read-only getBunnyModelState() previews balanced WITHOUT mutating SQLite!
    const preview = await h.cliService.getBunnyModelState();
    expect(preview?.modelPresetId).toBe('balanced');
    expect(preview?.effectiveCoordinatorModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      effort: 'medium',
      source: 'preset',
    });
    expect(preview?.effectiveTaskModel).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      effort: 'high',
      source: 'preset',
    });
    expect(preview?.modelAdvisory).toBeUndefined();

    // Verify strict zero-write side effect on DB during read-only preview.
    const stillUnmutated = await h.records.requireSession(rootId);
    expect(stillUnmutated.effectiveModelThinking).toEqual({ effort: 'low' });
    expect(stillUnmutated.bunnyModelPlan).toEqual({ automatic: true });

    // 4. Subsequent real dispatch matches the read-only preview 100% (Flash high) and persists balanced.
    const dispatched = await h.dispatchModelFor(stillUnmutated);
    expect(dispatched).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      thinking: { effort: 'high' },
    });
    const afterDispatch = await h.records.requireSession(rootId);
    expect(afterDispatch.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(afterDispatch.effectiveModelThinking).toEqual({ effort: 'medium' });
    expect(afterDispatch.bunnyModelPlan).toEqual({
      id: 'balanced',
      automatic: true,
      task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
    });
  });
});
