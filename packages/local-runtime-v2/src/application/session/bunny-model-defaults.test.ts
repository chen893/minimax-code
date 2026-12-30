import { describe, expect, it, vi } from 'vitest';
import {
  DEFAULT_MODEL_PRESETS,
  parseBunnyRemotePolicy,
} from '@mavis/config';

const OFFICIAL_MINIMAX_MODELS = DEFAULT_MODEL_PRESETS['en-prod'].provider.minimax!.models!;
import { ThinkingLevel } from '@mavis/protocol';
import {
  freezeManagedQueueModel,
  modelConfigForRef,
  modelRefForModel,
  readSelectedThinkingEffort,
  type LocalRuntimeConfig,
} from '../../service/model-system/index.js';
import type { SessionRecord } from '../../service/session-system/index.js';
import type { PluginServiceLogger } from '../../service/plugin-system/index.js';
import {
  BUILTIN_BUNNY_BALANCED_PRESET,
  bunnyPresetFields,
  bunnyPresetViews,
  detectBunnyInvertedModelPairing,
  previewBunnyRootSession,
  repairAutomaticBunnyRootParameters,
  resolveBuiltinOfficialProviderId,
  resolveBunnyEffectiveCoordinatorModel,
  resolveEffectiveBunnyModelPolicy,
  sessionMatchesBunnyPreset,
  withBunnyMainEffort,
  withBunnyTaskEffort,
  type BunnyRemoteModelDefaults,
} from './bunny-model-defaults.js';
import {
  bunnyTaskModel,
  readBunnyTaskModelSnapshot,
  resolveBunnyEffectiveTaskModel,
} from './bunny-task-model-selection.js';

function createLogger(): PluginServiceLogger {
  return {
    debug: vi.fn(),
    info: vi.fn(),
    warn: vi.fn(),
    error: vi.fn(),
  } as unknown as PluginServiceLogger;
}

function managedMinimaxConfig(overrides: Partial<LocalRuntimeConfig> = {}): LocalRuntimeConfig {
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

function makeRoot(overrides: Partial<SessionRecord> = {}): SessionRecord {
  return {
    sessionId: 'bunny-root-1',
    agentName: 'bunny',
    workspaceDir: '/tmp/workspace',
    runtime: 'pi-agent',
    sessionType: 'root',
    sessionKind: 'conversation',
    archived: false,
    status: 'idle',
    createdAtMs: 1_000,
    updatedAtMs: 1_000,
    ...overrides,
  };
}

function createMemoryRecords(initial: SessionRecord) {
  let current = initial;
  const mutateSession = vi.fn(async (_sessionId: string, fields: Record<string, unknown>) => {
    current = {
      ...current,
      ...fields,
      effectiveModel:
        fields.effectiveModel === null
          ? undefined
          : ((fields.effectiveModel as string | undefined) ?? current.effectiveModel),
      effectiveModelVariant:
        fields.effectiveModelVariant === null
          ? undefined
          : ((fields.effectiveModelVariant as string | undefined) ?? current.effectiveModelVariant),
      effectiveModelThinking:
        fields.effectiveModelThinking === null
          ? undefined
          : ((fields.effectiveModelThinking as SessionRecord['effectiveModelThinking']) ??
            current.effectiveModelThinking),
      effectiveModelContextWindow:
        fields.effectiveModelContextWindow === null
          ? undefined
          : ((fields.effectiveModelContextWindow as number | undefined) ??
            current.effectiveModelContextWindow),
      effectiveModelMaxOutputTokens:
        fields.effectiveModelMaxOutputTokens === null
          ? undefined
          : ((fields.effectiveModelMaxOutputTokens as number | undefined) ??
            current.effectiveModelMaxOutputTokens),
      bunnyModelPlan:
        fields.bunnyModelPlan === null
          ? undefined
          : ((fields.bunnyModelPlan as SessionRecord['bunnyModelPlan']) ?? current.bunnyModelPlan),
    };
    return current;
  });
  return {
    records: { mutateSession },
    current: () => current,
    mutateSession,
  };
}

describe('Bunny model defaults, policy priority, and route safety', () => {
  it('exposes and auto-selects built-in balanced on official managed, minimax_api, and minimax API-key routes', async () => {
    const cases: Array<{ name: string; config: LocalRuntimeConfig; expectedProvider: string }> = [
      {
        name: 'managed_token_plan',
        config: managedMinimaxConfig(),
        expectedProvider: 'minimax',
      },
      {
        name: 'minimax_api',
        config: managedMinimaxConfig({
          defaultModel: 'minimax_api/MiniMax-M3.1-Flash',
          minimax_api: { apiKey: 'test-key' },
        }),
        expectedProvider: 'minimax_api',
      },
      {
        name: 'minimax with minimax_api_key source',
        config: managedMinimaxConfig({
          defaultModel: 'minimax/MiniMax-M3.1-Flash',
          minimaxModelSource: 'minimax_api_key',
          minimax_api: { apiKey: 'test-key' },
        }),
        expectedProvider: 'minimax',
      },
    ];

    for (const testCase of cases) {
      expect(resolveBuiltinOfficialProviderId(testCase.config), testCase.name).toBe(
        testCase.expectedProvider,
      );
      const presets = bunnyPresetViews(testCase.config, undefined);
      expect(presets, testCase.name).toHaveLength(1);
      expect(presets[0], testCase.name).toMatchObject({
        id: BUILTIN_BUNNY_BALANCED_PRESET.id,
        available: true,
        coordinator: {
          providerId: testCase.expectedProvider,
          modelId: 'MiniMax-M4',
          effort: 'medium',
        },
        task: {
          providerId: testCase.expectedProvider,
          modelId: 'MiniMax-M3.1-Flash',
          effort: 'high',
        },
      });
      expect(presets[0]?.unavailableReason).toBeUndefined();

      const store = createMemoryRecords(makeRoot());
      const updated = await withBunnyMainEffort(store.records, testCase.config, store.current(), {
        logger: createLogger(),
      });
      expect(updated.effectiveModel, testCase.name).toBe(`${testCase.expectedProvider}/MiniMax-M4`);
      expect(updated.effectiveModelThinking, testCase.name).toEqual({ effort: 'medium' });
      expect(updated.bunnyModelPlan, testCase.name).toEqual({
        id: 'balanced',
        automatic: true,
        task: {
          providerId: testCase.expectedProvider,
          modelId: 'MiniMax-M3.1-Flash',
          effort: 'high',
        },
      });

      // Repeated materialization with the same config/policy is a strict no-op.
      const beforeCalls = store.mutateSession.mock.calls.length;
      const again = await withBunnyMainEffort(store.records, testCase.config, updated, {
        logger: createLogger(),
      });
      expect(again).toBe(updated);
      expect(store.mutateSession).toHaveBeenCalledTimes(beforeCalls);
    }
  });

  it('never hijacks pure BYOK, configured-provider minimax, malformed defaults, or withdrawn custom providers', async () => {
    const nonOfficialConfigs: Array<{ name: string; config: LocalRuntimeConfig }> = [
      {
        name: 'pure BYOK with built-in provider.minimax catalog still present',
        config: managedMinimaxConfig({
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
        }),
      },
      {
        name: 'configured provider named minimax with custom baseURL',
        config: {
          defaultModel: 'minimax/MiniMax-M3.1-Flash',
          provider: {
            minimax: {
              name: 'Custom Relay',
              options: {
                authMode: 'api-key',
                baseURL: 'https://relay.example.invalid/v1',
              },
              models: structuredClone(OFFICIAL_MINIMAX_MODELS),
            },
          },
        },
      },
      {
        name: 'missing defaultModel',
        config: managedMinimaxConfig({ defaultModel: undefined }),
      },
      {
        name: 'malformed defaultModel',
        config: managedMinimaxConfig({ defaultModel: 'MiniMax-M3.1-Flash' }),
      },
      {
        name: 'withdrawn custom provider that would replace to minimax',
        config: managedMinimaxConfig({
          defaultModel: 'custom_provider:retired-partner/some-model',
          custom_provider: {
            'retired-partner': {
              name: 'Retired Partner',
              enabled: true,
              withdrawn: true,
              models: { 'some-model': { name: 'Some Model' } },
            },
          },
        }),
      },
    ];

    for (const testCase of nonOfficialConfigs) {
      expect(resolveBuiltinOfficialProviderId(testCase.config), testCase.name).toBeUndefined();
      expect(resolveEffectiveBunnyModelPolicy(testCase.config, undefined), testCase.name).toEqual({
        source: 'none',
        presets: [],
      });
      expect(bunnyPresetViews(testCase.config, undefined), testCase.name).toEqual([]);
    }

    // Pure BYOK root stays on custom_provider and marks automatic provenance.
    const byokConfig = nonOfficialConfigs[0]!.config;
    const store = createMemoryRecords(makeRoot());
    const updated = await withBunnyMainEffort(store.records, byokConfig, store.current(), {
      logger: createLogger(),
    });
    expect(updated.effectiveModel).toBe('custom_provider:my-openai/gpt-5');
    expect(updated.effectiveModelThinking).toEqual({ effort: 'low' });
    expect(updated.bunnyModelPlan).toEqual({ automatic: true });
  });

  it('respects remote precedence: explicit [], non-empty without default ID, same-named balanced, single scalars, and pending -> ready', async () => {
    const config = managedMinimaxConfig();
    const logger = createLogger();

    // 1. Explicit remote empty array disables presets entirely.
    const explicitEmpty = parseBunnyRemotePolicy({ model_presets: [] });
    expect(bunnyPresetViews(config, explicitEmpty)).toEqual([]);
    const storeEmpty = createMemoryRecords(makeRoot());
    const emptyUpdated = await withBunnyMainEffort(storeEmpty.records, config, storeEmpty.current(), {
      logger,
      remote: explicitEmpty,
    });
    expect(emptyUpdated.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(emptyUpdated.bunnyModelPlan).toEqual({ automatic: true });

    // 2. Remote non-empty table containing a preset named `balanced` WITHOUT default_model_preset_id
    // must NOT auto-bind `balanced`.
    const remoteNoDefault = parseBunnyRemotePolicy({
      model_presets: [
        {
          id: 'balanced',
          labels: { en: 'Remote Balanced', 'zh-Hans': '远端均衡' },
          coordinator: { model: 'minimax/MiniMax-M4', effort: 'high' },
          task: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high' },
        },
      ],
    });
    expect(bunnyPresetViews(config, remoteNoDefault)[0]?.labels.en).toBe('Remote Balanced');
    const storeNoDef = createMemoryRecords(makeRoot());
    const noDefUpdated = await withBunnyMainEffort(storeNoDef.records, config, storeNoDef.current(), {
      logger,
      remote: remoteNoDefault,
    });
    expect(noDefUpdated.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(noDefUpdated.bunnyModelPlan).toEqual({ automatic: true });

    // 3. Remote scalar `default_model` alone blocks built-in pair auto-selection.
    const remoteMainOnly = parseBunnyRemotePolicy({
      default_model: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'medium' },
    });
    const remoteMainPolicy = resolveEffectiveBunnyModelPolicy(config, remoteMainOnly);
    expect(remoteMainPolicy.source).toBe('builtin');
    expect(remoteMainPolicy.defaultPresetId).toBeUndefined();
    const storeMainOnly = createMemoryRecords(makeRoot());
    const mainOnlyUpdated = await withBunnyMainEffort(
      storeMainOnly.records,
      config,
      storeMainOnly.current(),
      { logger, remote: remoteMainOnly },
    );
    expect(mainOnlyUpdated.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(mainOnlyUpdated.effectiveModelThinking).toEqual({ effort: 'medium' });
    expect(mainOnlyUpdated.bunnyModelPlan).toEqual({ automatic: true });
    expect(mainOnlyUpdated.bunnyModelPlan?.task).toBeUndefined();

    // 4. Remote scalar `default_task_model` alone blocks built-in pair auto-selection and stays effective on dispatch.
    const remoteTaskOnly = parseBunnyRemotePolicy({
      default_task_model: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high' },
    });
    const storeTaskOnly = createMemoryRecords(makeRoot());
    const taskOnlyUpdated = await withBunnyMainEffort(
      storeTaskOnly.records,
      config,
      storeTaskOnly.current(),
      { logger, remote: remoteTaskOnly },
    );
    expect(taskOnlyUpdated.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(taskOnlyUpdated.bunnyModelPlan).toEqual({ automatic: true });
    expect(taskOnlyUpdated.bunnyModelPlan?.task).toBeUndefined();
    const dispatched = withBunnyTaskEffort(config, undefined, remoteTaskOnly, logger);
    expect(dispatched).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      thinking: { effort: 'high' },
    });

    // 5. Pending remote defers preset binding, keeps automatic provenance, then upgrades when ready.
    const pendingRemote: BunnyRemoteModelDefaults = { defaultModelPresetPending: true };
    const storePending = createMemoryRecords(makeRoot());
    const afterPending = await withBunnyMainEffort(
      storePending.records,
      config,
      storePending.current(),
      { logger, remote: pendingRemote },
    );
    expect(afterPending.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(afterPending.bunnyModelPlan).toEqual({ automatic: true });

    const readyRemote = parseBunnyRemotePolicy({
      model_presets: [
        {
          id: 'pro',
          labels: { en: 'Pro', 'zh-Hans': '专业' },
          coordinator: { model: 'minimax/MiniMax-M4', effort: 'high' },
          task: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high' },
        },
      ],
      default_model_preset_id: 'pro',
    });
    const afterReady = await withBunnyMainEffort(storePending.records, config, afterPending, {
      logger,
      remote: readyRemote,
    });
    expect(afterReady.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(afterReady.effectiveModelThinking).toEqual({ effort: 'high' });
    expect(afterReady.bunnyModelPlan).toEqual({
      id: 'pro',
      automatic: true,
      task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
    });

    // 6. Opening that remote-managed automatic Root in standalone CLI (remote undefined) must NOT
    // overwrite its remote preset with built-in balanced.
    const standaloneRead = await withBunnyMainEffort(storePending.records, config, afterReady, {
      logger,
      remote: undefined,
    });
    expect(standaloneRead).toBe(afterReady);

    // 7. Both scalars together (`default_model` + `default_task_model`) block built-in auto-pair
    // and apply each scalar independently.
    const bothScalars = parseBunnyRemotePolicy({
      default_model: { model: 'minimax/MiniMax-M4', effort: 'high' },
      default_task_model: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'medium' },
    });
    const storeBoth = createMemoryRecords(makeRoot());
    const bothUpdated = await withBunnyMainEffort(storeBoth.records, config, storeBoth.current(), {
      logger,
      remote: bothScalars,
    });
    expect(bothUpdated.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(bothUpdated.effectiveModelThinking).toEqual({ effort: 'high' });
    expect(bothUpdated.bunnyModelPlan).toEqual({ automatic: true });
    expect(withBunnyTaskEffort(config, undefined, bothScalars, logger)).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      thinking: { effort: 'medium' },
    });

    // 8. Remote non-empty table whose default preset is unavailable must NOT jump to built-in balanced.
    const remoteUnavailableDefault = parseBunnyRemotePolicy({
      model_presets: [
        {
          id: 'missing-pro',
          labels: { en: 'Missing Pro', 'zh-Hans': '缺失' },
          coordinator: { model: 'minimax/MiniMax-M99', effort: 'high' },
          task: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high' },
        },
      ],
      default_model_preset_id: 'missing-pro',
    });
    const storeUnavailableDef = createMemoryRecords(makeRoot());
    const unavailableDefUpdated = await withBunnyMainEffort(
      storeUnavailableDef.records,
      config,
      storeUnavailableDef.current(),
      { logger, remote: remoteUnavailableDefault },
    );
    expect(unavailableDefUpdated.effectiveModel).toBe('minimax/MiniMax-M3.1-Flash');
    expect(unavailableDefUpdated.bunnyModelPlan).toEqual({ automatic: true });

    // 9. Remote preset withdrawal (to explicit `[]`) keeps an already-materialized automatic root
    // stable instead of rewriting it on read, while reporting no matching preset.
    const afterWithdraw = await withBunnyMainEffort(storePending.records, config, afterReady, {
      logger,
      remote: explicitEmpty,
    });
    expect(afterWithdraw).toBe(afterReady);
    expect(bunnyPresetViews(config, explicitEmpty)).toEqual([]);
  });

  it('does not silently cross-provider rebind an existing automatic Root when defaultModel switches routes', async () => {
    const managed = managedMinimaxConfig();
    const store = createMemoryRecords(makeRoot());
    const bound = await withBunnyMainEffort(store.records, managed, store.current(), {
      logger: createLogger(),
    });
    expect(bound.effectiveModel).toBe('minimax/MiniMax-M4');

    // Global default switches to minimax_api; existing minimax-bound root must stay on minimax.
    const apiConfig = managedMinimaxConfig({
      defaultModel: 'minimax_api/MiniMax-M3.1-Flash',
      minimax_api: { apiKey: 'test-key' },
    });
    const afterSwitch = await withBunnyMainEffort(store.records, apiConfig, bound, {
      logger: createLogger(),
    });
    expect(afterSwitch).toBe(bound);
    expect(afterSwitch.effectiveModel).toBe('minimax/MiniMax-M4');
  });

  it('reports structured unavailableReason & unavailableTargets for missing, disabled, forced_off, tool_call=false, bad effort/window, and config_unavailable', () => {
    // Missing config on explicit remote preset -> config_unavailable (distinct from missing_model).
    const remotePreset = parseBunnyRemotePolicy({
      model_presets: [
        {
          id: 'p1',
          labels: { en: 'P1', 'zh-Hans': 'P1' },
          coordinator: { model: 'minimax/MiniMax-M4', effort: 'medium' },
          task: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high' },
        },
      ],
      default_model_preset_id: 'p1',
    });
    expect(bunnyPresetViews(undefined, remotePreset)[0]).toMatchObject({
      available: false,
      unavailableReason: 'config_unavailable',
      unavailableTargets: {
        coordinator: 'config_unavailable',
        task: 'config_unavailable',
      },
    });

    // Missing M4 in minimax catalog -> coordinator MODEL_NOT_AVAILABLE_FOR_ROUTE.
    const noM4Config = managedMinimaxConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: { authMode: 'managed-login', baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1' },
          models: { 'MiniMax-M3.1-Flash': structuredClone(OFFICIAL_MINIMAX_MODELS['MiniMax-M3.1-Flash']!) },
        },
      },
    });
    expect(bunnyPresetViews(noM4Config, undefined)[0]).toMatchObject({
      available: false,
      unavailableReason: 'MODEL_NOT_AVAILABLE_FOR_ROUTE',
      unavailableTargets: { coordinator: 'MODEL_NOT_AVAILABLE_FOR_ROUTE' },
    });

    // Thinking forced_off on task model -> unsupported_effort.
    const forcedOffModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
    forcedOffModels['MiniMax-M3.1-Flash']!.thinking_config = { mode: 'forced_off' };
    const forcedOffConfig = managedMinimaxConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: { authMode: 'managed-login', baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1' },
          models: forcedOffModels,
        },
      },
    });
    expect(bunnyPresetViews(forcedOffConfig, undefined)[0]).toMatchObject({
      available: false,
      unavailableReason: 'unsupported_effort',
      unavailableTargets: { task: 'unsupported_effort' },
    });

    // tool_call: false on coordinator -> unsupported_tool_call.
    const noToolModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
    noToolModels['MiniMax-M4']!.tool_call = false;
    const noToolConfig = managedMinimaxConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: { authMode: 'managed-login', baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1' },
          models: noToolModels,
        },
      },
    });
    expect(bunnyPresetViews(noToolConfig, undefined)[0]).toMatchObject({
      available: false,
      unavailableReason: 'unsupported_tool_call',
      unavailableTargets: { coordinator: 'unsupported_tool_call' },
    });

    // Unsupported context window on remote preset task.
    const badWindowRemote = parseBunnyRemotePolicy({
      model_presets: [
        {
          id: 'bad-win',
          labels: { en: 'Bad Window', 'zh-Hans': '无效窗口' },
          coordinator: { model: 'minimax/MiniMax-M4', effort: 'medium' },
          task: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high', context_window: 12345 },
        },
      ],
    });
    expect(bunnyPresetViews(managedMinimaxConfig(), badWindowRemote)[0]).toMatchObject({
      available: false,
      unavailableReason: 'unsupported_context_window',
      unavailableTargets: { task: 'unsupported_context_window' },
    });

    // Disabled model (`enabled: false`) -> MODEL_NOT_AVAILABLE_FOR_ROUTE.
    const disabledM4Models = structuredClone(OFFICIAL_MINIMAX_MODELS);
    disabledM4Models['MiniMax-M4']!.enabled = false;
    const disabledM4Config = managedMinimaxConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: { authMode: 'managed-login', baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1' },
          models: disabledM4Models,
        },
      },
    });
    expect(bunnyPresetViews(disabledM4Config, undefined)[0]).toMatchObject({
      available: false,
      unavailableReason: 'MODEL_NOT_AVAILABLE_FOR_ROUTE',
      unavailableTargets: { coordinator: 'MODEL_NOT_AVAILABLE_FOR_ROUTE' },
    });

    // Managed switchable thinking defaulting to off -> unsupported_effort (effort would be stripped).
    const switchableOffModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
    switchableOffModels['MiniMax-M4']!.thinking_config = {
      mode: 'switchable',
      default_value: 'false',
    };
    const switchableOffConfig = managedMinimaxConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: { authMode: 'managed-login', baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1' },
          models: switchableOffModels,
        },
      },
    });
    expect(bunnyPresetViews(switchableOffConfig, undefined)[0]).toMatchObject({
      available: false,
      unavailableReason: 'unsupported_effort',
      unavailableTargets: { coordinator: 'unsupported_effort' },
    });
  });

  it('rejects disabled thinking variant and max-output mismatch in sessionMatchesBunnyPreset', () => {
    const config = managedMinimaxConfig();
    const preset = bunnyPresetViews(config, undefined)[0]!;
    const fields = bunnyPresetFields(config, preset);
    const matchingRoot = makeRoot({
      effectiveModel: fields.effectiveModel,
      effectiveModelVariant: fields.effectiveModelVariant ?? undefined,
      effectiveModelThinking: fields.effectiveModelThinking ?? undefined,
      effectiveModelContextWindow: fields.effectiveModelContextWindow ?? undefined,
      effectiveModelMaxOutputTokens: fields.effectiveModelMaxOutputTokens ?? undefined,
      bunnyModelPlan: fields.bunnyModelPlan,
    });
    expect(sessionMatchesBunnyPreset(matchingRoot, fields)).toBe(true);
    expect(sessionMatchesBunnyPreset({ ...matchingRoot, effectiveModelVariant: '' }, fields)).toBe(
      false,
    );
    expect(
      sessionMatchesBunnyPreset({ ...matchingRoot, effectiveModelVariant: 'none-thinking' }, fields),
    ).toBe(false);
    expect(
      sessionMatchesBunnyPreset({ ...matchingRoot, effectiveModelMaxOutputTokens: 4096 }, fields),
    ).toBe(false);
  });

  it('resolves retired task replacement, strips stale task effort/window, and detects only confirmed official inverted pairings', async () => {
    // Retired Flash with M4 as delivered default -> effectiveTaskModel reports replacement & drops stale high -> max.
    const m4OnlyConfig = managedMinimaxConfig({
      defaultModel: 'minimax/MiniMax-M4',
      provider: {
        minimax: {
          name: 'MiniMax',
          options: { authMode: 'managed-login', baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1' },
          model_order: ['MiniMax-M4'],
          models: { 'MiniMax-M4': structuredClone(OFFICIAL_MINIMAX_MODELS['MiniMax-M4']!) },
        },
      },
    });
    const rootWithBalanced = makeRoot({
      effectiveModel: 'minimax/MiniMax-M4',
      effectiveModelVariant: 'thinking',
      effectiveModelThinking: { effort: 'medium' },
      bunnyModelPlan: {
        id: 'balanced',
        automatic: true,
        task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
      },
    });
    const effectiveTask = resolveBunnyEffectiveTaskModel({
      config: m4OnlyConfig,
      root: rootWithBalanced,
      savedTaskSetting: undefined,
      remote: undefined,
    });
    expect(effectiveTask).toMatchObject({
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      effort: 'max',
      source: 'preset',
      replacedFrom: 'minimax/MiniMax-M3.1-Flash',
    });

    // Same model ID whose effort became forced_off -> stale effort stripped on both dispatch and projection.
    const forcedOffModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
    forcedOffModels['MiniMax-M3.1-Flash']!.thinking_config = { mode: 'forced_off' };
    const forcedOffConfig = managedMinimaxConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: { authMode: 'managed-login', baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1' },
          models: forcedOffModels,
        },
      },
    });
    const forcedOffEffective = resolveBunnyEffectiveTaskModel({
      config: forcedOffConfig,
      root: rootWithBalanced,
      savedTaskSetting: undefined,
      remote: undefined,
    });
    expect(forcedOffEffective?.effort).toBeUndefined();
    const resolveDispatch = bunnyTaskModel(
      {
        taskModelState: async () => ({
          stored: true,
          model: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
        }),
      },
      { modelConfig: () => forcedOffConfig },
      createLogger(),
      () => undefined,
    );
    expect(await resolveDispatch('bunny', undefined)).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
    });

    // Inverted pairing detection: official Flash coordinator + official M4 task -> advisory with recommendedPresetId.
    const official = managedMinimaxConfig();
    const presets = bunnyPresetViews(official, undefined);
    expect(
      detectBunnyInvertedModelPairing({
        config: official,
        coordinator: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash' },
        task: { providerId: 'minimax', modelId: 'MiniMax-M4' },
        presets,
      }),
    ).toEqual({
      code: 'inverted_coordinator_task_models',
      coordinatorModel: 'minimax/MiniMax-M3.1-Flash',
      taskModel: 'minimax/MiniMax-M4',
      recommendedPresetId: 'balanced',
    });

    // When host explicitly withdraws presets (`[]`), advisory omits recommendedPresetId.
    expect(
      detectBunnyInvertedModelPairing({
        config: official,
        coordinator: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash' },
        task: { providerId: 'minimax', modelId: 'MiniMax-M4' },
        presets: [],
      }),
    ).toEqual({
      code: 'inverted_coordinator_task_models',
      coordinatorModel: 'minimax/MiniMax-M3.1-Flash',
      taskModel: 'minimax/MiniMax-M4',
    });

    // Third-party custom provider using the exact same model IDs is NEVER flagged.
    const thirdParty = managedMinimaxConfig({
      defaultModel: 'custom_provider:relay/MiniMax-M3.1-Flash',
      custom_provider: {
        relay: {
          name: 'Relay',
          enabled: true,
          models: {
            'MiniMax-M3.1-Flash': { name: 'Flash' },
            'MiniMax-M4': { name: 'M4' },
          },
        },
      },
    });
    expect(
      detectBunnyInvertedModelPairing({
        config: thirdParty,
        coordinator: { providerId: 'custom_provider:relay', modelId: 'MiniMax-M3.1-Flash' },
        task: { providerId: 'custom_provider:relay', modelId: 'MiniMax-M4' },
        presets: [],
      }),
    ).toBeUndefined();

    // readBunnyTaskModelSnapshot distinguishes plan.task=null (blocks legacy row & remote) from plan.task=undefined (inherits legacy row).
    expect(
      readBunnyTaskModelSnapshot(
        { bunnyModelPlan: { task: null } },
        { providerId: 'minimax', modelId: 'MiniMax-M4' },
      ),
    ).toEqual({ stored: true });
    expect(
      readBunnyTaskModelSnapshot(
        { bunnyModelPlan: { automatic: true } },
        { providerId: 'minimax', modelId: 'MiniMax-M4' },
      ),
    ).toEqual({
      stored: true,
      model: { providerId: 'minimax', modelId: 'MiniMax-M4' },
      origin: 'saved_setting',
    });

    // resolveBunnyEffectiveCoordinatorModel projects legacy Flash session cleanly without side effects.
    const legacyRoot = makeRoot({
      effectiveModel: 'minimax/MiniMax-M3.1-Flash',
      effectiveModelVariant: 'thinking',
      effectiveModelThinking: { effort: 'medium' },
      effectiveModelContextWindow: 512000,
    });
    expect(
      resolveBunnyEffectiveCoordinatorModel({
        config: official,
        root: legacyRoot,
        remote: undefined,
      }),
    ).toEqual({
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      variant: 'thinking',
      effort: 'medium',
      contextLimit: 512000,
      source: 'session',
    });
  });

  it('cleans stale automatic parameters when a bound model becomes forced_off or drops an effort level, stays idempotent, preserves manual roots, and auto-recovers', async () => {
    const official = managedMinimaxConfig();
    const store = createMemoryRecords(makeRoot());
    await withBunnyMainEffort(store.records, official, store.current(), {
      logger: createLogger(),
    });
    expect(store.current()).toMatchObject({
      effectiveModel: 'minimax/MiniMax-M4',
      effectiveModelVariant: 'thinking',
      effectiveModelThinking: { effort: 'medium' },
      bunnyModelPlan: {
        id: 'balanced',
        automatic: true,
        task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
      },
    });

    // Catalog updates MiniMax-M4 to forced_off -> balanced becomes unavailable.
    const forcedOffModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
    forcedOffModels['MiniMax-M4']!.thinking_config = { mode: 'forced_off' };
    const forcedOffConfig = managedMinimaxConfig({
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

    // Before DB write, read-only preview already strips stale thinking params.
    const previewed = previewBunnyRootSession(forcedOffConfig, store.current(), {});
    expect(previewed.effectiveModelVariant).toBeNull();
    expect(previewed.effectiveModelThinking).toBeNull();
    expect(previewed.bunnyModelPlan).toEqual({
      task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
      automatic: true,
    });

    // withBunnyMainEffort persists the cleanup so queue admission succeeds without throwing.
    const cleaned = await withBunnyMainEffort(store.records, forcedOffConfig, store.current(), {
      logger: createLogger(),
    });
    expect(cleaned.effectiveModel).toBe('minimax/MiniMax-M4');
    expect(cleaned.effectiveModelVariant).toBeUndefined();
    expect(cleaned.effectiveModelThinking).toBeUndefined();
    expect(cleaned.bunnyModelPlan).toEqual({
      task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
      automatic: true,
    });
    expect(freezeManagedQueueModel(forcedOffConfig, cleaned)).toMatchObject({
      provider_id: 'minimax',
      model_id: 'MiniMax-M4',
      reasoning: false,
    });

    // Repeated call is strictly idempotent (zero additional writes).
    const writesAfterClean = store.mutateSession.mock.calls.length;
    await withBunnyMainEffort(store.records, forcedOffConfig, store.current(), {
      logger: createLogger(),
    });
    expect(store.mutateSession).toHaveBeenCalledTimes(writesAfterClean);

    // When M4 recovers back to forced_on, automatic root re-adopts balanced cleanly.
    const recovered = await withBunnyMainEffort(store.records, official, store.current(), {
      logger: createLogger(),
    });
    expect(recovered).toMatchObject({
      effectiveModel: 'minimax/MiniMax-M4',
      effectiveModelVariant: 'thinking',
      effectiveModelThinking: { effort: 'medium' },
      bunnyModelPlan: {
        id: 'balanced',
        automatic: true,
        task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
      },
    });

    // Direct open-chat enqueue helper also cleans stale parameters when called before ensure().
    const directStore = createMemoryRecords(store.current());
    const directCleaned = await repairAutomaticBunnyRootParameters(
      directStore.records,
      forcedOffConfig,
      directStore.current(),
    );
    expect(directCleaned.effectiveModelVariant).toBeUndefined();
    expect(directCleaned.effectiveModelThinking).toBeUndefined();
    expect(freezeManagedQueueModel(forcedOffConfig, directCleaned)).toMatchObject({
      provider_id: 'minimax',
      model_id: 'MiniMax-M4',
      reasoning: false,
    });

    // Dropped effort option (`medium` removed while still forced_on) clears only invalid thinking.
    const narrowEffortModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
    narrowEffortModels['MiniMax-M4']!.thinking = {
      effortOptions: ['low', 'high'],
      defaultEffort: 'low',
    };
    const narrowEffortConfig = managedMinimaxConfig({
      provider: {
        minimax: {
          name: 'MiniMax',
          options: {
            authMode: 'managed-login',
            baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1',
          },
          models: narrowEffortModels,
        },
      },
    });
    const effortStore = createMemoryRecords(store.current());
    const effortCleaned = await withBunnyMainEffort(
      effortStore.records,
      narrowEffortConfig,
      effortStore.current(),
      { logger: createLogger() },
    );
    expect(effortCleaned.effectiveModelVariant).toBe('thinking');
    expect(effortCleaned.effectiveModelThinking).toBeUndefined();
    const frozenAfterDroppedEffort = freezeManagedQueueModel(narrowEffortConfig, effortCleaned);
    expect(frozenAfterDroppedEffort).toMatchObject({
      provider_id: 'minimax',
      model_id: 'MiniMax-M4',
      reasoning: true,
    });
    expect(frozenAfterDroppedEffort?.thinking).toBeUndefined();

    // A manually locked root (no automatic flag) is NEVER silently rewritten.
    const manualStore = createMemoryRecords(
      makeRoot({
        effectiveModel: 'minimax/MiniMax-M4',
        effectiveModelVariant: 'thinking',
        effectiveModelThinking: { effort: 'medium' },
        bunnyModelPlan: {
          id: 'balanced',
          task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
        },
      }),
    );
    await withBunnyMainEffort(manualStore.records, forcedOffConfig, manualStore.current(), {
      logger: createLogger(),
    });
    await repairAutomaticBunnyRootParameters(
      manualStore.records,
      forcedOffConfig,
      manualStore.current(),
    );
    expect(manualStore.mutateSession).not.toHaveBeenCalled();
  });

  it('matches actual modelRefForModel effort retention across managed_token_plan, minimax_api, and minimax API-key routes for all thinking modes', () => {
    const routes: Array<{
      readonly name: string;
      readonly providerId: string;
      readonly managed: boolean;
      readonly buildConfig: (models: typeof OFFICIAL_MINIMAX_MODELS) => LocalRuntimeConfig;
    }> = [
      {
        name: 'managed_token_plan',
        providerId: 'minimax',
        managed: true,
        buildConfig: (models) =>
          managedMinimaxConfig({
            defaultModel: 'minimax/MiniMax-M3.1-Flash',
            provider: {
              minimax: {
                name: 'MiniMax',
                options: {
                  authMode: 'managed-login',
                  baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1',
                },
                models,
              },
            },
          }),
      },
      {
        name: 'minimax_api',
        providerId: 'minimax_api',
        managed: false,
        buildConfig: (models) =>
          managedMinimaxConfig({
            defaultModel: 'minimax_api/MiniMax-M3.1-Flash',
            provider: {
              minimax: {
                name: 'MiniMax',
                options: {
                  authMode: 'managed-login',
                  baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1',
                },
                models,
              },
            },
          }),
      },
      {
        name: 'minimax_with_api_key',
        providerId: 'minimax',
        managed: false,
        buildConfig: (models) =>
          managedMinimaxConfig({
            defaultModel: 'minimax/MiniMax-M3.1-Flash',
            minimaxModelSource: 'minimax_api_key',
            provider: {
              minimax: {
                name: 'MiniMax',
                options: {
                  authMode: 'managed-login',
                  baseURL: 'https://agent.minimax.io/mavis/api/v1/llm/v1',
                },
                models,
              },
            },
          }),
      },
    ];

    const modes: Array<{
      readonly name: string;
      readonly thinkingConfig: NonNullable<(typeof OFFICIAL_MINIMAX_MODELS)['MiniMax-M4']>['thinking_config'];
      readonly expectedAvailable: boolean;
    }> = [
      { name: 'forced_on', thinkingConfig: { mode: 'forced_on' }, expectedAvailable: true },
      { name: 'forced_off', thinkingConfig: { mode: 'forced_off' }, expectedAvailable: false },
      {
        name: 'switchable_default_true',
        thinkingConfig: { mode: 'switchable', default_value: 'true' },
        expectedAvailable: true,
      },
      {
        name: 'switchable_default_false',
        thinkingConfig: { mode: 'switchable', default_value: 'false' },
        expectedAvailable: false,
      },
      {
        name: 'switchable_default_omitted',
        thinkingConfig: { mode: 'switchable' },
        expectedAvailable: false,
      },
    ];

    for (const route of routes) {
      for (const mode of modes) {
        // Test coordinator (M4) in this mode while task (Flash) stays forced_on.
        const coordModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
        coordModels['MiniMax-M4']!.thinking_config = mode.thinkingConfig;
        const coordConfig = route.buildConfig(coordModels);
        const [coordView] = bunnyPresetViews(coordConfig, undefined);

        const coordEntry = modelConfigForRef(coordConfig, route.providerId, 'MiniMax-M4');
        const coordRef = modelRefForModel(route.providerId, 'MiniMax-M4', coordEntry, {
          managed: route.managed,
          thinking: { effort: 'medium' },
        });
        const coordActualEffort = route.managed
          ? coordRef.thinking_effort
          : readSelectedThinkingEffort(coordRef.capabilities as Record<string, unknown> | undefined);
        const coordRetainsEffort =
          coordRef.thinking_level !== ThinkingLevel.OFF && coordActualEffort === 'medium';

        expect(coordRetainsEffort, `${route.name}/${mode.name} coordinator ref`).toBe(
          mode.expectedAvailable,
        );
        expect(coordView?.available, `${route.name}/${mode.name} coordinator view`).toBe(
          mode.expectedAvailable,
        );
        if (!mode.expectedAvailable) {
          expect(coordView?.unavailableReason).toBe('unsupported_effort');
          expect(coordView?.unavailableTargets).toEqual({ coordinator: 'unsupported_effort' });
        }

        // Test task (M3.1-Flash) in this mode while coordinator (M4) stays forced_on.
        const taskModels = structuredClone(OFFICIAL_MINIMAX_MODELS);
        taskModels['MiniMax-M3.1-Flash']!.thinking_config = mode.thinkingConfig;
        const taskConfig = route.buildConfig(taskModels);
        const [taskView] = bunnyPresetViews(taskConfig, undefined);

        const taskEntry = modelConfigForRef(taskConfig, route.providerId, 'MiniMax-M3.1-Flash');
        const taskRef = modelRefForModel(route.providerId, 'MiniMax-M3.1-Flash', taskEntry, {
          managed: route.managed,
          thinking: { effort: 'high' },
        });
        const taskActualEffort = route.managed
          ? taskRef.thinking_effort
          : readSelectedThinkingEffort(taskRef.capabilities as Record<string, unknown> | undefined);
        const taskRetainsEffort =
          taskRef.thinking_level !== ThinkingLevel.OFF && taskActualEffort === 'high';

        expect(taskRetainsEffort, `${route.name}/${mode.name} task ref`).toBe(
          mode.expectedAvailable,
        );
        expect(taskView?.available, `${route.name}/${mode.name} task view`).toBe(
          mode.expectedAvailable,
        );
        if (!mode.expectedAvailable) {
          expect(taskView?.unavailableReason).toBe('unsupported_effort');
          expect(taskView?.unavailableTargets).toEqual({ task: 'unsupported_effort' });
          const effectiveTask = resolveBunnyEffectiveTaskModel({
            config: taskConfig,
            root: makeRoot({
              bunnyModelPlan: {
                id: 'balanced',
                automatic: true,
                task: { providerId: route.providerId, modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
              },
            }),
            savedTaskSetting: undefined,
            remote: undefined,
          });
          expect(effectiveTask?.effort).toBeUndefined();
        }
      }
    }
  });
});
