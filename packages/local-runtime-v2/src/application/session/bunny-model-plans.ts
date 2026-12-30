import {
  BunnyTaskModelInvalidError,
  type BunnyModelPlanView,
  type BunnyModelStateSnapshot,
  type BunnyOptions,
} from '../../service/bunny/index.js';
import {
  SessionModelConflictError,
  type SessionRecord,
  type SessionSystemOwner,
} from '../../service/session-system/index.js';
import type { LocalRuntimeConfig } from '../../service/model-system/index.js';
import type { PluginServiceLogger } from '../../service/plugin-system/index.js';
import type { GlobalEventPublisher } from '../events.js';
import { publishModelUpdated } from './lifecycle-application.js';
import {
  activeRootModelSnapshot,
  bunnyPresetViews,
  bunnyPresetFields,
  detectBunnyInvertedModelPairing,
  previewBunnyRootSession,
  resolveBunnyEffectiveCoordinatorModel,
  sessionMatchesBunnyPreset,
  type BunnyRemoteModelDefaults,
} from './bunny-model-defaults.js';
import {
  readBunnyTaskModelSnapshot,
  resolveBunnyEffectiveTaskModel,
} from './bunny-task-model-selection.js';

function isActiveRootRecord(root: SessionRecord | undefined): root is SessionRecord {
  return Boolean(root && root.sessionType === 'root' && !root.archived);
}

export function createBunnyModelPlans(options: {
  config(): LocalRuntimeConfig | undefined;
  policy(): BunnyRemoteModelDefaults | undefined;
  activeRoot(): Promise<SessionRecord | undefined>;
  /** Pure read-only lookup for the active Bunny root without triggering ensure/materialization. */
  peekRoot?(): Promise<SessionRecord | undefined>;
  /** Pure read-only lookup for `bunny_settings['bunny.taskModel']`. */
  readSavedTaskModel?(): unknown;
  records: Pick<SessionSystemOwner['sessions']['records'], 'requireSession' | 'mutateSession'>;
  validate: BunnyOptions['validateTaskModel'];
  publish: GlobalEventPublisher;
  logger?: Pick<PluginServiceLogger, 'warn'>;
}): NonNullable<BunnyOptions['modelPlans']> {
  let lastLoggedAdvisoryKey: string | undefined;

  async function assertActiveRootSession(sessionId: string): Promise<void> {
    if (!options.peekRoot) return;
    const active = await options.peekRoot();
    if (!active || active.sessionId !== sessionId) {
      throw new BunnyTaskModelInvalidError('Bunny model settings changed');
    }
  }

  function buildView(root: SessionRecord): BunnyModelPlanView {
    const config = options.config();
    const policy = options.policy();
    const savedTaskSetting = options.readSavedTaskModel?.();
    const inheritsSavedTaskModel =
      root.bunnyModelPlan?.task === undefined && savedTaskSetting !== undefined;
    const effectiveRoot = isActiveRootRecord(root)
      ? previewBunnyRootSession(config, root, {
          remote: policy,
          suppressDefaultPreset: inheritsSavedTaskModel,
        })
      : root;
    const modelPresets = bunnyPresetViews(config, policy);
    const plan = effectiveRoot.bunnyModelPlan;
    const preset = modelPresets.find((p) => p.id === plan?.id);
    const fields = config && preset?.available && bunnyPresetFields(config, preset);
    const matches = fields && sessionMatchesBunnyPreset(effectiveRoot, fields);
    const modelPresetId = matches ? preset?.id : undefined;
    const storedTask = readBunnyTaskModelSnapshot(effectiveRoot, savedTaskSetting);
    const effectiveCoordinatorModel = resolveBunnyEffectiveCoordinatorModel({
      config,
      root: effectiveRoot,
      remote: policy,
      matchedPresetId: modelPresetId,
    });
    const effectiveTaskModel = resolveBunnyEffectiveTaskModel({
      config,
      root: effectiveRoot,
      savedTaskSetting,
      remote: policy,
    });
    const modelAdvisory = detectBunnyInvertedModelPairing({
      config,
      coordinator: effectiveCoordinatorModel,
      task: effectiveTaskModel,
      presets: modelPresets,
    });
    const advisoryKey = modelAdvisory
      ? `${effectiveRoot.sessionId}|${modelAdvisory.coordinatorModel}|${modelAdvisory.taskModel}|${modelAdvisory.recommendedPresetId ?? ''}`
      : undefined;
    if (modelAdvisory && advisoryKey && advisoryKey !== lastLoggedAdvisoryKey) {
      lastLoggedAdvisoryKey = advisoryKey;
      options.logger?.warn(
        {
          event: 'bunny_inverted_model_pairing_detected',
          sessionId: effectiveRoot.sessionId,
          coordinatorModel: modelAdvisory.coordinatorModel,
          taskModel: modelAdvisory.taskModel,
          ...(modelAdvisory.recommendedPresetId
            ? { recommendedPresetId: modelAdvisory.recommendedPresetId }
            : {}),
        },
        'Bunny is running with a Flash coordinator and flagship task model; consider applying a balanced preset',
      );
    } else if (!advisoryKey) {
      lastLoggedAdvisoryKey = undefined;
    }
    return {
      modelPresets,
      modelPresetId,
      taskModel: storedTask.model,
      ...(effectiveCoordinatorModel ? { effectiveCoordinatorModel } : {}),
      ...(effectiveTaskModel ? { effectiveTaskModel } : {}),
      ...(modelAdvisory ? { modelAdvisory } : {}),
    };
  }

  return {
    activeTask: async () => {
      const task = (await options.activeRoot())?.bunnyModelPlan?.task;
      return task === undefined ? undefined : { task };
    },
    changeTask: async (model) => {
      const root = await options.activeRoot();
      if (!root?.bunnyModelPlan) return false;
      if (!isActiveRootRecord(root)) {
        throw new BunnyTaskModelInvalidError('Bunny model settings changed');
      }
      try {
        const updated = await options.records.mutateSession(
          root.sessionId,
          { bunnyModelPlan: { task: model ?? null } },
          activeRootModelSnapshot(root),
        );
        publishModelUpdated(options.publish, updated);
        return true;
      } catch (error) {
        if (error instanceof SessionModelConflictError) {
          throw new BunnyTaskModelInvalidError('Bunny model settings changed');
        }
        throw error;
      }
    },
    view: async (sessionId) => buildView(await options.records.requireSession(sessionId)),
    peekModelState: async (): Promise<BunnyModelStateSnapshot | undefined> => {
      const root = await options.peekRoot?.();
      if (!root) return undefined;
      return { mainSessionId: root.sessionId, ...buildView(root) };
    },
    apply: async (sessionId, id) => {
      const root = await options.records.requireSession(sessionId);
      if (!isActiveRootRecord(root)) {
        throw new BunnyTaskModelInvalidError('Bunny model settings changed');
      }
      await assertActiveRootSession(sessionId);
      if (!id) {
        try {
          await options.records.mutateSession(
            sessionId,
            { bunnyModelPlan: { task: root.bunnyModelPlan?.task } },
            activeRootModelSnapshot(root),
          );
        } catch (error) {
          if (error instanceof SessionModelConflictError) {
            throw new BunnyTaskModelInvalidError('Bunny model settings changed');
          }
          throw error;
        }
        return;
      }
      const config = options.config();
      const preset = bunnyPresetViews(config, options.policy()).find((p) => p.id === id);
      if (!config || !preset?.available) {
        const detail = preset?.unavailableReason ? ` (${preset.unavailableReason})` : '';
        throw new BunnyTaskModelInvalidError(`Model preset is unavailable${detail}`);
      }
      const check = options.validate;
      try {
        await Promise.all([check?.(preset.coordinator), check?.(preset.task)]);
      } catch (error) {
        throw new BunnyTaskModelInvalidError(
          error instanceof Error ? error.message : String(error),
        );
      }
      // Re-verify after async validation and enforce atomically inside the SQLite transaction.
      await assertActiveRootSession(sessionId);
      const latest = await options.records.requireSession(sessionId);
      if (!isActiveRootRecord(latest)) {
        throw new BunnyTaskModelInvalidError('Bunny model settings changed');
      }
      try {
        const updated = await options.records.mutateSession(
          sessionId,
          bunnyPresetFields(config, preset),
          activeRootModelSnapshot(root),
        );
        publishModelUpdated(options.publish, updated);
      } catch (error) {
        if (error instanceof SessionModelConflictError) {
          throw new BunnyTaskModelInvalidError('Bunny model settings changed');
        }
        throw error;
      }
    },
  };
}
