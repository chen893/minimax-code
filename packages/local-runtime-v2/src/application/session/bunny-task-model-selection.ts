import { isBunnyAgentName } from '@mavis/shared/agent-avatar';
import type { ConversationModelSelection } from '@mavis/conversation-contract';
import type {
  BunnyEffectiveTaskModel,
  BunnyService,
  BunnyTaskModel,
  BunnyTaskModelSource,
} from '../../service/bunny/index.js';
import {
  formatModelKey,
  modelConfigForRef,
  resolveSavedAgentModelReplacement,
  sanitizeStoredModelParameters,
  type LocalRuntimeConfig,
} from '../../service/model-system/index.js';
import type { SessionRecord } from '../../service/session-system/index.js';
import type { PluginServiceLogger } from '../../service/plugin-system/index.js';
import {
  isThinkingDisabledForSelection,
  resolveFallbackBunnyTaskChoice,
  withBunnyTaskEffort,
  type BunnyRemoteModelDefaults,
} from './bunny-model-defaults.js';
import { TaskModelLoginRequiredError } from './bunny-task-model-check.js';

export interface BunnyTaskModelOwners {
  /** Current model config; lets a retired task model fall back on its own provider. */
  readonly modelConfig?: () => LocalRuntimeConfig;
  /** Resolution-only task model check, run before a task is created and before a save. */
  readonly taskModelCheck?: (model: ConversationModelSelection) => Promise<void>;
}

export interface BunnyStoredTaskModelState {
  readonly stored: boolean;
  readonly model?: BunnyTaskModel;
  readonly origin?: 'preset' | 'session_plan' | 'saved_setting';
}

/**
 * Pure task-model state read from an already-fetched Root record and `bunny.taskModel` setting
 * snapshot: `root.bunnyModelPlan.task` (object or explicit `null`) takes precedence over the
 * legacy `bunny_settings` row (object or explicit `null`).
 */
export function readBunnyTaskModelSnapshot(
  root: Pick<SessionRecord, 'bunnyModelPlan'> | undefined,
  savedTaskSetting: unknown,
): BunnyStoredTaskModelState {
  const plan = root?.bunnyModelPlan;
  if (plan?.task !== undefined) {
    if (plan.task === null) return { stored: true };
    return {
      stored: true,
      model: plan.task,
      origin: plan.id ? 'preset' : 'session_plan',
    };
  }
  if (savedTaskSetting === undefined) return { stored: false };
  if (savedTaskSetting === null) return { stored: true };
  return {
    stored: true,
    model: savedTaskSetting as BunnyTaskModel,
    origin: 'saved_setting',
  };
}

function normalizeBunnyTaskSelection(
  model: BunnyTaskModel,
  config: LocalRuntimeConfig | undefined,
  logger?: PluginServiceLogger,
): {
  readonly selection: ConversationModelSelection;
  readonly replacedFrom?: string;
} {
  const replacement = config ? resolveSavedAgentModelReplacement(config, model) : undefined;
  if (replacement) {
    logger?.warn(
      {
        event: 'bunny_task_model_replaced',
        from: formatModelKey(model.providerId, model.modelId),
        to: formatModelKey(replacement.providerId, replacement.modelId),
      },
      'Bunny task model is no longer available; using the provider default',
    );
    return {
      selection: { ...replacement },
      replacedFrom: formatModelKey(model.providerId, model.modelId),
    };
  }
  const { effort, variant, contextLimit, ...identity } = model;
  if (!config) {
    return {
      selection: {
        ...identity,
        ...(variant !== undefined ? { variant } : {}),
        ...(contextLimit !== undefined ? { contextLimit } : {}),
        ...(effort ? { thinking: { effort } } : {}),
      },
    };
  }
  const sanitized = sanitizeStoredModelParameters(config, model.providerId, model.modelId, {
    variant,
    thinking: effort ? { effort } : undefined,
    contextLimit,
  });
  const modelConfig = modelConfigForRef(config, model.providerId, model.modelId);
  const thinkingDisabled = isThinkingDisabledForSelection(modelConfig, sanitized.variant);
  return {
    selection: {
      ...identity,
      ...(sanitized.variant !== undefined ? { variant: sanitized.variant } : {}),
      ...(sanitized.contextLimit !== undefined ? { contextLimit: sanitized.contextLimit } : {}),
      ...(!thinkingDisabled && sanitized.thinking ? { thinking: sanitized.thinking } : {}),
    },
  };
}

/**
 * Pure read-only projection of the exact model the next Bunny assignment dispatch will resolve to,
 * sharing replacement, parameter sanitization, and fallback logic with {@link bunnyTaskModel}
 * without triggering storage writes or recursive Root materialization.
 */
export function resolveBunnyEffectiveTaskModel(input: {
  readonly config: LocalRuntimeConfig | undefined;
  readonly root: Pick<SessionRecord, 'bunnyModelPlan'> | undefined;
  readonly savedTaskSetting: unknown;
  readonly remote: BunnyRemoteModelDefaults | undefined;
}): BunnyEffectiveTaskModel | undefined {
  const { config, root, savedTaskSetting, remote } = input;
  const { stored, model, origin } = readBunnyTaskModelSnapshot(root, savedTaskSetting);
  if (model) {
    const { selection, replacedFrom } = normalizeBunnyTaskSelection(model, config);
    const resolved = config ? withBunnyTaskEffort(config, selection, undefined) : selection;
    if (!resolved?.providerId || !resolved.modelId) return undefined;
    const source: BunnyTaskModelSource = origin ?? 'saved_setting';
    return {
      providerId: resolved.providerId,
      modelId: resolved.modelId,
      ...(resolved.variant !== undefined ? { variant: resolved.variant } : {}),
      ...(resolved.thinking?.effort ? { effort: resolved.thinking.effort } : {}),
      ...(resolved.contextLimit !== undefined ? { contextLimit: resolved.contextLimit } : {}),
      source,
      ...(replacedFrom ? { replacedFrom } : {}),
    };
  }
  if (!config) return undefined;
  const fallback = resolveFallbackBunnyTaskChoice(config, stored ? undefined : remote);
  if (!fallback) return undefined;
  return {
    providerId: fallback.choice.providerId,
    modelId: fallback.choice.modelId,
    ...(fallback.choice.variant !== undefined ? { variant: fallback.choice.variant } : {}),
    ...(fallback.choice.thinking?.effort ? { effort: fallback.choice.thinking.effort } : {}),
    ...(fallback.choice.contextLimit !== undefined
      ? { contextLimit: fallback.choice.contextLimit }
      : {}),
    source: fallback.source,
  };
}

/** Saving a task model checks what a task would run: a retired official model as its replacement. */
export function withTaskModelCheck(owners: BunnyTaskModelOwners, logger: PluginServiceLogger) {
  const check = owners.taskModelCheck;
  if (!check) return {};
  return {
    validateTaskModel: async (model: BunnyTaskModel) => {
      try {
        await check(normalizeBunnyTaskSelection(model, owners.modelConfig?.(), logger).selection);
      } catch (error) {
        // Signing in is the user's state, not the model's: the dispatch on it says so then.
        if (error instanceof TaskModelLoginRequiredError) return;
        throw error;
      }
    },
  };
}

/**
 * The model a task Bunny dispatches runs on: the task model the user saved, else Apollo's
 * `agent_config.bunny.default_task_model` while the setting was never written at all, else the
 * Runtime default; with the task default effort when none was chosen (requirement 5.1). Only the
 * user picks it: a model named on Bunny's behalf is ignored. A task model the
 * user saved, or cleared on purpose, is never replaced by the remote default.
 * Other assigners keep the model they named.
 */
export function bunnyTaskModel(
  bunny: Pick<BunnyService, 'taskModelState'>,
  owners: Pick<BunnyTaskModelOwners, 'modelConfig'>,
  logger: PluginServiceLogger,
  remote: () => BunnyRemoteModelDefaults | undefined,
) {
  return async (agentName: string, named: ConversationModelSelection | undefined) => {
    if (!isBunnyAgentName(agentName)) return named;
    const config = owners.modelConfig?.();
    const { stored, model } = await bunny.taskModelState();
    const selection = model ? normalizeBunnyTaskSelection(model, config, logger).selection : undefined;
    if (!config) return selection;
    // A task model the user saved — or cleared on purpose — is never replaced by a remote default;
    // only a setting that was never written at all may take Apollo's.
    return withBunnyTaskEffort(config, selection, stored ? undefined : remote(), logger);
  };
}
