import {
  getRuntimePresetKey,
  isOfficialCatalogRoute,
  resolveModelAvailability,
  resolveModelCallRoute,
  resolveModelReplacement,
  type BunnyRemoteModelPreset,
  type BunnyRemotePolicy,
} from '@mavis/config';
import type { ConversationModelSelection } from '@mavis/conversation-contract';
import { ThinkingLevel } from '@mavis/protocol';
import {
  formatModelKey,
  modelConfigForRef,
  modelRefForModel,
  normalizeModelThinkingEffortOptions,
  parseSourceQualifiedModelKey,
  readRuntimeDefaultModelSelection,
  readSelectedThinkingEffort,
  resolveLegacyMinimaxModel,
  resolveRequestedSessionModel,
  resolveThinkingLevel,
  sanitizeStoredModelParameters,
  type LocalRuntimeConfig,
} from '../../service/model-system/index.js';
import type { SessionRecord, SessionSystemOwner } from '../../service/session-system/index.js';
import type {
  BunnyEffectiveCoordinatorModel,
  BunnyModelAdvisory,
  BunnyModelPreset,
  BunnyModelPresetUnavailableTargets,
  BunnyModelUnavailableReason,
  BunnyTaskModel,
} from '../../service/bunny/index.js';
import type { PluginServiceLogger } from '../../service/plugin-system/index.js';

/**
 * The two Apollo `agent_config.bunny` model defaults, as the owning product parsed them. Each names
 * a model and may pin the thinking effort and the context window it should run at; whatever it
 * leaves out stays Bunny's own rule (main conversation lowest effort, task highest) and the model's
 * own window, so a rollout only has to spell out what it wants to change.
 */
export type BunnyRemoteModelDefaults = Pick<
  BunnyRemotePolicy,
  | 'defaultModel'
  | 'defaultTaskModel'
  | 'modelPresets'
  | 'defaultModelPresetId'
  | 'defaultModelPresetPending'
>;

/**
 * Single built-in Bunny role pairing for confirmed official MiniMax routes.
 * Routing binds the active official provider (`minimax` or `minimax_api`) at resolution time.
 */
export const BUILTIN_BUNNY_BALANCED_PRESET = {
  id: 'balanced',
  labels: {
    en: 'Balanced',
    'zh-Hans': '均衡',
  },
  coordinator: {
    modelId: 'MiniMax-M4',
    effort: 'medium',
  },
  task: {
    modelId: 'MiniMax-M3.1-Flash',
    effort: 'high',
  },
} as const;

/** Which of the two remote defaults a resolution reads. */
type BunnyRemoteModelTarget = 'main' | 'task';

/**
 * Requirement 5.1: Bunny's own conversation defaults to a lower reasoning effort and the tasks it
 * dispatches to a higher one. A model lists its effort options from lowest to highest; Bunny's
 * conversation takes the first level and a task the last. `default` hands the choice back to the
 * provider and is not a level. A model without effort levels gets none.
 */
type BunnyEffortEnd = 'lowest' | 'highest';

type ModelChoice = ConversationModelSelection & {
  readonly providerId: string;
  readonly modelId: string;
};

/** What applying one Apollo default needs: the catalog, which default is being read, and where to report. */
interface RemoteApplyContext {
  readonly config: LocalRuntimeConfig;
  readonly target: BunnyRemoteModelTarget;
  readonly logger?: PluginServiceLogger;
}

/** A usable Apollo default: the model it named, plus the overrides that survived validation. */
interface RemoteModelChoice {
  readonly base: ModelChoice;
  readonly effort?: string;
  readonly contextWindow?: number;
}

export interface EffectiveBunnyModelPolicy {
  readonly source: 'remote' | 'builtin' | 'none';
  readonly presets: readonly BunnyRemoteModelPreset[];
  readonly defaultPresetId?: string;
}

function namesModel(selection: ConversationModelSelection): selection is ModelChoice {
  return Boolean(selection.providerId?.trim() && selection.modelId?.trim());
}

/** The same "thinking off" reading the model application applies to a selection. */
function turnsThinkingOff(selection: ConversationModelSelection): boolean {
  return (
    selection.reasoning === false ||
    selection.variant === '' ||
    selection.variant === 'none-thinking'
  );
}

/** Matches `session-model-selection.ts` / `freezeManagedQueueModel` managed-parameter execution. */
function isManagedExecutionModel(config: LocalRuntimeConfig, providerId: string): boolean {
  return providerId === 'minimax' && config.minimaxModelSource !== 'minimax_api_key';
}

/** Whether thinking is off for this model + variant on both managed and API-key routes. */
export function isThinkingDisabledForSelection(
  modelConfig: ReturnType<typeof modelConfigForRef>,
  variant: string | undefined,
): boolean {
  if (!modelConfig) return false;
  if (modelConfig.thinking_config?.mode === 'forced_off' || modelConfig.reasoning === false) {
    return true;
  }
  return (
    modelConfig.thinking_config?.mode === 'switchable' &&
    resolveThinkingLevel(modelConfig, variant) === ThinkingLevel.OFF
  );
}

/** The effort levels a model really offers, lowest to highest; `default` is not a level. */
function effortLevels(config: LocalRuntimeConfig, selection: ModelChoice): string[] | undefined {
  const model = modelConfigForRef(config, selection.providerId, selection.modelId);
  if (!model || model.parameterErrors?.effortOptions) return undefined;
  if (isThinkingDisabledForSelection(model, selection.variant)) return undefined;
  return normalizeModelThinkingEffortOptions(model.thinking?.effortOptions)?.filter(
    (option) => option !== 'default',
  );
}

/** The single fixed window a model without `contextWindowOptions` offers, if it has one. */
function fixedContextWindow(model: NonNullable<ReturnType<typeof modelConfigForRef>>): number[] {
  return model.limit?.context === undefined ? [] : [model.limit.context];
}

/**
 * The context windows a model declares, or `undefined` when it declares none that can be pinned.
 * Mirrors what the managed model application accepts (`validateManagedContext`): it takes
 * `contextWindowOptions` when the model has the field at all and otherwise the single fixed
 * `limit.context`, and rejects any pinned window outside that set — and rejects every pinned
 * window at all when the model's context options are themselves broken. A model that declares
 * nothing therefore cannot take a pinned window, rather than taking any.
 */
function declaredContextWindows(model: ReturnType<typeof modelConfigForRef>): number[] | undefined {
  if (!model || model.parameterErrors?.contextOptions) return undefined;
  const declared = model.contextWindowOptions ?? fixedContextWindow(model);
  const usable = declared.filter((value) => Number.isSafeInteger(value) && Number(value) > 0);
  return usable.length > 0 ? usable : undefined;
}

/**
 * The selection with Bunny's default effort when it carries none. A chosen effort, a selection
 * that turns thinking off, or a model without (valid) effort options is returned unchanged.
 */
function withDefaultEffort(
  config: LocalRuntimeConfig,
  selection: ModelChoice,
  end: BunnyEffortEnd,
): ModelChoice {
  if (selection.thinking?.effort?.trim() || turnsThinkingOff(selection)) return selection;
  const levels = effortLevels(config, selection);
  if (!levels?.length) return selection;
  const effort = end === 'lowest' ? levels.at(0) : levels.at(-1);
  return effort ? { ...selection, thinking: { ...selection.thinking, effort } } : selection;
}

/**
 * The selection at the effort Apollo pinned, when the model really offers that level. An effort the
 * model does not offer — including `default`, which is not a level, and any effort at all on a
 * model whose effort options are themselves broken — is reported and leaves Bunny's own rule in
 * place; a selection that already carries an effort, or turns thinking off, is never touched.
 */
function withRemoteEffort(
  context: RemoteApplyContext,
  selection: ModelChoice,
  effort: string | undefined,
  end: BunnyEffortEnd,
): ModelChoice {
  const { config, target, logger } = context;
  if (effort === undefined) return withDefaultEffort(config, selection, end);
  if (selection.thinking?.effort?.trim() || turnsThinkingOff(selection)) return selection;
  const levels = effortLevels(config, selection);
  if (!levels?.includes(effort)) {
    logger?.warn(
      {
        event: 'bunny_remote_default_effort_unsupported',
        target,
        providerId: selection.providerId,
        modelId: selection.modelId,
        effort,
        ...(levels ? { effortOptions: levels } : {}),
      },
      "Apollo's Bunny default effort is not a level this model offers; Bunny's own rule applies",
    );
    return withDefaultEffort(config, selection, end);
  }
  logger?.info(
    {
      event: 'bunny_remote_default_effort_applied',
      target,
      providerId: selection.providerId,
      modelId: selection.modelId,
      effort,
    },
    "Bunny's default thinking effort comes from Apollo",
  );
  return { ...selection, thinking: { ...selection.thinking, effort } };
}

/**
 * The selection pinned to the context window Apollo named. Only a window the model itself declares
 * is pinned; anything else is reported and ignored, leaving the model's own window. A window the
 * model does not declare is rejected further down — the managed model application validates
 * `context_limit` against the declared set and throws for anything outside it, including on a
 * model that declares none — and that rejection would take the whole default, model and effort
 * included, down with it.
 */
function withRemoteContextWindow(
  context: RemoteApplyContext,
  selection: ModelChoice,
  contextWindow: number | undefined,
): ModelChoice {
  if (contextWindow === undefined || selection.contextLimit !== undefined) return selection;
  const { config, target, logger } = context;
  const model = modelConfigForRef(config, selection.providerId, selection.modelId);
  const declared = declaredContextWindows(model);
  if (!declared?.includes(contextWindow)) {
    logger?.warn(
      {
        event: 'bunny_remote_default_context_window_unsupported',
        target,
        providerId: selection.providerId,
        modelId: selection.modelId,
        contextWindow,
        ...(declared ? { contextWindowOptions: declared } : { contextWindowOptions: null }),
      },
      "Apollo's Bunny default context window is not one this model offers; the model's own window applies",
    );
    return selection;
  }
  logger?.info(
    {
      event: 'bunny_remote_default_context_window_applied',
      target,
      providerId: selection.providerId,
      modelId: selection.modelId,
      contextWindow,
    },
    "Bunny's default context window comes from Apollo",
  );
  return { ...selection, contextLimit: contextWindow };
}

/**
 * The model a session without a model of its own runs on, picked the way Turn preparation picks
 * it: a retired alias or model becomes its replacement and stale parameters are dropped, while
 * global thinking effort is intentionally omitted so Bunny's asymmetric low/high rule applies.
 */
export function runtimeDefaultModel(config: LocalRuntimeConfig): ModelChoice | undefined {
  const resolved = readRuntimeDefaultModelSelection(config);
  if (!resolved) return undefined;
  return {
    providerId: resolved.providerId,
    modelId: resolved.modelId,
    ...(resolved.variant !== undefined ? { variant: resolved.variant } : {}),
    ...(resolved.contextLimit !== undefined ? { contextLimit: resolved.contextLimit } : {}),
  };
}

/**
 * Official MiniMax provider (`minimax` or `minimax_api`) confirmed directly from the raw
 * `config.defaultModel` route before any replacement. Missing, malformed, BYOK, or configured
 * providers never resolve as official here, preventing cross-route hijacking.
 */
export function resolveBuiltinOfficialProviderId(
  config: LocalRuntimeConfig | undefined,
): string | undefined {
  if (!config) return undefined;
  const rawDefault = parseSourceQualifiedModelKey(config.defaultModel);
  if (!rawDefault) return undefined;
  const route = resolveModelCallRoute(config, rawDefault.providerId);
  return isOfficialCatalogRoute(route) ? rawDefault.providerId : undefined;
}

function buildBuiltinBalancedPreset(providerId: string): BunnyRemoteModelPreset {
  return {
    id: BUILTIN_BUNNY_BALANCED_PRESET.id,
    labels: { ...BUILTIN_BUNNY_BALANCED_PRESET.labels },
    coordinator: {
      model: formatModelKey(providerId, BUILTIN_BUNNY_BALANCED_PRESET.coordinator.modelId),
      effort: BUILTIN_BUNNY_BALANCED_PRESET.coordinator.effort,
    },
    task: {
      model: formatModelKey(providerId, BUILTIN_BUNNY_BALANCED_PRESET.task.modelId),
      effort: BUILTIN_BUNNY_BALANCED_PRESET.task.effort,
    },
  };
}

/**
 * Resolves the effective preset list and default preset ID from host policy and built-in rules:
 * - An explicit remote `modelPresets` array (including `[]`) replaces built-in presets completely.
 * - When `remote?.modelPresets` is undefined and the raw default route is an official MiniMax
 *   route, the built-in `balanced` preset is exposed; automatic selection applies only when
 *   neither pending nor any remote scalar default (`defaultModel` / `defaultTaskModel`) is set.
 * - Non-official / BYOK / missing default routes never receive built-in MiniMax presets.
 */
export function resolveEffectiveBunnyModelPolicy(
  config: LocalRuntimeConfig | undefined,
  remote: BunnyRemoteModelDefaults | undefined,
): EffectiveBunnyModelPolicy {
  if (remote?.modelPresets !== undefined) {
    const defaultPresetId =
      remote.defaultModelPresetPending === true
        ? undefined
        : remote.defaultModelPresetId &&
            remote.modelPresets.some((preset) => preset.id === remote.defaultModelPresetId)
          ? remote.defaultModelPresetId
          : undefined;
    return {
      source: 'remote',
      presets: remote.modelPresets,
      ...(defaultPresetId ? { defaultPresetId } : {}),
    };
  }
  const officialProviderId = resolveBuiltinOfficialProviderId(config);
  if (!officialProviderId) {
    return { source: 'none', presets: [] };
  }
  const canAutoSelectBuiltin =
    remote?.defaultModelPresetPending !== true &&
    remote?.defaultModel === undefined &&
    remote?.defaultTaskModel === undefined;
  return {
    source: 'builtin',
    presets: [buildBuiltinBalancedPreset(officialProviderId)],
    ...(canAutoSelectBuiltin ? { defaultPresetId: BUILTIN_BUNNY_BALANCED_PRESET.id } : {}),
  };
}

function catalogModel(config: LocalRuntimeConfig, providerId: string, modelId: string) {
  const availability = resolveModelAvailability({
    config,
    providerId,
    modelId,
    preset: getRuntimePresetKey(),
    source: 'explicit_request',
  });
  const entry = modelConfigForRef(config, providerId, modelId);
  if (!availability.available) return { entry, reason: availability.code };
  return { entry, reason: entry ? undefined : ('missing_model' as const) };
}

/**
 * The Apollo-named default for this target, or `undefined` when Apollo sent nothing usable: absent,
 * not a `provider/model` reference, or naming a model this Runtime cannot run right now. Every
 * rejection is reported so a rollout that silently reaches nobody stays visible; the caller then
 * falls back to the built-in default, which is exactly how a build without this feature behaves.
 *
 * "Cannot run" is the answer the dispatch gate's own availability check gives, not merely "has no
 * catalog entry": a model the user disabled, and every model of a provider that is disabled or
 * withdrawn, still has an entry here and is refused on the same grounds task creation refuses it.
 * Choosing such a default would turn a rollout into a failing dispatch instead of a fallback, so
 * it is dropped like any other unusable one — with its effort and context window, which belong to
 * the model Apollo named.
 *
 * The gate is not reproduced in full, and deliberately so. It skips availability entirely for
 * `custom_provider` routes, and it applies a second resolver stage — BYOK entry, API key, base URL
 * — that only a live credential check can answer. A model Apollo names that has a catalog entry but
 * no working credential on this machine is therefore still pinned here, exactly as it was before
 * this check existed.
 *
 * A model that cannot be used takes its effort and context window down with it: both belong to the
 * model Apollo named, and the built-in default is a different one.
 */
function remoteBaseModel(
  config: LocalRuntimeConfig,
  remote: BunnyRemoteModelDefaults | undefined,
  target: BunnyRemoteModelTarget,
  logger?: PluginServiceLogger,
): RemoteModelChoice | undefined {
  const raw = target === 'main' ? remote?.defaultModel : remote?.defaultTaskModel;
  if (raw === undefined) return undefined;
  const parsed = parseSourceQualifiedModelKey(raw.model.trim());
  if (!parsed) {
    logger?.warn(
      { event: 'bunny_remote_default_model_invalid', target, value: raw.model },
      "Apollo's Bunny default model is not a provider/model reference; the built-in default applies",
    );
    return undefined;
  }
  const { providerId, modelId } = parsed;
  const { reason } = catalogModel(config, providerId, modelId);
  // The catalog entry is still required: the effort levels and context windows read below come
  // from it, and a model without one cannot be described even where the route would accept it.
  if (reason) {
    logger?.warn(
      {
        event: 'bunny_remote_default_model_unavailable',
        target,
        providerId,
        modelId,
        reason,
      },
      "Apollo's Bunny default model is not available on this Runtime; the built-in default applies",
    );
    return undefined;
  }
  logger?.info(
    { event: 'bunny_remote_default_model_applied', target, providerId, modelId },
    "Bunny's default model comes from Apollo",
  );
  return {
    base: { providerId, modelId },
    ...(raw.effort === undefined ? {} : { effort: raw.effort }),
    ...(raw.contextWindow === undefined ? {} : { contextWindow: raw.contextWindow }),
  };
}

/**
 * The model a task Bunny dispatches runs on: the given one (named by Bunny or saved in its
 * settings), else Apollo's default when it is usable, else the Runtime default — at the effort
 * Apollo pinned when it named a level the model offers, at the highest level otherwise, and at the
 * context window Apollo pinned when the model offers it. `undefined` keeps following the Runtime
 * default, as when there is no effort to add; a model Apollo named is always returned concretely.
 */
export function withBunnyTaskEffort(
  config: LocalRuntimeConfig,
  selection: ConversationModelSelection | undefined,
  remote: BunnyRemoteModelDefaults | undefined,
  logger?: PluginServiceLogger,
): ConversationModelSelection | undefined {
  // A model Bunny named, or one the user saved, is never replaced by a remote default.
  if (selection)
    return namesModel(selection) ? withDefaultEffort(config, selection, 'highest') : selection;
  const remoteChoice = remoteBaseModel(config, remote, 'task', logger);
  const fallback = remoteChoice?.base ?? runtimeDefaultModel(config);
  if (!fallback) return undefined;
  if (!remoteChoice) {
    // Only the Runtime default may collapse into "follow the default".
    const chosen = withDefaultEffort(config, fallback, 'highest');
    return chosen === fallback ? undefined : chosen;
  }
  // Apollo's pick has to survive even when the model offers no effort levels and no window.
  const context: RemoteApplyContext = { config, target: 'task', logger };
  return withRemoteContextWindow(
    context,
    withRemoteEffort(context, fallback, remoteChoice.effort, 'highest'),
    remoteChoice.contextWindow,
  );
}

/**
 * Read-only companion to {@link withBunnyTaskEffort} that always returns a concrete model choice
 * and its origin (`remote_default` vs `runtime_default`) when no saved task model applies.
 */
export function resolveFallbackBunnyTaskChoice(
  config: LocalRuntimeConfig,
  remote: BunnyRemoteModelDefaults | undefined,
): { readonly choice: ModelChoice; readonly source: 'remote_default' | 'runtime_default' } | undefined {
  const remoteChoice = remoteBaseModel(config, remote, 'task');
  if (remoteChoice) {
    const context: RemoteApplyContext = { config, target: 'task' };
    return {
      source: 'remote_default',
      choice: withRemoteContextWindow(
        context,
        withRemoteEffort(context, remoteChoice.base, remoteChoice.effort, 'highest'),
        remoteChoice.contextWindow,
      ),
    };
  }
  const fallback = runtimeDefaultModel(config);
  if (!fallback) return undefined;
  return {
    source: 'runtime_default',
    choice: withDefaultEffort(config, fallback, 'highest'),
  };
}

function supportsRequestedEffort(
  config: LocalRuntimeConfig,
  entry: NonNullable<ReturnType<typeof modelConfigForRef>>,
  model: ModelChoice,
  effort: string,
): boolean {
  if (isThinkingDisabledForSelection(entry, model.variant)) return false;
  if (!effortLevels(config, model)?.includes(effort)) return false;
  const managed = isManagedExecutionModel(config, model.providerId);
  try {
    const resolved = modelRefForModel(model.providerId, model.modelId, entry, {
      managed,
      ...(model.variant !== undefined ? { variant: model.variant } : {}),
      thinking: { effort },
    });
    if (resolved.thinking_level === ThinkingLevel.OFF) return false;
    const actualEffort = managed
      ? resolved.thinking_effort
      : readSelectedThinkingEffort(resolved.capabilities as Record<string, unknown> | undefined);
    return actualEffort === effort;
  } catch {
    return false;
  }
}

function unavailableReason(
  config: LocalRuntimeConfig,
  model: {
    providerId: string;
    modelId: string;
    effort?: string;
    contextLimit?: number;
  },
): BunnyModelUnavailableReason | undefined {
  const { entry, reason } = catalogModel(config, model.providerId, model.modelId);
  if (reason || !entry) return reason ?? 'missing_model';
  if (entry.tool_call === false) return 'unsupported_tool_call';
  if (model.effort && !supportsRequestedEffort(config, entry, model, model.effort))
    return 'unsupported_effort';
  if (model.contextLimit && !declaredContextWindows(entry)?.includes(model.contextLimit))
    return 'unsupported_context_window';
  return undefined;
}

export function bunnyPresetViews(
  config: LocalRuntimeConfig | undefined,
  remote: BunnyRemoteModelDefaults | undefined,
  logger?: PluginServiceLogger,
): BunnyModelPreset[] {
  const effective = resolveEffectiveBunnyModelPolicy(config, remote);
  return effective.presets.map((preset) => {
    function resolve(raw: typeof preset.task, target: 'coordinator' | 'task') {
      const parsed = parseSourceQualifiedModelKey(raw.model);
      const model: BunnyTaskModel = {
        providerId: parsed?.providerId ?? '',
        modelId: parsed?.modelId ?? raw.model,
        ...(raw.effort !== undefined ? { effort: raw.effort } : {}),
        ...(raw.contextWindow !== undefined ? { contextLimit: raw.contextWindow } : {}),
      };
      let reason: BunnyModelUnavailableReason | undefined;
      if (!config) reason = 'config_unavailable';
      else if (!parsed) reason = 'invalid_model_ref';
      else reason = unavailableReason(config, model);
      if (reason && preset.id === effective.defaultPresetId)
        logger?.warn(
          {
            event:
              effective.source === 'remote'
                ? 'bunny_remote_model_preset_unavailable'
                : 'bunny_builtin_model_preset_unavailable',
            presetId: preset.id,
            target,
            model: raw.model,
            reason,
          },
          'Bunny default model preset is unavailable',
        );
      return { model, available: !reason, reason };
    }
    const coordinator = resolve(preset.coordinator, 'coordinator');
    const task = resolve(preset.task, 'task');
    const available = coordinator.available && task.available;
    // Coordinator failure takes precedence when both sides fail; `unavailableTargets` keeps both.
    const reason = coordinator.reason ?? task.reason;
    const targets: BunnyModelPresetUnavailableTargets | undefined =
      coordinator.reason || task.reason
        ? {
            ...(coordinator.reason ? { coordinator: coordinator.reason } : {}),
            ...(task.reason ? { task: task.reason } : {}),
          }
        : undefined;
    return {
      id: preset.id,
      labels: preset.labels,
      coordinator: coordinator.model,
      task: task.model,
      available,
      ...(reason ? { unavailableReason: reason } : {}),
      ...(targets ? { unavailableTargets: targets } : {}),
    };
  });
}

export function bunnyPresetFields(config: LocalRuntimeConfig, preset: BunnyModelPreset) {
  const { effort, ...model } = preset.coordinator;
  const selected = resolveRequestedSessionModel(
    config,
    withDefaultEffort(config, { ...model, thinking: effort ? { effort } : undefined }, 'lowest'),
  );
  return {
    effectiveModel: formatModelKey(model.providerId, model.modelId),
    effectiveModelVariant: selected.variant ?? null,
    effectiveModelThinking: selected.thinking ?? null,
    effectiveModelContextWindow: selected.contextLimit ?? null,
    effectiveModelMaxOutputTokens: null,
    bunnyModelPlan: { id: preset.id, task: preset.task },
  };
}

export function sessionMatchesBunnyPreset(
  root: SessionRecord,
  fields: ReturnType<typeof bunnyPresetFields>,
) {
  if (
    fields.effectiveModelThinking?.effort &&
    (root.effectiveModelVariant === '' || root.effectiveModelVariant === 'none-thinking')
  ) {
    return false;
  }
  return (
    root.effectiveModel === fields.effectiveModel &&
    (root.effectiveModelVariant ?? null) === fields.effectiveModelVariant &&
    root.effectiveModelThinking?.effort === fields.effectiveModelThinking?.effort &&
    (root.effectiveModelContextWindow ?? null) === fields.effectiveModelContextWindow &&
    (root.effectiveModelMaxOutputTokens ?? null) === fields.effectiveModelMaxOutputTokens &&
    root.bunnyModelPlan?.id === fields.bunnyModelPlan.id &&
    sameTaskModel(fields.bunnyModelPlan.task, root.bunnyModelPlan.task)
  );
}

function sameTaskModel(left: BunnyTaskModel, right: BunnyTaskModel | null | undefined) {
  if (!right) return false;
  const keys = Object.keys({ ...left, ...right }) as (keyof BunnyTaskModel)[];
  return keys.every((key) => left[key] === right[key]);
}

/** Model fields checked before updating a previously read session. */
export function modelSnapshot(session: SessionRecord) {
  return {
    bunnyModelPlan: session.bunnyModelPlan ?? null,
    effectiveModel: session.effectiveModel ?? null,
    effectiveModelVariant: session.effectiveModelVariant ?? null,
    effectiveModelThinking: session.effectiveModelThinking ?? null,
    effectiveModelContextWindow: session.effectiveModelContextWindow ?? null,
    effectiveModelMaxOutputTokens: session.effectiveModelMaxOutputTokens ?? null,
  };
}

/** Active-root model snapshot checked atomically before mutating a Bunny root session. */
export function activeRootModelSnapshot(session: SessionRecord) {
  return {
    ...modelSnapshot(session),
    sessionType: 'root' as const,
    archived: false,
  };
}

/** The selection Bunny's main conversation gets when it has no model of its own, if any. */
function mainConversationDefault(
  config: LocalRuntimeConfig,
  remote: BunnyRemoteModelDefaults | undefined,
  logger?: PluginServiceLogger,
) {
  const remoteChoice = remoteBaseModel(config, remote, 'main', logger);
  const fallback = remoteChoice?.base ?? runtimeDefaultModel(config);
  if (!fallback) return undefined;
  const context: RemoteApplyContext = { config, target: 'main', logger };
  const chosen = remoteChoice
    ? withRemoteContextWindow(
        context,
        withRemoteEffort(context, fallback, remoteChoice.effort, 'lowest'),
        remoteChoice.contextWindow,
      )
    : withDefaultEffort(config, fallback, 'lowest');
  // Without a remote default the only reason to write anything is the effort; with one, the model
  // itself has to be pinned even when it offers no effort levels.
  if (chosen === fallback && !remoteChoice) return undefined;
  // The same normalization a session created with a requested model gets.
  const resolved = resolveRequestedSessionModel(config, chosen);
  if (!resolved.providerId || !resolved.modelId) return undefined;
  if (!remoteChoice && !resolved.thinking?.effort) return undefined;
  return { ...resolved, providerId: resolved.providerId, modelId: resolved.modelId };
}

/**
 * Pure read-only projection of what model the Bunny main conversation will run on next.
 * Uses the same legacy/replacement and parameter sanitization rules as Turn preparation without
 * writing to storage or triggering side effects.
 */
export function resolveBunnyEffectiveCoordinatorModel(input: {
  readonly config: LocalRuntimeConfig | undefined;
  readonly root: SessionRecord;
  readonly remote: BunnyRemoteModelDefaults | undefined;
  readonly matchedPresetId?: string;
}): BunnyEffectiveCoordinatorModel | undefined {
  const { config, root, remote, matchedPresetId } = input;
  const sessionModel = parseSourceQualifiedModelKey(root.effectiveModel ?? undefined);
  if (sessionModel) {
    const baseSource = matchedPresetId ? ('preset' as const) : ('session' as const);
    if (!config) {
      return {
        providerId: sessionModel.providerId,
        modelId: sessionModel.modelId,
        ...(root.effectiveModelVariant ? { variant: root.effectiveModelVariant } : {}),
        ...(root.effectiveModelThinking?.effort
          ? { effort: root.effectiveModelThinking.effort }
          : {}),
        ...(root.effectiveModelContextWindow != null
          ? { contextLimit: root.effectiveModelContextWindow }
          : {}),
        source: baseSource,
      };
    }
    const legacy = resolveLegacyMinimaxModel(config, sessionModel);
    const candidate = legacy ?? sessionModel;
    const outcome = resolveModelReplacement({
      config,
      providerId: candidate.providerId,
      modelId: candidate.modelId,
      preset: getRuntimePresetKey(),
      fallbacks: [parseSourceQualifiedModelKey(config.defaultModel)],
    });
    if (outcome.kind === 'replaced') {
      return {
        providerId: outcome.model.providerId,
        modelId: outcome.model.modelId,
        source: baseSource,
        replacedFrom: formatModelKey(sessionModel.providerId, sessionModel.modelId),
      };
    }
    if (legacy) {
      return {
        providerId: legacy.providerId,
        modelId: legacy.modelId,
        source: baseSource,
        ...(legacy.modelId !== sessionModel.modelId
          ? { replacedFrom: formatModelKey(sessionModel.providerId, sessionModel.modelId) }
          : {}),
      };
    }
    const sanitized = sanitizeStoredModelParameters(
      config,
      sessionModel.providerId,
      sessionModel.modelId,
      {
        variant: root.effectiveModelVariant ?? undefined,
        thinking: root.effectiveModelThinking ?? undefined,
        contextLimit: root.effectiveModelContextWindow ?? undefined,
      },
    );
    const modelConfig = modelConfigForRef(config, sessionModel.providerId, sessionModel.modelId);
    const thinkingDisabled = isThinkingDisabledForSelection(modelConfig, sanitized.variant);
    return {
      providerId: sessionModel.providerId,
      modelId: sessionModel.modelId,
      ...(sanitized.variant !== undefined ? { variant: sanitized.variant } : {}),
      ...(!thinkingDisabled && sanitized.thinking?.effort
        ? { effort: sanitized.thinking.effort }
        : {}),
      ...(sanitized.contextLimit !== undefined ? { contextLimit: sanitized.contextLimit } : {}),
      source: baseSource,
    };
  }
  if (!config) return undefined;
  const remoteChoice = remoteBaseModel(config, remote, 'main');
  if (remoteChoice) {
    const context: RemoteApplyContext = { config, target: 'main' };
    const chosen = withRemoteContextWindow(
      context,
      withRemoteEffort(context, remoteChoice.base, remoteChoice.effort, 'lowest'),
      remoteChoice.contextWindow,
    );
    return {
      providerId: chosen.providerId,
      modelId: chosen.modelId,
      ...(chosen.variant !== undefined ? { variant: chosen.variant } : {}),
      ...(chosen.thinking?.effort ? { effort: chosen.thinking.effort } : {}),
      ...(chosen.contextLimit !== undefined ? { contextLimit: chosen.contextLimit } : {}),
      source: 'remote_default',
    };
  }
  const fallback = runtimeDefaultModel(config);
  if (!fallback) return undefined;
  const chosen = withDefaultEffort(config, fallback, 'lowest');
  return {
    providerId: chosen.providerId,
    modelId: chosen.modelId,
    ...(chosen.variant !== undefined ? { variant: chosen.variant } : {}),
    ...(chosen.thinking?.effort ? { effort: chosen.thinking.effort } : {}),
    ...(chosen.contextLimit !== undefined ? { contextLimit: chosen.contextLimit } : {}),
    source: 'runtime_default',
  };
}

/**
 * Flags the confirmed official-route inverted pairing (known Flash coordinator + known Flagship
 * task model) as a read-only advisory. Never guesses on third-party models, same-tier pairings, or
 * unconfirmed routes, and attaches `recommendedPresetId` only when the current candidate table
 * actually contains an available corrective preset.
 */
export function detectBunnyInvertedModelPairing(input: {
  readonly config: LocalRuntimeConfig | undefined;
  readonly coordinator:
    | { readonly providerId: string; readonly modelId: string }
    | undefined;
  readonly task: { readonly providerId: string; readonly modelId: string } | undefined;
  readonly presets: readonly BunnyModelPreset[];
}): BunnyModelAdvisory | undefined {
  const { config, coordinator, task, presets } = input;
  if (!config || !coordinator || !task) return undefined;
  if (
    !isOfficialCatalogRoute(resolveModelCallRoute(config, coordinator.providerId)) ||
    !isOfficialCatalogRoute(resolveModelCallRoute(config, task.providerId))
  ) {
    return undefined;
  }
  const flagshipId = BUILTIN_BUNNY_BALANCED_PRESET.coordinator.modelId;
  const flashId = BUILTIN_BUNNY_BALANCED_PRESET.task.modelId;
  if (coordinator.modelId !== flashId || task.modelId !== flagshipId) return undefined;
  const correctivePresets = presets.filter(
    (preset) =>
      preset.available &&
      preset.coordinator.modelId === flagshipId &&
      preset.task.modelId !== flagshipId,
  );
  const recommended =
    correctivePresets.find((preset) => preset.id === BUILTIN_BUNNY_BALANCED_PRESET.id) ??
    correctivePresets[0];
  return {
    code: 'inverted_coordinator_task_models',
    coordinatorModel: formatModelKey(coordinator.providerId, coordinator.modelId),
    taskModel: formatModelKey(task.providerId, task.modelId),
    ...(recommended ? { recommendedPresetId: recommended.id } : {}),
  };
}

function defaultPreset(
  config: LocalRuntimeConfig,
  remote: BunnyRemoteModelDefaults | undefined,
  session: SessionRecord,
  logger?: PluginServiceLogger,
): BunnyModelPreset | undefined {
  const effective = resolveEffectiveBunnyModelPolicy(config, remote);
  if (!effective.defaultPresetId) return undefined;
  const preset = bunnyPresetViews(config, remote, logger).find(
    (p) => p.id === effective.defaultPresetId && p.available,
  );
  if (!preset) return undefined;
  if (effective.source === 'builtin') {
    const coordinatorKey = formatModelKey(preset.coordinator.providerId, preset.coordinator.modelId);
    // Built-in defaults must not overwrite a root already bound to a different (e.g. remote)
    // automatic preset, while still allowing a built-in balanced root to recover after a retired
    // coordinator model was temporarily repaired away and later returned.
    if (session.bunnyModelPlan?.id) {
      if (session.bunnyModelPlan.id !== preset.id) return undefined;
      if (!sameTaskModel(preset.task, session.bunnyModelPlan.task)) return undefined;
      if (session.effectiveModel === coordinatorKey) {
        const currentEffort = session.effectiveModelThinking?.effort?.trim();
        const entry = modelConfigForRef(
          config,
          preset.coordinator.providerId,
          preset.coordinator.modelId,
        );
        if (
          currentEffort &&
          entry &&
          supportsRequestedEffort(config, entry, preset.coordinator, currentEffort)
        ) {
          return undefined;
        }
      }
    }
    // An existing automatic root must not silently rebind across providers when global defaultModel
    // switches between e.g. `minimax` and `minimax_api`.
    if (session.effectiveModel) {
      const currentProvider = parseSourceQualifiedModelKey(session.effectiveModel)?.providerId;
      if (currentProvider && currentProvider !== preset.coordinator.providerId) return undefined;
    }
  }
  return preset;
}

/** Only new roots and roots explicitly marked as following the recommendation take a new default. */
function followsRecommendation(session: SessionRecord): boolean {
  if (session.bunnyModelPlan) return session.bunnyModelPlan.automatic === true;
  return !session.effectiveModel;
}

function mainModelFields(selection: NonNullable<ReturnType<typeof mainConversationDefault>>) {
  return {
    effectiveModel: formatModelKey(selection.providerId, selection.modelId),
    effectiveModelVariant: selection.variant ?? null,
    effectiveModelThinking: selection.thinking ?? null,
    effectiveModelContextWindow: selection.contextLimit ?? null,
  };
}

export interface BunnyMainModelPlanPatch {
  readonly effectiveModel?: string;
  readonly effectiveModelVariant?: string | null;
  readonly effectiveModelThinking?: SessionRecord['effectiveModelThinking'];
  readonly effectiveModelContextWindow?: number | null;
  readonly effectiveModelMaxOutputTokens?: number | null;
  readonly bunnyModelPlan: NonNullable<SessionRecord['bunnyModelPlan']>;
}

function sameThinkingSelection(
  left: SessionRecord['effectiveModelThinking'],
  right: SessionRecord['effectiveModelThinking'],
): boolean {
  if (!left && !right) return true;
  if (!left || !right) return false;
  return (
    left.effort === right.effort &&
    JSON.stringify(left.budgets ?? null) === JSON.stringify(right.budgets ?? null)
  );
}

function canResolveManagedModelRef(
  providerId: string,
  modelId: string,
  entry: NonNullable<ReturnType<typeof modelConfigForRef>>,
  variant: string | null,
  thinking: SessionRecord['effectiveModelThinking'],
  contextWindow: number | null,
): boolean {
  try {
    modelRefForModel(providerId, modelId, entry, {
      managed: true,
      ...(variant !== null ? { variant } : {}),
      ...(thinking ? { thinking } : {}),
      ...(contextWindow !== null ? { contextLimit: contextWindow } : {}),
    });
    return true;
  } catch {
    return false;
  }
}

function ensureValidManagedParameters(
  providerId: string,
  modelId: string,
  entry: NonNullable<ReturnType<typeof modelConfigForRef>>,
  variant: string | null,
  thinking: SessionRecord['effectiveModelThinking'],
  contextWindow: number | null,
) {
  if (canResolveManagedModelRef(providerId, modelId, entry, variant, thinking, contextWindow)) {
    return { variant, thinking, contextWindow };
  }
  if (
    variant !== null &&
    canResolveManagedModelRef(providerId, modelId, entry, null, thinking, contextWindow)
  ) {
    return { variant: null, thinking, contextWindow };
  }
  if (
    (variant !== null || thinking !== null) &&
    canResolveManagedModelRef(providerId, modelId, entry, null, null, contextWindow)
  ) {
    return { variant: null, thinking: null, contextWindow };
  }
  return { variant: null, thinking: null, contextWindow: null };
}

/**
 * When an automatically managed root's stored model parameters become invalid under an updated
 * catalog (e.g. a model switches to `forced_off` or removes a previously pinned effort level),
 * clear the invalid parameters and drop the stale preset ID while keeping `automatic: true` so
 * message enqueue never fails and the root can automatically re-adopt a preset once valid again.
 */
function sanitizeAutomaticSessionPatch(
  config: LocalRuntimeConfig,
  session: SessionRecord,
): BunnyMainModelPlanPatch | undefined {
  const parsed = parseSourceQualifiedModelKey(session.effectiveModel ?? undefined);
  if (!parsed) return undefined;
  const entry = modelConfigForRef(config, parsed.providerId, parsed.modelId);
  if (!entry) return undefined;
  const sanitized = sanitizeStoredModelParameters(config, parsed.providerId, parsed.modelId, {
    variant: session.effectiveModelVariant ?? undefined,
    thinking: session.effectiveModelThinking ?? undefined,
    contextLimit: session.effectiveModelContextWindow ?? undefined,
  });
  const thinkingDisabled = isThinkingDisabledForSelection(entry, sanitized.variant);
  let nextVariant: string | null =
    thinkingDisabled && sanitized.variant === 'thinking' ? null : (sanitized.variant ?? null);
  let nextThinking: SessionRecord['effectiveModelThinking'] = thinkingDisabled
    ? null
    : (sanitized.thinking ?? null);
  let nextContextWindow: number | null = sanitized.contextLimit ?? null;
  if (isManagedExecutionModel(config, parsed.providerId)) {
    const checked = ensureValidManagedParameters(
      parsed.providerId,
      parsed.modelId,
      entry,
      nextVariant,
      nextThinking,
      nextContextWindow,
    );
    nextVariant = checked.variant;
    nextThinking = checked.thinking;
    nextContextWindow = checked.contextWindow;
  }
  const currentVariant = session.effectiveModelVariant ?? null;
  const currentThinking = session.effectiveModelThinking ?? null;
  const currentContextWindow = session.effectiveModelContextWindow ?? null;
  if (
    nextVariant === currentVariant &&
    sameThinkingSelection(nextThinking, currentThinking) &&
    nextContextWindow === currentContextWindow
  ) {
    return undefined;
  }
  return {
    effectiveModelVariant: nextVariant,
    effectiveModelThinking: nextThinking,
    effectiveModelContextWindow: nextContextWindow,
    bunnyModelPlan: {
      ...(session.bunnyModelPlan?.task !== undefined ? { task: session.bunnyModelPlan.task } : {}),
      automatic: true,
    },
  };
}

/**
 * Pure planner shared by write-time materialization (`withBunnyMainEffort`) and read-only preview
 * (`previewBunnyRootSession`), guaranteeing that read-only views match the next real Turn/dispatch.
 */
export function planBunnyMainModelUpdate(
  config: LocalRuntimeConfig | undefined,
  session: SessionRecord,
  context: {
    readonly logger?: PluginServiceLogger;
    readonly remote?: BunnyRemoteModelDefaults;
    readonly suppressDefaultPreset?: boolean;
  },
): BunnyMainModelPlanPatch | undefined {
  if (!config || !followsRecommendation(session)) return undefined;
  const { logger, remote, suppressDefaultPreset } = context;
  const preset =
    suppressDefaultPreset || remote?.defaultModelPresetPending
      ? undefined
      : defaultPreset(config, remote, session, logger);
  if (preset) {
    const fields = bunnyPresetFields(config, preset);
    if (session.bunnyModelPlan?.automatic === true && sessionMatchesBunnyPreset(session, fields)) {
      return undefined;
    }
    return {
      ...fields,
      bunnyModelPlan: { ...fields.bunnyModelPlan, automatic: true },
    };
  }
  if (session.effectiveModel) {
    return sanitizeAutomaticSessionPatch(config, session);
  }
  const selection = mainConversationDefault(config, remote, logger);
  if (!selection) return undefined;
  return {
    ...mainModelFields(selection),
    bunnyModelPlan: { automatic: true },
  };
}

function applyBunnyMainModelPatchToRecord(
  session: SessionRecord,
  patch: BunnyMainModelPlanPatch,
): SessionRecord {
  return {
    ...session,
    ...(patch.effectiveModel !== undefined ? { effectiveModel: patch.effectiveModel } : {}),
    ...(patch.effectiveModelVariant !== undefined
      ? { effectiveModelVariant: patch.effectiveModelVariant }
      : {}),
    ...(patch.effectiveModelThinking !== undefined
      ? { effectiveModelThinking: patch.effectiveModelThinking }
      : {}),
    ...(patch.effectiveModelContextWindow !== undefined
      ? { effectiveModelContextWindow: patch.effectiveModelContextWindow }
      : {}),
    ...(patch.effectiveModelMaxOutputTokens !== undefined
      ? { effectiveModelMaxOutputTokens: patch.effectiveModelMaxOutputTokens }
      : {}),
    bunnyModelPlan: patch.bunnyModelPlan,
  };
}

/**
 * Pure read-only simulation of the next automatic Bunny root materialization without writing to
 * storage or emitting logs.
 */
export function previewBunnyRootSession(
  config: LocalRuntimeConfig | undefined,
  session: SessionRecord,
  context: {
    readonly remote?: BunnyRemoteModelDefaults;
    readonly suppressDefaultPreset?: boolean;
  },
): SessionRecord {
  const patch = planBunnyMainModelUpdate(config, session, context);
  return patch ? applyBunnyMainModelPatchToRecord(session, patch) : session;
}

/**
 * Sanitizes stale catalog-invalid parameters on an automatically managed Bunny root when it is
 * reached directly (for example, message enqueue in an already-open conversation after a live
 * catalog reload turns the bound model `forced_off`) without triggering preset adoption.
 */
export async function repairAutomaticBunnyRootParameters(
  records: Pick<SessionSystemOwner['sessions']['records'], 'mutateSession'>,
  config: LocalRuntimeConfig | undefined,
  session: SessionRecord,
): Promise<SessionRecord> {
  if (!config || !session.effectiveModel || session.bunnyModelPlan?.automatic !== true) {
    return session;
  }
  const patch = sanitizeAutomaticSessionPatch(config, session);
  if (!patch) return session;
  try {
    return await records.mutateSession(session.sessionId, patch, activeRootModelSnapshot(session));
  } catch {
    return applyBunnyMainModelPatchToRecord(session, patch);
  }
}

export async function withBunnyMainEffort(
  records: Pick<SessionSystemOwner['sessions']['records'], 'mutateSession'>,
  config: LocalRuntimeConfig | undefined,
  session: SessionRecord,
  context: {
    readonly logger: PluginServiceLogger;
    /** The live Apollo default, absent when the owning product injects none. */
    readonly remote?: BunnyRemoteModelDefaults;
    /**
     * Suppresses automatic preset adoption (both remote and built-in) when this Root would inherit
     * a user-saved or explicitly cleared `bunny.taskModel` setting, while preserving remote scalar
     * coordinator defaults and manual preset views.
     */
    readonly suppressDefaultPreset?: boolean;
  },
): Promise<SessionRecord> {
  if (!config || !followsRecommendation(session)) return session;
  const { logger } = context;
  try {
    const patch = planBunnyMainModelUpdate(config, session, context);
    if (!patch) return session;
    return await records.mutateSession(session.sessionId, patch, activeRootModelSnapshot(session));
  } catch (error) {
    logger.warn(
      {
        event: 'bunny_main_effort_skipped',
        sessionId: session.sessionId,
        error: error instanceof Error ? error.message : String(error),
      },
      "Bunny's main conversation keeps its current model; the default effort applies next time",
    );
    return session;
  }
}
