import type {
  TuiBunnyModelAdvisory,
  TuiBunnyModelPort,
  TuiBunnyModelPreset,
  TuiBunnyModelRef,
  TuiBunnyModelState,
  TuiBunnyModelUnavailableReason,
} from '../../../runtime/port.js';
import type { TuiCommandContribution } from '../../commands/catalog.js';

type AppendLocalLine = (content: string, kind?: 'final-summary' | 'warning' | 'error') => void;

export interface TuiBunnyModelFlowOptions {
  readonly runtime: TuiBunnyModelPort;
  readonly currentSession: () =>
    { readonly sessionId: string; readonly agentName?: string } | undefined;
  readonly append: AppendLocalLine;
  readonly onModelStateChanged: (sessionId: string) => Promise<void>;
}

const REASON_DESCRIPTIONS: Readonly<Record<TuiBunnyModelUnavailableReason, string>> = {
  MODEL_NOT_AVAILABLE_FOR_ROUTE: 'model not available on the current route',
  DEFAULT_MODEL_NOT_AVAILABLE_FOR_ROUTE: 'default model not available on the current route',
  config_unavailable: 'runtime model config unavailable',
  invalid_model_ref: 'invalid provider/model reference',
  missing_model: 'model missing from catalog',
  unsupported_tool_call: 'model does not support tool calls',
  unsupported_effort: 'thinking effort unsupported on this model',
  unsupported_context_window: 'context window unsupported on this model',
};

const SOURCE_LABELS: Readonly<Record<string, string>> = {
  preset: 'preset',
  session: 'session',
  session_plan: 'session task override',
  saved_setting: 'saved Bunny task setting',
  remote_default: 'remote default',
  runtime_default: 'runtime default',
};

/** Narrows Runtime to the independent optional Bunny model capability. */
export function resolveTuiBunnyModelPort(
  runtime: Partial<TuiBunnyModelPort>,
): TuiBunnyModelPort | undefined {
  const { getBunnyModelState, setBunnyModelPreset } = runtime;
  if (!getBunnyModelState || !setBunnyModelPreset) return undefined;
  return {
    getBunnyModelState: () => getBunnyModelState.call(runtime),
    setBunnyModelPreset: (sessionId, presetId) =>
      setBunnyModelPreset.call(runtime, sessionId, presetId),
  };
}

function formatModelRef(
  model:
    (TuiBunnyModelRef & { readonly source?: string; readonly replacedFrom?: string }) | undefined,
): string {
  if (!model) return 'unset (follows runtime default)';
  const parts = [`${model.providerId}/${model.modelId}`];
  if (model.effort) parts.push(`effort=${model.effort}`);
  if (model.contextLimit) parts.push(`context=${String(model.contextLimit)}`);
  const meta: string[] = [];
  if (model.source) meta.push(SOURCE_LABELS[model.source] ?? model.source);
  if (model.replacedFrom) meta.push(`replaced from ${model.replacedFrom}`);
  return meta.length > 0 ? `${parts.join(' ')} (${meta.join(', ')})` : parts.join(' ');
}

function formatUnavailableReason(preset: TuiBunnyModelPreset): string {
  const targets = preset.unavailableTargets;
  if (targets?.coordinator || targets?.task) {
    const parts: string[] = [];
    if (targets.coordinator) {
      parts.push(`coordinator: ${REASON_DESCRIPTIONS[targets.coordinator] ?? targets.coordinator}`);
    }
    if (targets.task) {
      parts.push(`task: ${REASON_DESCRIPTIONS[targets.task] ?? targets.task}`);
    }
    return parts.join('; ');
  }
  if (preset.unavailableReason) {
    return REASON_DESCRIPTIONS[preset.unavailableReason] ?? preset.unavailableReason;
  }
  return 'unavailable';
}

export function formatBunnyModelAdvisory(advisory: TuiBunnyModelAdvisory): string {
  const fix = advisory.recommendedPresetId
    ? ` Run /bunny-model ${advisory.recommendedPresetId} on Bunny's main conversation to switch (applies only to subsequent main turns and newly dispatched tasks; existing tasks and your global default model stay unchanged).`
    : ' Consider switching Bunny to a flagship coordinator with a Flash task model.';
  return `Advisory: Bunny is currently paired with a Flash coordinator (${advisory.coordinatorModel}) and flagship task model (${advisory.taskModel}).${fix}`;
}

export function formatBunnyModelState(
  state: TuiBunnyModelState,
  currentSessionId: string | undefined,
): string {
  const lines = [
    `Bunny models (active root: ${state.mainSessionId}):`,
    `  Main conversation: ${formatModelRef(state.effectiveCoordinatorModel)}`,
    `  Next dispatched task: ${formatModelRef(state.effectiveTaskModel)}`,
    `  Active preset: ${state.modelPresetId ?? 'none (custom or legacy)'}`,
  ];
  if (state.modelPresets.length === 0) {
    lines.push('  Presets: none available for the current route/policy.');
  } else {
    lines.push('  Presets:');
    for (const preset of state.modelPresets) {
      const label = preset.labels.en || preset.id;
      const activeMarker = preset.id === state.modelPresetId ? ' [active]' : '';
      const pairing = `${formatModelRef(preset.coordinator)} -> ${formatModelRef(preset.task)}`;
      const status = preset.available ? '' : ` [unavailable: ${formatUnavailableReason(preset)}]`;
      lines.push(`    - ${preset.id} (${label})${activeMarker}: ${pairing}${status}`);
    }
  }
  if (currentSessionId && currentSessionId !== state.mainSessionId) {
    lines.push(
      '  Note: you are viewing another session. Switch back to Bunny main conversation to apply a preset.',
    );
  }
  return lines.join('\n');
}

/**
 * TUI-side Bunny model inspection and explicit preset application.
 * Always targets the active Bunny root session and never mutates the global default model.
 */
export class TuiBunnyModelFlow {
  constructor(private readonly options: TuiBunnyModelFlowOptions) {}

  async execute(args: string): Promise<void> {
    const query = args.trim();
    if (!query || query === 'status') {
      await this.showState();
      return;
    }
    await this.applyPreset(query);
  }

  private async showState(): Promise<void> {
    try {
      const state = await this.options.runtime.getBunnyModelState();
      if (!state) {
        this.options.append(
          'Bunny main conversation is not initialized yet. Open or message Bunny first, then run /bunny-model.',
        );
        return;
      }
      const currentSessionId = this.options.currentSession()?.sessionId;
      this.options.append(formatBunnyModelState(state, currentSessionId));
      if (state.modelAdvisory) {
        this.options.append(formatBunnyModelAdvisory(state.modelAdvisory), 'warning');
      }
    } catch (error) {
      this.options.append(`Failed to read Bunny model state: ${errorMessage(error)}`, 'error');
    }
  }

  private async applyPreset(presetId: string): Promise<void> {
    const session = this.options.currentSession();
    if (!session) {
      this.options.append(
        "Open Bunny's main conversation before changing its model preset.",
        'error',
      );
      return;
    }
    try {
      const current = await this.options.runtime.getBunnyModelState();
      if (!current || current.mainSessionId !== session.sessionId) {
        this.options.append(
          "Switch back to Bunny's main conversation before changing its model preset.",
          'error',
        );
        return;
      }
      const updated = await this.options.runtime.setBunnyModelPreset(
        current.mainSessionId,
        presetId,
      );
      await this.options.onModelStateChanged(updated.mainSessionId);
      const summary = [
        `Applied Bunny model preset "${updated.modelPresetId ?? presetId}":`,
        `  Main conversation: ${formatModelRef(updated.effectiveCoordinatorModel)}`,
        `  Next dispatched task: ${formatModelRef(updated.effectiveTaskModel)}`,
        '  Scope: applies to subsequent main turns and newly dispatched tasks only; existing tasks and your global default model are unchanged.',
      ].join('\n');
      this.options.append(summary);
      if (updated.modelAdvisory) {
        this.options.append(formatBunnyModelAdvisory(updated.modelAdvisory), 'warning');
      }
    } catch (error) {
      await this.options.onModelStateChanged(session.sessionId).catch(() => undefined);
      this.options.append(
        `Could not apply Bunny model preset "${presetId}": ${errorMessage(error)}`,
        'error',
      );
    }
  }
}

export function createTuiBunnyModelCommand(flow: TuiBunnyModelFlow): TuiCommandContribution {
  return {
    id: 'bunny/command/model',
    source: {
      name: 'bunny-model',
      description: 'Inspect or switch the Bunny coordinator and task model preset',
      category: 'Runtime',
      argumentHint: '[preset-id]',
      runAvailability: 'idle',
    },
    execute: async ({ args }) => {
      await flow.execute(args);
    },
  };
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
