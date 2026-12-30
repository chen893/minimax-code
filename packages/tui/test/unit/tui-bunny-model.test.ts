import { describe, expect, it, vi } from 'vitest';
import type {
  TuiBunnyModelPort,
  TuiBunnyModelState,
  TuiBunnyPort,
} from '../../src/runtime/port.js';
import { resolveTuiBunnyPort } from '../../src/tui/features/bunny/space.js';
import {
  TuiBunnyModelFlow,
  createTuiBunnyModelCommand,
  formatBunnyModelState,
  resolveTuiBunnyModelPort,
} from '../../src/tui/features/bunny/model.js';

function makeState(overrides: Partial<TuiBunnyModelState> = {}): TuiBunnyModelState {
  return {
    mainSessionId: 'bunny-root-1',
    modelPresets: [
      {
        id: 'balanced',
        labels: { en: 'Balanced', 'zh-Hans': '均衡' },
        coordinator: { providerId: 'minimax', modelId: 'MiniMax-M4', effort: 'medium' },
        task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
        available: true,
      },
    ],
    effectiveCoordinatorModel: {
      providerId: 'minimax',
      modelId: 'MiniMax-M3.1-Flash',
      effort: 'medium',
      source: 'session',
    },
    effectiveTaskModel: {
      providerId: 'minimax',
      modelId: 'MiniMax-M4',
      effort: 'max',
      source: 'saved_setting',
    },
    modelAdvisory: {
      code: 'inverted_coordinator_task_models',
      coordinatorModel: 'minimax/MiniMax-M3.1-Flash',
      taskModel: 'minimax/MiniMax-M4',
      recommendedPresetId: 'balanced',
    },
    ...overrides,
  };
}

describe('Bunny /bunny-model TUI flow and port compatibility', () => {
  it('keeps legacy TuiBunnyPort hosts working when optional model methods are absent', () => {
    const legacyRuntime: TuiBunnyPort = {
      getBunnyViewState: vi.fn(async () => ({ panelOpen: false })),
      reportBunnyViewState: vi.fn(async () => undefined),
      listBunnySpaces: vi.fn(async () => []),
      listBunnyOpenAssignments: vi.fn(async () => []),
      listBunnyArtifacts: vi.fn(async () => ({
        artifacts: [],
        hasMore: false,
        indexing: false,
        indexErrorCount: 0,
        spaces: [],
      })),
    };

    expect(resolveTuiBunnyPort(legacyRuntime)).toBeDefined();
    expect(resolveTuiBunnyModelPort(legacyRuntime)).toBeUndefined();
  });

  it('displays current models, unavailable reasons, and advisory without mutating anything', async () => {
    const state = makeState({
      modelPresets: [
        {
          id: 'balanced',
          labels: { en: 'Balanced', 'zh-Hans': '均衡' },
          coordinator: { providerId: 'minimax', modelId: 'MiniMax-M4', effort: 'medium' },
          task: { providerId: 'minimax', modelId: 'MiniMax-M3.1-Flash', effort: 'high' },
          available: false,
          unavailableReason: 'MODEL_NOT_AVAILABLE_FOR_ROUTE',
          unavailableTargets: { coordinator: 'MODEL_NOT_AVAILABLE_FOR_ROUTE' },
        },
      ],
      modelAdvisory: {
        code: 'inverted_coordinator_task_models',
        coordinatorModel: 'minimax/MiniMax-M3.1-Flash',
        taskModel: 'minimax/MiniMax-M4',
      },
    });
    const runtime: TuiBunnyModelPort = {
      getBunnyModelState: vi.fn(async () => state),
      setBunnyModelPreset: vi.fn(async () => state),
    };
    const append = vi.fn();
    const onModelStateChanged = vi.fn(async () => undefined);
    const flow = new TuiBunnyModelFlow({
      runtime,
      currentSession: () => ({ sessionId: 'bunny-root-1', agentName: 'bunny' }),
      append,
      onModelStateChanged,
    });

    await flow.execute('');

    expect(runtime.setBunnyModelPreset).not.toHaveBeenCalled();
    expect(onModelStateChanged).not.toHaveBeenCalled();
    expect(append).toHaveBeenCalledTimes(2);
    expect(append.mock.calls[0]?.[0]).toContain('minimax/MiniMax-M3.1-Flash effort=medium');
    expect(append.mock.calls[0]?.[0]).toContain('minimax/MiniMax-M4 effort=max');
    expect(append.mock.calls[0]?.[0]).toContain(
      'unavailable: coordinator: model not available on the current route',
    );
    expect(append.mock.calls[1]?.[1]).toBe('warning');
    expect(append.mock.calls[1]?.[0]).toContain('Flash coordinator');
  });

  it('refuses preset application on welcome screen or when viewing a dispatched task session', async () => {
    const state = makeState();
    const runtime: TuiBunnyModelPort = {
      getBunnyModelState: vi.fn(async () => state),
      setBunnyModelPreset: vi.fn(async () => state),
    };
    const append = vi.fn();
    const onModelStateChanged = vi.fn(async () => undefined);

    const welcomeFlow = new TuiBunnyModelFlow({
      runtime,
      currentSession: () => undefined,
      append,
      onModelStateChanged,
    });
    await welcomeFlow.execute('balanced');
    expect(runtime.setBunnyModelPreset).not.toHaveBeenCalled();
    expect(append).toHaveBeenLastCalledWith(
      "Open Bunny's main conversation before changing its model preset.",
      'error',
    );

    const taskSessionFlow = new TuiBunnyModelFlow({
      runtime,
      currentSession: () => ({ sessionId: 'task-session-9', agentName: 'mavis' }),
      append,
      onModelStateChanged,
    });
    await taskSessionFlow.execute('balanced');
    expect(runtime.setBunnyModelPreset).not.toHaveBeenCalled();
    expect(append).toHaveBeenLastCalledWith(
      "Switch back to Bunny's main conversation before changing its model preset.",
      'error',
    );
  });

  it('applies a preset directly to the active Bunny root, refreshes local state, and never calls global selectModel', async () => {
    const before = makeState();
    const after = makeState({
      modelPresetId: 'balanced',
      effectiveCoordinatorModel: {
        providerId: 'minimax',
        modelId: 'MiniMax-M4',
        effort: 'medium',
        source: 'preset',
      },
      effectiveTaskModel: {
        providerId: 'minimax',
        modelId: 'MiniMax-M3.1-Flash',
        effort: 'high',
        source: 'preset',
      },
      modelAdvisory: undefined,
    });
    const selectModel = vi.fn();
    const runtime = {
      getBunnyModelState: vi.fn(async () => before),
      setBunnyModelPreset: vi.fn(async () => after),
      selectModel,
    };
    const append = vi.fn();
    const onModelStateChanged = vi.fn(async () => undefined);
    const modelPort = resolveTuiBunnyModelPort(runtime);
    expect(modelPort).toBeDefined();
    if (!modelPort) return;
    const flow = new TuiBunnyModelFlow({
      runtime: modelPort,
      currentSession: () => ({ sessionId: 'bunny-root-1', agentName: 'bunny' }),
      append,
      onModelStateChanged,
    });
    const command = createTuiBunnyModelCommand(flow);

    await command.execute?.({
      raw: '/bunny-model balanced',
      name: 'bunny-model',
      args: 'balanced',
    });

    expect(runtime.setBunnyModelPreset).toHaveBeenCalledWith('bunny-root-1', 'balanced');
    expect(selectModel).not.toHaveBeenCalled();
    expect(onModelStateChanged).toHaveBeenCalledWith('bunny-root-1');
    expect(append).toHaveBeenCalledWith(
      expect.stringContaining('Applied Bunny model preset "balanced"'),
    );
    expect(append).toHaveBeenCalledWith(
      expect.stringContaining('minimax/MiniMax-M4 effort=medium'),
    );
    expect(append).toHaveBeenCalledWith(
      expect.stringContaining('minimax/MiniMax-M3.1-Flash effort=high'),
    );
    expect(append).toHaveBeenCalledWith(
      expect.stringContaining('global default model are unchanged'),
    );
  });

  it('refreshes state and reports the error cleanly when applying a preset fails', async () => {
    const state = makeState();
    const runtime: TuiBunnyModelPort = {
      getBunnyModelState: vi.fn(async () => state),
      setBunnyModelPreset: vi.fn(async () => {
        throw new Error('Model preset is unavailable (unsupported_effort)');
      }),
    };
    const append = vi.fn();
    const onModelStateChanged = vi.fn(async () => undefined);
    const flow = new TuiBunnyModelFlow({
      runtime,
      currentSession: () => ({ sessionId: 'bunny-root-1', agentName: 'bunny' }),
      append,
      onModelStateChanged,
    });

    await flow.execute('balanced');

    expect(onModelStateChanged).toHaveBeenCalledWith('bunny-root-1');
    expect(append).toHaveBeenLastCalledWith(
      'Could not apply Bunny model preset "balanced": Model preset is unavailable (unsupported_effort)',
      'error',
    );
  });

  it('notes task-session mismatch when formatting Bunny model state from another session', () => {
    const formatted = formatBunnyModelState(makeState(), 'task-session-42');
    expect(formatted).toContain('viewing another session');
  });

  it('surfaces login-required errors clearly while refreshing local state', async () => {
    const state = makeState();
    const runtime: TuiBunnyModelPort = {
      getBunnyModelState: vi.fn(async () => state),
      setBunnyModelPreset: vi.fn(async () => {
        throw new Error('Sign in to MiniMax to use MiniMax-M4');
      }),
    };
    const append = vi.fn();
    const onModelStateChanged = vi.fn(async () => undefined);
    const flow = new TuiBunnyModelFlow({
      runtime,
      currentSession: () => ({ sessionId: 'bunny-root-1', agentName: 'bunny' }),
      append,
      onModelStateChanged,
    });

    await flow.execute('balanced');

    expect(onModelStateChanged).toHaveBeenCalledWith('bunny-root-1');
    expect(append).toHaveBeenLastCalledWith(
      'Could not apply Bunny model preset "balanced": Sign in to MiniMax to use MiniMax-M4',
      'error',
    );
  });
});
