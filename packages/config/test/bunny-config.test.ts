import { describe, expect, it, vi } from 'vitest';
import { parseBunnyRemotePolicy } from '../src/bunny-config.js';

describe('parseBunnyRemotePolicy', () => {
  it('leaves modelPresets undefined when omitted or null so standalone fallback can apply', () => {
    const warn = vi.fn();
    expect(parseBunnyRemotePolicy({}, warn).modelPresets).toBeUndefined();
    expect(parseBunnyRemotePolicy({ model_presets: null }, warn).modelPresets).toBeUndefined();
    expect(warn).not.toHaveBeenCalled();
  });

  it('preserves an explicit empty model_presets array and warns on non-array values', () => {
    const warn = vi.fn();
    const explicitEmpty = parseBunnyRemotePolicy({ model_presets: [] }, warn);
    expect(explicitEmpty.modelPresets).toEqual([]);
    expect(explicitEmpty.defaultModelPresetId).toBeUndefined();
    expect(warn).not.toHaveBeenCalled();

    const nonArray = parseBunnyRemotePolicy({ model_presets: 'balanced' }, warn);
    expect(nonArray.modelPresets).toBeUndefined();
    expect(warn).toHaveBeenCalledWith('model_presets must be an array; ignoring it');
  });

  it('keeps an empty array when every preset entry is invalid and drops unmatched default ids', () => {
    const warn = vi.fn();
    const policy = parseBunnyRemotePolicy(
      {
        model_presets: [
          { id: '', labels: { en: 'Bad', 'zh-Hans': '坏' } },
          {
            id: 'broken-model',
            labels: { en: 'Broken', 'zh-Hans': '坏' },
            coordinator: 'not-a-model-ref',
            task: 'minimax/MiniMax-M3.1-Flash',
          },
        ],
        default_model_preset_id: 'broken-model',
      },
      warn,
    );
    expect(policy.modelPresets).toEqual([]);
    expect(policy.defaultModelPresetId).toBeUndefined();
    expect(warn).toHaveBeenCalled();
  });

  it('normalizes string/object scalar defaults, model presets, duplicates, overrides, and pending flags', () => {
    const warn = vi.fn();
    const policy = parseBunnyRemotePolicy(
      {
        default_model: 'minimax/MiniMax-M4',
        default_task_model: {
          model: 'minimax/MiniMax-M3.1-Flash',
          effort: 'high',
          context_window: 512000,
        },
        default_model_preset_pending: true,
        model_id_overrides: {
          'minimax/MiniMax-M4': 'minimax/MiniMax-M4-Override',
          'minimax/MiniMax-M3.1-Flash': 'invalid override',
        },
        model_presets: [
          {
            id: 'balanced',
            labels: { en: 'Remote Balanced', 'zh-Hans': '远端均衡' },
            coordinator: { model: 'minimax/MiniMax-M4', effort: 'high' },
            task: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high', context_window: 512000 },
          },
          {
            id: 'balanced',
            labels: { en: 'Duplicate', 'zh-Hans': '重复' },
            coordinator: 'minimax/MiniMax-M3',
            task: 'minimax/MiniMax-M3',
          },
        ],
        default_model_preset_id: 'balanced',
      },
      warn,
    );

    expect(policy.defaultModel).toEqual({ model: 'minimax/MiniMax-M4' });
    expect(policy.defaultTaskModel).toEqual({
      model: 'minimax/MiniMax-M3.1-Flash',
      effort: 'high',
      contextWindow: 512000,
    });
    expect(policy.defaultModelPresetPending).toBe(true);
    expect(policy.defaultModelPresetId).toBe('balanced');
    expect(policy.modelPresets).toEqual([
      {
        id: 'balanced',
        labels: { en: 'Remote Balanced', 'zh-Hans': '远端均衡' },
        coordinator: { model: 'minimax/MiniMax-M4-Override', effort: 'high' },
        task: { model: 'minimax/MiniMax-M3.1-Flash', effort: 'high', contextWindow: 512000 },
      },
    ]);
    expect(warn).toHaveBeenCalledWith(
      'Invalid Bunny model ID override; keeping the configured model',
    );
    expect(warn).toHaveBeenCalledWith('Invalid or duplicate Bunny model preset; ignoring it');
  });

  it('drops default_model_preset_id when it does not match any parsed preset', () => {
    const warn = vi.fn();
    const policy = parseBunnyRemotePolicy(
      {
        model_presets: [
          {
            id: 'balanced',
            labels: { en: 'Balanced', 'zh-Hans': '均衡' },
            coordinator: 'minimax/MiniMax-M4',
            task: 'minimax/MiniMax-M3.1-Flash',
          },
        ],
        default_model_preset_id: 'missing',
      },
      warn,
    );
    expect(policy.modelPresets).toHaveLength(1);
    expect(policy.defaultModelPresetId).toBeUndefined();
    expect(warn).not.toHaveBeenCalled();
  });

  it('supports camelCase defaultModelPresetPending and ignores non-boolean values with a warning', () => {
    const warn = vi.fn();
    expect(parseBunnyRemotePolicy({ defaultModelPresetPending: true }, warn).defaultModelPresetPending).toBe(
      true,
    );
    expect(
      parseBunnyRemotePolicy({ default_model_preset_pending: 'yes' }, warn)
        .defaultModelPresetPending,
    ).toBeUndefined();
    expect(warn).toHaveBeenCalledWith('default_model_preset_pending is not a boolean; ignoring it');
  });
});
