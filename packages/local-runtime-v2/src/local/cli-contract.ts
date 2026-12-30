/** The Session facts a dispatched-task read carries, structurally typed. */
interface CliDispatchedTaskSessionRecord {
  readonly sessionId: string;
  readonly agentName: string;
  readonly title?: string | null;
  readonly sessionType: 'root' | 'branch';
  readonly sessionKind?: string;
  readonly purpose?: string;
  readonly archived?: boolean;
  readonly workspaceDir?: string;
  readonly createdAtMs: number;
  readonly updatedAtMs: number;
  readonly status: string;
  readonly errorMessage?: string;
}

/**
 * The delivered-file catalog, narrowed to what a terminal surface lists.
 *
 * `spaceId` lists one space's library; `sessionId` lists what a single Session
 * delivered, which is how a dispatched task's output is read back.
 */
export interface CliArtifactQuery {
  readonly limit?: number;
  readonly cursor?: string;
  readonly spaceId?: string;
  readonly sessionId?: string;
}

interface CliArtifact {
  readonly id: string;
  readonly name: string;
  readonly path: string;
  readonly extension: string;
  readonly category: string;
  readonly sessionId: string;
  readonly sessionTitle: string;
  readonly workspaceDir: string;
  readonly deliveredAtMs: number;
  readonly spaceId?: string;
}

export interface CliArtifactPage {
  readonly artifacts: readonly CliArtifact[];
  readonly hasMore: boolean;
  readonly nextCursor?: string;
  /** True while older messages are still being indexed; the page is then partial. */
  readonly indexing: boolean;
  readonly indexErrorCount: number;
  readonly spaces: readonly {
    readonly id: string;
    readonly name: string;
    readonly count: number;
  }[];
}

type CliBunnyAssignmentState =
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'
  | 'stopped'
  | 'waiting_approval'
  | 'waiting_answer'
  | 'review_failed';

export interface CliBunnyAssignmentPort {
  list(
    agentName: string,
    limit?: number,
  ): Promise<
    readonly {
      session: { sessionId: string; title?: string | null };
      assignment?: { completion?: unknown };
      state: CliBunnyAssignmentState;
      worklineId?: string;
    }[]
  >;
  /** The coordinator Session that dispatched this one, or undefined when it runs no task. */
  assignerSessionOf(sessionId: string): Promise<string | undefined>;
  /** Tasks these assigner Sessions dispatched, open first, newest assigned first. */
  listDispatched(
    assignerSessionIds: readonly string[],
    limit?: number,
  ): Promise<
    readonly {
      sessionId: string;
      assignerSessionId: string;
      session: CliDispatchedTaskSessionRecord;
      completionState?: 'completed' | 'failed' | 'stopped';
    }[]
  >;
}

interface CliArtifactCatalogPort {
  list(query: CliArtifactQuery): Promise<CliArtifactPage>;
}

export interface CliSessionSystemPort {
  readonly artifactCatalog?: CliArtifactCatalogPort;
}

export interface CliBunnySpace {
  readonly id: string;
  readonly name: string;
}

export interface CliBunnyAssignment {
  readonly sessionId: string;
  readonly title: string;
  readonly state: CliBunnyAssignmentState;
  readonly spaceId?: string;
}

export type CliBunnyModelUnavailableReason =
  | 'MODEL_NOT_AVAILABLE_FOR_ROUTE'
  | 'DEFAULT_MODEL_NOT_AVAILABLE_FOR_ROUTE'
  | 'config_unavailable'
  | 'invalid_model_ref'
  | 'missing_model'
  | 'unsupported_tool_call'
  | 'unsupported_effort'
  | 'unsupported_context_window';

export interface CliBunnyModelRef {
  readonly providerId: string;
  readonly modelId: string;
  readonly variant?: string;
  readonly effort?: string;
  readonly contextLimit?: number;
}

export interface CliBunnyModelPreset {
  readonly id: string;
  readonly labels: Record<string, string>;
  readonly coordinator: CliBunnyModelRef;
  readonly task: CliBunnyModelRef;
  readonly available: boolean;
  readonly unavailableReason?: CliBunnyModelUnavailableReason;
  readonly unavailableTargets?: {
    readonly coordinator?: CliBunnyModelUnavailableReason;
    readonly task?: CliBunnyModelUnavailableReason;
  };
}

export interface CliBunnyEffectiveCoordinatorModel extends CliBunnyModelRef {
  readonly source: 'preset' | 'session' | 'remote_default' | 'runtime_default';
  readonly replacedFrom?: string;
}

export interface CliBunnyEffectiveTaskModel extends CliBunnyModelRef {
  readonly source:
    | 'preset'
    | 'session_plan'
    | 'saved_setting'
    | 'remote_default'
    | 'runtime_default';
  readonly replacedFrom?: string;
}

export interface CliBunnyModelAdvisory {
  readonly code: 'inverted_coordinator_task_models';
  readonly coordinatorModel: string;
  readonly taskModel: string;
  readonly recommendedPresetId?: string;
}

export interface CliBunnyModelState {
  readonly mainSessionId: string;
  readonly modelPresets: readonly CliBunnyModelPreset[];
  readonly modelPresetId?: string;
  readonly taskModel?: CliBunnyModelRef;
  readonly effectiveCoordinatorModel?: CliBunnyEffectiveCoordinatorModel;
  readonly effectiveTaskModel?: CliBunnyEffectiveTaskModel;
  readonly modelAdvisory?: CliBunnyModelAdvisory;
}

/** Tasks linked by the authoritative assignment graph, including parentless Sessions. */
export interface CliDispatchedTaskSession {
  readonly assignmentCompletionState?: 'completed' | 'failed' | 'stopped';
  readonly sessionId: string;
  /** The coordinator Session that dispatched this round. */
  readonly assignerSessionId: string;
  readonly agentName: string;
  readonly title?: string;
  readonly sessionType: 'root' | 'branch';
  readonly sessionKind?: string;
  readonly purpose?: string;
  readonly archived?: boolean;
  readonly workspaceDir?: string;
  readonly createdAtMs: number;
  readonly updatedAtMs: number;
  readonly status: string;
  readonly errorMessage?: string;
}
