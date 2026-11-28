import { useEffect, useMemo, useState } from 'react';
import { generateResearchReport, downloadReportFile } from '../../services/api';

const STATE_META = {
  pending: { label: 'Pending', marker: '○' },
  running: { label: 'Running', marker: '◔' },
  completed: { label: 'Completed', marker: '✓' },
  failed: { label: 'Failed', marker: '✕' },
  blocked: { label: 'Blocked', marker: '⊘' },
};

function safeSourceUrl(value) {
  if (!value) return null;
  try {
    const url = new URL(value);
    return url.protocol === 'http:' || url.protocol === 'https:' ? url : null;
  } catch {
    return null;
  }
}

function sanitizeUiError(text, errorCode) {
  if (errorCode === 'GeminiQuotaError') {
    return 'Gemini API quota exhausted during report generation.';
  }
  if (errorCode === 'RequestDeadlineExceeded') {
    return 'Execution exceeded the request time budget before completing.';
  }
  if (!text) return 'Task execution failed.';
  return String(text)
    .replace(/tvly-[A-Za-z0-9_-]+/g, '[redacted]')
    .replace(/AIza[A-Za-z0-9_-]+/g, '[redacted]')
    .replace(/api_key=[^&\s]+/gi, 'api_key=[redacted]')
    .replace(/Bearer\s+[A-Za-z0-9._-]+/gi, 'Bearer [redacted]');
}

function deriveTaskExecutionState(task) {
  if (task?.execution_state) return task.execution_state;
  const err = task?.error_message || '';
  if (task?.status === 'failed' && err.startsWith('Blocked by failed upstream dependency:')) {
    return 'blocked';
  }
  return task?.status || 'pending';
}

function deriveTaskOutcomeStatus(task, executionState) {
  if (task?.outcome_status) return task.outcome_status;
  if (executionState === 'completed') {
    return task?.result?.status || 'succeeded';
  }
  return executionState;
}

function deriveBlockedBy(task, planTasksById) {
  if (Array.isArray(task?.blocked_by) && task.blocked_by.length > 0) {
    return task.blocked_by;
  }
  const deps = Array.isArray(task?.dependencies) ? task.dependencies : [];
  const failedDeps = deps.filter((depId) => {
    const upstream = planTasksById[depId];
    const upstreamState = upstream ? deriveTaskExecutionState(upstream) : '';
    return upstreamState === 'failed' || upstreamState === 'blocked';
  });
  if (failedDeps.length > 0) return failedDeps;
  const err = task?.error_message || '';
  if (err.startsWith('Blocked by failed upstream dependency:')) {
    return err
      .split(':', 2)[1]
      .replace(/\.$/, '')
      .split(',')
      .map((item) => item.trim())
      .filter(Boolean);
  }
  return [];
}

function formatProviderAttribution(attempt, taskOutcome) {
  const provider = attempt?.provider || '';
  const ops = Array.isArray(attempt?.provider_operations) ? attempt.provider_operations : [];
  const hasTavilyOp = ops.some((op) => op.provider === 'tavily');
  const geminiOp = ops.find((op) => op.provider === 'gemini');
  const hasGeminiOp = Boolean(geminiOp);
  const hasTavily = hasTavilyOp || provider.includes('tavily');
  const hasGemini = hasGeminiOp || provider.includes('gemini');

  if (
    attempt?.status === 'succeeded'
    && (provider === 'tavily+gemini' || (hasTavily && hasGemini))
  ) {
    return 'Tavily search + Gemini report';
  }
  if (
    (hasGeminiOp && geminiOp.status !== 'succeeded')
    || ((provider === 'gemini' || hasGemini) && attempt?.status === 'failed')
  ) {
    if (attempt?.error_code === 'GeminiQuotaError' || geminiOp?.status === 'quota_exhausted') {
      return hasTavily ? 'Gemini quota exhausted (after Tavily search)' : 'Gemini quota exhausted';
    }
    return hasTavily ? 'Gemini failed after Tavily search' : 'Gemini report';
  }
  if (attempt?.status === 'interrupted' || attempt?.status === 'started') {
    if (hasTavilyOp && !hasGeminiOp) {
      return 'Tavily search (interrupted before Gemini report)';
    }
    if (hasTavilyOp && hasGeminiOp) {
      return 'Tavily search + Gemini report';
    }
  }
  if (hasTavily) {
    if (taskOutcome === 'no_evidence' && !hasGeminiOp) {
      return 'Tavily search only (Gemini skipped — 0 sources)';
    }
    return 'Tavily search';
  }
  return provider || 'Execution provider';
}

function formatOperationLine(op) {
  const name = op.provider === 'tavily'
    ? 'Tavily search'
    : op.provider === 'gemini'
    ? 'Gemini report'
    : String(op.provider || 'Provider');
  const statusLabel = op.status === 'quota_exhausted' ? 'quota exhausted' : op.status || 'unknown';
  const countSuffix = typeof op.source_count === 'number'
    ? ` (${op.source_count} ${op.source_count === 1 ? 'source' : 'sources'})`
    : '';
  return `${name}: ${statusLabel}${countSuffix}`;
}

function formatErrorCode(code) {
  if (!code) return null;
  if (code === 'GeminiQuotaError') return 'Quota exhausted (GeminiQuotaError)';
  if (code === 'RequestDeadlineExceeded') return 'Request deadline exceeded';
  if (code === 'timeout') return 'Provider timeout';
  if (code === 'unavailable') return 'Provider unavailable';
  if (code === 'failed') return 'Provider error';
  return code;
}

function contentFromPlan(plan) {
  return {
    title: plan.title,
    summary: plan.summary,
    tasks: plan.tasks.map(({ task_id, objective, search_query, dependencies }) => ({
      task_id,
      objective,
      search_query,
      dependencies: [...dependencies],
    })),
  };
}

export default function ResearchPlanReview({
  plan,
  loading = false,
  onSave,
  onApprove,
  onRegenerate,
  onExecute,
}) {
  const [draft, setDraft] = useState(() => contentFromPlan(plan));
  const [localError, setLocalError] = useState('');

  useEffect(() => {
    setDraft(contentFromPlan(plan));
    setLocalError('');
  }, [plan]);

  const isDirty = useMemo(
    () => JSON.stringify(draft) !== JSON.stringify(contentFromPlan(plan)),
    [draft, plan],
  );
  const canEdit = ['draft', 'approved'].includes(plan.status);

  const planTasksById = useMemo(
    () => Object.fromEntries((plan.tasks || []).map((task) => [task.task_id, task])),
    [plan.tasks],
  );

  const stateCounts = useMemo(() => {
    const counts = {
      pending: 0,
      running: 0,
      completed: 0,
      failed: 0,
      blocked: 0,
    };
    for (const task of plan.tasks || []) {
      const state = deriveTaskExecutionState(task);
      counts[state] = (counts[state] || 0) + 1;
    }
    return counts;
  }, [plan.tasks]);

  const totalTasks = (plan.tasks || []).length;
  const hasFailuresOrBlocked = stateCounts.failed > 0 || stateCounts.blocked > 0;
  const isCompletedCleanly = plan.status === 'completed' && !hasFailuresOrBlocked;
  const isPartialFailure = (plan.status === 'failed' || hasFailuresOrBlocked) && stateCounts.completed > 0;
  const showExecutionSummary = Boolean(
    plan.execution_generation > 0
    || ['running', 'completed', 'failed', 'paused'].includes(plan.status)
    || stateCounts.completed > 0
    || hasFailuresOrBlocked
    || stateCounts.running > 0,
  );

  const headerEyebrow = canEdit
    ? `DRAFT PLAN · ${plan.status.toUpperCase()}`
    : isPartialFailure
    ? 'RESEARCH PLAN · PARTIAL FAILURE'
    : `RESEARCH PLAN · ${plan.status.toUpperCase()}`;

  const headerTitle = plan.status === 'approved'
    ? 'Plan approved — ready for research'
    : plan.status === 'running'
    ? 'Research in progress'
    : isCompletedCleanly
    ? 'Research complete'
    : isPartialFailure
    ? 'Partial execution — review failures'
    : plan.status === 'failed'
    ? 'Research execution failed'
    : 'Review the research plan';

  function updateTask(index, changes) {
    setDraft((current) => ({
      ...current,
      tasks: current.tasks.map((task, taskIndex) => (
        taskIndex === index ? { ...task, ...changes } : task
      )),
    }));
    setLocalError('');
  }

  function addTask() {
    if (draft.tasks.length >= 5) return;
    const existingIds = new Set(draft.tasks.map((task) => task.task_id));
    let suffix = draft.tasks.length + 1;
    while (existingIds.has(`task-${suffix}`)) suffix += 1;
    const taskId = `task-${suffix}`;
    setDraft((current) => ({
      ...current,
      tasks: [...current.tasks, {
        task_id: taskId,
        objective: '',
        search_query: '',
        dependencies: [],
      }],
    }));
    setLocalError('');
  }

  function removeTask(taskId) {
    setDraft((current) => ({
      ...current,
      tasks: current.tasks
        .filter((task) => task.task_id !== taskId)
        .map((task) => ({
          ...task,
          dependencies: task.dependencies.filter((dependency) => dependency !== taskId),
        })),
    }));
    setLocalError('');
  }

  async function save() {
    setLocalError('');
    if (!draft.title.trim() || !draft.summary.trim() || draft.tasks.length < 1) {
      setLocalError('Add a plan title, summary, and at least one task.');
      return;
    }
    if (draft.tasks.some((task) => !task.objective.trim() || !task.search_query.trim())) {
      setLocalError('Every task needs an objective and a search query.');
      return;
    }
    await onSave(draft);
  }

  return (
    <section className="research-plan-review" aria-label="Research plan review">
      <div className="plan-review-heading">
        <div>
          <span className="eyebrow">{headerEyebrow}</span>
          <h2>{headerTitle}</h2>
        </div>
        <span className="plan-step-count">{draft.tasks.length} tasks</span>
      </div>
      <p className="plan-review-notice">
        {plan.status === 'approved'
          ? 'Approval records your review only. Start research to run the multi-agent execution pipeline.'
          : plan.status === 'running'
          ? 'Task-aware DAG pipeline is executing independent and dependent tasks…'
          : isCompletedCleanly
          ? 'Research execution completed. Task-level findings, evidence, and synthesis are available below.'
          : isPartialFailure
          ? 'Some independent tasks succeeded while other tasks failed or were blocked. Completed task outputs are preserved below.'
          : plan.status === 'failed'
          ? 'Research execution failed. Review task errors below and retry execution when ready.'
          : 'Approval records your review only. It does not start research or run any task.'}
      </p>

      {showExecutionSummary && (
        <div
          className={`plan-execution-summary ${isPartialFailure ? 'is-partial' : plan.status === 'failed' ? 'is-failed' : ''}`}
          aria-label="Plan execution summary"
        >
          <div className="plan-execution-overview">
            <strong>{stateCounts.completed} of {totalTasks} tasks completed</strong>
            {plan.execution_generation > 0 && (
              <span className="execution-generation-tag">Run #{plan.execution_generation}</span>
            )}
          </div>
          <div className="plan-state-counts">
            {stateCounts.completed > 0 && <span className="state-count count-completed">{stateCounts.completed} completed</span>}
            {stateCounts.running > 0 && <span className="state-count count-running">{stateCounts.running} running</span>}
            {stateCounts.failed > 0 && <span className="state-count count-failed">{stateCounts.failed} failed</span>}
            {stateCounts.blocked > 0 && <span className="state-count count-blocked">{stateCounts.blocked} blocked</span>}
            {stateCounts.pending > 0 && <span className="state-count count-pending">{stateCounts.pending} pending</span>}
          </div>
          {plan.status === 'failed' && plan.last_error && (
            <p className="plan-execution-error" role="status">
              {sanitizeUiError(plan.last_error)}
            </p>
          )}
        </div>
      )}

      {plan.generation_warning && (
        <p className="inline-warning" role="status">{plan.generation_warning}</p>
      )}
      <label className="plan-field">
        <span>Plan title</span>
        <input
          value={draft.title}
          maxLength={200}
          disabled={!canEdit || loading}
          onChange={(event) => {
            setDraft((current) => ({ ...current, title: event.target.value }));
            setLocalError('');
          }}
        />
      </label>
      <label className="plan-field">
        <span>Summary</span>
        <textarea
          value={draft.summary}
          maxLength={5000}
          rows={3}
          disabled={!canEdit || loading}
          onChange={(event) => {
            setDraft((current) => ({ ...current, summary: event.target.value }));
            setLocalError('');
          }}
        />
      </label>
      <ol className="plan-task-list">
        {draft.tasks.map((task, index) => {
          const persistedTask = plan.tasks?.[index];
          const executionState = persistedTask ? deriveTaskExecutionState(persistedTask) : 'pending';
          const outcomeStatus = persistedTask ? deriveTaskOutcomeStatus(persistedTask, executionState) : 'pending';
          const stateMeta = STATE_META[executionState] || STATE_META.pending;
          const blockedBy = executionState === 'blocked' && persistedTask
            ? deriveBlockedBy(persistedTask, planTasksById)
            : [];
          const attempts = Array.isArray(persistedTask?.attempts) ? persistedTask.attempts : [];
          const attemptCount = persistedTask?.attempt_count ?? attempts.length;
          const latestAttempt = attempts[attempts.length - 1] || null;
          const taskResult = persistedTask?.result || null;
          const taskEvidence = Array.isArray(taskResult?.evidence) ? taskResult.evidence : [];
          const taskOps = latestAttempt?.provider_operations?.length
            ? latestAttempt.provider_operations
            : (Array.isArray(taskResult?.provider_operations) ? taskResult.provider_operations : []);

          return (
            <li
              className={`plan-task plan-task-state-${executionState}`}
              key={task.task_id}
              aria-label={`Task ${index + 1}: ${task.task_id}`}
            >
              <div className="plan-task-heading">
                <strong>Task {index + 1}</strong>
                <code>{task.task_id}</code>
                {persistedTask && (
                  <span
                    className={`task-status-badge task-status-${executionState}`}
                    aria-label={`Task ${index + 1} status: ${stateMeta.label}`}
                  >
                    <span aria-hidden="true">{stateMeta.marker}</span> {stateMeta.label}
                  </span>
                )}
                {canEdit && draft.tasks.length > 1 && (
                  <button
                    type="button"
                    className="text-button danger-text"
                    onClick={() => removeTask(task.task_id)}
                    disabled={loading}
                  >
                    Remove
                  </button>
                )}
              </div>

              {task.dependencies.length > 0 && (
                <div className="task-dependency-row">
                  <span>Depends on:</span>
                  {task.dependencies.map((depId) => (
                    <code className="dependency-chip" key={depId}>{depId}</code>
                  ))}
                </div>
              )}

              <label className="plan-field">
                <span>Objective / task description</span>
                <textarea
                  value={task.objective}
                  maxLength={2000}
                  rows={2}
                  disabled={!canEdit || loading}
                  onChange={(event) => updateTask(index, { objective: event.target.value })}
                />
              </label>
              <label className="plan-field">
                <span>Search query</span>
                <input
                  value={task.search_query}
                  maxLength={1000}
                  disabled={!canEdit || loading}
                  onChange={(event) => updateTask(index, { search_query: event.target.value })}
                />
              </label>
              {canEdit && (
                <label className="plan-field">
                  <span>Depends on</span>
                  <select
                    multiple
                    value={task.dependencies}
                    disabled={!canEdit || loading}
                    onChange={(event) => updateTask(index, {
                      dependencies: Array.from(event.target.selectedOptions, (option) => option.value),
                    })}
                    aria-label={`Dependencies for task ${index + 1}`}
                  >
                    {draft.tasks.filter((candidate) => candidate.task_id !== task.task_id).map((candidate) => (
                      <option key={candidate.task_id} value={candidate.task_id}>{candidate.task_id}</option>
                    ))}
                  </select>
                </label>
              )}

              {executionState === 'blocked' && (
                <div className="task-blocked-notice" role="status">
                  <strong>Execution skipped — blocked by upstream dependency failure</strong>
                  <p>
                    {blockedBy.length > 0
                      ? `Blocked by: ${blockedBy.map((depId) => {
                        const depTask = planTasksById[depId];
                        return depTask ? `${depId} (Task ${depTask.position + 1})` : depId;
                      }).join(', ')}. This task did not execute.`
                      : 'Did not execute because an upstream dependency failed.'}
                  </p>
                </div>
              )}

              {executionState === 'failed' && (
                <div className="task-error-notice" role="status">
                  <strong>Task execution failed</strong>
                  <p>{sanitizeUiError(persistedTask?.error_message, latestAttempt?.error_code)}</p>
                </div>
              )}

              {executionState === 'completed' && outcomeStatus === 'no_evidence' && (
                <div className="task-no-evidence" role="status">
                  <strong>Outcome: No evidence found</strong>
                  <p>
                    Search completed cleanly with zero external sources matching this task query.
                    This is not a provider failure and does not imply the claim is false.
                  </p>
                </div>
              )}

              {executionState === 'completed' && outcomeStatus !== 'no_evidence' && taskResult && (
                <div className="task-outcome-panel">
                  <div className="task-outcome-header">
                    <span className="task-outcome-tag">Outcome: {outcomeStatus}</span>
                    {typeof taskResult.execution_time === 'number' && (
                      <span className="task-timing">{taskResult.execution_time.toFixed(2)}s</span>
                    )}
                  </div>
                  {taskResult.summary && (
                    <p className="task-result-summary">{taskResult.summary}</p>
                  )}
                  {taskEvidence.length > 0 && (
                    <div className="source-list task-source-list">
                      <h4>Task evidence ({taskEvidence.length})</h4>
                      {taskEvidence.map((source, sourceIndex) => {
                        const validUrl = safeSourceUrl(source.url);
                        const sourceId = source.source_id || `S${String(sourceIndex + 1).padStart(2, '0')}`;
                        const title = source.title || validUrl?.hostname || sourceId;
                        return (
                          <div className="source-item" key={`${task.task_id}-${sourceId}-${sourceIndex}`}>
                            <span className="source-number">{sourceId}</span>
                            <div>
                              {validUrl ? (
                                <a href={validUrl.href} target="_blank" rel="noopener noreferrer">
                                  {title}
                                </a>
                              ) : (
                                <strong>{title}</strong>
                              )}
                              {validUrl && <div className="source-host">{validUrl.hostname}</div>}
                              {source.snippet && <p>{source.snippet}</p>}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {(attempts.length > 0 || attemptCount > 0 || taskOps.length > 0) && (
                <details className="task-execution-details">
                  <summary>
                    Execution details · {attemptCount} {attemptCount === 1 ? 'attempt' : 'attempts'}
                    {latestAttempt ? ` · ${formatProviderAttribution(latestAttempt, outcomeStatus)}` : ''}
                  </summary>
                  <div className="attempt-history-list">
                    {attempts.length > 0 ? attempts.map((attempt) => (
                      <div className="attempt-row" key={`${task.task_id}-att-${attempt.attempt_number}`}>
                        <div className="attempt-row-top">
                          <strong>Attempt #{attempt.attempt_number}</strong>
                          <span>Gen {attempt.execution_generation}</span>
                          <span className={`attempt-status attempt-status-${attempt.status}`}>
                            {attempt.status}
                          </span>
                        </div>
                        <div className="attempt-provider-line">
                          Provider: {formatProviderAttribution(attempt, outcomeStatus)}
                        </div>
                        {attempt.error_code && (
                          <div className="attempt-error-code">
                            Failure code: {formatErrorCode(attempt.error_code)}
                          </div>
                        )}
                        {attempt.outcome_unknown && (
                          <div className="attempt-outcome-unknown">
                            Outcome unknown — attempt interrupted before completion.
                          </div>
                        )}
                        {Array.isArray(attempt.provider_operations) && attempt.provider_operations.length > 0 && (
                          <ul className="provider-op-list">
                            {attempt.provider_operations.map((op, opIndex) => (
                              <li key={`${task.task_id}-att-${attempt.attempt_number}-op-${opIndex}`}>
                                {formatOperationLine(op)}
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    )) : (
                      <ul className="provider-op-list">
                        {taskOps.map((op, opIndex) => (
                          <li key={`${task.task_id}-op-${opIndex}`}>{formatOperationLine(op)}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                </details>
              )}
            </li>
          );
        })}
      </ol>
      {canEdit && draft.tasks.length < 5 && (
        <button type="button" className="text-button" onClick={addTask} disabled={loading}>
          Add task
        </button>
      )}
      {localError && <p className="inline-warning" role="alert">{localError}</p>}
      <div className="plan-review-actions">
        {canEdit && (
          <>
            <button type="button" className="text-button" onClick={onRegenerate} disabled={loading || isDirty}>
              Regenerate draft
            </button>
            <button type="button" className="secondary-button" onClick={save} disabled={loading || !isDirty}>
              Save changes
            </button>
            {plan.status === 'draft' && (
              <button type="button" className="primary-button" onClick={onApprove} disabled={loading || isDirty}>
                {loading ? 'Saving…' : 'Approve plan'}
              </button>
            )}
          </>
        )}
        {plan.status === 'approved' && onExecute && (
          <button
            type="button"
            className="primary-button"
            onClick={onExecute}
            disabled={loading || isDirty}
          >
            {loading ? 'Executing research…' : 'Start research'}
          </button>
        )}
        {plan.status === 'running' && (
          <span className="plan-status-indicator">Executing research pipeline…</span>
        )}
        {isCompletedCleanly && (
          <>
            <span className="plan-status-indicator">✓ Research Complete</span>
            <button
              type="button"
              className="secondary-button"
              onClick={async () => {
                try {
                  const rep = await generateResearchReport(plan.plan_id);
                  await downloadReportFile(rep.report_id, 'markdown', `Research_Report_${plan.plan_id.slice(0, 8)}`);
                } catch (e) {
                  console.error('Failed to export report', e);
                }
              }}
            >
              Export Report (MD)
            </button>
            <button
              type="button"
              className="secondary-button"
              onClick={async () => {
                try {
                  const rep = await generateResearchReport(plan.plan_id);
                  await downloadReportFile(rep.report_id, 'pdf', `Research_Report_${plan.plan_id.slice(0, 8)}`);
                } catch (e) {
                  console.error('Failed to export PDF', e);
                }
              }}
            >
              Export PDF
            </button>
          </>
        )}
        {(plan.status === 'failed' || hasFailuresOrBlocked) && onExecute && (
          <button
            type="button"
            className="secondary-button"
            onClick={onExecute}
            disabled={loading}
          >
            {loading ? 'Retrying…' : 'Retry research'}
          </button>
        )}
      </div>
    </section>
  );
}
