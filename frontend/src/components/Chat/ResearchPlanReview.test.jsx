import { fireEvent, render, screen, within } from '@testing-library/react';
import ResearchPlanReview from './ResearchPlanReview';

function makePlan(overrides = {}) {
  return {
    plan_id: '123e4567-e89b-12d3-a456-426614174000',
    conversation_id: 10,
    project_id: 1,
    estimated_steps: 5,
    title: 'Multi-Branch DAG Verification',
    summary: 'Inspect all task execution states.',
    version: 1,
    status: 'failed',
    approved_version: 1,
    execution_id: 'exec-1',
    execution_generation: 2,
    last_error: 'Search provider failed: ConnectionError.',
    generation_fallback: false,
    fallback_reason: null,
    generation_warning: null,
    created_at: '2026-11-25T00:00:00Z',
    updated_at: '2026-11-25T00:01:00Z',
    tasks: [
      {
        task_id: 'task-pending',
        position: 0,
        objective: 'Pending task objective',
        search_query: 'pending query',
        dependencies: [],
        status: 'pending',
        execution_state: 'pending',
        blocked_by: [],
        outcome_status: 'pending',
        attempt_count: 0,
        attempts: [],
        result: null,
        error_message: null,
      },
      {
        task_id: 'task-running',
        position: 1,
        objective: 'Running task objective',
        search_query: 'running query',
        dependencies: [],
        status: 'running',
        execution_state: 'running',
        blocked_by: [],
        outcome_status: 'running',
        attempt_count: 1,
        attempts: [
          {
            attempt_number: 1,
            execution_generation: 2,
            provider: 'tavily',
            status: 'started',
            outcome_unknown: false,
            error_code: null,
            provider_operations: [],
          },
        ],
        result: null,
        error_message: null,
      },
      {
        task_id: 'task-completed-evidence',
        position: 2,
        objective: 'Completed task with sources',
        search_query: 'evidence query',
        dependencies: [],
        status: 'completed',
        execution_state: 'completed',
        blocked_by: [],
        outcome_status: 'succeeded',
        attempt_count: 1,
        attempts: [
          {
            attempt_number: 1,
            execution_generation: 2,
            provider: 'tavily+gemini',
            status: 'succeeded',
            outcome_unknown: false,
            error_code: null,
            provider_operations: [
              { provider: 'tavily', operation: 'web_search', status: 'succeeded', source_count: 1 },
              { provider: 'gemini', operation: 'structured_report', status: 'succeeded' },
            ],
          },
        ],
        result: {
          status: 'succeeded',
          task_id: 'task-completed-evidence',
          summary: 'Verified evidence finding from independent branch.',
          evidence: [
            {
              source_id: 'S01',
              title: 'Primary Research Article',
              url: 'https://research.example.org/article-1',
              snippet: 'Detailed verified evidence snippet.',
              position: 1,
            },
          ],
          execution_time: 0.45,
        },
        error_message: null,
      },
      {
        task_id: 'task-failed',
        position: 3,
        objective: 'Failed upstream objective',
        search_query: 'failing query',
        dependencies: [],
        status: 'failed',
        execution_state: 'failed',
        blocked_by: [],
        outcome_status: 'failed',
        attempt_count: 1,
        attempts: [
          {
            attempt_number: 1,
            execution_generation: 2,
            provider: 'tavily',
            status: 'failed',
            outcome_unknown: false,
            error_code: 'timeout',
            provider_operations: [
              { provider: 'tavily', operation: 'web_search', status: 'timeout', error_type: 'TimeoutError' },
            ],
          },
        ],
        result: null,
        error_message: 'Search provider request timed out: TimeoutError. api_key=tvly-SECRET123',
      },
      {
        task_id: 'task-blocked',
        position: 4,
        objective: 'Downstream blocked objective',
        search_query: 'blocked query',
        dependencies: ['task-failed'],
        status: 'failed',
        execution_state: 'blocked',
        blocked_by: ['task-failed'],
        outcome_status: 'blocked',
        attempt_count: 0,
        attempts: [],
        result: null,
        error_message: 'Blocked by failed upstream dependency: task-failed.',
      },
    ],
    ...overrides,
  };
}

describe('ResearchPlanReview DAG execution visibility', () => {
  test('renders pending, running, completed, failed, and blocked states distinctly without color-only cues', () => {
    render(
      <ResearchPlanReview
        plan={makePlan()}
        onSave={jest.fn()}
        onApprove={jest.fn()}
        onRegenerate={jest.fn()}
        onExecute={jest.fn()}
      />,
    );

    expect(screen.getByLabelText(/task 1 status: pending/i)).toHaveTextContent(/○ Pending/);
    expect(screen.getByLabelText(/task 2 status: running/i)).toHaveTextContent(/◔ Running/);
    expect(screen.getByLabelText(/task 3 status: completed/i)).toHaveTextContent(/✓ Completed/);
    expect(screen.getByLabelText(/task 4 status: failed/i)).toHaveTextContent(/✕ Failed/);
    expect(screen.getByLabelText(/task 5 status: blocked/i)).toHaveTextContent(/⊘ Blocked/);

    // Verify CSS state differentiation classes
    expect(screen.getByLabelText(/task 4 status: failed/i)).toHaveClass('task-status-failed');
    expect(screen.getByLabelText(/task 5 status: blocked/i)).toHaveClass('task-status-blocked');
  });

  test('displays blocked_by upstream dependencies clearly and distinguishes blocked from failed execution', () => {
    render(
      <ResearchPlanReview
        plan={makePlan()}
        onSave={jest.fn()}
        onApprove={jest.fn()}
        onRegenerate={jest.fn()}
        onExecute={jest.fn()}
      />,
    );

    const failedTaskItem = screen.getByRole('listitem', { name: /Task 4: task-failed/i });
    const blockedTaskItem = screen.getByRole('listitem', { name: /Task 5: task-blocked/i });
    expect(within(blockedTaskItem).getByText(/execution skipped — blocked by upstream dependency failure/i)).toBeInTheDocument();
    expect(within(blockedTaskItem).getByText(/Blocked by: task-failed \(Task 4\)/i)).toBeInTheDocument();
    expect(within(blockedTaskItem).queryByText(/Execution details/i)).not.toBeInTheDocument();

    // Redact accidental secret-like values if passed in error text
    expect(within(failedTaskItem).queryByText(/tvly-SECRET123/)).not.toBeInTheDocument();
  });

  test('displays task-isolated evidence and distinguishes no_evidence from provider failure', () => {
    const plan = makePlan({
      status: 'completed',
      last_error: null,
      tasks: [
        {
          task_id: 'with-evidence',
          position: 0,
          objective: 'Task with source',
          search_query: 'with source query',
          dependencies: [],
          status: 'completed',
          execution_state: 'completed',
          blocked_by: [],
          outcome_status: 'succeeded',
          attempt_count: 1,
          attempts: [
            {
              attempt_number: 1,
              execution_generation: 1,
              provider: 'tavily+gemini',
              status: 'succeeded',
              provider_operations: [
                { provider: 'tavily', operation: 'web_search', status: 'succeeded', source_count: 1 },
                { provider: 'gemini', operation: 'structured_report', status: 'succeeded' },
              ],
            },
          ],
          result: {
            status: 'succeeded',
            summary: 'Found real evidence.',
            evidence: [
              {
                source_id: 'S01',
                title: 'Isolated Source Title',
                url: 'https://isolated.example.org/doc',
                snippet: 'Isolated snippet text.',
              },
            ],
            execution_time: 0.31,
          },
          error_message: null,
        },
        {
          task_id: 'zero-evidence',
          position: 1,
          objective: 'Task with zero sources',
          search_query: 'zero source query',
          dependencies: [],
          status: 'completed',
          execution_state: 'completed',
          blocked_by: [],
          outcome_status: 'no_evidence',
          attempt_count: 1,
          attempts: [
            {
              attempt_number: 1,
              execution_generation: 1,
              provider: 'tavily',
              status: 'succeeded',
              provider_operations: [
                { provider: 'tavily', operation: 'web_search', status: 'succeeded', source_count: 0 },
              ],
            },
          ],
          result: {
            status: 'no_evidence',
            summary: 'No external sources were found.',
            evidence: [],
          },
          error_message: null,
        },
      ],
    });

    render(
      <ResearchPlanReview
        plan={plan}
        onSave={jest.fn()}
        onApprove={jest.fn()}
        onRegenerate={jest.fn()}
        onExecute={jest.fn()}
      />,
    );

    const evidenceItem = screen.getByRole('listitem', { name: /Task 1: with-evidence/i });
    const zeroItem = screen.getByRole('listitem', { name: /Task 2: zero-evidence/i });
    // Evidence stays strictly inside task 1
    expect(within(evidenceItem).getByRole('link', { name: 'Isolated Source Title' })).toHaveAttribute(
      'href',
      'https://isolated.example.org/doc',
    );
    expect(within(zeroItem).queryByRole('link', { name: 'Isolated Source Title' })).not.toBeInTheDocument();

    // Zero evidence explained clearly without implying error or claim falsity
    expect(within(zeroItem).getByText(/Outcome: No evidence found/i)).toBeInTheDocument();
    expect(within(zeroItem).getByText(/not a provider failure and does not imply the claim is false/i)).toBeInTheDocument();

    // Expandable attempt details show Tavily only (Gemini skipped) on task 2 vs Tavily + Gemini on task 1
    expect(within(zeroItem).getAllByText(/Tavily search only \(Gemini skipped — 0 sources\)/i)).toHaveLength(2);
    expect(within(evidenceItem).getAllByText(/Tavily search \+ Gemini report/i)).toHaveLength(2);
  });

  test('displays partial failure vs total plan failure accurately and preserves completed outputs', () => {
    const partialPlan = makePlan();
    const { rerender } = render(
      <ResearchPlanReview
        plan={partialPlan}
        onSave={jest.fn()}
        onApprove={jest.fn()}
        onRegenerate={jest.fn()}
        onExecute={jest.fn()}
      />,
    );

    expect(screen.getByText(/RESEARCH PLAN · PARTIAL FAILURE/i)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /partial execution — review failures/i })).toBeInTheDocument();
    expect(screen.getByText('1 of 5 tasks completed')).toBeInTheDocument();
    expect(screen.getByText('Verified evidence finding from independent branch.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /retry research/i })).toBeInTheDocument();

    const totalFailPlan = makePlan({
      last_error: 'All branches failed.',
      tasks: [
        {
          ...partialPlan.tasks[3],
          task_id: 'only-task',
          position: 0,
        },
      ],
    });
    rerender(
      <ResearchPlanReview
        plan={totalFailPlan}
        onSave={jest.fn()}
        onApprove={jest.fn()}
        onRegenerate={jest.fn()}
        onExecute={jest.fn()}
      />,
    );

    expect(screen.getByText(/RESEARCH PLAN · FAILED/i)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /research execution failed/i })).toBeInTheDocument();
    expect(screen.getByText('0 of 1 tasks completed')).toBeInTheDocument();
  });

  test('expands attempt history to display provider operations and quota exhaustion cleanly', () => {
    const quotaPlan = makePlan({
      status: 'failed',
      last_error: 'Gemini API quota exhausted.',
      tasks: [
        {
          task_id: 'quota-task',
          position: 0,
          objective: 'Task hitting Gemini quota',
          search_query: 'quota query',
          dependencies: [],
          status: 'failed',
          execution_state: 'failed',
          blocked_by: [],
          outcome_status: 'failed',
          attempt_count: 2,
          attempts: [
            {
              attempt_number: 1,
              execution_generation: 1,
              provider: 'tavily+gemini',
              status: 'interrupted',
              outcome_unknown: true,
              error_code: 'execution_stopped',
              provider_operations: [
                { provider: 'tavily', operation: 'web_search', status: 'succeeded', source_count: 2 },
              ],
            },
            {
              attempt_number: 2,
              execution_generation: 2,
              provider: 'gemini',
              status: 'failed',
              outcome_unknown: false,
              error_code: 'GeminiQuotaError',
              provider_operations: [
                { provider: 'tavily', operation: 'web_search', status: 'succeeded', source_count: 2 },
                { provider: 'gemini', operation: 'structured_report', status: 'quota_exhausted' },
              ],
            },
          ],
          result: null,
          error_message: 'GeminiQuotaError',
        },
      ],
    });

    render(
      <ResearchPlanReview
        plan={quotaPlan}
        onSave={jest.fn()}
        onApprove={jest.fn()}
        onRegenerate={jest.fn()}
        onExecute={jest.fn()}
      />,
    );

    expect(screen.getByText(/Gemini API quota exhausted during report generation/i)).toBeInTheDocument();
    const summaryEl = screen.getByText(/Execution details · 2 attempts/i);
    fireEvent.click(summaryEl);

    expect(screen.getByText('Attempt #1')).toBeInTheDocument();
    expect(screen.getByText('Attempt #2')).toBeInTheDocument();
    expect(screen.getByText(/Tavily search \(interrupted before Gemini report\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Outcome unknown — attempt interrupted before completion/i)).toBeInTheDocument();
    expect(screen.getByText(/Failure code: Quota exhausted \(GeminiQuotaError\)/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Tavily search: succeeded \(2 sources\)/i)).toHaveLength(2);
    expect(screen.getByText(/Gemini report: quota exhausted/i)).toBeInTheDocument();
  });

  test('preserves draft editing, saving, approval, and approved execution flows', async () => {
    const onSave = jest.fn().mockResolvedValue(null);
    const onApprove = jest.fn().mockResolvedValue(null);
    const onExecute = jest.fn().mockResolvedValue(null);

    const draftPlan = makePlan({
      status: 'draft',
      approved_version: null,
      execution_id: null,
      execution_generation: 0,
      last_error: null,
      tasks: [
        { ...makePlan().tasks[0], task_id: 'root-step', position: 0 },
        { ...makePlan().tasks[0], task_id: 'child-step', position: 1, dependencies: [] },
      ],
    });

    const { rerender } = render(
      <ResearchPlanReview
        plan={draftPlan}
        onSave={onSave}
        onApprove={onApprove}
        onRegenerate={jest.fn()}
        onExecute={onExecute}
      />,
    );

    const titleInput = screen.getByLabelText(/Plan title/i);
    fireEvent.change(titleInput, { target: { value: 'Edited Draft Plan' } });
    fireEvent.click(screen.getByRole('button', { name: /save changes/i }));
    expect(onSave).toHaveBeenCalledWith(expect.objectContaining({ title: 'Edited Draft Plan' }));

    const savedPlan = { ...draftPlan, title: 'Edited Draft Plan', version: 2 };
    rerender(
      <ResearchPlanReview
        plan={savedPlan}
        onSave={onSave}
        onApprove={onApprove}
        onRegenerate={jest.fn()}
        onExecute={onExecute}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: /approve plan/i }));
    expect(onApprove).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('button', { name: /start research/i })).not.toBeInTheDocument();

    rerender(
      <ResearchPlanReview
        plan={{ ...savedPlan, status: 'approved', approved_version: 2 }}
        onSave={onSave}
        onApprove={onApprove}
        onRegenerate={jest.fn()}
        onExecute={onExecute}
      />,
    );

    fireEvent.click(screen.getByRole('button', { name: /start research/i }));
    expect(onExecute).toHaveBeenCalledTimes(1);
  });
});
