import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import App from '../App';
import { SESSION_KEY } from '../services/api';

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => null },
    json: async () => body,
  };
}

const sessionCred = {
  access_token: 'signed-session-token',
  session_id: '11111111-1111-4111-8111-111111111111',
  expires_at: Math.floor(Date.now() / 1000) + 3600,
};

const generalProject = {
  id: 1,
  name: 'General Research',
  conversation_count: 1,
  created_at: '2026-11-25T00:00:00Z',
};

function persistedDagPlan(status = 'failed', generation = 2) {
  return {
    plan_id: 'plan-uuid-1234',
    conversation_id: 77,
    project_id: 1,
    estimated_steps: 2,
    title: 'Persisted DAG Plan',
    summary: 'Persisted execution states across reload.',
    version: 1,
    status,
    approved_version: 1,
    execution_id: 'exec-uuid-1',
    execution_generation: generation,
    last_error: status === 'failed' ? 'Search provider failed: ConnectionError.' : null,
    generation_fallback: false,
    fallback_reason: null,
    generation_warning: null,
    created_at: '2026-11-25T00:00:00Z',
    updated_at: '2026-11-25T00:01:00Z',
    tasks: [
      {
        task_id: 'root-task',
        position: 0,
        objective: 'Root objective',
        search_query: 'root query',
        dependencies: [],
        status: status === 'running' ? 'running' : 'completed',
        execution_state: status === 'running' ? 'running' : 'completed',
        blocked_by: [],
        outcome_status: status === 'running' ? 'running' : 'succeeded',
        attempt_count: 1,
        attempts: [
          {
            attempt_number: 1,
            execution_generation: generation,
            provider: 'tavily+gemini',
            status: status === 'running' ? 'started' : 'succeeded',
            provider_operations: status === 'running' ? [] : [
              { provider: 'tavily', operation: 'web_search', status: 'succeeded', source_count: 1 },
              { provider: 'gemini', operation: 'structured_report', status: 'succeeded' },
            ],
          },
        ],
        result: status === 'running' ? null : {
          status: 'succeeded',
          summary: 'Persisted root evidence summary.',
          evidence: [
            {
              source_id: 'S01',
              title: 'Persisted Evidence Title',
              url: 'https://persisted.example.org/doc',
              snippet: 'Persisted snippet.',
            },
          ],
        },
        error_message: null,
      },
      {
        task_id: 'child-task',
        position: 1,
        objective: 'Child objective',
        search_query: 'child query',
        dependencies: ['root-task'],
        status: status === 'completed' ? 'completed' : status === 'running' ? 'pending' : 'failed',
        execution_state: status === 'completed' ? 'completed' : status === 'running' ? 'pending' : 'blocked',
        blocked_by: status === 'failed' ? ['root-task'] : [],
        outcome_status: status === 'completed' ? 'no_evidence' : status === 'running' ? 'pending' : 'blocked',
        attempt_count: status === 'completed' ? 1 : 0,
        attempts: status === 'completed' ? [
          {
            attempt_number: 1,
            execution_generation: generation,
            provider: 'tavily',
            status: 'succeeded',
            provider_operations: [
              { provider: 'tavily', operation: 'web_search', status: 'succeeded', source_count: 0 },
            ],
          },
        ] : [],
        result: status === 'completed' ? {
          status: 'no_evidence',
          summary: 'No external sources found.',
          evidence: [],
        } : null,
        error_message: status === 'failed' ? 'Blocked by failed upstream dependency: root-task.' : null,
      },
    ],
  };
}

describe('ChatContext DAG persistence, reload, polling, and stale protection', () => {
  beforeEach(() => {
    jest.useRealTimers();
    window.localStorage.clear();
  });

  test('restores persisted DAG execution state on reload without calling execute', async () => {
    window.localStorage.setItem(SESSION_KEY, JSON.stringify(sessionCred));
    window.localStorage.setItem(`neuralyn.activeProject.${sessionCred.session_id}`, '1');
    window.localStorage.setItem(`neuralyn.activeConversation.${sessionCred.session_id}.1`, '77');

    const savedPlan = persistedDagPlan('failed', 2);
    global.fetch = jest.fn((url) => {
      if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
      if (url.includes('/chat/history?')) {
        return Promise.resolve(jsonResponse([
          { id: 77, query: 'Persisted question', created_at: '2026-11-25T00:00:00Z', pipeline_status: 'partial' },
        ]));
      }
      if (url.endsWith('/chat/history/77')) {
        return Promise.resolve(jsonResponse({
          id: 77,
          query: 'Persisted question',
          final_answer: 'Partial findings.',
          pipeline_status: 'partial',
          agent_runs: [],
        }));
      }
      if (url.endsWith('/chat/conversations/77/plan')) {
        return Promise.resolve(jsonResponse(savedPlan));
      }
      throw new Error(`Unexpected request ${url}`);
    });

    render(<App />);

    expect(await screen.findByDisplayValue('Persisted DAG Plan')).toBeInTheDocument();
    expect(screen.getByText('Persisted root evidence summary.')).toBeInTheDocument();
    expect(screen.getByLabelText(/task 2 status: blocked/i)).toHaveTextContent(/⊘ Blocked/);
    expect(screen.getByText(/Blocked by: root-task \(Task 1\)/i)).toBeInTheDocument();
    // Never invokes /execute automatically on reload
    expect(global.fetch.mock.calls.some(([url]) => url.includes('/execute'))).toBe(false);
  });

  test('polls running plan cleanly, ignores stale lower-generation snapshots, and stops on terminal state and unmount', async () => {
    jest.useFakeTimers();
    window.localStorage.setItem(SESSION_KEY, JSON.stringify(sessionCred));
    window.localStorage.setItem(`neuralyn.activeProject.${sessionCred.session_id}`, '1');
    window.localStorage.setItem(`neuralyn.activeConversation.${sessionCred.session_id}.1`, '77');

    let pollCount = 0;
    global.fetch = jest.fn((url) => {
      if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
      if (url.includes('/chat/history?')) {
        return Promise.resolve(jsonResponse([
          { id: 77, query: 'Running question', created_at: '2026-11-25T00:00:00Z', pipeline_status: 'success' },
        ]));
      }
      if (url.endsWith('/chat/history/77')) {
        return Promise.resolve(jsonResponse({
          id: 77,
          query: 'Running question',
          final_answer: pollCount >= 2 ? 'Completed answer.' : null,
          pipeline_status: 'success',
          agent_runs: [],
        }));
      }
      if (url.endsWith('/chat/conversations/77/plan')) {
        return Promise.resolve(jsonResponse(persistedDagPlan('running', 2)));
      }
      if (url.endsWith('/chat/plans/plan-uuid-1234')) {
        pollCount += 1;
        if (pollCount === 1) {
          // Stale lower-generation snapshot should be ignored without regressing generation 2
          return Promise.resolve(jsonResponse({ ...persistedDagPlan('failed', 1), last_error: 'Stale error' }));
        }
        return Promise.resolve(jsonResponse(persistedDagPlan('completed', 2)));
      }
      throw new Error(`Unexpected request ${url}`);
    });

    const { unmount } = render(<App />);

    expect(await screen.findByText(/Research in progress/i)).toBeInTheDocument();

    // First poll returns stale gen 1 -> plan must still stay 'running' (gen 2 preserved)
    await act(async () => {
      jest.advanceTimersByTime(2600);
    });
    await waitFor(() => expect(pollCount).toBe(1));
    expect(screen.queryByText('Stale error')).not.toBeInTheDocument();
    expect(screen.getByText(/Research in progress/i)).toBeInTheDocument();

    // Second poll returns terminal 'completed' gen 2 -> updates UI and stops polling
    await act(async () => {
      jest.advanceTimersByTime(2600);
    });
    expect(await screen.findByRole('heading', { name: /Research complete/i })).toBeInTheDocument();
    expect(screen.getByText('Outcome: No evidence found')).toBeInTheDocument();

    // Advancing timers further must not issue additional polls after terminal state
    await act(async () => {
      jest.advanceTimersByTime(10000);
    });
    expect(pollCount).toBe(2);

    unmount();
  });

  test('restores partial task outcomes when execute returns HTTP 502 with structured plan_execution', async () => {
    const approvedPlan = persistedDagPlan('approved', 0);
    approvedPlan.status = 'approved';
    approvedPlan.tasks[0].status = 'pending';
    approvedPlan.tasks[0].execution_state = 'pending';
    approvedPlan.tasks[0].result = null;
    approvedPlan.tasks[0].attempts = [];
    approvedPlan.tasks[0].attempt_count = 0;
    approvedPlan.tasks[1].status = 'pending';
    approvedPlan.tasks[1].execution_state = 'pending';
    approvedPlan.tasks[1].blocked_by = [];
    approvedPlan.tasks[1].error_message = null;

    const failedPlan = persistedDagPlan('failed', 1);
    failedPlan.tasks[1].status = 'failed';
    failedPlan.tasks[1].execution_state = 'blocked';

    global.fetch = jest.fn((url) => {
      if (url.endsWith('/chat/session')) return Promise.resolve(jsonResponse(sessionCred));
      if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
      if (url.includes('/chat/history?')) {
        return Promise.resolve(jsonResponse([
          { id: 77, query: 'Partial question', created_at: '2026-11-25T00:00:00Z' },
        ]));
      }
      if (url.endsWith('/chat/history/77')) {
        return Promise.resolve(jsonResponse({
          id: 77,
          query: 'Partial question',
          final_answer: null,
          agent_runs: [],
        }));
      }
      if (url.endsWith('/chat/conversations/77/plan')) {
        return Promise.resolve(jsonResponse(approvedPlan));
      }
      if (url.endsWith('/chat/plans/plan-uuid-1234/execute')) {
        return Promise.resolve(jsonResponse({
          detail: {
            message: 'Search provider failed: ConnectionError.',
            pipeline: {
              query: 'Partial question',
              status: 'partial',
              research: {
                agent: 'Research Agent',
                status: 'partial',
                output: 'Partial branch output.',
                sources: [],
                execution_time: 0.2,
              },
              decision: {
                agent: 'Decision Agent',
                status: 'partial',
                final_answer: '[root-task] Partial branch output.',
                claims: [],
              },
            },
            plan_execution: {
              plan_id: 'plan-uuid-1234',
              execution_id: 'exec-uuid-1',
              execution_generation: 1,
              plan_status: 'failed',
              last_error: 'Search provider failed: ConnectionError.',
              tasks: failedPlan.tasks,
            },
          },
        }, 502));
      }
      if (url.endsWith('/chat/plans/plan-uuid-1234')) {
        return Promise.resolve(jsonResponse(failedPlan));
      }
      throw new Error(`Unexpected request ${url}`);
    });

    render(<App />);
    const [historyBtn] = await screen.findAllByRole('button', { name: /partial question/i });
    fireEvent.click(historyBtn);

    const startBtn = await screen.findByRole('button', { name: /start research/i });
    fireEvent.click(startBtn);

    expect(await screen.findByText(/Partial execution — review failures/i)).toBeInTheDocument();
    expect(screen.getByText('Persisted root evidence summary.')).toBeInTheDocument();
    expect(screen.getByLabelText(/task 2 status: blocked/i)).toHaveTextContent(/⊘ Blocked/);
    expect(screen.getByRole('button', { name: /retry research/i })).toBeInTheDocument();
  });

  test('switching conversations and returning restores persisted task state without executing again', async () => {
    const planA = persistedDagPlan('failed', 2);
    const planB = {
      ...persistedDagPlan('draft', 0),
      plan_id: 'plan-uuid-5678',
      conversation_id: 88,
      title: 'Second Conversation Draft',
      summary: 'Draft summary B',
      approved_version: null,
      execution_id: null,
      last_error: null,
      tasks: [
        {
          task_id: 'draft-task',
          position: 0,
          objective: 'Draft objective B',
          search_query: 'draft query b',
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
      ],
    };

    window.localStorage.setItem(SESSION_KEY, JSON.stringify(sessionCred));
    global.fetch = jest.fn((url) => {
      if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([{ ...generalProject, conversation_count: 2 }]));
      if (url.includes('/chat/history?')) {
        return Promise.resolve(jsonResponse([
          { id: 77, query: 'First persisted question', created_at: '2026-11-25T00:00:00Z', pipeline_status: 'partial' },
          { id: 88, query: 'Second draft question', created_at: '2026-11-25T00:01:00Z' },
        ]));
      }
      if (url.endsWith('/chat/history/77')) {
        return Promise.resolve(jsonResponse({
          id: 77,
          query: 'First persisted question',
          final_answer: 'Partial findings.',
          pipeline_status: 'partial',
          agent_runs: [],
        }));
      }
      if (url.endsWith('/chat/history/88')) {
        return Promise.resolve(jsonResponse({
          id: 88,
          query: 'Second draft question',
          final_answer: null,
          agent_runs: [],
        }));
      }
      if (url.endsWith('/chat/conversations/77/plan')) return Promise.resolve(jsonResponse(planA));
      if (url.endsWith('/chat/conversations/88/plan')) return Promise.resolve(jsonResponse(planB));
      throw new Error(`Unexpected request ${url}`);
    });

    render(<App />);
    const [firstBtn] = await screen.findAllByRole('button', { name: /first persisted question/i });
    fireEvent.click(firstBtn);
    expect(await screen.findByDisplayValue('Persisted DAG Plan')).toBeInTheDocument();

    const [secondBtn] = await screen.findAllByRole('button', { name: /second draft question/i });
    fireEvent.click(secondBtn);
    expect(await screen.findByDisplayValue('Second Conversation Draft')).toBeInTheDocument();

    const [firstBtnAgain] = await screen.findAllByRole('button', { name: /first persisted question/i });
    fireEvent.click(firstBtnAgain);
    expect(await screen.findByDisplayValue('Persisted DAG Plan')).toBeInTheDocument();
    expect(screen.getByText('Persisted root evidence summary.')).toBeInTheDocument();
    expect(global.fetch.mock.calls.some(([url]) => url.includes('/execute'))).toBe(false);
  });

  test('does not report Decision Agent as complete when Fact Checker Agent failed', async () => {
    window.localStorage.setItem(SESSION_KEY, JSON.stringify(sessionCred));
    global.fetch = jest.fn((url) => {
      if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
      if (url.endsWith('/projects/1')) return Promise.resolve(jsonResponse(generalProject));
      if (url.includes('/chat/history?')) {
        return Promise.resolve(jsonResponse([
          { id: 42, query: 'What is AI?', created_at: '2026-11-26T17:30:00Z', pipeline_status: 'failed' },
        ]));
      }
      if (url.endsWith('/chat/history/42')) {
        return Promise.resolve(jsonResponse({
          id: 42,
          query: 'What is AI?',
          final_answer: null,
          pipeline_status: 'failed',
          agent_runs: [
            { agent: 'Research Agent', status: 'success', execution_time: 1.2, output: 'Research', metadata: { pipeline_status: 'failed' } },
            { agent: 'Analysis Agent', status: 'success', execution_time: 0.8, output: 'Analysis', metadata: { pipeline_status: 'failed' } },
            { agent: 'Critic Agent', status: 'success', execution_time: 0.7, output: 'Critic', metadata: { pipeline_status: 'failed' } },
            { agent: 'Analysis Agent Defense', status: 'success', execution_time: 0.9, output: 'Defense', metadata: { pipeline_status: 'failed' } },
            { agent: 'Fact Checker Agent', status: 'failed', execution_time: 3.1, output: 'Fact Checker Agent could not complete this stage.', metadata: { pipeline_status: 'failed' } },
          ],
        }));
      }
      if (url.endsWith('/chat/conversations/42/plan')) {
        return Promise.resolve(jsonResponse({ detail: 'No research plan found' }, 404));
      }
      throw new Error(`Unexpected request ${url}`);
    });

    render(<App />);
    const [convBtn] = await screen.findAllByRole('button', { name: /what is ai\?/i });
    fireEvent.click(convBtn);

    expect(await screen.findByText('Fact Checker Agent failed. No verified final answer is available.')).toBeInTheDocument();
    expect(screen.queryByText('Decision Agent')).not.toBeInTheDocument();
  });
});
