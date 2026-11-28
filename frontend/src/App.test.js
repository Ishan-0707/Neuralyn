import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import App from './App';
import { AgentProvider } from './context/AgentContext';
import { ChatProvider } from './context/ChatContext';
import { useChat } from './hooks/useChat';

function jsonResponse(body) {
  return { ok: true, status: 200, json: async () => body };
}

const sessionResponse = () => jsonResponse({
  access_token: 'signed-session-token',
  session_id: '11111111-1111-4111-8111-111111111111',
  expires_at: Math.floor(Date.now() / 1000) + 3600,
});

const generalProject = {
  id: 1,
  name: 'General Research',
  conversation_count: 0,
  created_at: '2026-10-30T00:00:00',
};

const secondProject = {
  id: 2,
  name: 'Project B',
  conversation_count: 1,
  created_at: '2026-10-30T00:00:00',
};

function deferred() {
  let resolve;
  const promise = new Promise((resolvePromise) => {
    resolve = resolvePromise;
  });
  return { promise, resolve };
}

function researchPlanResponse({ conversationId = 12, projectId = 1, title = 'Evidence review plan' } = {}) {
  return {
    plan_id: '123e4567-e89b-12d3-a456-426614174000',
    conversation_id: conversationId,
    project_id: projectId,
    estimated_steps: 2,
    title,
    summary: 'Find primary sources and compare the findings.',
    version: 1,
    status: 'draft',
    approved_version: null,
    generation_fallback: false,
    fallback_reason: null,
    generation_warning: null,
    created_at: '2026-10-30T00:00:00',
    updated_at: '2026-10-30T00:00:00',
    tasks: [
      {
        task_id: 'sources',
        position: 0,
        objective: 'Find primary sources.',
        search_query: 'primary sources',
        dependencies: [],
        status: 'pending',
      },
      {
        task_id: 'synthesis',
        position: 1,
        objective: 'Compare the source findings.',
        search_query: 'compare source findings',
        dependencies: ['sources'],
        status: 'pending',
      },
    ],
  };
}

function ChatContextHarness() {
  const chat = useChat();
  return (
    <div>
      <output data-testid="active-project">{chat.activeProjectId}</output>
      <output data-testid="active-conversation">{chat.activeConversation?.id || ''}</output>
      <output data-testid="active-plan">{chat.activeResearchPlan?.title || ''}</output>
      <output data-testid="project-action-loading">
        {String(chat.projectActionLoading)}
      </output>
      <button type="button" onClick={() => chat.createProject('Earlier project', '')}>
        Create earlier
      </button>
      <button type="button" onClick={() => chat.createProject('Later project', '')}>
        Create later
      </button>
      <button type="button" onClick={() => chat.selectProject(2)}>
        Select project B
      </button>
      <button
        type="button"
        onClick={() => chat.generatePlan('Question in project B', { projectId: 2 })}
      >
        Generate project B plan
      </button>
    </div>
  );
}

function renderChatContextHarness() {
  return render(
    <AgentProvider>
      <ChatProvider>
        <ChatContextHarness />
      </ChatProvider>
    </AgentProvider>,
  );
}

function mockProjectContextRequests() {
  const pendingCreates = [];
  const createdProjects = [];
  const pendingPlans = [];
  global.fetch = jest.fn((url, options = {}) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects') && options.method === 'POST') {
      const request = JSON.parse(options.body);
      const project = {
        ...secondProject,
        id: request.name === 'Earlier project' ? 3 : 4,
        name: request.name,
      };
      const pending = deferred();
      pendingCreates.push({ project, ...pending });
      return pending.promise.then((response) => {
        createdProjects.push(project);
        return response;
      });
    }
    if (url.endsWith('/projects')) {
      return Promise.resolve(jsonResponse([generalProject, secondProject, ...createdProjects]));
    }
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) {
      const pending = deferred();
      pendingPlans.push(pending);
      return pending.promise;
    }
    throw new Error(`Unexpected request ${url}`);
  });
  return { pendingCreates, pendingPlans };
}

test('generates a draft plan for review without starting research', async () => {
  window.localStorage.clear();
  global.fetch = jest.fn((url, options = {}) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) return Promise.resolve(jsonResponse(researchPlanResponse()));
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'What is a testable claim?' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));

  expect(await screen.findByRole('heading', { name: /review the research plan/i })).toBeInTheDocument();
  expect(screen.getByDisplayValue('Evidence review plan')).toBeInTheDocument();
  expect(screen.getByText('2 tasks')).toBeInTheDocument();
  expect(screen.getByText(/approval records your review only/i)).toBeInTheDocument();
  expect(screen.queryByText(/research is in progress/i)).not.toBeInTheDocument();
  expect(screen.queryByText('signed-session-token')).not.toBeInTheDocument();
  await waitFor(() => expect(global.fetch).toHaveBeenCalledWith(
    'http://localhost:8000/chat/plan',
    expect.objectContaining({
      method: 'POST',
      headers: expect.objectContaining({ Authorization: 'Bearer signed-session-token' }),
    }),
  ));
  const submittedRequest = global.fetch.mock.calls.find(([url]) => url.endsWith('/chat/plan'));
  expect(JSON.parse(submittedRequest[1].body)).toMatchObject({
    query: 'What is a testable claim?',
    project_id: 1,
  });
  expect(JSON.parse(submittedRequest[1].body).generation_request_id)
    .toMatch(/^[0-9a-f-]{36}$/i);
  expect(global.fetch.mock.calls.some(([url]) => url.endsWith('/chat/'))).toBe(false);
  expect(JSON.parse(window.localStorage.getItem('neuralyn.sessionCredential')).access_token).toBe('signed-session-token');
});

test('a late plan response cannot replace the selected project plan', async () => {
  window.localStorage.clear();
  const pendingPlans = [];
  global.fetch = jest.fn((url, options = {}) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject, secondProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) {
      const request = JSON.parse(options.body);
      const pending = deferred();
      pendingPlans.push({ projectId: request.project_id, ...pending });
      return pending.promise;
    }
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'Question in project A' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));
  await waitFor(() => expect(pendingPlans).toHaveLength(1));

  fireEvent.change(screen.getByLabelText(/research project/i), { target: { value: '2' } });
  await waitFor(() => expect(screen.getByLabelText(/research project/i)).toHaveValue('2'));
  fireEvent.change(screen.getByLabelText(/ask neuralyn/i), { target: { value: 'Question in project B' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));
  await waitFor(() => expect(pendingPlans).toHaveLength(2));

  await act(async () => {
    pendingPlans[1].resolve(jsonResponse(researchPlanResponse({
      conversationId: 22,
      projectId: 2,
      title: 'Project B plan',
    })));
  });
  expect(await screen.findByDisplayValue('Project B plan')).toBeInTheDocument();

  await act(async () => {
    pendingPlans[0].resolve(jsonResponse(researchPlanResponse({
      conversationId: 12,
      projectId: 1,
      title: 'Stale project A plan',
    })));
  });
  expect(screen.getByDisplayValue('Project B plan')).toBeInTheDocument();
  expect(screen.queryByDisplayValue('Stale project A plan')).not.toBeInTheDocument();
});

test('creating a project invalidates an in-flight plan from the previous project', async () => {
  window.localStorage.clear();
  const pendingPlan = deferred();
  let projectCreated = false;
  const createdProject = { ...secondProject, id: 3, name: 'New project' };
  global.fetch = jest.fn((url, options = {}) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects') && options.method === 'POST') {
      projectCreated = true;
      return Promise.resolve(jsonResponse(createdProject));
    }
    if (url.endsWith('/projects')) {
      return Promise.resolve(jsonResponse(projectCreated
        ? [generalProject, createdProject]
        : [generalProject]));
    }
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) return pendingPlan.promise;
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'Plan before project creation' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));
  await waitFor(() => expect(global.fetch).toHaveBeenCalledWith(
    'http://localhost:8000/chat/plan',
    expect.anything(),
  ));

  fireEvent.click(screen.getByRole('button', { name: /\+ create project/i }));
  fireEvent.change(screen.getByLabelText(/project name/i), {
    target: { value: 'New project' },
  });
  fireEvent.click(screen.getByRole('button', { name: /save project/i }));
  await waitFor(() => expect(screen.getByLabelText(/research project/i)).toHaveValue('3'));

  await act(async () => {
    pendingPlan.resolve(jsonResponse(researchPlanResponse({
      conversationId: 12,
      projectId: 1,
      title: 'Stale pre-creation plan',
    })));
  });
  expect(screen.queryByDisplayValue('Stale pre-creation plan')).not.toBeInTheDocument();
});

test('a late conversation load cannot display its plan after switching projects', async () => {
  window.localStorage.clear();
  const pendingDetail = deferred();
  const pendingPlan = deferred();
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject, secondProject]));
    if (url.includes('/chat/history?')) {
      return Promise.resolve(jsonResponse(url.includes('project_id=1')
        ? [{
          id: 12,
          query: 'Question in project A',
          created_at: '2026-10-30T00:00:00',
          pipeline_status: 'success',
        }]
        : []));
    }
    if (url.endsWith('/chat/history/12')) return pendingDetail.promise;
    if (url.endsWith('/chat/conversations/12/plan')) return pendingPlan.promise;
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  fireEvent.click((await screen.findAllByRole('button', { name: /question in project a/i }))[0]);
  await waitFor(() => expect(global.fetch).toHaveBeenCalledWith(
    'http://localhost:8000/chat/conversations/12/plan',
    expect.anything(),
  ));
  fireEvent.change(screen.getByLabelText(/research project/i), { target: { value: '2' } });
  await waitFor(() => expect(screen.getByLabelText(/research project/i)).toHaveValue('2'));

  await act(async () => {
    pendingDetail.resolve(jsonResponse({
      id: 12,
      query: 'Question in project A',
      final_answer: null,
      agent_runs: [],
    }));
    pendingPlan.resolve(jsonResponse(researchPlanResponse({
      conversationId: 12,
      projectId: 1,
      title: 'Stale conversation plan',
    })));
  });

  expect(screen.queryByRole('heading', { name: /review the research plan/i })).not.toBeInTheDocument();
  expect(screen.queryByDisplayValue('Stale conversation plan')).not.toBeInTheDocument();
});

test('a project selection and active plan win over an earlier pending project creation', async () => {
  window.localStorage.clear();
  const { pendingCreates, pendingPlans } = mockProjectContextRequests();
  renderChatContextHarness();

  await waitFor(() => expect(screen.getByTestId('active-project')).toHaveTextContent('1'));
  fireEvent.click(screen.getByRole('button', { name: /create earlier/i }));
  await waitFor(() => expect(pendingCreates).toHaveLength(1));

  fireEvent.click(screen.getByRole('button', { name: /select project b/i }));
  await waitFor(() => expect(screen.getByTestId('active-project')).toHaveTextContent('2'));
  fireEvent.click(screen.getByRole('button', { name: /generate project b plan/i }));
  await waitFor(() => expect(pendingPlans).toHaveLength(1));
  await act(async () => {
    pendingPlans[0].resolve(jsonResponse(researchPlanResponse({
      conversationId: 22,
      projectId: 2,
      title: 'Current project B plan',
    })));
  });
  await waitFor(() => expect(screen.getByTestId('active-plan'))
    .toHaveTextContent('Current project B plan'));

  await act(async () => {
    pendingCreates[0].resolve(jsonResponse(pendingCreates[0].project));
  });
  await waitFor(() => expect(screen.getByTestId('project-action-loading'))
    .toHaveTextContent('false'));
  expect(screen.getByTestId('active-project')).toHaveTextContent('2');
  expect(screen.getByTestId('active-conversation')).toHaveTextContent('22');
  expect(screen.getByTestId('active-plan')).toHaveTextContent('Current project B plan');
});

test('a later project creation and selection win over an earlier creation response', async () => {
  window.localStorage.clear();
  const { pendingCreates } = mockProjectContextRequests();
  renderChatContextHarness();

  await waitFor(() => expect(screen.getByTestId('active-project')).toHaveTextContent('1'));
  fireEvent.click(screen.getByRole('button', { name: /create earlier/i }));
  fireEvent.click(screen.getByRole('button', { name: /create later/i }));
  await waitFor(() => expect(pendingCreates).toHaveLength(2));

  await act(async () => {
    pendingCreates[1].resolve(jsonResponse(pendingCreates[1].project));
  });
  await waitFor(() => expect(screen.getByTestId('active-project')).toHaveTextContent('4'));
  expect(screen.getByTestId('project-action-loading')).toHaveTextContent('true');

  await act(async () => {
    pendingCreates[0].resolve(jsonResponse(pendingCreates[0].project));
  });
  await waitFor(() => expect(screen.getByTestId('project-action-loading'))
    .toHaveTextContent('false'));
  expect(screen.getByTestId('active-project')).toHaveTextContent('4');
});

test('project creation selects the new project when no newer context wins', async () => {
  window.localStorage.clear();
  const { pendingCreates } = mockProjectContextRequests();
  renderChatContextHarness();

  await waitFor(() => expect(screen.getByTestId('active-project')).toHaveTextContent('1'));
  fireEvent.click(screen.getByRole('button', { name: /create earlier/i }));
  await waitFor(() => expect(pendingCreates).toHaveLength(1));
  await act(async () => {
    pendingCreates[0].resolve(jsonResponse(pendingCreates[0].project));
  });

  await waitFor(() => expect(screen.getByTestId('active-project')).toHaveTextContent('3'));
  expect(screen.getByTestId('project-action-loading')).toHaveTextContent('false');
});

test('reopened conversations display persisted fallback warnings', async () => {
  window.localStorage.clear();
  const fallbackPlan = researchPlanResponse();
  fallbackPlan.generation_fallback = true;
  fallbackPlan.fallback_reason = 'structured_output_invalid';
  fallbackPlan.generation_warning = 'The planner response could not be validated. This is a one-task fallback; review it before approval.';
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([{
      id: 12,
      query: 'Question with fallback plan',
      created_at: '2026-10-30T00:00:00',
      pipeline_status: 'success',
    }]));
    if (url.endsWith('/chat/history/12')) return Promise.resolve(jsonResponse({
      id: 12,
      query: 'Question with fallback plan',
      final_answer: null,
      agent_runs: [],
    }));
    if (url.endsWith('/chat/conversations/12/plan')) return Promise.resolve(jsonResponse(fallbackPlan));
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  fireEvent.click((await screen.findAllByRole('button', { name: /question with fallback plan/i }))[0]);

  expect(await screen.findByText(fallbackPlan.generation_warning)).toBeInTheDocument();
});

test('saves edited objectives and search queries with the current plan version', async () => {
  window.localStorage.clear();
  const savedContent = {
    title: 'Edited review plan',
    summary: 'A refined summary.',
    tasks: [
      {
        task_id: 'sources',
        objective: 'Collect primary sources and verify their dates.',
        search_query: 'dated primary sources',
        dependencies: [],
      },
      {
        task_id: 'synthesis',
        objective: 'Compare the source findings.',
        search_query: 'compare source findings',
        dependencies: ['sources'],
      },
    ],
  };
  let updateRequest;
  global.fetch = jest.fn((url, options = {}) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) return Promise.resolve(jsonResponse(researchPlanResponse()));
    if (url.endsWith('/chat/plans/123e4567-e89b-12d3-a456-426614174000') && options.method === 'PATCH') {
      updateRequest = JSON.parse(options.body);
      return Promise.resolve(jsonResponse({
        ...researchPlanResponse({ title: savedContent.title }),
        ...savedContent,
        version: 2,
      }));
    }
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'Plan editing question' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));
  await screen.findByRole('heading', { name: /review the research plan/i });
  fireEvent.change(screen.getAllByLabelText(/objective \/ task description/i)[0], {
    target: { value: savedContent.tasks[0].objective },
  });
  fireEvent.change(screen.getAllByLabelText(/search query/i)[0], {
    target: { value: savedContent.tasks[0].search_query },
  });
  fireEvent.change(screen.getByLabelText(/plan title/i), {
    target: { value: savedContent.title },
  });
  fireEvent.change(screen.getByLabelText(/summary/i), {
    target: { value: savedContent.summary },
  });
  fireEvent.click(screen.getByRole('button', { name: /save changes/i }));

  await waitFor(() => expect(screen.getByRole('button', { name: /save changes/i })).toBeDisabled());
  expect(updateRequest).toEqual({ ...savedContent, expected_version: 1 });
  expect(screen.getByDisplayValue(savedContent.tasks[0].objective)).toBeInTheDocument();
});

test('creates, filters, uses, and deletes a project', async () => {
  window.localStorage.clear();
  const existingProject = {
    id: 2,
    name: 'Existing project',
    conversation_count: 1,
    created_at: '2026-10-30T00:00:00',
  };
  let projects = [generalProject, existingProject];
  const historyRequests = [];
  global.fetch = jest.fn((url, options = {}) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects') && options.method === 'POST') {
      const request = JSON.parse(options.body);
      const created = {
        id: 3,
        name: request.name,
        description: request.description,
        conversation_count: 0,
        created_at: '2026-10-30T00:00:00',
      };
      projects = [...projects, created];
      return Promise.resolve(jsonResponse(created));
    }
    if (url.endsWith('/projects/3') && options.method === 'DELETE') {
      projects = projects.filter((project) => project.id !== 3);
      return Promise.resolve(jsonResponse({ deleted: true }));
    }
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse(projects));
    if (url.includes('/chat/history?')) {
      historyRequests.push(url);
      return Promise.resolve(jsonResponse([]));
    }
    if (url.endsWith('/chat/plan')) {
      const request = JSON.parse(options.body);
      return Promise.resolve(jsonResponse(researchPlanResponse({ projectId: request.project_id })));
    }
    throw new Error(`Unexpected request ${url}`);
  });
  const confirm = jest.spyOn(window, 'confirm').mockReturnValue(true);

  render(<App />);
  const projectSelect = await screen.findByLabelText(/research project/i);
  await waitFor(() => expect(projectSelect).toBeEnabled());
  fireEvent.change(projectSelect, { target: { value: '2' } });
  await waitFor(() => expect(historyRequests).toContain(
    'http://localhost:8000/chat/history?limit=50&offset=0&project_id=2',
  ));

  fireEvent.click(screen.getByRole('button', { name: /create project/i }));
  fireEvent.change(screen.getByLabelText(/project name/i), { target: { value: 'New project' } });
  fireEvent.change(screen.getByLabelText(/description \(optional\)/i), { target: { value: 'Focused research' } });
  fireEvent.click(screen.getByRole('button', { name: /save project/i }));

  await waitFor(() => expect(projectSelect).toHaveValue('3'));
  expect(global.fetch).toHaveBeenCalledWith(
    'http://localhost:8000/projects',
    expect.objectContaining({
      method: 'POST',
      body: JSON.stringify({ name: 'New project', description: 'Focused research' }),
    }),
  );
  await waitFor(() => expect(historyRequests).toContain(
    'http://localhost:8000/chat/history?limit=50&offset=0&project_id=3',
  ));

  fireEvent.change(screen.getByLabelText(/ask neuralyn/i), { target: { value: 'Project-specific question' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));
  expect(await screen.findByRole('heading', { name: /review the research plan/i })).toBeInTheDocument();
  const submittedRequest = global.fetch.mock.calls.find(([url]) => url.endsWith('/chat/plan'));
  expect(JSON.parse(submittedRequest[1].body).project_id).toBe(3);

  fireEvent.click(screen.getByRole('button', { name: /delete project/i }));
  await waitFor(() => expect(projectSelect).toHaveValue('1'));
  expect(confirm).toHaveBeenCalledWith(
    'Delete "New project"? Its conversations will be moved to General Research.',
  );
  expect(screen.getByRole('status')).toHaveTextContent(/remain in general research/i);
  await waitFor(() => expect(historyRequests).toContain(
    'http://localhost:8000/chat/history?limit=50&offset=0&project_id=1',
  ));
});

test('shows an actionable error when the backend is unavailable', async () => {
  window.localStorage.clear();
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    return Promise.reject(new Error('network unavailable'));
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'A question that cannot be sent' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));

  expect(await screen.findByRole('alert')).toHaveTextContent(/cannot reach neuralyn/i);
  expect(screen.getByText(/could not generate a plan/i)).toBeInTheDocument();
});

test('shows plan generation failures without creating a fallback plan', async () => {
  window.localStorage.clear();
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) return Promise.resolve({
      ok: false,
      status: 502,
      json: async () => ({
        detail: {
          message: 'The research pipeline failed before producing a successful answer.',
          pipeline: {
            query: 'A failed question',
            status: 'failed',
            research: { agent: 'Research Agent', status: 'failed', output: 'Stage failed.', execution_time: 0.1, metadata: { error_type: 'RuntimeError' } },
            pipeline_execution_time: 0.1,
            memory_status: 'excluded',
          },
        },
      }),
    });
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'A failed question' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));

  expect(await screen.findByText(/could not generate a plan/i)).toBeInTheDocument();
  expect(screen.getByRole('alert')).toHaveTextContent(/research request failed/i);
  expect(screen.queryByRole('heading', { name: /review the research plan/i })).not.toBeInTheDocument();
  expect(global.fetch.mock.calls.some(([url]) => url.endsWith('/chat/'))).toBe(false);
});

test('approval records plan review without executing its pending tasks', async () => {
  window.localStorage.clear();
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) return Promise.resolve(jsonResponse(researchPlanResponse()));
    if (url.endsWith('/approve')) return Promise.resolve(jsonResponse({
      ...researchPlanResponse(),
      status: 'approved',
      approved_version: 1,
    }));
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'A partially supported question' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));

  expect(await screen.findByRole('heading', { name: /review the research plan/i })).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /approve plan/i }));
  expect(await screen.findByText(/DRAFT PLAN · APPROVED/i)).toBeInTheDocument();
  expect(screen.getByText(/approval records your review only/i)).toBeInTheDocument();
  expect(global.fetch.mock.calls.some(([url]) => url.includes('/execute-plan'))).toBe(false);
});

test('deletes a saved conversation from session history', async () => {
  window.localStorage.clear();
  global.fetch = jest.fn((url, options = {}) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) {
      return Promise.resolve(jsonResponse([{ id: 5, query: 'Old research question', created_at: '2026-09-29T12:00:00' }]));
    }
    if (url.endsWith('/chat/history/5') && options.method === 'DELETE') {
      return Promise.resolve(jsonResponse({ deleted: true, memory_deleted: true }));
    }
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const deleteButton = await screen.findByRole('button', { name: /delete conversation: old research question/i });
  fireEvent.click(deleteButton);

  await waitFor(() => expect(screen.queryByRole('button', { name: /delete conversation: old research question/i })).not.toBeInTheDocument());
  expect(global.fetch).toHaveBeenCalledWith(
    'http://localhost:8000/chat/history/5',
    expect.objectContaining({ method: 'DELETE' }),
  );
});

test('navigation updates URL and responds to browser history changes', async () => {
  window.localStorage.clear();
  window.history.replaceState({}, '', '/');
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/analytics')) return Promise.resolve(jsonResponse({
      total_conversations: 0,
      average_pipeline_time: null,
      average_execution_time: null,
      average_score: null,
      score_note: 'Evidence only.',
      agents: [],
      total_supported_claims: 0,
      total_uncertain_claims: 0,
    }));
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  fireEvent.click(screen.getByRole('button', { name: /analytics/i }));
  expect(await screen.findByRole('heading', { name: /evidence and time/i })).toBeInTheDocument();
  expect(window.location.hash).toBe('#/analytics');

  window.history.pushState({}, '', '#/chat');
  fireEvent(window, new PopStateEvent('popstate'));
  expect(await screen.findByRole('heading', { name: /research room/i })).toBeInTheDocument();
});

test('starts each submitted query as a separate plan conversation', async () => {
  window.localStorage.clear();
  let requestCount = 0;
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) {
      requestCount += 1;
      return Promise.resolve(jsonResponse(researchPlanResponse({
        conversationId: requestCount,
        title: `Plan ${requestCount}`,
      })));
    }
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'Question one' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));
  expect(await screen.findByDisplayValue('Plan 1')).toBeInTheDocument();

  fireEvent.change(input, { target: { value: 'Question two' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));

  expect(await screen.findByDisplayValue('Plan 2')).toBeInTheDocument();
  expect(screen.queryByDisplayValue('Plan 1')).not.toBeInTheDocument();
  expect(screen.queryByText('Question one')).not.toBeInTheDocument();
});

test('offers an explicit retry after a retryable plan generation failure', async () => {
  window.localStorage.clear();
  let requests = 0;
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    if (url.endsWith('/chat/plan')) {
      requests += 1;
      if (requests === 1) return Promise.resolve({
        ok: false,
        status: 502,
        headers: { get: () => null },
        json: async () => ({ detail: { pipeline: { status: 'failed', research: { agent: 'Research Agent', status: 'failed' } } } }),
      });
      return Promise.resolve(jsonResponse(researchPlanResponse({ title: 'Recovered plan' })));
    }
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const input = await screen.findByLabelText(/ask neuralyn/i);
  fireEvent.change(input, { target: { value: 'Retry this research' } });
  fireEvent.click(screen.getByRole('button', { name: /generate research plan/i }));

  expect(await screen.findByRole('button', { name: /retry plan/i })).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /retry plan/i }));
  expect(await screen.findByDisplayValue('Recovered plan')).toBeInTheDocument();
  expect(requests).toBe(2);
});

test('distinguishes history failure from an empty history and allows retry', async () => {
  window.localStorage.clear();
  let historyRequests = 0;
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) {
      historyRequests += 1;
      return Promise.resolve(historyRequests === 1
        ? { ok: false, status: 503, headers: { get: () => null }, json: async () => ({ detail: 'private detail' }) }
        : jsonResponse([]));
    }
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  expect(await screen.findByRole('button', { name: /retry history/i })).toBeInTheDocument();
  expect(screen.queryByText('Saved questions will appear here.')).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: /retry history/i }));
  expect(await screen.findByText('Saved questions will appear here.')).toBeInTheDocument();
});

test('restores citations when opening a saved conversation', async () => {
  window.localStorage.clear();
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([
      { id: 5, query: 'Saved cited question', created_at: '2026-09-29T12:00:00', pipeline_status: 'success' },
    ]));
    if (url.endsWith('/chat/history/5')) return Promise.resolve(jsonResponse({
      id: 5,
      query: 'Saved cited question',
      final_answer: 'Saved answer with a source.',
      pipeline_status: 'success',
      evidence_coverage: 0.8,
      agent_runs: [{
        agent: 'Decision Agent',
        status: 'success',
        output: 'Saved answer with a source.',
        execution_time: 0.2,
        sources: [],
        metadata: { claims: [{
          claim_id: 'C1',
          claim: 'Saved supported claim.',
          sources: [{ source_id: 'S01', title: 'Saved source', url: 'https://sources.example.org/item', snippet: 'Saved evidence passage.' }],
        }] },
      }],
    }));
    if (url.endsWith('/chat/conversations/5/plan')) return Promise.resolve({
      ok: false,
      status: 404,
      headers: { get: () => null },
      json: async () => ({ detail: 'Research plan not found.' }),
    });
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const historyButtons = await screen.findAllByRole('button', { name: /saved cited question/i });
  fireEvent.click(historyButtons[0]);

  expect(await screen.findByText('Saved answer with a source.')).toBeInTheDocument();
  expect(screen.getByRole('link', { name: /S01: Saved source/i })).toHaveAttribute('href', 'https://sources.example.org/item');
  expect(screen.getByText('Saved evidence passage.')).toBeInTheDocument();
});

test('reopens the latest saved plan with its conversation', async () => {
  window.localStorage.clear();
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([
      { id: 5, query: 'Saved plan question', created_at: '2026-09-29T12:00:00' },
    ]));
    if (url.endsWith('/chat/history/5')) return Promise.resolve(jsonResponse({
      id: 5,
      query: 'Saved plan question',
      final_answer: null,
      agent_runs: [],
    }));
    if (url.endsWith('/chat/conversations/5/plan')) {
      return Promise.resolve(jsonResponse(researchPlanResponse({ conversationId: 5 })));
    }
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const historyButtons = await screen.findAllByRole('button', { name: /saved plan question/i });
  fireEvent.click(historyButtons[0]);

  expect(await screen.findByDisplayValue('Evidence review plan')).toBeInTheDocument();
  expect(screen.getByTitle('Saved plan question')).toBeInTheDocument();
});

test('displays live backend connectivity status in navbar', async () => {
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/health')) return Promise.resolve(jsonResponse({ status: 'ok', project: 'Neuralyn AI' }));
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([]));
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  expect(await screen.findByText(/BACKEND READY/i)).toBeInTheDocument();
});

test('executes approved research plan and displays research result', async () => {
  window.localStorage.clear();
  const plan = researchPlanResponse({ conversationId: 5 });
  plan.status = 'approved';
  plan.approved_version = 1;
  global.fetch = jest.fn((url) => {
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history?')) return Promise.resolve(jsonResponse([
      { id: 5, query: 'Execute approved plan question', created_at: '2026-09-29T12:00:00' },
    ]));
    if (url.endsWith('/chat/history/5')) return Promise.resolve(jsonResponse({
      id: 5,
      query: 'Execute approved plan question',
      final_answer: null,
      agent_runs: [],
    }));
    if (url.endsWith('/chat/conversations/5/plan')) {
      return Promise.resolve(jsonResponse(plan));
    }
    if (url.includes('/chat/plans/') && url.endsWith('/execute')) {
      return Promise.resolve(jsonResponse({
        query: 'Execute approved plan question',
        conversation_id: 5,
        status: 'success',
        decision: {
          agent: 'Decision Agent',
          status: 'success',
          final_answer: 'Executed research verified answer.',
          confidence: null,
          consensus_score: null,
          execution_time: 1.2,
          claims: [],
          evidence_coverage: 1.0,
        },
      }));
    }
    if (url.includes('/chat/plans/')) {
      return Promise.resolve(jsonResponse({ ...plan, status: 'completed' }));
    }
    throw new Error(`Unexpected request ${url}`);
  });

  render(<App />);
  const historyButtons = await screen.findAllByRole('button', { name: /execute approved plan question/i });
  fireEvent.click(historyButtons[0]);

  const startButton = await screen.findByRole('button', { name: /start research/i });
  expect(startButton).toBeInTheDocument();

  fireEvent.click(startButton);
  expect(await screen.findByText('Executed research verified answer.')).toBeInTheDocument();
});

test('toggles between light and dark themes and persists preference', async () => {
  window.localStorage.removeItem('neuralyn.theme');
  document.documentElement.removeAttribute('data-theme');
  window.fetch.mockImplementation((url) => {
    if (url.endsWith('/health')) return Promise.resolve(jsonResponse({ status: 'ok' }));
    if (url.endsWith('/chat/session')) return Promise.resolve(sessionResponse());
    if (url.endsWith('/projects')) return Promise.resolve(jsonResponse([generalProject]));
    if (url.includes('/chat/history')) return Promise.resolve(jsonResponse([]));
    return Promise.resolve(jsonResponse({}));
  });

  const { unmount } = render(<App />);
  const toggleBtn = await screen.findByRole('button', { name: /switch to dark theme/i });
  expect(document.documentElement.getAttribute('data-theme')).toBe('light');

  fireEvent.click(toggleBtn);
  expect(document.documentElement.getAttribute('data-theme')).toBe('dark');
  expect(window.localStorage.getItem('neuralyn.theme')).toBe('dark');
  expect(screen.getByRole('button', { name: /switch to light theme/i })).toHaveAttribute('aria-pressed', 'true');

  unmount();
  render(<App />);
  expect(document.documentElement.getAttribute('data-theme')).toBe('dark');
  expect(await screen.findByRole('button', { name: /switch to light theme/i })).toBeInTheDocument();
});
