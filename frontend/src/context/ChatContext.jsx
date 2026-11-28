import { createContext, useCallback, useEffect, useRef, useState } from 'react';
import { useAgents } from '../hooks/useAgents';
import * as chatService from '../services/chatService';
import * as agentService from '../services/agentService';
import * as projectService from '../services/projectService';
import { SESSION_KEY } from '../services/api';

export const ChatContext = createContext(null);

function sessionKeyScope() {
  try {
    const credential = JSON.parse(window.localStorage.getItem(SESSION_KEY) || '{}');
    return credential.session_id || 'current';
  } catch {
    return 'current';
  }
}

function projectSelectionStorageKey() {
  return `neuralyn.activeProject.${sessionKeyScope()}`;
}

function conversationSelectionStorageKey(projectId) {
  return `neuralyn.activeConversation.${sessionKeyScope()}.${projectId || 'none'}`;
}

function saveActiveConversationId(projectId, conversationId) {
  if (!projectId || !conversationId) return;
  try {
    window.localStorage.setItem(conversationSelectionStorageKey(projectId), String(conversationId));
  } catch {
    // ignore storage quota errors
  }
}

function clearSavedConversationId(projectId) {
  if (!projectId) return;
  try {
    window.localStorage.removeItem(conversationSelectionStorageKey(projectId));
  } catch {
    // ignore
  }
}

function sanitizeExecutionErrorMessage(requestError) {
  if (!requestError) return 'The research request could not be completed.';
  if (requestError.status === 409) {
    const detail = String(requestError.detailMessage || '').toLowerCase();
    if (detail.includes('already executing')) {
      return 'Execution is already running for this plan. Syncing latest task progress.';
    }
    if (detail.includes('lease')) {
      return 'Execution lease was lost or superseded. Synced latest persisted plan state.';
    }
    return requestError.message;
  }
  return requestError.message;
}

function pipelineTranscriptEntry(result, fallbackQuery, conversationId) {
  const decision = result.decision || {};
  const pipelineStatus = result.status || decision.status || 'success';
  const role = pipelineStatus === 'failed'
    ? 'failure'
    : pipelineStatus === 'partial'
    ? 'partial'
    : 'assistant';
  const defaultFailureText = 'The research pipeline failed before producing a successful answer.';
  return [
    { role: 'user', content: fallbackQuery },
    {
      role,
      content: pipelineStatus === 'failed'
        ? (decision.final_answer && decision.final_answer !== fallbackQuery ? decision.final_answer : defaultFailureText)
        : decision.final_answer || '',
      conversationId,
      claims: decision.claims || [],
      scoreNote: decision.score_note || 'Evidence coverage is a model judgment, not an accuracy probability.',
    },
  ];
}

function createGenerationRequestId() {
  if (window.crypto && typeof window.crypto.randomUUID === 'function') {
    return window.crypto.randomUUID().toLowerCase();
  }
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (character) => {
    const value = Math.floor(Math.random() * 16);
    return (character === 'x' ? value : (value & 0x3) | 0x8).toString(16);
  }).toLowerCase();
}

export function ChatProvider({ children }) {
  const [messages, setMessages] = useState([]);
  const [history, setHistory] = useState([]);
  const [historyHasMore, setHistoryHasMore] = useState(false);
  const [projects, setProjects] = useState([]);
  const [activeProjectId, setActiveProjectId] = useState(null);
  const [projectLoading, setProjectLoading] = useState(true);
  const [projectActionLoading, setProjectActionLoading] = useState(false);
  const [projectError, setProjectError] = useState('');
  const [loading, setLoading] = useState(false);
  const [activity, setActivity] = useState(null);
  const [historyLoading, setHistoryLoading] = useState(true);
  const [historyError, setHistoryError] = useState('');
  const [error, setError] = useState('');
  const [retryable, setRetryable] = useState(false);
  const [retryAfter, setRetryAfter] = useState(null);
  const [lastQuery, setLastQuery] = useState('');
  const [lastRequest, setLastRequest] = useState(null);
  const [activeConversation, setActiveConversation] = useState(null);
  const [activeResearchPlan, setActiveResearchPlan] = useState(null);
  const [deletingConversationId, setDeletingConversationId] = useState(null);
  const { setLatestPipeline } = useAgents();
  const activeProjectIdRef = useRef(null);
  const activeConversationIdRef = useRef(null);
  const activeResearchPlanRef = useRef(null);
  const historyRef = useRef([]);
  const workspaceVersionRef = useRef(0);
  const viewRequestVersionRef = useRef(0);
  const planRefreshVersionRef = useRef(0);
  const historyRequestVersionRef = useRef(0);
  const projectListRequestVersionRef = useRef(0);
  const projectActionCountRef = useRef(0);
  const autoRestoredProjectRef = useRef(null);

  useEffect(() => {
    activeResearchPlanRef.current = activeResearchPlan;
  }, [activeResearchPlan]);

  const invalidateView = useCallback((projectId) => {
    workspaceVersionRef.current += 1;
    viewRequestVersionRef.current += 1;
    planRefreshVersionRef.current += 1;
    historyRequestVersionRef.current += 1;
    activeProjectIdRef.current = projectId;
    activeConversationIdRef.current = null;
    activeResearchPlanRef.current = null;
    autoRestoredProjectRef.current = null;
    historyRef.current = [];
    setActiveProjectId(projectId);
    setActiveConversation(null);
    setActiveResearchPlan(null);
    setMessages([]);
    setHistory([]);
    setHistoryHasMore(false);
    setError('');
    setRetryable(false);
    setRetryAfter(null);
    setLastRequest(null);
    setLatestPipeline(null);
    setLoading(false);
    setActivity(null);
  }, [setLatestPipeline]);

  const activeProject = projects.find((project) => project.id === activeProjectId) || null;

  const applyLatestPlanSnapshot = useCallback((updatedPlan) => {
    if (!updatedPlan) return activeResearchPlanRef.current;
    const current = activeResearchPlanRef.current;
    if (
      current
      && current.plan_id === updatedPlan.plan_id
      && (updatedPlan.execution_generation || 0) < (current.execution_generation || 0)
    ) {
      return current;
    }
    activeResearchPlanRef.current = updatedPlan;
    setActiveResearchPlan(updatedPlan);
    return updatedPlan;
  }, []);

  const refreshProjects = useCallback(async () => {
    const requestVersion = ++projectListRequestVersionRef.current;
    setProjectLoading(true);
    setProjectError('');
    try {
      const loadedProjects = await projectService.getProjects();
      if (requestVersion !== projectListRequestVersionRef.current) {
        return activeProjectIdRef.current;
      }
      const storageKey = projectSelectionStorageKey();
      const savedProjectId = Number(window.localStorage.getItem(storageKey));
      const selectedProject = loadedProjects.find((project) => project.id === savedProjectId)
        || loadedProjects.find((project) => project.name === 'General Research')
        || loadedProjects[0]
        || null;
      setProjects(loadedProjects);
      const selectedProjectId = selectedProject?.id ?? null;
      if (activeProjectIdRef.current !== selectedProjectId) {
        invalidateView(selectedProjectId);
      }
      if (selectedProject) window.localStorage.setItem(storageKey, String(selectedProject.id));
      return selectedProjectId;
    } catch (requestError) {
      if (requestVersion === projectListRequestVersionRef.current) {
        setProjectError(requestError.message);
      }
      return null;
    } finally {
      if (requestVersion === projectListRequestVersionRef.current) {
        setProjectLoading(false);
      }
    }
  }, [invalidateView]);

  const refreshHistory = useCallback(async (targetProjectId) => {
    const projectId = targetProjectId === null || Number.isInteger(targetProjectId)
      ? targetProjectId
      : activeProjectIdRef.current;
    const requestVersion = ++historyRequestVersionRef.current;
    if (projectId !== activeProjectIdRef.current) return false;
    setHistoryLoading(true);
    setHistoryError('');
    if (!projectId) {
      historyRef.current = [];
      setHistory([]);
      setHistoryHasMore(false);
      setHistoryError('Project history is unavailable until a project is loaded.');
      setHistoryLoading(false);
      return false;
    }
    try {
      const firstPage = await chatService.getHistory(50, 0, projectId);
      if (
        requestVersion !== historyRequestVersionRef.current
        || projectId !== activeProjectIdRef.current
      ) return false;
      historyRef.current = firstPage;
      setHistory(firstPage);
      setHistoryHasMore(firstPage.length === 50);
      return true;
    } catch (requestError) {
      if (
        requestVersion !== historyRequestVersionRef.current
        || projectId !== activeProjectIdRef.current
      ) return false;
      setHistoryError(requestError.message);
      return false;
    } finally {
      if (requestVersion === historyRequestVersionRef.current) {
        setHistoryLoading(false);
      }
    }
  }, []);

  const loadMoreHistory = useCallback(async () => {
    const projectId = activeProjectIdRef.current;
    const requestVersion = ++historyRequestVersionRef.current;
    setHistoryLoading(true);
    setHistoryError('');
    try {
      const nextPage = await chatService.getHistory(50, historyRef.current.length, projectId);
      if (
        requestVersion !== historyRequestVersionRef.current
        || projectId !== activeProjectIdRef.current
      ) return;
      const nextHistory = [...historyRef.current, ...nextPage];
      historyRef.current = nextHistory;
      setHistory(nextHistory);
      setHistoryHasMore(nextPage.length === 50);
    } catch (requestError) {
      if (requestVersion === historyRequestVersionRef.current) {
        setHistoryError(requestError.message);
      }
    } finally {
      if (requestVersion === historyRequestVersionRef.current) {
        setHistoryLoading(false);
      }
    }
  }, []);

  const applySavedConversationDetail = useCallback((detail) => {
    const decisionRun = detail.agent_runs.find((run) => run.agent === 'Decision Agent');
    const factCheckRun = detail.agent_runs.find((run) => run.agent === 'Fact Checker Agent');
    const pipelineStatus = detail.pipeline_status || decisionRun?.metadata?.pipeline_status || 'success';
    const failedRun = detail.agent_runs.find((run) => run.status === 'failed');
    setActiveConversation({ id: detail.id, query: detail.query });
    setLastQuery(detail.query);
    const transcript = [{ role: 'user', content: detail.query }];
    if (detail.agent_runs.length || detail.final_answer) {
      transcript.push({
        role: pipelineStatus === 'failed' ? 'failure' : pipelineStatus === 'partial' ? 'partial' : 'assistant',
        content: pipelineStatus === 'failed'
          ? `${failedRun?.agent || 'The pipeline'} failed. No verified final answer is available.`
          : detail.final_answer || '',
        conversationId: detail.id,
        claims: decisionRun?.metadata?.claims || [],
        scoreNote: decisionRun?.metadata?.metrics_note || 'Evidence coverage is a model judgment, not an accuracy probability.',
      });
    }
    setMessages(transcript);
    const effectiveDecisionStatus = (
      pipelineStatus === 'failed' || factCheckRun?.status === 'failed'
        ? 'failed'
        : (decisionRun?.status || 'success')
    );
    setLatestPipeline(detail.agent_runs.length ? {
      query: detail.query,
      conversation_id: detail.id,
      status: pipelineStatus,
      research: detail.agent_runs.find((run) => run.agent === 'Research Agent'),
      analysis: detail.agent_runs.find((run) => run.agent === 'Analysis Agent'),
      critic: detail.agent_runs.find((run) => run.agent === 'Critic Agent'),
      analysis_defense: detail.agent_runs.find((run) => run.agent === 'Analysis Agent Defense'),
      fact_check: factCheckRun,
      decision: decisionRun ? {
        agent: 'Decision Agent',
        status: effectiveDecisionStatus,
        final_answer: detail.final_answer,
        confidence: null,
        consensus_score: null,
        execution_time: decisionRun.execution_time ?? detail.pipeline_execution_time ?? 0,
        claims: decisionRun.metadata?.claims || [],
        evidence_coverage: detail.evidence_coverage,
        score_note: 'Legacy score fields are unset; coverage counts are model judgments, not accuracy probabilities.',
        metrics_note: 'Evidence coverage is not an accuracy probability.',
      } : null,
    } : null);
  }, [setLatestPipeline]);

  const openConversation = useCallback(async (conversationId) => {
    const projectId = activeProjectIdRef.current;
    if (!historyRef.current.some((item) => item.id === Number(conversationId))) return false;
    const workspaceVersion = workspaceVersionRef.current;
    const viewRequestVersion = ++viewRequestVersionRef.current;
    const refreshVersion = ++planRefreshVersionRef.current;
    activeConversationIdRef.current = Number(conversationId);
    setError('');
    setRetryable(false);
    setRetryAfter(null);
    setLoading(true);
    setActivity('opening');
    setMessages([]);
    setLatestPipeline(null);
    setActiveConversation(null);
    activeResearchPlanRef.current = null;
    setActiveResearchPlan(null);
    setLastRequest({
      conversationId,
      projectId,
      kind: 'conversation',
    });
    try {
      const [detail, researchPlan] = await Promise.all([
        agentService.getConversationPipeline(conversationId),
        chatService.getConversationResearchPlan(conversationId).catch((requestError) => {
          if (requestError.status === 404) return null;
          throw requestError;
        }),
      ]);
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
        || refreshVersion !== planRefreshVersionRef.current
        || activeProjectIdRef.current !== projectId
        || activeConversationIdRef.current !== Number(conversationId)
        || Number(detail.id) !== Number(conversationId)
        || (researchPlan && researchPlan.project_id !== projectId)
        || (researchPlan && researchPlan.conversation_id !== Number(conversationId))
      ) return false;
      applySavedConversationDetail(detail);
      activeResearchPlanRef.current = researchPlan;
      setActiveResearchPlan(researchPlan);
      saveActiveConversationId(projectId, detail.id);
      return true;
    } catch (requestError) {
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
      ) return false;
      setError(requestError.message);
      setRetryable(Boolean(requestError.retryable));
      setRetryAfter(requestError.retryAfter || null);
      return false;
    } finally {
      if (viewRequestVersion === viewRequestVersionRef.current) {
        setLoading(false);
        setActivity(null);
      }
    }
  }, [applySavedConversationDetail, setLatestPipeline]);

  useEffect(() => {
    let active = true;
    const loadWorkspace = async () => {
      const projectId = await refreshProjects();
      if (!active) return;
      const loaded = await refreshHistory(projectId);
      if (
        !active
        || !loaded
        || !projectId
        || autoRestoredProjectRef.current === projectId
        || activeConversationIdRef.current !== null
      ) return;
      autoRestoredProjectRef.current = projectId;
      const savedConversationId = Number(
        window.localStorage.getItem(conversationSelectionStorageKey(projectId)),
      );
      if (
        Number.isInteger(savedConversationId)
        && savedConversationId > 0
        && historyRef.current.some((item) => item.id === savedConversationId)
      ) {
        await openConversation(savedConversationId);
      } else if (Number.isInteger(savedConversationId) && savedConversationId > 0) {
        clearSavedConversationId(projectId);
      }
    };
    loadWorkspace();
    return () => { active = false; };
  }, [openConversation, refreshHistory, refreshProjects]);

  const selectProject = useCallback(async (projectId) => {
    const project = projects.find((item) => item.id === Number(projectId));
    if (!project) return false;
    if (activeProjectIdRef.current !== project.id) {
      invalidateView(project.id);
      historyRef.current = [];
      setHistory([]);
      setHistoryHasMore(false);
    }
    window.localStorage.setItem(projectSelectionStorageKey(), String(project.id));
    return refreshHistory(project.id);
  }, [invalidateView, projects, refreshHistory]);

  const createProject = useCallback(async (name, description) => {
    const workspaceVersion = workspaceVersionRef.current;
    projectActionCountRef.current += 1;
    setProjectActionLoading(true);
    setProjectError('');
    try {
      const created = await projectService.createProject(name, description);
      const requestVersion = ++projectListRequestVersionRef.current;
      const loadedProjects = await projectService.getProjects();
      if (requestVersion === projectListRequestVersionRef.current) {
        setProjects(loadedProjects);
      }
      if (workspaceVersion !== workspaceVersionRef.current) return true;
      invalidateView(created.id);
      window.localStorage.setItem(projectSelectionStorageKey(), String(created.id));
      historyRef.current = [];
      setHistory([]);
      setHistoryHasMore(false);
      await refreshHistory(created.id);
      return true;
    } catch (requestError) {
      if (workspaceVersion === workspaceVersionRef.current) {
        setProjectError(requestError.message);
      }
      return false;
    } finally {
      projectActionCountRef.current -= 1;
      setProjectActionLoading(projectActionCountRef.current > 0);
    }
  }, [invalidateView, refreshHistory]);

  const removeProject = useCallback(async (projectId) => {
    projectActionCountRef.current += 1;
    setProjectActionLoading(true);
    setProjectError('');
    try {
      await projectService.deleteProject(projectId);
      clearSavedConversationId(projectId);
      const loadedProjects = await projectService.getProjects();
      setProjects(loadedProjects);
      if (Number(projectId) === activeProjectId) {
        const generalProject = loadedProjects.find((project) => project.name === 'General Research');
        const nextProjectId = generalProject?.id ?? null;
        invalidateView(nextProjectId);
        if (generalProject) {
          window.localStorage.setItem(projectSelectionStorageKey(), String(generalProject.id));
        }
        historyRef.current = [];
        setHistory([]);
        setHistoryHasMore(false);
        await refreshHistory(generalProject?.id ?? null);
      }
      return true;
    } catch (requestError) {
      setProjectError(requestError.message);
      return false;
    } finally {
      projectActionCountRef.current -= 1;
      setProjectActionLoading(projectActionCountRef.current > 0);
    }
  }, [activeProjectId, invalidateView, refreshHistory]);

  const generatePlan = useCallback(async (
    query,
    {
      retry = false,
      projectId = activeProjectId,
      generationRequestId = createGenerationRequestId(),
    } = {},
  ) => {
    const cleanQuery = query.trim();
    if (!cleanQuery || projectId !== activeProjectIdRef.current) return null;

    const requestSettings = {
      query: cleanQuery,
      projectId,
      generationRequestId,
      kind: 'generation',
    };
    const workspaceVersion = workspaceVersionRef.current;
    const viewRequestVersion = ++viewRequestVersionRef.current;
    const refreshVersion = ++planRefreshVersionRef.current;
    activeConversationIdRef.current = null;
    clearSavedConversationId(projectId);
    setError('');
    setRetryable(false);
    setRetryAfter(null);
    setLastQuery(cleanQuery);
    setLastRequest(requestSettings);
    setActiveConversation(null);
    activeResearchPlanRef.current = null;
    setActiveResearchPlan(null);
    setLatestPipeline(null);
    setActivity('planning');
    setMessages((current) => retry
      ? current.filter((message) => !['error', 'failure'].includes(message.role))
      : [{ role: 'user', content: cleanQuery }]);
    setLoading(true);
    try {
      const result = await chatService.generateResearchPlan({
        query: cleanQuery,
        project_id: projectId,
        generation_request_id: generationRequestId,
      });
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
        || refreshVersion !== planRefreshVersionRef.current
        || projectId !== activeProjectIdRef.current
        || (projectId !== null && result.project_id !== projectId)
        || activeConversationIdRef.current !== null
      ) return null;
      setActiveResearchPlan(result);
      setActiveConversation({ id: result.conversation_id, query: cleanQuery });
      activeConversationIdRef.current = result.conversation_id;
      saveActiveConversationId(result.project_id, result.conversation_id);
      setMessages([{ role: 'user', content: cleanQuery }]);
      await refreshHistory(projectId);
      await refreshProjects();
      return result;
    } catch (requestError) {
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
      ) return null;
      setError(requestError.message);
      setRetryable(Boolean(requestError.retryable));
      setRetryAfter(requestError.retryAfter || null);
      setMessages((current) => [...current, {
        role: 'error',
        content: 'Neuralyn could not generate a plan. Your question remains in the transcript; retry to try again.',
      }]);
      return null;
    } finally {
      if (viewRequestVersion === viewRequestVersionRef.current) {
        setLoading(false);
        setActivity(null);
      }
    }
  }, [activeProjectId, refreshHistory, refreshProjects, setLatestPipeline]);

  const regeneratePlan = useCallback(async (options = {}) => {
    if (!activeResearchPlan || !activeConversation || loading) return null;
    const generationRequestId = options.generationRequestId || createGenerationRequestId();
    const workspaceVersion = workspaceVersionRef.current;
    const viewRequestVersion = ++viewRequestVersionRef.current;
    const refreshVersion = ++planRefreshVersionRef.current;
    const projectId = activeResearchPlan.project_id;
    const conversationId = activeConversation.id;
    setLastRequest({
      query: activeConversation.query,
      projectId: activeResearchPlan.project_id,
      generationRequestId,
      planId: activeResearchPlan.plan_id,
      kind: 'regeneration',
    });
    setError('');
    setRetryable(false);
    setRetryAfter(null);
    setActivity('planning');
    setLoading(true);
    try {
      const result = await chatService.generateResearchPlan({
        query: activeConversation.query,
        project_id: activeResearchPlan.project_id,
        conversation_id: activeResearchPlan.conversation_id,
        regenerate_plan_id: activeResearchPlan.plan_id,
        expected_version: activeResearchPlan.version,
        generation_request_id: generationRequestId,
      });
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
        || refreshVersion !== planRefreshVersionRef.current
        || activeProjectIdRef.current !== projectId
        || activeConversationIdRef.current !== conversationId
      ) return null;
      setActiveResearchPlan(result);
      await refreshHistory(projectId);
      return result;
    } catch (requestError) {
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
      ) return null;
      setError(requestError.message);
      setRetryable(Boolean(requestError.retryable));
      setRetryAfter(requestError.retryAfter || null);
      return null;
    } finally {
      if (viewRequestVersion === viewRequestVersionRef.current) {
        setLoading(false);
        setActivity(null);
      }
    }
  }, [activeConversation, activeResearchPlan, loading, refreshHistory]);

  const saveResearchPlan = useCallback(async (content) => {
    if (!activeResearchPlan || loading) return null;
    const workspaceVersion = workspaceVersionRef.current;
    const viewRequestVersion = viewRequestVersionRef.current;
    const refreshVersion = ++planRefreshVersionRef.current;
    const conversationId = activeConversationIdRef.current;
    setError('');
    setLoading(true);
    setActivity('saving');
    try {
      const result = await chatService.updateResearchPlan(
        activeResearchPlan.plan_id,
        { ...content, expected_version: activeResearchPlan.version },
      );
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
        || refreshVersion !== planRefreshVersionRef.current
        || activeConversationIdRef.current !== conversationId
      ) return null;
      setActiveResearchPlan(result);
      return result;
    } catch (requestError) {
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
      ) return null;
      setError(requestError.message);
      setRetryable(false);
      setRetryAfter(requestError.retryAfter || null);
      return null;
    } finally {
      if (viewRequestVersion === viewRequestVersionRef.current) {
        setLoading(false);
        setActivity(null);
      }
    }
  }, [activeResearchPlan, loading]);

  const approveResearchPlan = useCallback(async () => {
    if (!activeResearchPlan || loading) return null;
    const workspaceVersion = workspaceVersionRef.current;
    const viewRequestVersion = viewRequestVersionRef.current;
    const refreshVersion = ++planRefreshVersionRef.current;
    const conversationId = activeConversationIdRef.current;
    setError('');
    setLoading(true);
    setActivity('saving');
    try {
      const result = await chatService.approveResearchPlan(
        activeResearchPlan.plan_id,
        { expected_version: activeResearchPlan.version },
      );
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
        || refreshVersion !== planRefreshVersionRef.current
        || activeConversationIdRef.current !== conversationId
      ) return null;
      setActiveResearchPlan(result);
      return result;
    } catch (requestError) {
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
      ) return null;
      setError(requestError.message);
      setRetryable(false);
      setRetryAfter(requestError.retryAfter || null);
      return null;
    } finally {
      if (viewRequestVersion === viewRequestVersionRef.current) {
        setLoading(false);
        setActivity(null);
      }
    }
  }, [activeResearchPlan, loading]);

  const executeResearchPlan = useCallback(async () => {
    if (!activeResearchPlan || !activeConversation || loading) return null;
    const planId = activeResearchPlan.plan_id;
    const conversationId = activeConversation.id;
    const projectId = activeResearchPlan.project_id;
    const workspaceVersion = workspaceVersionRef.current;
    const viewRequestVersion = ++viewRequestVersionRef.current;
    const refreshVersion = ++planRefreshVersionRef.current;
    setLastRequest({
      planId,
      expectedVersion: activeResearchPlan.version,
      kind: 'execution',
    });
    setError('');
    setRetryable(false);
    setRetryAfter(null);
    setActivity('research');
    setLoading(true);
    try {
      const result = await chatService.executeResearchPlan(planId, {
        plan_id: planId,
        expected_version: activeResearchPlan.version,
      });
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
        || activeProjectIdRef.current !== projectId
        || activeConversationIdRef.current !== conversationId
      ) return null;
      setLatestPipeline(result);
      setMessages(pipelineTranscriptEntry(result, activeConversation.query, conversationId));
      saveActiveConversationId(projectId, conversationId);
      try {
        const updatedPlan = await chatService.getResearchPlan(planId);
        if (
          workspaceVersion === workspaceVersionRef.current
          && viewRequestVersion === viewRequestVersionRef.current
          && refreshVersion === planRefreshVersionRef.current
          && activeProjectIdRef.current === projectId
          && activeConversationIdRef.current === conversationId
        ) {
          applyLatestPlanSnapshot(updatedPlan);
        }
      } catch {
        setActiveResearchPlan((current) => current ? {
          ...current,
          status: result.plan_execution?.plan_status || 'completed',
          tasks: result.plan_execution?.tasks || current.tasks,
        } : current);
      }
      await refreshHistory(projectId);
      return result;
    } catch (requestError) {
      if (
        workspaceVersion !== workspaceVersionRef.current
        || viewRequestVersion !== viewRequestVersionRef.current
        || activeProjectIdRef.current !== projectId
        || activeConversationIdRef.current !== conversationId
      ) return null;
      setError(sanitizeExecutionErrorMessage(requestError));
      setRetryable(Boolean(requestError.retryable));
      setRetryAfter(requestError.retryAfter || null);
      if (requestError.pipeline) {
        setLatestPipeline(requestError.pipeline);
        setMessages(pipelineTranscriptEntry(
          requestError.pipeline,
          activeConversation.query,
          conversationId,
        ));
      }
      try {
        const updatedPlan = await chatService.getResearchPlan(planId);
        if (
          workspaceVersion === workspaceVersionRef.current
          && viewRequestVersion === viewRequestVersionRef.current
          && refreshVersion === planRefreshVersionRef.current
          && activeProjectIdRef.current === projectId
          && activeConversationIdRef.current === conversationId
        ) {
          applyLatestPlanSnapshot(updatedPlan);
        }
      } catch {
        if (requestError.planExecution?.tasks) {
          setActiveResearchPlan((current) => current ? {
            ...current,
            status: requestError.planExecution.plan_status || 'failed',
            execution_id: requestError.planExecution.execution_id || current.execution_id,
            execution_generation: requestError.planExecution.execution_generation ?? current.execution_generation,
            last_error: requestError.planExecution.last_error || current.last_error,
            tasks: requestError.planExecution.tasks,
          } : current);
        }
      }
      return null;
    } finally {
      if (viewRequestVersion === viewRequestVersionRef.current) {
        setLoading(false);
        setActivity(null);
      }
    }
  }, [activeConversation, activeResearchPlan, applyLatestPlanSnapshot, loading, refreshHistory, setLatestPipeline]);

  const syncConversationAfterPlanFinish = useCallback(async (conversationId, projectId, workspaceVersion) => {
    try {
      const detail = await agentService.getConversationPipeline(conversationId);
      if (
        workspaceVersion !== workspaceVersionRef.current
        || activeProjectIdRef.current !== projectId
        || activeConversationIdRef.current !== Number(conversationId)
      ) return;
      applySavedConversationDetail(detail);
      await refreshHistory(projectId);
    } catch {
      // Ignore background refresh error cleanly
    }
  }, [applySavedConversationDetail, refreshHistory]);

  // Lifecycle-aware bounded polling only while viewing a plan whose persisted status is 'running'
  useEffect(() => {
    const planId = activeResearchPlan?.plan_id;
    const planStatus = activeResearchPlan?.status;
    const convId = activeResearchPlan?.conversation_id;
    const projId = activeResearchPlan?.project_id;
    if (!planId || planStatus !== 'running' || loading) return undefined;

    let cancelled = false;
    let timeoutId = null;
    let pollsRemaining = 60;
    const workspaceVersion = workspaceVersionRef.current;

    const pollPlan = async () => {
      if (cancelled || pollsRemaining <= 0) return;
      pollsRemaining -= 1;
      const refreshVersion = ++planRefreshVersionRef.current;
      try {
        const refreshed = await chatService.getResearchPlan(planId);
        if (
          cancelled
          || workspaceVersion !== workspaceVersionRef.current
          || refreshVersion !== planRefreshVersionRef.current
          || activeProjectIdRef.current !== projId
          || activeConversationIdRef.current !== convId
        ) return;
        const effectivePlan = applyLatestPlanSnapshot(refreshed);
        const effectiveStatus = effectivePlan?.status || refreshed.status;
        if (effectiveStatus === 'running') {
          if (pollsRemaining > 0) timeoutId = setTimeout(pollPlan, 2500);
        } else if (effectiveStatus === 'completed' || effectiveStatus === 'failed') {
          await syncConversationAfterPlanFinish(convId, projId, workspaceVersion);
        }
      } catch {
        if (!cancelled && pollsRemaining > 0) {
          timeoutId = setTimeout(pollPlan, 4000);
        }
      }
    };

    timeoutId = setTimeout(pollPlan, 2500);
    return () => {
      cancelled = true;
      if (timeoutId) clearTimeout(timeoutId);
    };
  }, [
    activeResearchPlan?.plan_id,
    activeResearchPlan?.status,
    activeResearchPlan?.conversation_id,
    activeResearchPlan?.project_id,
    applyLatestPlanSnapshot,
    loading,
    syncConversationAfterPlanFinish,
  ]);

  const removeConversation = useCallback(async (conversationId) => {
    const workspaceVersion = workspaceVersionRef.current;
    const projectId = activeProjectIdRef.current;
    const normalizedConversationId = Number(conversationId);
    setError('');
    setDeletingConversationId(conversationId);
    try {
      await chatService.deleteConversation(conversationId);
      if (
        workspaceVersion !== workspaceVersionRef.current
        || projectId !== activeProjectIdRef.current
      ) return false;
      setHistory((current) => {
        const nextHistory = current.filter((item) => item.id !== normalizedConversationId);
        historyRef.current = nextHistory;
        return nextHistory;
      });
      await refreshProjects();
      if (
        activeConversation?.id === normalizedConversationId
        || activeConversationIdRef.current === normalizedConversationId
        || messages.some((message) => message.conversationId === normalizedConversationId)
      ) {
        workspaceVersionRef.current += 1;
        viewRequestVersionRef.current += 1;
        planRefreshVersionRef.current += 1;
        activeConversationIdRef.current = null;
        activeResearchPlanRef.current = null;
        clearSavedConversationId(projectId);
        setLoading(false);
        setActivity(null);
        setMessages([]);
        setLatestPipeline(null);
        setActiveConversation(null);
        setActiveResearchPlan(null);
      }
      return true;
    } catch (requestError) {
      if (
        workspaceVersion !== workspaceVersionRef.current
        || projectId !== activeProjectIdRef.current
      ) return false;
      setError(requestError.message);
      setRetryable(false);
      setRetryAfter(requestError.retryAfter || null);
      return false;
    } finally {
      setDeletingConversationId(null);
    }
  }, [activeConversation, messages, refreshProjects, setLatestPipeline]);

  const clearConversation = useCallback(() => {
    const projectId = activeProjectIdRef.current;
    viewRequestVersionRef.current += 1;
    planRefreshVersionRef.current += 1;
    activeConversationIdRef.current = null;
    clearSavedConversationId(projectId);
    setLoading(false);
    setActivity(null);
    setMessages([]);
    setError('');
    setRetryable(false);
    setRetryAfter(null);
    setLastQuery('');
    setLastRequest(null);
    setActiveConversation(null);
    activeResearchPlanRef.current = null;
    setActiveResearchPlan(null);
    setLatestPipeline(null);
  }, [setLatestPipeline]);

  const retryLast = useCallback(() => {
    if (lastRequest && retryable && !loading) {
      if (lastRequest.kind === 'conversation') {
        openConversation(lastRequest.conversationId);
      } else if (lastRequest.kind === 'regeneration') {
        regeneratePlan({ generationRequestId: lastRequest.generationRequestId });
      } else if (lastRequest.kind === 'execution') {
        executeResearchPlan();
      } else {
        generatePlan(lastRequest.query, {
          projectId: lastRequest.projectId,
          generationRequestId: lastRequest.generationRequestId,
          retry: true,
        });
      }
    }
  }, [executeResearchPlan, generatePlan, lastRequest, loading, openConversation, regeneratePlan, retryable]);

  return (
    <ChatContext.Provider value={{
      messages, history, historyHasMore, projects, activeProject, activeProjectId,
      projectLoading, projectActionLoading, projectError, refreshProjects,
      selectProject, createProject, removeProject,
      loading, activity, historyLoading, historyError,
      error, retryable, retryAfter, lastQuery, activeConversation, activeResearchPlan,
      deletingConversationId, generatePlan, regeneratePlan, saveResearchPlan,
      approveResearchPlan, executeResearchPlan, retryLast, openConversation, removeConversation,
      refreshHistory, loadMoreHistory, clearConversation,
    }}>
      {children}
    </ChatContext.Provider>
  );
}
