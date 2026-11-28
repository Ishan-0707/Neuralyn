const DEV_API_BASE = process.env.NODE_ENV === 'production' ? '' : 'http://localhost:8000';
const API_BASE = (process.env.REACT_APP_API_URL || DEV_API_BASE).replace(/\/$/, '');
const SESSION_KEY = 'neuralyn.sessionCredential';
const REQUEST_TIMEOUT_MS = Number(process.env.REACT_APP_REQUEST_TIMEOUT_MS || 210000);
let sessionRequest;

function retryAfterSeconds(response) {
  const value = Number(response.headers?.get?.('Retry-After'));
  return Number.isFinite(value) && value > 0 ? value : null;
}

function apiError(status, retryAfter) {
  const messages = {
    401: 'Your browser session could not be verified. Start a new session and try again.',
    404: 'This conversation or resource is no longer available in this session.',
    409: 'This research plan changed, is already executing, or lost its execution lease.',
    413: 'This request is too large. Shorten it and try again.',
    422: 'Check the request values and try again.',
    429: retryAfter
      ? `Neuralyn is limiting requests. Try again in ${retryAfter} seconds.`
      : 'Neuralyn is limiting requests. Wait a moment and try again.',
    502: 'The research request failed. You can retry this question.',
    503: 'Neuralyn is temporarily unavailable. Try again shortly.',
    504: 'This research request took too long. You can retry it.',
  };
  const error = new Error(messages[status] || 'The request could not be completed.');
  error.status = status;
  error.retryAfter = retryAfter;
  error.retryable = [502, 503, 504].includes(status);
  return error;
}

async function getSessionCredential(forceRefresh = false) {
  if (!forceRefresh) {
    const saved = window.localStorage.getItem(SESSION_KEY);
    if (saved) {
      try {
        const credential = JSON.parse(saved);
        if (credential.access_token && credential.expires_at * 1000 > Date.now() + 30000) return credential;
      } catch {
        window.localStorage.removeItem(SESSION_KEY);
      }
    }
  }
  if (!sessionRequest) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    sessionRequest = fetch(`${API_BASE}/chat/session`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: controller.signal,
    }).then(async (response) => {
      const credential = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw apiError(response.status, retryAfterSeconds(response));
      }
      if (!credential.access_token || !credential.expires_at) {
        throw new Error('Neuralyn returned an invalid browser session.');
      }
      window.localStorage.setItem(SESSION_KEY, JSON.stringify(credential));
      return credential;
    }).finally(() => {
      clearTimeout(timeout);
      sessionRequest = null;
    });
  }
  return sessionRequest;
}

async function send(path, options, credential) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...(credential ? { Authorization: `Bearer ${credential.access_token}` } : {}),
        ...options.headers,
      },
      signal: controller.signal,
    });
  } catch (error) {
    if (error.name === 'AbortError') {
      const timeoutError = new Error('The request exceeded the client time budget.');
      timeoutError.retryable = true;
      throw timeoutError;
    }
    const networkError = new Error(`Cannot reach Neuralyn at ${API_BASE}. Check that the backend is running.`);
    networkError.retryable = true;
    throw networkError;
  } finally {
    clearTimeout(timeout);
  }
  return response;
}

export async function request(path, options = {}) {
  if (path === '/chat/session') return send(path, options, null);
  let credential = await getSessionCredential();
  let response = await send(path, options, credential);
  if (response.status === 401) {
    window.localStorage.removeItem(SESSION_KEY);
    credential = await getSessionCredential(true);
    response = await send(path, options, credential);
  }

  if (response.status === 204) return null;
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const error = apiError(response.status, retryAfterSeconds(response));
    error.pipeline = body?.detail?.pipeline;
    error.planExecution = body?.detail?.plan_execution || null;
    error.detailMessage = (
      typeof body?.detail === 'string'
        ? body.detail
        : body?.detail?.message
    ) || null;
    throw error;
  }
  if (body === null) throw new Error('Neuralyn returned an unreadable response.');
  return body;
}

export async function generateResearchReport(planId, title = null, includeAppendix = true) {
  return request('/chat/reports/generate', {
    method: 'POST',
    body: JSON.stringify({
      plan_id: planId,
      title: title || undefined,
      include_appendix: includeAppendix,
    }),
  });
}

export async function getReportForPlan(planId) {
  return request(`/chat/reports/plan/${planId}`, {
    method: 'GET',
  });
}

async function fetchWithSessionRetry(path, buildOptions) {
  let credential = await getSessionCredential();
  let res = await fetch(`${API_BASE}${path}`, buildOptions(credential));
  if (res.status === 401) {
    window.localStorage.removeItem(SESSION_KEY);
    credential = await getSessionCredential(true);
    res = await fetch(`${API_BASE}${path}`, buildOptions(credential));
  }
  return res;
}

export async function downloadReportFile(reportId, format = 'markdown', filename = 'report') {
  const res = await fetchWithSessionRetry(
    `/chat/reports/${reportId}/export?format=${format}`,
    (credential) => ({
      headers: {
        Authorization: `Bearer ${credential.access_token}`,
      },
    }),
  );
  if (!res.ok) throw new Error(`Export failed (${res.status})`);
  const blob = await res.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  const ext = format === 'markdown' ? 'md' : format;
  a.download = `${filename}.${ext}`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.URL.revokeObjectURL(url);
}

export async function uploadResearchDocument(file) {
  const res = await fetchWithSessionRetry(
    '/chat/documents/upload',
    (credential) => {
      const formData = new FormData();
      formData.append('file', file);
      return {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${credential.access_token}`,
        },
        body: formData,
      };
    },
  );
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body?.detail || `Upload failed with status ${res.status}`);
  }
  return res.json();
}

export async function listResearchDocuments() {
  return request('/chat/documents', {
    method: 'GET',
  });
}

export async function deleteResearchDocument(documentId) {
  return request(`/chat/documents/${documentId}`, {
    method: 'DELETE',
  });
}

export async function getQuotaStatus() {
  return request('/chat/usage/quota-status', {
    method: 'GET',
  });
}

export async function getUsageHistory(limit = 50) {
  return request(`/chat/usage/history?limit=${limit}`, {
    method: 'GET',
  });
}

export async function getUsageSummary() {
  return request('/chat/usage/summary', {
    method: 'GET',
  });
}

export async function getExecutionUsage(executionId) {
  return request(`/chat/usage/execution/${executionId}`, {
    method: 'GET',
  });
}

export async function runBenchmark(options = {}) {
  return request('/chat/eval/run', {
    method: 'POST',
    body: JSON.stringify(options),
  });
}

export async function listBenchmarkRuns(limit = 20) {
  return request(`/chat/eval/results?limit=${limit}`, {
    method: 'GET',
  });
}

export async function getBenchmarkRun(runId) {
  return request(`/chat/eval/results/${runId}`, {
    method: 'GET',
  });
}

export { API_BASE, SESSION_KEY };
