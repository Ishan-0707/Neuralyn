import { request } from './api';

export const getHistory = (limit = 50, offset = 0, projectId = null) => {
  const projectFilter = projectId ? `&project_id=${encodeURIComponent(projectId)}` : '';
  return request(`/chat/history?limit=${limit}&offset=${offset}${projectFilter}`);
};
export const deleteConversation = (id) => request(`/chat/history/${id}`, { method: 'DELETE' });

export const generateResearchPlan = (payload) => request('/chat/plan', {
  method: 'POST',
  body: JSON.stringify(payload),
});

export const updateResearchPlan = (planId, payload) => request(
  `/chat/plans/${encodeURIComponent(planId)}`,
  {
    method: 'PATCH',
    body: JSON.stringify(payload),
  },
);

export const approveResearchPlan = (planId, payload) => request(
  `/chat/plans/${encodeURIComponent(planId)}/approve`,
  {
    method: 'POST',
    body: JSON.stringify(payload),
  },
);

export const executeResearchPlan = (planId, payload) => request(
  `/chat/plans/${encodeURIComponent(planId)}/execute`,
  {
    method: 'POST',
    body: JSON.stringify(payload),
  },
);

export const getResearchPlan = (planId) => request(
  `/chat/plans/${encodeURIComponent(planId)}`,
);

export const getConversationResearchPlan = (conversationId) => request(
  `/chat/conversations/${encodeURIComponent(conversationId)}/plan`,
);