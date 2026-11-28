import { request } from './api';

export const listSemanticMemories = (params = {}) => {
  const query = new URLSearchParams();
  if (params.category && params.category !== 'all') query.set('category', params.category);
  if (params.search) query.set('search', params.search);
  if (params.status && params.status !== 'all') query.set('status', params.status);
  const qs = query.toString();
  return request(`/chat/semantic-memories${qs ? `?${qs}` : ''}`);
};

export const getSemanticMemory = (memoryId) =>
  request(`/chat/semantic-memories/${encodeURIComponent(memoryId)}`);

export const createSemanticMemory = (data) =>
  request('/chat/semantic-memories', {
    method: 'POST',
    body: JSON.stringify(data),
  });

export const updateSemanticMemory = (memoryId, data) =>
  request(`/chat/semantic-memories/${encodeURIComponent(memoryId)}`, {
    method: 'PUT',
    body: JSON.stringify(data),
  });

export const deleteSemanticMemory = (memoryId) =>
  request(`/chat/semantic-memories/${encodeURIComponent(memoryId)}`, {
    method: 'DELETE',
  });

export const getMemoryConflicts = (category) => {
  const qs = category && category !== 'all' ? `?category=${encodeURIComponent(category)}` : '';
  return request(`/chat/semantic-memories/conflicts${qs}`);
};

export const listMemories = () => request('/chat/memories');
export const deleteMemory = (memoryId) => request(`/chat/memories/${encodeURIComponent(memoryId)}`, { method: 'DELETE' });
export const getSyncStatus = () => request('/chat/sync/status');
export const retrySync = () => request('/chat/sync/retry', { method: 'POST' });
