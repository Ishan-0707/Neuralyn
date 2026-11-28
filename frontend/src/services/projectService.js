import { request } from './api';

export const getProjects = () => request('/projects');

export const getProject = (projectId) => request(`/projects/${encodeURIComponent(projectId)}`);

export const createProject = (name, description) => request('/projects', {
  method: 'POST',
  body: JSON.stringify({ name, description }),
});

export const deleteProject = (projectId) => request(`/projects/${encodeURIComponent(projectId)}`, {
  method: 'DELETE',
});
