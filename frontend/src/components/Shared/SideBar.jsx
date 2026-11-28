import { useState } from 'react';
import { useChat } from '../../hooks/useChat';
import { AnalyticsIcon, ChatIcon, MemoryIcon, OverviewIcon } from './Icons';

const navigation = [
  { id: 'chat', label: 'Research room', marker: '01', Icon: ChatIcon },
  { id: 'dashboard', label: 'Overview', marker: '02', Icon: OverviewIcon },
  { id: 'analytics', label: 'Analytics', marker: '03', Icon: AnalyticsIcon },
  { id: 'memory', label: 'Memory', marker: '04', Icon: MemoryIcon },
];

export default function SideBar({ activePage, onNavigate, onNewSession }) {
  const {
    projects,
    activeProject,
    activeProjectId,
    projectLoading,
    projectActionLoading,
    projectError,
    selectProject,
    createProject,
    removeProject,
  } = useChat();
  const [creating, setCreating] = useState(false);
  const [projectName, setProjectName] = useState('');
  const [projectDescription, setProjectDescription] = useState('');
  const [projectNotice, setProjectNotice] = useState('');

  async function submitProject(event) {
    event.preventDefault();
    if (!projectName.trim() || projectActionLoading) return;
    const created = await createProject(projectName, projectDescription);
    if (created) {
      setProjectName('');
      setProjectDescription('');
      setCreating(false);
      setProjectNotice('Project created and selected.');
    }
  }

  async function deleteActiveProject() {
    if (!activeProject || activeProject.name === 'General Research' || projectActionLoading) return;
    const confirmed = window.confirm(
      `Delete "${activeProject.name}"? Its conversations will be moved to General Research.`,
    );
    if (confirmed && await removeProject(activeProjectId)) {
      setProjectNotice('Project deleted; its conversations remain in General Research.');
    }
  }

  return (
    <aside className="sidebar">
      <button className="brand" onClick={() => onNavigate('chat')} aria-label="Neuralyn home">
        <span className="brand-mark">N<span>.</span></span>
        <span className="brand-name">neuralyn</span>
      </button>
      <div className="sidebar-label">WORKSPACE</div>
      <nav aria-label="Main navigation">
        {navigation.map(({ id, label, marker, Icon }) => (
          <button
            key={id}
            className={`nav-link ${activePage === id ? 'active' : ''}`}
            onClick={() => onNavigate(id)}
            aria-current={activePage === id ? 'page' : undefined}
          >
            <span className="nav-icon"><Icon size={15} /></span>
            <span className="nav-label-text">{label}</span>
            <span className="nav-marker">{marker}</span>
          </button>
        ))}
      </nav>
      <section className="project-navigation" aria-label="Project workspace">
        <label htmlFor="active-project">RESEARCH PROJECT</label>
        <select
          id="active-project"
          value={activeProjectId || ''}
          disabled={projectLoading || projectActionLoading || projects.length === 0}
          onChange={(event) => selectProject(event.target.value)}
          aria-busy={projectLoading}
        >
          {projects.length === 0 && <option value="">No projects loaded</option>}
          {projects.map((project) => (
            <option key={project.id} value={project.id}>
              {project.name} · {project.conversation_count}
            </option>
          ))}
        </select>
        {projectError && <p className="project-error" role="alert">{projectError}</p>}
        {projectNotice && <p className="project-notice" role="status">{projectNotice}</p>}
        {creating ? (
          <form className="project-create-form" onSubmit={submitProject}>
            <label htmlFor="new-project-name">Project name</label>
            <input
              id="new-project-name"
              value={projectName}
              onChange={(event) => setProjectName(event.target.value)}
              maxLength={120}
              required
              autoFocus
            />
            <label htmlFor="new-project-description">Description (optional)</label>
            <textarea
              id="new-project-description"
              value={projectDescription}
              onChange={(event) => setProjectDescription(event.target.value)}
              maxLength={2000}
              rows={2}
            />
            <button type="submit" disabled={!projectName.trim() || projectActionLoading}>
              {projectActionLoading ? 'Creating…' : 'Save project'}
            </button>
            <button type="button" onClick={() => setCreating(false)} disabled={projectActionLoading}>
              Cancel
            </button>
          </form>
        ) : (
          <div className="project-actions">
            <button
              type="button"
              onClick={() => { setProjectNotice(''); setCreating(true); }}
              disabled={projectActionLoading}
            >
              + Create project
            </button>
            {activeProject && activeProject.name !== 'General Research' && (
              <button
                type="button"
                onClick={deleteActiveProject}
                disabled={projectActionLoading}
              >
                Delete project
              </button>
            )}
          </div>
        )}
      </section>
      <div className="sidebar-foot">
        <span className="connection-dot" />
        <span>Browser session</span>
        <button className="new-session-button" onClick={onNewSession}>New session</button>
      </div>
    </aside>
  );
}