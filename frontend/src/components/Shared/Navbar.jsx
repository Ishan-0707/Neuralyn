import { useEffect, useState } from 'react';
import { API_BASE } from '../../services/api';
import { MoonIcon, SunIcon } from './Icons';

const titles = {
  chat: ['RESEARCH', 'Research room'],
  dashboard: ['WORKSPACE', 'Overview'],
  analytics: ['PERFORMANCE', 'Analytics'],
  memory: ['KNOWLEDGE', 'Memory'],
};

export default function Navbar({ activePage, theme = 'light', onToggleTheme }) {
  const [section, title] = titles[activePage];
  const [backendStatus, setBackendStatus] = useState('connected');
  const isDark = theme === 'dark';

  useEffect(() => {
    let mounted = true;
    const checkBackend = async () => {
      try {
        const response = await fetch(`${API_BASE}/health`);
        if (mounted) {
          setBackendStatus(response.ok ? 'connected' : 'offline');
        }
      } catch {
        if (mounted) {
          setBackendStatus('offline');
        }
      }
    };

    checkBackend();
    const interval = setInterval(checkBackend, 30000);
    return () => {
      mounted = false;
      clearInterval(interval);
    };
  }, []);

  return (
    <header className="topbar">
      <div>
        <div className="eyebrow">{section}</div>
        <h1>{title}</h1>
      </div>
      <div className="topbar-actions">
        <div className="topbar-status">
          <span className={`connection-dot ${backendStatus === 'connected' ? 'connected' : 'offline'}`} />
          {backendStatus === 'connected' ? 'BACKEND READY' : 'BACKEND OFFLINE'}
        </div>
        {onToggleTheme && (
          <button
            type="button"
            className="theme-toggle"
            onClick={onToggleTheme}
            aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
            aria-pressed={isDark}
            title={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
          >
            <span className="theme-toggle-icon" aria-hidden="true">
              {isDark ? <SunIcon size={14} /> : <MoonIcon size={14} />}
            </span>
            <span>{isDark ? 'Light' : 'Dark'}</span>
          </button>
        )}
      </div>
    </header>
  );
}
