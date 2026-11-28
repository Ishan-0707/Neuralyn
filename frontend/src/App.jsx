import { useEffect, useState, startTransition } from 'react';
import './App.css';
import { AgentProvider } from './context/AgentContext';
import { ChatProvider } from './context/ChatContext';
import Analytics from './pages/Analytics';
import Chat from './pages/Chat';
import Dashboard from './pages/Dashboard';
import Memory from './pages/Memory';
import ErrorBoundary from './components/Shared/ErrorBoundary';
import Navbar from './components/Shared/Navbar';
import SideBar from './components/Shared/SideBar';

const THEME_STORAGE_KEY = 'neuralyn.theme';

const pages = {
	chat: Chat,
	dashboard: Dashboard,
	analytics: Analytics,
	memory: Memory,
};

function initialTheme() {
	try {
		const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
		if (saved === 'dark' || saved === 'light') return saved;
		const attr = document.documentElement.getAttribute('data-theme');
		if (attr === 'dark' || attr === 'light') return attr;
	} catch {
		// ignore storage errors
	}
	return 'light';
}

function pageFromLocation() {
	const candidate = window.location.hash.replace(/^#\/?/, '');
	return Object.hasOwn(pages, candidate) ? candidate : 'chat';
}

function Workspace() {
	const [activePage, setActivePage] = useState(pageFromLocation);
	const [theme, setTheme] = useState(initialTheme);
	const Page = pages[activePage];
	useEffect(() => {
		document.documentElement.setAttribute('data-theme', theme);
		document.documentElement.style.colorScheme = theme;
		const metaTheme = document.querySelector('meta[name="theme-color"]');
		if (metaTheme) metaTheme.setAttribute('content', theme === 'dark' ? '#0a1210' : '#152b28');
		try {
			window.localStorage.setItem(THEME_STORAGE_KEY, theme);
		} catch {
			// ignore storage errors
		}
	}, [theme]);
	const toggleTheme = () => {
		setTheme((current) => (current === 'dark' ? 'light' : 'dark'));
	};
	useEffect(() => {
		const syncPage = () => {
			startTransition(() => {
				setActivePage(pageFromLocation());
			});
		};
		window.addEventListener('popstate', syncPage);
		window.addEventListener('hashchange', syncPage);
		return () => {
			window.removeEventListener('popstate', syncPage);
			window.removeEventListener('hashchange', syncPage);
		};
	}, []);
	const navigateTo = (page) => {
		if (!Object.hasOwn(pages, page)) return;
		window.history.pushState({}, '', `#/${page}`);
		setActivePage(page);
	};
	const startNewSession = () => {
		window.localStorage.removeItem('neuralyn.sessionCredential');
		window.location.reload();
	};

	return (
		<div className="app-shell">
			<SideBar activePage={activePage} onNavigate={navigateTo} onNewSession={startNewSession} />
			<div className="workspace">
				<Navbar activePage={activePage} theme={theme} onToggleTheme={toggleTheme} />
				<main className="page-content">
					<Page onNavigate={navigateTo} />
				</main>
			</div>
		</div>
	);
}

export default function App() {
	return (
		<ErrorBoundary>
			<AgentProvider>
				<ChatProvider>
					<Workspace />
				</ChatProvider>
			</AgentProvider>
		</ErrorBoundary>
	);
}
