import { useCallback, useEffect, useState } from 'react';
import * as analyticsService from '../services/analyticsService';
import * as chatService from '../services/chatService';
import * as projectService from '../services/projectService';
import { useAgents } from '../hooks/useAgents';
import { useChat } from '../hooks/useChat';
import Statistics from '../components/Dashboard/Statistics';
import AgentTimingChart from '../components/Dashboard/AgentTimingChart';
import EvidenceSummary from '../components/Dashboard/EvidenceSummary';
import AgentTimeline from '../components/Dashboard/AgentTimeline';
import QuotaUsageMeter from '../components/Dashboard/QuotaUsageMeter';
import Loader from '../components/Shared/Loader';

export default function Dashboard({ onNavigate }) {
	const [analytics, setAnalytics] = useState(null);
	const [history, setHistory] = useState([]);
	const [project, setProject] = useState(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState('');
	const { latestPipeline } = useAgents();
	const { openConversation, activeProjectId, activeProject } = useChat();

	const loadDashboard = useCallback(async () => {
		setLoading(true);
		setError('');
		const [summaryResult, historyResult, projectResult] = await Promise.allSettled([
			analyticsService.getAnalytics(activeProjectId),
			chatService.getHistory(50, 0, activeProjectId),
			activeProjectId ? projectService.getProject(activeProjectId) : Promise.resolve(null),
		]);
		const failures = [];
		if (summaryResult.status === 'fulfilled') setAnalytics(summaryResult.value);
		else failures.push(`Analytics: ${summaryResult.reason.message}`);
		if (historyResult.status === 'fulfilled') setHistory(historyResult.value);
		else failures.push(`History: ${historyResult.reason.message}`);
		if (projectResult.status === 'fulfilled') setProject(projectResult.value);
		else failures.push(`Project: ${projectResult.reason.message}`);
		setError(failures.join(' '));
		setLoading(false);
	}, [activeProjectId]);

	 useEffect(() => { loadDashboard(); }, [loadDashboard]);

	 if (loading && !analytics && history.length === 0) return <Loader label="Loading workspace" />;
	return <div className="dashboard-page">
		{error && <div className="error-banner" role="alert"><span>{error}</span><button className="text-button" onClick={loadDashboard} disabled={loading}>Retry overview</button></div>}
		<section className="dashboard-intro"><div><span className="eyebrow">YOUR RESEARCH DESK</span><h2>Evidence, in context.</h2><p>A private view of the conversations and pipeline runs in this browser session.</p></div><button className="primary-button" onClick={() => onNavigate('chat')}>Open research room <span aria-hidden="true">↗</span></button></section>
		<section className="data-panel project-summary">
			<div className="section-heading">
				<div><span className="eyebrow">ACTIVE PROJECT</span><h2>{project?.name || activeProject?.name || 'Project unavailable'}</h2></div>
				<span className="count-label">{project?.conversation_count ?? activeProject?.conversation_count ?? 0} investigations</span>
			</div>
			<p>{project?.description || 'A private workspace for organizing research conversations.'}</p>
			<div className="project-findings" aria-label="Project findings summary">
				<div><strong>{analytics?.total_supported_claims ?? 0}</strong><span>Supported findings</span></div>
				<div><strong>{analytics?.total_uncertain_claims ?? 0}</strong><span>Uncertain findings</span></div>
			</div>
		</section>
	 <Statistics analytics={analytics} />
		<QuotaUsageMeter />
		<div className="dashboard-grid">
			<section className="data-panel"><div className="section-heading"><div><span className="eyebrow">STAGE TIMING</span><h2>Average agent duration</h2></div></div><AgentTimingChart agents={analytics?.agents} /><p className="score-note">Times are averages by persisted agent stage.</p></section>
			<section className="data-panel"><div className="section-heading"><div><span className="eyebrow">LATEST RUN</span><h2>Stage timing</h2></div></div>{latestPipeline ? <AgentTimeline pipeline={latestPipeline} /> : <p className="empty-inline">Submit a question to inspect a pipeline run.</p>}</section>
		</div>
		<section className="data-panel recent-panel"><div className="section-heading"><div><span className="eyebrow">PROJECT HISTORY</span><h2>Recent investigations</h2></div><button className="text-button" onClick={() => onNavigate('chat')}>View all <span aria-hidden="true">↗</span></button></div>{history.length === 0 ? <p className="empty-inline">No conversations have been saved in this project.</p> : <div className="recent-list">{history.slice(0, 5).map((item) => <button key={item.id} onClick={() => { openConversation(item.id); onNavigate('chat'); }}><span>{item.query}</span><small>{new Date(item.created_at).toLocaleString()}</small></button>)}</div>}</section>
		<EvidenceSummary analytics={analytics} />
	</div>;
}
