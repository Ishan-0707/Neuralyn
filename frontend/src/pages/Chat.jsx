import { useState } from 'react';
import { useAgents } from '../hooks/useAgents';
import { useChat } from '../hooks/useChat';
import AgentCard from '../components/Agents/AgentCard';
import AgentOutput from '../components/Agents/AgentOutput';
import AgentTimeline from '../components/Dashboard/AgentTimeline';
import ChatBox from '../components/Chat/ChatBox';
import ResearchPlanReview from '../components/Chat/ResearchPlanReview';
import UserInput from '../components/Chat/UserInput';
import Loader from '../components/Shared/Loader';

const stages = ['research', 'analysis', 'critic', 'analysis_defense', 'fact_check'];

export default function Chat() {
	const { messages, history, historyHasMore, loading, activity, historyLoading, historyError, error, retryable, retryAfter, retryLast, activeConversation, activeResearchPlan, activeProject, deletingConversationId, generatePlan, regeneratePlan, saveResearchPlan, approveResearchPlan, executeResearchPlan, openConversation, removeConversation, refreshHistory, loadMoreHistory, clearConversation } = useChat();
	const { latestPipeline } = useAgents();
	const [visibleHistoryCount, setVisibleHistoryCount] = useState(8);
	const showOlderHistory = async () => {
		if (visibleHistoryCount >= history.length && historyHasMore) await loadMoreHistory();
		setVisibleHistoryCount((current) => current + 8);
	};

	return (
		<div className="chat-page">
			<section className="chat-column">
				<div className="chat-toolbar">
					<div className="chat-context"><span><span className="live-mark" /> {activeProject?.name || 'PROJECT LOADING'} · PLAN REVIEW</span><strong title={activeConversation?.query}>{activeConversation?.query || 'New research'}</strong></div>
					<button className="text-button" onClick={clearConversation}>New question <span aria-hidden="true">+</span></button>
				</div>
				<ChatBox messages={messages} activity={activity} />
				{error && <div className="error-banner" role="alert"><span>{error}{retryAfter ? ` Retry after ${retryAfter} seconds.` : ''}</span>{retryable && <button className="text-button" onClick={retryLast} disabled={loading}>Retry plan</button>}</div>}
				{activeResearchPlan && <ResearchPlanReview
					plan={activeResearchPlan}
					loading={loading}
					onSave={saveResearchPlan}
					onApprove={approveResearchPlan}
					onRegenerate={regeneratePlan}
					onExecute={executeResearchPlan}
				/>}
				<UserInput onSubmit={generatePlan} loading={loading} />
				<p className="chat-footnote">Review and approve your research plan, then start execution to run the multi-agent pipeline.</p>
			</section>
			<aside className="inspector-column">
				<section className="inspector-section">
					<div className="section-heading"><div><span className="eyebrow">PIPELINE</span><h2>Review stages</h2></div></div>
					<AgentTimeline pipeline={latestPipeline} loading={activity === 'research'} />
					{latestPipeline?.decision?.score_note && <p className="score-note panel-note">{latestPipeline.decision.score_note}</p>}
					  {latestPipeline?.memory_warning && <p className="inline-warning">{latestPipeline.memory_warning}</p>}
				</section>
				{latestPipeline && <section className="inspector-section agent-results">
					<div className="section-heading"><div><span className="eyebrow">RUN DETAILS</span><h2>Agent outputs</h2></div></div>
					{stages.map((key) => latestPipeline[key] && <AgentCard key={key} agent={latestPipeline[key]} />)}
					{stages.map((key) => latestPipeline[key] && <details className="agent-detail" key={`${key}-detail`}>
						<summary>Read {latestPipeline[key].agent}</summary><AgentOutput agent={latestPipeline[key]} />
					</details>)}
				</section>}
				<section className="inspector-section history-section">
					<div className="section-heading"><div><span className="eyebrow">THIS SESSION</span><h2>Recent questions</h2></div><span className="count-label">{history.length}</span></div>
					{historyLoading && history.length === 0 ? <Loader label="Loading history" /> : historyError ? <div className="history-error" role="alert"><span>{historyError}</span><button className="text-button" onClick={refreshHistory} disabled={historyLoading}>Retry history</button></div> : history.length === 0 ? <p className="empty-inline">Saved questions will appear here.</p> : <>
						<ul className="history-list">{history.slice(0, visibleHistoryCount).map((item) => <li key={item.id} className="history-item"><button className={`history-open ${activeConversation?.id === item.id ? 'selected' : ''}`} onClick={() => openConversation(item.id)} disabled={loading} aria-current={activeConversation?.id === item.id ? 'true' : undefined}><span>{item.query}</span><small>{new Date(item.created_at).toLocaleDateString()} · {item.pipeline_status || 'saved'} · memory {item.chroma_sync_status || 'unknown'}</small></button><button className="history-delete" onClick={() => removeConversation(item.id)} disabled={loading || deletingConversationId === item.id} aria-label={`Delete conversation: ${item.query}`} title={`Delete conversation: ${item.query}`}>{deletingConversationId === item.id ? '…' : '×'}</button></li>)}</ul>
						{(visibleHistoryCount < history.length || historyHasMore) && <button className="text-button" onClick={showOlderHistory} disabled={historyLoading}>{historyLoading ? 'Loading…' : 'Older questions'}</button>}
					</>}
				</section>
			</aside>
		</div>
	);
}
