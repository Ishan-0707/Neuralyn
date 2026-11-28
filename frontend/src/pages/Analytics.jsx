import { useCallback, useEffect, useState } from 'react';
import * as analyticsService from '../services/analyticsService';
import Loader from '../components/Shared/Loader';
import EvalDashboard from '../components/Dashboard/EvalDashboard';

export default function Analytics() {
	const [activeTab, setActiveTab] = useState('session');
	const [analytics, setAnalytics] = useState(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState('');

	const loadAnalytics = useCallback(async () => {
		setLoading(true);
		setError('');
		try {
			setAnalytics(await analyticsService.getAnalytics());
		} catch (requestError) {
			setError(requestError.message);
		} finally {
			setLoading(false);
		}
	}, []);

	useEffect(() => { loadAnalytics(); }, [loadAnalytics]);

	if (loading && !analytics && activeTab === 'session') return <Loader label="Loading analytics" />;

	return (
		<div className="analytics-page">
			<nav className="analytics-tab-bar" aria-label="Analytics sub-navigation">
				<button
					type="button"
					className={`analytics-tab ${activeTab === 'session' ? 'active' : ''}`}
					onClick={() => setActiveTab('session')}
					aria-pressed={activeTab === 'session'}
				>
					Session Performance
				</button>
				<button
					type="button"
					className={`analytics-tab ${activeTab === 'eval' ? 'active' : ''}`}
					onClick={() => setActiveTab('eval')}
					aria-pressed={activeTab === 'eval'}
				>
					Evaluation Lab
				</button>
			</nav>

			{activeTab === 'session' && (
				<>
					<section className="page-lede">
						<span className="eyebrow">SESSION PERFORMANCE</span>
						<h2>Evidence and time,<br /><span>not certainty.</span></h2>
						<p>Evidence coverage counts model-judged supported findings. It is not a calibrated probability that an answer is correct.</p>
					</section>
					{error && (
						<div className="error-banner" role="alert">
							<span>{error}</span>
							<button className="text-button" onClick={loadAnalytics} disabled={loading}>Retry analytics</button>
						</div>
					)}
					{analytics && (
						<>
							<div className="analytics-summary">
								<div><span>Total saved conversations</span><strong>{analytics.total_conversations}</strong></div>
								<div><span>Average full pipeline time</span><strong>{analytics.average_pipeline_time == null ? '—' : `${analytics.average_pipeline_time}s`}</strong></div>
								<div><span>Supported claims</span><strong>{analytics.total_supported_claims}</strong></div>
							</div>
							<section className="data-panel agent-analytics">
								<div className="section-heading">
									<div>
										<span className="eyebrow">AGENT BREAKDOWN</span>
										<h2>Observed runs</h2>
									</div>
								</div>
								{!Array.isArray(analytics.agents) || analytics.agents.length === 0 ? (
									<p className="empty-inline">Agent timings appear after the first completed run.</p>
								) : (
									<div className="analytics-table-wrap">
										<table>
											<caption className="sr-only">Agent execution counts and average durations</caption>
											<thead>
												<tr>
													<th scope="col">Stage</th>
													<th scope="col">Runs</th>
													<th scope="col">Mean runtime</th>
													<th scope="col">Successful</th>
													<th scope="col">Partial</th>
													<th scope="col">Failed</th>
												</tr>
											</thead>
											<tbody>
												{analytics.agents.map((agent) => (
													<tr key={agent.agent}>
														<th scope="row">{agent.agent}</th>
														<td>{agent.runs}</td>
														<td>{agent.average_execution_time == null ? '—' : `${agent.average_execution_time}s`}</td>
														<td>{agent.success_runs}</td>
														<td>{agent.partial_runs}</td>
														<td>{agent.failed_runs}</td>
													</tr>
												))}
											</tbody>
										</table>
									</div>
								)}
							</section>
						</>
					)}
				</>
			)}

			{activeTab === 'eval' && (
				<EvalDashboard />
			)}
		</div>
	);
}
