export default function AgentTimingChart({ agents = [] }) {
  const measuredAgents = Array.isArray(agents) ? agents : [];
  if (!measuredAgents.length) return <p className="empty-inline">Stage timings appear after a saved analysis.</p>;
  const maxDuration = Math.max(...measuredAgents.map((agent) => agent.average_execution_time || 0));
  return <div className="score-chart">
    {measuredAgents.map((agent) => {
      const duration = agent.average_execution_time || 0;
      const width = maxDuration > 0 ? Math.max(2, duration / maxDuration * 100) : 0;
      return <div className="score-row" key={agent.agent}>
      <span>{agent.agent}</span>
      <div className="score-track" role="meter" aria-label={`${agent.agent} average duration`} aria-valuemin="0" aria-valuemax={maxDuration} aria-valuenow={duration}><span style={{ width: `${width}%` }} /></div>
      <b>{agent.average_execution_time == null ? '—' : `${agent.average_execution_time}s`}</b>
    </div>;})}
  </div>;
}