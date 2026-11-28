export default function AgentStatus({ status = 'success' }) {
  const label = status === 'partial' ? 'Partial' : status === 'failed' ? 'Failed' : 'Complete';
  return <span className={`agent-status status-${status}`}>{label}</span>;
}