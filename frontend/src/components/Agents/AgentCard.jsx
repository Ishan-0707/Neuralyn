import AgentStatus from './AgentStatus';
import { AgentRoleIcon } from '../Shared/Icons';

function agentRoleKey(name = '') {
  const lower = String(name).toLowerCase();
  if (lower.includes('research')) return 'research';
  if (lower.includes('defense')) return 'defense';
  if (lower.includes('analysis')) return 'analysis';
  if (lower.includes('critic')) return 'critic';
  if (lower.includes('fact')) return 'fact';
  return 'decision';
}

export default function AgentCard({ agent }) {
  if (!agent) return null;
  const roleKey = agentRoleKey(agent.agent);
  return (
    <article className="agent-card" data-agent={roleKey}>
      <div className="agent-card-top">
        <span className="agent-card-title">
          <span className="agent-role-badge"><AgentRoleIcon agentName={agent.agent} size={14} /></span>
          <strong>{agent.agent}</strong>
        </span>
        <AgentStatus status={agent.status} />
      </div>
      <div className="agent-metrics">
        <span>Signal <b>{typeof agent.confidence === 'number' ? `${Math.round(agent.confidence * 100)}%` : '—'}</b></span>
        <span>Time <b>{typeof agent.execution_time === 'number' ? `${agent.execution_time.toFixed(2)}s` : '—'}</b></span>
      </div>
    </article>
  );
}
