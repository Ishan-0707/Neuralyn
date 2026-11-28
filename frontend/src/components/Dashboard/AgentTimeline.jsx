const stages = [
  ['research', 'Research', 'Find current sources'],
  ['analysis', 'Analysis', 'Synthesize the evidence'],
  ['critic', 'Critic', 'Challenge the analysis'],
  ['analysis_defense', 'Defense', 'Revise in response'],
  ['fact_check', 'Fact checker', 'Check claims against sources'],
  ['decision', 'Decision', 'Select supported claims'],
];

function formatDuration(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
    ? `${value.toFixed(2)}s`
    : '—';
}

export default function AgentTimeline({ pipeline, loading = false }) {
  return (
    <ol className="agent-timeline">
      {stages.map(([key, label, purpose], index) => {
        const stage = pipeline?.[key];
        const status = stage?.status;
        const state = status === 'failed'
          ? 'failed'
          : status === 'partial'
            ? 'partial'
            : stage
              ? 'complete'
              : 'waiting';
        const statusLabel = status === 'failed'
          ? 'Failed'
          : status === 'partial'
            ? 'Partial'
            : stage
              ? 'Complete'
              : loading
                ? 'Awaiting result'
                : 'Not run';
        return <li key={key} className={state} aria-label={`${label}: ${statusLabel}`}>
          <span className="timeline-node">{stage?.status === 'failed' ? '!' : stage ? '✓' : String(index + 1).padStart(2, '0')}</span>
          <span className="timeline-stage"><strong>{label}</strong><small className="timeline-purpose">{purpose}</small></span>
          <span className="timeline-result">{statusLabel}<small>{formatDuration(stage?.execution_time)}</small></span>
        </li>;
      })}
    </ol>
  );
}