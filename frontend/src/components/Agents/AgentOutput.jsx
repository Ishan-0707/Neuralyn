export default function AgentOutput({ agent }) {
  if (!agent) return null;
  const sources = Array.isArray(agent.sources) ? agent.sources : [];
  const sourceById = Object.fromEntries(sources.map((source) => [source.source_id, source]));
  return (
    <section className="agent-output">
      <div className="section-heading"><h3>{agent.agent}</h3><span>{agent.execution_time?.toFixed(2)}s</span></div>
      <p className="agent-text">{agent.output}</p>
      {agent.metadata?.research_warning && <p className="inline-warning">{agent.metadata.research_warning}</p>}
      {agent.findings?.length > 0 && <div className="fact-findings"><h4>Evidence review</h4>{agent.findings.map((finding) => <article className={`finding finding-${finding.verdict}`} key={finding.claim_id}>
        <strong>{finding.verdict}</strong><p>{finding.claim}</p><small>{finding.rationale}</small>
        {finding.source_ids?.map((sourceId) => sourceById[sourceId] && <a key={sourceId} href={sourceById[sourceId].url} target="_blank" rel="noreferrer">{sourceId}: {sourceById[sourceId].title}</a>)}
      </article>)}</div>}
      {sources.length > 0 && (
        <div className="source-list">
          <h4>Sources · {sources.length}</h4>
          {sources.map((source, index) => {
            const href = /^https?:\/\//i.test(source.url || '') ? source.url : null;
            return (
              <article className="source-item" key={source.url || `${source.title}-${index}`}>
                <span className="source-number">{String(index + 1).padStart(2, '0')}</span>
                <div>
                  {href ? <a href={href} target="_blank" rel="noreferrer">{source.title || href}</a> : <strong>{source.title || `Source ${index + 1}`}</strong>}
                  {source.content && <p>{source.content}</p>}
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}