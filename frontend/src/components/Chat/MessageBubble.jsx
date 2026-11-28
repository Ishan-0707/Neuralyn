function safeSourceUrl(value) {
  try {
    const url = new URL(value);
    return url.protocol === 'http:' || url.protocol === 'https:' ? url : null;
  } catch {
    return null;
  }
}

export default function MessageBubble({ message }) {
  const isUser = message.role === 'user';
  return (
    <article className={`message-row ${isUser ? 'from-user' : 'from-assistant'}`}>
      <div className="message-avatar" aria-hidden="true">{isUser ? 'YOU' : 'N.'}</div>
      <div className="message-body">
        <div className="message-meta">{isUser ? 'YOU' : message.role === 'error' ? 'REQUEST ERROR' : message.role === 'failure' ? 'PIPELINE FAILURE' : message.role === 'partial' ? 'PARTIAL RESULT' : 'NEURALYN'}</div>
        <div className={`message-copy ${message.role === 'error' || message.role === 'failure' ? 'message-error' : message.role === 'partial' ? 'message-partial' : ''}`}>{message.content}</div>
        {message.scoreNote && <p className="score-note">{message.scoreNote}</p>}
        {message.claims?.map((claim, claimIndex) => <article className="claim-evidence" key={claim.claim_id || `${claim.claim}-${claimIndex}`}>
          <p>{claim.claim}</p>
          <div className="claim-citations">
            {claim.sources?.map((source, sourceIndex) => {
              const sourceUrl = safeSourceUrl(source.url);
              const sourceId = source.source_id || `Source ${sourceIndex + 1}`;
              const title = source.title || sourceUrl?.hostname || sourceId;
              return <div className="claim-citation" key={source.source_id || `${source.url}-${sourceIndex}`}>
                {sourceUrl ? <a href={sourceUrl.href} target="_blank" rel="noopener noreferrer">{sourceId}: {title}</a> : <strong>{sourceId}: {title}</strong>}
                {sourceUrl && <small>{sourceUrl.hostname}</small>}
                {source.snippet && <details><summary>Supporting passage</summary><p>{source.snippet}</p></details>}
                {source.source_type && <small>{source.source_type}</small>}
              </div>;
            })}
            {claim.uncertainty && <span>{claim.uncertainty}</span>}
          </div>
        </article>)}
      </div>
    </article>
  );
}