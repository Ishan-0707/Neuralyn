import MessageBubble from './MessageBubble';

export default function ChatBox({ messages, activity }) {
  return (
    <div className="chat-transcript" aria-live="polite" aria-busy={activity === 'research' || activity === 'planning'}>
      {messages.length === 0 ? (
        <div className="chat-welcome">
          <div className="welcome-index">FIELDNOTE / 01</div>
          <h2>Start with a question.<br /><span>Shape a clearer plan.</span></h2>
          <p>Neuralyn drafts a source-oriented research plan for you to review and edit. Generating or approving a plan does not start research.</p>
        </div>
      ) : messages.map((message, index) => <MessageBubble key={`${message.role}-${index}`} message={message} />)}
      {activity === 'planning' && <div className="thinking-row" role="status"><span className="thinking-pulse" />Generating a draft plan. No research tasks are running.</div>}
      {activity === 'research' && <div className="thinking-row" role="status"><span className="thinking-pulse" />Research is in progress. Stage results appear when the request completes.</div>}
      {activity === 'opening' && <div className="thinking-row" role="status"><span className="loader-mark" />Loading saved research</div>}
    </div>
  );
}