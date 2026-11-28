import { useState } from 'react';
import { SendIcon } from '../Shared/Icons';

export default function UserInput({ onSubmit, loading }) {
  const [query, setQuery] = useState('');

  function submit(event) {
    event.preventDefault();
    if (!query.trim() || loading) return;
    onSubmit(query);
    setQuery('');
  }

  return (
    <form className="composer" onSubmit={submit}>
      <label className="sr-only" htmlFor="query-input">Ask Neuralyn</label>
      <textarea
        id="query-input"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            submit(event);
          }
        }}
        placeholder="Describe the question you want to research..."
        maxLength={5000}
        rows={2}
        disabled={loading}
      />
      <div className="composer-footer">
        <span>Generate a draft for review; this does not start research.</span>
        <button className="send-button" type="submit" disabled={loading || !query.trim()} aria-label="Generate research plan">
          <span>{loading ? 'Generating plan' : 'Generate plan'}</span>
          <SendIcon size={15} />
        </button>
      </div>
    </form>
  );
}
