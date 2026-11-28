import MemoryCard from './MemoryCard';

export default function MemoryList({
  memories = [],
  conflicts = [],
  category = 'all',
  onCategoryChange,
  search = '',
  onSearchChange,
  onDelete,
  onUpdate,
  deletingIds = [],
  updatingIds = [],
}) {
  const categories = [
    { id: 'all', label: 'All Categories' },
    { id: 'user_context', label: 'User Context' },
    { id: 'conversation', label: 'Conversation' },
    { id: 'research', label: 'Research' },
    { id: 'knowledge', label: 'Knowledge' },
    { id: 'working', label: 'Working' },
  ];

  return (
    <div className="memory-management-wrap">
      <div className="memory-filter-toolbar">
        <div className="category-pills" role="tablist" aria-label="Memory category filter">
          {categories.map((cat) => (
            <button
              key={cat.id}
              type="button"
              role="tab"
              aria-selected={category === cat.id}
              className={`filter-pill ${category === cat.id ? 'active' : ''}`}
              onClick={() => onCategoryChange && onCategoryChange(cat.id)}
            >
              {cat.label}
            </button>
          ))}
        </div>

        <div className="memory-search-box">
          <input
            type="search"
            placeholder="Search stored memories by keyword…"
            value={search}
            onChange={(e) => onSearchChange && onSearchChange(e.target.value)}
            className="search-input"
            aria-label="Search memories"
          />
        </div>
      </div>

      {conflicts.length > 0 && (
        <div className="conflict-alert-banner" role="alert">
          <span className="conflict-kicker">CONFLICTING MEMORIES DETECTED</span>
          <p>
            The following stored memories contain opposing or contradictory assertions. Consider
            editing or superseding the obsolete entry:
          </p>
          <ul>
            {conflicts.map((c, idx) => (
              <li key={idx}>
                <strong>{c.conflict_reason}</strong>
                <div className="conflict-preview">
                  <span>Entry A: &quot;{c.memory_1?.content?.slice(0, 100)}…&quot;</span>
                  <span>Entry B: &quot;{c.memory_2?.content?.slice(0, 100)}…&quot;</span>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}

      {memories.length === 0 ? (
        <div className="empty-state">
          <span className="empty-kicker">
            {search || category !== 'all' ? 'NO MATCHING MEMORIES' : 'NO STORED CONTEXT'}
          </span>
          <h2>
            {search || category !== 'all'
              ? 'No memories match your filter.'
              : 'Your session memory is clear.'}
          </h2>
          <p>
            {search || category !== 'all'
              ? 'Try resetting the category filter or searching for a different keyword.'
              : 'Persistent context and research findings from conversations will appear here.'}
          </p>
        </div>
      ) : (
        <div className="memory-list">
          {memories.map((memory) => (
            <MemoryCard
              key={memory.id}
              memory={memory}
              onDelete={onDelete}
              onUpdate={onUpdate}
              deleting={deletingIds.includes(memory.id)}
              updating={updatingIds.includes(memory.id)}
            />
          ))}
        </div>
      )}
    </div>
  );
}
