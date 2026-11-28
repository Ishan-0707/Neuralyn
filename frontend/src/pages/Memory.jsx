import { useMemory } from '../hooks/useMemory';
import MemoryList from '../components/Memory/MemoryList';
import Loader from '../components/Shared/Loader';

export default function Memory() {
  const {
    memories,
    conflicts,
    syncStatus,
    loading,
    error,
    success,
    category,
    setCategory,
    search,
    setSearch,
    deletingIds,
    updatingIds,
    retryingSync,
    remove,
    update,
    refresh,
    retrySync,
  } = useMemory();

  return (
    <div className="memory-page">
      <section className="page-lede memory-lede">
        <span className="eyebrow">SESSION CONTEXT</span>
        <h2>
          What Neuralyn<br />
          <span>can remember.</span>
        </h2>
        <p>
          Semantic memories and research insights associated with this authenticated session.
          Inspect, update, filter by category, or prune items to guide retrieval.
        </p>
        <button className="text-button" onClick={refresh} disabled={loading}>
          Refresh memory <span aria-hidden="true">↻</span>
        </button>
      </section>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button className="text-button" onClick={refresh} disabled={loading}>
            Retry
          </button>
        </div>
      )}

      {success && <div className="success-banner" role="status">{success}</div>}

      {!loading && syncStatus.pending_or_failed > 0 && (
        <div className="sync-warning" role="status">
          <span>{syncStatus.pending_or_failed} conversation(s) need memory indexing.</span>
          <button className="text-button" onClick={retrySync} disabled={retryingSync}>
            {retryingSync ? 'Retrying…' : 'Retry indexing'}
          </button>
        </div>
      )}

      {loading ? (
        <Loader label="Loading session memory" />
      ) : error && memories.length === 0 ? (
        <div className="empty-state">
          <span className="empty-kicker">MEMORY UNAVAILABLE</span>
          <h2>Could not load session memory.</h2>
          <p>Your stored memory was not deleted. Retry when the service is available.</p>
          <button className="text-button" onClick={refresh}>
            Retry loading
          </button>
        </div>
      ) : (
        <MemoryList
          memories={memories}
          conflicts={conflicts}
          category={category}
          onCategoryChange={setCategory}
          search={search}
          onSearchChange={setSearch}
          onDelete={remove}
          onUpdate={update}
          deletingIds={deletingIds}
          updatingIds={updatingIds}
        />
      )}
    </div>
  );
}
