import { useCallback, useEffect, useState } from 'react';
import * as memoryService from '../services/memoryService';

export function useMemory() {
  const [memories, setMemories] = useState([]);
  const [conflicts, setConflicts] = useState([]);
  const [syncStatus, setSyncStatus] = useState({ pending_or_failed: 0, conversations: [] });
  const [category, setCategory] = useState('all');
  const [search, setSearch] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');
  const [deletingIds, setDeletingIds] = useState([]);
  const [updatingIds, setUpdatingIds] = useState([]);
  const [retryingSync, setRetryingSync] = useState(false);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [semanticMems, conflictReport, status] = await Promise.all([
        memoryService.listSemanticMemories({ category, search }).catch(() => null),
        memoryService.getMemoryConflicts(category).catch(() => ({ conflicts: [] })),
        memoryService.getSyncStatus().catch(() => ({ pending_or_failed: 0, conversations: [] })),
      ]);

      if (semanticMems !== null && Array.isArray(semanticMems)) {
        setMemories(semanticMems);
      } else {
        // Fallback to legacy conversation memories if semantic endpoint unavailable
        const legacy = await memoryService.listMemories().catch(() => []);
        setMemories(legacy);
      }

      setConflicts(conflictReport?.conflicts || []);
      setSyncStatus(status || { pending_or_failed: 0, conversations: [] });
      return true;
    } catch (requestError) {
      setError(requestError.message || 'Failed to load memories.');
      return false;
    } finally {
      setLoading(false);
    }
  }, [category, search]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const remove = useCallback(async (id) => {
    setError('');
    setSuccess('');
    setDeletingIds((current) => [...current, id]);
    try {
      try {
        await memoryService.deleteSemanticMemory(id);
      } catch (e) {
        // Fallback delete
        await memoryService.deleteMemory(id);
      }
      setMemories((current) => current.filter((memory) => memory.id !== id));
      setSuccess('Memory removed from this session.');
      return true;
    } catch (requestError) {
      setError(requestError.message || 'Failed to delete memory.');
      return false;
    } finally {
      setDeletingIds((current) => current.filter((memoryId) => memoryId !== id));
    }
  }, []);

  const update = useCallback(async (id, updateData) => {
    setError('');
    setSuccess('');
    setUpdatingIds((current) => [...current, id]);
    try {
      const updated = await memoryService.updateSemanticMemory(id, updateData);
      setMemories((current) =>
        current.map((m) => (m.id === id ? { ...m, ...updated } : m))
      );
      setSuccess('Memory updated successfully.');
      return true;
    } catch (requestError) {
      setError(requestError.message || 'Failed to update memory.');
      return false;
    } finally {
      setUpdatingIds((current) => current.filter((memoryId) => memoryId !== id));
    }
  }, []);

  const retrySync = useCallback(async () => {
    setError('');
    setSuccess('');
    setRetryingSync(true);
    try {
      await memoryService.retrySync();
      const loaded = await refresh();
      if (loaded) setSuccess('Memory sync status refreshed.');
    } catch (requestError) {
      setError(requestError.message || 'Sync retry failed.');
    } finally {
      setRetryingSync(false);
    }
  }, [refresh]);

  return {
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
    refresh,
    remove,
    update,
    retrySync,
  };
}
