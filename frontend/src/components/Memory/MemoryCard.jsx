import { useState } from 'react';

export default function MemoryCard({
  memory,
  onDelete,
  onUpdate,
  deleting = false,
  updating = false,
}) {
  const [isEditing, setIsEditing] = useState(false);
  const [showDetails, setShowDetails] = useState(false);

  const textContent = memory.content || memory.text || '';
  const [editContent, setEditContent] = useState(textContent);
  const [editCategory, setEditCategory] = useState(memory.category || 'conversation');
  const [editStatus, setEditStatus] = useState(memory.status || 'active');

  const preview = textContent.length > 280 ? `${textContent.slice(0, 280).trimEnd()}…` : textContent;
  const label = textContent.slice(0, 80).replace(/\s+/g, ' ').trim();

  const handleSave = async (e) => {
    e.preventDefault();
    if (!onUpdate) return;
    const success = await onUpdate(memory.id, {
      content: editContent,
      category: editCategory,
      status: editStatus,
      update_reason: 'User manual edit',
    });
    if (success) {
      setIsEditing(false);
    }
  };

  const handleCancel = () => {
    setEditContent(textContent);
    setEditCategory(memory.category || 'conversation');
    setEditStatus(memory.status || 'active');
    setIsEditing(false);
  };

  const hasSources =
    memory.conversation_id || memory.plan_id || memory.execution_id || memory.document_id;
  const updateHistory = memory.update_history || memory.metadata?.update_history || [];

  return (
    <article className={`memory-row ${memory.status === 'superseded' ? 'memory-superseded' : ''}`}>
      <div className="memory-date">
        <span className="memory-category-tag">
          {(memory.category || 'context').toUpperCase().replace('_', ' ')}
        </span>
        {memory.status && memory.status !== 'active' && (
          <span className={`memory-status-badge status-${memory.status}`}>{memory.status}</span>
        )}
        <time dateTime={memory.created_at}>
          {memory.created_at ? new Date(memory.created_at).toLocaleDateString() : 'Stored context'}
        </time>
        {memory.confidence !== undefined && memory.confidence !== null && (
          <span className="memory-confidence">
            {Math.round(memory.confidence * 100)}% conf
          </span>
        )}
      </div>

      <div className="memory-copy">
        {isEditing ? (
          <form className="memory-edit-form" onSubmit={handleSave}>
            <textarea
              className="memory-edit-textarea"
              value={editContent}
              onChange={(e) => setEditContent(e.target.value)}
              rows={4}
              required
            />
            <div className="memory-edit-controls">
              <label>
                Category:
                <select
                  value={editCategory}
                  onChange={(e) => setEditCategory(e.target.value)}
                  className="memory-select"
                >
                  <option value="user_context">User Context</option>
                  <option value="conversation">Conversation</option>
                  <option value="research">Research</option>
                  <option value="knowledge">Knowledge</option>
                  <option value="working">Working</option>
                </select>
              </label>

              <label>
                Status:
                <select
                  value={editStatus}
                  onChange={(e) => setEditStatus(e.target.value)}
                  className="memory-select"
                >
                  <option value="active">Active</option>
                  <option value="superseded">Superseded</option>
                  <option value="inactive">Inactive</option>
                  <option value="archived">Archived</option>
                </select>
              </label>

              <div className="memory-edit-actions">
                <button type="submit" className="text-button" disabled={updating}>
                  {updating ? 'Saving…' : 'Save'}
                </button>
                <button
                  type="button"
                  className="text-button secondary-text"
                  onClick={handleCancel}
                  disabled={updating}
                >
                  Cancel
                </button>
              </div>
            </div>
          </form>
        ) : (
          <>
            <p>{preview}</p>
            {preview !== textContent && (
              <details>
                <summary>Read full memory</summary>
                <p>{textContent}</p>
              </details>
            )}

            <div className="memory-footer-actions">
              <button
                type="button"
                className="text-button text-muted"
                onClick={() => setShowDetails(!showDetails)}
              >
                {showDetails ? 'Hide details' : 'Inspect details & sources'}
              </button>

              {onUpdate && (
                <button
                  type="button"
                  className="text-button"
                  onClick={() => setIsEditing(true)}
                  disabled={deleting}
                >
                  Edit
                </button>
              )}
            </div>

            {showDetails && (
              <div className="memory-details-panel">
                <div className="detail-item">
                  <strong>ID:</strong> <code>{memory.id}</code>
                </div>
                {hasSources && (
                  <div className="detail-item detail-sources">
                    <strong>Source Attribution:</strong>
                    <ul>
                      {memory.conversation_id && (
                        <li>Conversation #{memory.conversation_id}</li>
                      )}
                      {memory.plan_id && <li>Research Plan: {memory.plan_id}</li>}
                      {memory.execution_id && <li>Execution: {memory.execution_id}</li>}
                      {memory.document_id && <li>Document: {memory.document_id}</li>}
                    </ul>
                  </div>
                )}
                {memory.last_accessed_at && (
                  <div className="detail-item">
                    <strong>Last Accessed:</strong>{' '}
                    {new Date(memory.last_accessed_at).toLocaleString()}
                  </div>
                )}
                {updateHistory.length > 0 && (
                  <div className="detail-item detail-history">
                    <strong>Update History:</strong>
                    <ul>
                      {updateHistory.map((rev, idx) => (
                        <li key={idx}>
                          <span>{rev.updated_at ? new Date(rev.updated_at).toLocaleString() : 'Past'}:</span>{' '}
                          {rev.reason || 'Edited'} (was &quot;{rev.previous_content?.slice(0, 60)}…&quot;)
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>

      <button
        className="text-button danger-text"
        onClick={() => onDelete(memory.id)}
        disabled={deleting || isEditing}
        aria-label={`Delete memory: ${label || 'stored context'}`}
      >
        {deleting ? 'Deleting…' : 'Delete'}
      </button>
    </article>
  );
}
