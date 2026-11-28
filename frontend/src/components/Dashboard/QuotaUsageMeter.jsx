import { useCallback, useEffect, useState } from 'react';
import { getQuotaStatus, getUsageSummary } from '../../services/api';

export default function QuotaUsageMeter() {
  const [quotaData, setQuotaData] = useState(null);
  const [usageSummary, setUsageSummary] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadQuota = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [quotaRes, summaryRes] = await Promise.all([
        getQuotaStatus(),
        getUsageSummary(),
      ]);
      setQuotaData(quotaRes);
      setUsageSummary(summaryRes);
    } catch (err) {
      setError(err.message || 'Failed to load quota and usage data.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadQuota();
  }, [loadQuota]);

  if (loading && !quotaData) {
    return (
      <section className="data-panel quota-panel" aria-busy="true">
        <div className="section-heading">
          <div>
            <span className="eyebrow">RESOURCE GOVERNANCE</span>
            <h2>Quota & Budget Controls</h2>
          </div>
        </div>
        <p className="meta-text">Loading resource status...</p>
      </section>
    );
  }

  return (
    <section className="data-panel quota-panel" aria-label="Quota and Budget Status">
      <div className="section-heading">
        <div>
          <span className="eyebrow">RESOURCE GOVERNANCE</span>
          <h2>Quota & Budget Controls</h2>
        </div>
        <button
          className="text-button"
          onClick={loadQuota}
          disabled={loading}
          aria-label="Refresh quota"
        >
          {loading ? 'Refreshing...' : 'Refresh'}
        </button>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
        </div>
      )}

      {quotaData?.is_exhausted && (
        <div className="warning-banner quota-warning-banner" role="alert">
          <strong>Resource Limit Warning:</strong> One or more resource budgets are exhausted. Incomplete research will not be scheduled until limits reset.
        </div>
      )}

      {(!quotaData?.quotas || quotaData.quotas.length === 0) ? (
        <p className="empty-state">No quota limits are currently configured.</p>
      ) : (
        <div className="quota-grid">
          {quotaData.quotas.map((q) => {
            const pct = q.limit > 0 ? Math.min(100, Math.round((q.used / q.limit) * 100)) : 0;
            const isExhausted = q.remaining <= 0;
            const barTone = isExhausted ? 'is-exhausted' : pct > 80 ? 'is-warning' : 'is-healthy';
            return (
              <div
                key={`${q.provider}-${q.resource_category}`}
                className={`stat-card quota-card ${isExhausted ? 'is-exhausted' : ''}`}
              >
                <div className="quota-card-header">
                  <span className="eyebrow">
                    {q.provider} / {q.resource_category}
                  </span>
                  <span className="quota-window">
                    {q.window}
                  </span>
                </div>
                <div className="quota-value">
                  {q.used.toLocaleString()} / {q.limit.toLocaleString()}
                </div>
                <div className={`quota-remaining ${isExhausted ? 'is-exhausted' : ''}`}>
                  {q.remaining.toLocaleString()} remaining ({pct}% consumed)
                </div>
                <div className="quota-track">
                  <div
                    className={`quota-fill ${barTone}`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      )}

      {usageSummary.length > 0 && (
        <div className="quota-breakdown">
          <h3>Provider Operations Breakdown</h3>
          <div className="analytics-table-wrap quota-table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Provider</th>
                  <th>Operation</th>
                  <th>Category</th>
                  <th>Count</th>
                  <th>Actual Units</th>
                  <th>Estimated Units</th>
                </tr>
              </thead>
              <tbody>
                {usageSummary.map((item, idx) => (
                  <tr key={idx}>
                    <td>{item.provider}</td>
                    <td>{item.operation}</td>
                    <td>{item.resource_category}</td>
                    <td>{item.total_records}</td>
                    <td>{item.total_actual.toLocaleString()}</td>
                    <td>{item.total_estimated.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
