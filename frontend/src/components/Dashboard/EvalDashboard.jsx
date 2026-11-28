import { useCallback, useEffect, useMemo, useState } from 'react';
import { getBenchmarkRun, listBenchmarkRuns, runBenchmark } from '../../services/api';

const AGENT_DISPLAY_NAMES = {
  research: 'Research Agent',
  analysis: 'Analysis Agent',
  critic: 'Critic Agent',
  fact_checker: 'Fact Checker Agent',
  decision: 'Decision Agent',
};

export default function EvalDashboard() {
  const [runs, setRuns] = useState([]);
  const [selectedRunId, setSelectedRunId] = useState(null);
  const [activeRun, setActiveRun] = useState(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const [successNotice, setSuccessNotice] = useState('');

  // Filtering options
  const [categoryFilter, setCategoryFilter] = useState('all');
  const [caseSearch, setCaseSearch] = useState('');
  const [expandedCaseId, setExpandedCaseId] = useState(null);

  // Benchmark Run trigger configuration
  const [runCategory, setRunCategory] = useState('all');
  const [compareBaseline, setCompareBaseline] = useState(true);
  const [evalAgents, setEvalAgents] = useState(true);

  const fetchRuns = useCallback(async (selectLatest = false) => {
    try {
      setError('');
      const runList = await listBenchmarkRuns(20);
      setRuns(runList || []);

      if (runList && runList.length > 0) {
        const targetId = selectLatest ? runList[0].run_id : (selectedRunId || runList[0].run_id);
        setSelectedRunId(targetId);
        const detailedRun = await getBenchmarkRun(targetId);
        setActiveRun(detailedRun);
      } else {
        setActiveRun(null);
        setSelectedRunId(null);
      }
    } catch (err) {
      setError(err.message || 'Failed to load evaluation benchmark runs.');
    } finally {
      setLoading(false);
    }
  }, [selectedRunId]);

  useEffect(() => {
    fetchRuns();
  }, [fetchRuns]);

  const handleSelectRun = async (runId) => {
    if (!runId || runId === selectedRunId) return;
    setLoading(true);
    setError('');
    setSelectedRunId(runId);
    try {
      const detailedRun = await getBenchmarkRun(runId);
      setActiveRun(detailedRun);
    } catch (err) {
      setError(err.message || `Failed to load details for benchmark run ${runId}`);
    } finally {
      setLoading(false);
    }
  };

  const handleRunBenchmark = async (event) => {
    if (event) event.preventDefault();
    setRunning(true);
    setError('');
    setSuccessNotice('');

    try {
      const reqPayload = {
        dataset_name: 'default_offline',
        categories: runCategory === 'all' ? null : [runCategory],
        compare_with_baseline: compareBaseline,
        evaluate_individual_agents: evalAgents,
      };

      const result = await runBenchmark(reqPayload);
      setSuccessNotice(`Benchmark completed successfully: ${result.metrics.passed_test_cases}/${result.metrics.total_test_cases} cases passed.`);
      await fetchRuns(true);
    } catch (err) {
      setError(err.message || 'Benchmark execution failed.');
    } finally {
      setRunning(false);
    }
  };

  // Derive unique categories from active run cases
  const availableCategories = useMemo(() => {
    if (!activeRun?.case_results) return ['all'];
    const cats = new Set(activeRun.case_results.map((c) => c.category).filter(Boolean));
    return ['all', ...Array.from(cats)];
  }, [activeRun]);

  // Filter case results
  const filteredCases = useMemo(() => {
    if (!activeRun?.case_results) return [];
    return activeRun.case_results.filter((c) => {
      const matchesCategory = categoryFilter === 'all' || c.category === categoryFilter;
      const matchesSearch = !caseSearch.trim() ||
        c.question.toLowerCase().includes(caseSearch.toLowerCase()) ||
        c.case_id.toLowerCase().includes(caseSearch.toLowerCase()) ||
        (c.neuralyn_final_answer && c.neuralyn_final_answer.toLowerCase().includes(caseSearch.toLowerCase()));
      return matchesCategory && matchesSearch;
    });
  }, [activeRun, categoryFilter, caseSearch]);

  // Aggregate agent statistics across all cases in active run
  const aggregateAgentStats = useMemo(() => {
    if (!activeRun?.case_results) return [];
    const agentMap = {
      research: { name: 'research', runs: 0, totalTime: 0, passed: 0, metrics: {} },
      analysis: { name: 'analysis', runs: 0, totalTime: 0, passed: 0, metrics: {} },
      critic: { name: 'critic', runs: 0, totalTime: 0, passed: 0, metrics: {} },
      fact_checker: { name: 'fact_checker', runs: 0, totalTime: 0, passed: 0, metrics: {} },
      decision: { name: 'decision', runs: 0, totalTime: 0, passed: 0, metrics: {} },
    };

    activeRun.case_results.forEach((c) => {
      (c.agent_evaluations || []).forEach((ae) => {
        const ag = agentMap[ae.agent_name];
        if (ag) {
          ag.runs += 1;
          ag.totalTime += ae.execution_time_seconds || 0;
          if (ae.status === 'passed') ag.passed += 1;
        }
      });
    });

    return Object.values(agentMap).map((ag) => ({
      ...ag,
      avgTime: ag.runs > 0 ? (ag.totalTime / ag.runs).toFixed(3) : '—',
      passRate: ag.runs > 0 ? `${Math.round((ag.passed / ag.runs) * 100)}%` : '—',
    }));
  }, [activeRun]);

  return (
    <section className="eval-dashboard" aria-label="Evaluation Lab and Reliability Benchmarks">
      {/* Top Banner & Run Trigger Controls */}
      <div className="data-panel eval-panel">
        <div className="section-heading">
          <div>
            <span className="eyebrow">EVALUATION LAB & BENCHMARKS</span>
            <h2>Multi-Agent Reliability Lab</h2>
          </div>
          <div className="eval-actions">
            <button
              className="primary-button"
              onClick={handleRunBenchmark}
              disabled={running || loading}
              aria-label="Run Benchmark"
            >
              {running ? 'Running benchmark...' : 'Run Benchmark'}
            </button>
          </div>
        </div>

        <p className="eval-lede-copy">
          Deterministic evaluation measuring citation precision, citation recall, evidence grounding,
          and hallucination rejection against standardized research benchmark sets.
        </p>

        {/* Trigger Configuration Bar */}
        <div className="eval-controls-bar">
          <div className="control-group">
            <label htmlFor="eval-cat-select">Category:</label>
            <select
              id="eval-cat-select"
              value={runCategory}
              onChange={(e) => setRunCategory(e.target.value)}
              disabled={running}
            >
              <option value="all">All Categories</option>
              <option value="scientific">Scientific</option>
              <option value="market">Market</option>
              <option value="adversarial">Adversarial</option>
              <option value="factual">Factual</option>
            </select>
          </div>

          <div className="control-group-checkbox">
            <label>
              <input
                type="checkbox"
                checked={compareBaseline}
                onChange={(e) => setCompareBaseline(e.target.checked)}
                disabled={running}
              />
              Compare with baseline
            </label>
          </div>

          <div className="control-group-checkbox">
            <label>
              <input
                type="checkbox"
                checked={evalAgents}
                onChange={(e) => setEvalAgents(e.target.checked)}
                disabled={running}
              />
              Evaluate individual agents
            </label>
          </div>

          {runs.length > 0 && (
            <div className="control-group history-picker">
              <label htmlFor="run-history-select">Benchmark Run:</label>
              <select
                id="run-history-select"
                value={selectedRunId || ''}
                onChange={(e) => handleSelectRun(e.target.value)}
                disabled={running || loading}
              >
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {new Date(r.created_at).toLocaleDateString()} {new Date(r.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })} ({r.metrics.passed_test_cases}/{r.metrics.total_test_cases} passed)
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
      </div>

      {/* Notifications */}
      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button className="text-button" onClick={() => fetchRuns()} disabled={loading || running}>
            Retry
          </button>
        </div>
      )}

      {successNotice && (
        <div className="success-banner" role="status">
          <span>{successNotice}</span>
        </div>
      )}

      {/* Loading state during execution or initial load */}
      {loading && !activeRun && (
        <div className="data-panel eval-loading" aria-busy="true">
          <div className="inline-loader">
            <span className="loader-mark" />
            <span>Loading evaluation benchmark data...</span>
          </div>
        </div>
      )}

      {/* Empty state when no runs exist */}
      {!loading && !activeRun && runs.length === 0 && (
        <div className="empty-state eval-empty">
          <span className="empty-kicker">BENCHMARK LAB READY</span>
          <h2>No evaluation runs recorded yet</h2>
          <p>
            Execute your first reproducible benchmark suite to evaluate citation precision,
            evidence recall, and hallucination rejection across multi-agent pipelines.
          </p>
          <button
            className="primary-button"
            onClick={handleRunBenchmark}
            disabled={running}
          >
            {running ? 'Running benchmark...' : 'Run Benchmark Now'}
          </button>
        </div>
      )}

      {/* Active Benchmark Results */}
      {activeRun && (
        <>
          {/* Metadata & Reproducibility Strip */}
          <div className="eval-meta-strip">
            <div>
              <span>RUN ID</span>
              <code>{activeRun.run_id}</code>
            </div>
            <div>
              <span>DATASET VERSION</span>
              <strong>{activeRun.evaluator_config?.dataset_version || '1.0.0'}</strong>
            </div>
            <div>
              <span>EVALUATOR VERSION</span>
              <strong>{activeRun.evaluator_config?.evaluator_version || '1.1.0'}</strong>
            </div>
            <div>
              <span>ALGORITHM</span>
              <code>{activeRun.evaluator_config?.algorithm || 'semantic_overlap_and_citation_graph'}</code>
            </div>
            <div>
              <span>EVALUATION MODE</span>
              <span className="eval-mode-tag">
                {activeRun.evaluator_config?.offline_mode ? 'ZERO-COST DETERMINISTIC OFFLINE' : 'LIVE API'}
              </span>
            </div>
          </div>

          {/* Key Metric Gauges / Cards */}
          <div className="eval-metrics-grid">
            <div className="metric-card">
              <span className="metric-label">CITATION RECALL</span>
              <strong className="metric-value">
                {`${(activeRun.metrics.citation_recall * 100).toFixed(1)}%`}
              </strong>
              <div className="score-track">
                <span style={{ width: `${Math.min(100, activeRun.metrics.citation_recall * 100)}%` }} />
              </div>
              <small className="metric-caption">Verifiable claims backed by citations</small>
            </div>

            <div className="metric-card">
              <span className="metric-label">CITATION PRECISION</span>
              <strong className="metric-value">
                {`${(activeRun.metrics.citation_precision * 100).toFixed(1)}%`}
              </strong>
              <div className="score-track">
                <span style={{ width: `${Math.min(100, activeRun.metrics.citation_precision * 100)}%` }} />
              </div>
              <small className="metric-caption">Citations pointing to valid sources</small>
            </div>

            <div className="metric-card">
              <span className="metric-label">HALLUCINATION REJECTION</span>
              <strong className="metric-value">
                {`${(activeRun.metrics.hallucination_rejection_rate * 100).toFixed(1)}%`}
              </strong>
              <div className="score-track">
                <span style={{ width: `${Math.min(100, activeRun.metrics.hallucination_rejection_rate * 100)}%` }} />
              </div>
              <small className="metric-caption">Misleading assertions filtered out</small>
            </div>

            <div className="metric-card">
              <span className="metric-label">EVIDENCE COVERAGE</span>
              <strong className="metric-value">
                {`${(activeRun.metrics.evidence_coverage * 100).toFixed(1)}%`}
              </strong>
              <div className="score-track">
                <span style={{ width: `${Math.min(100, activeRun.metrics.evidence_coverage * 100)}%` }} />
              </div>
              <small className="metric-caption">Coverage of required reference evidence</small>
            </div>

            <div className="metric-card">
              <span className="metric-label">PASSED TEST CASES</span>
              <strong className="metric-value">
                {activeRun.metrics.passed_test_cases} / {activeRun.metrics.total_test_cases}
              </strong>
              <div className="score-track">
                <span style={{ width: `${(activeRun.metrics.passed_test_cases / Math.max(1, activeRun.metrics.total_test_cases)) * 100}%` }} />
              </div>
              <small className="metric-caption">Passing benchmark test cases</small>
            </div>

            <div className="metric-card">
              <span className="metric-label">PIPELINE LATENCY</span>
              <strong className="metric-value">
                {activeRun.metrics.pipeline_latency_seconds.toFixed(2)}s
              </strong>
              <small className="metric-caption">
                Baseline latency: {activeRun.metrics.baseline_latency_seconds != null ? `${activeRun.metrics.baseline_latency_seconds.toFixed(2)}s` : 'N/A (offline)'}
              </small>
            </div>
          </div>

          {/* Neuralyn vs Baseline Comparison Panel */}
          <div className="data-panel eval-comparison-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">SYSTEM COMPARISON</span>
                <h2>Neuralyn Multi-Agent vs. Single-Model Baseline</h2>
              </div>
              <div className="baseline-status-badge">
                <span className="baseline-mode-pill">
                  {activeRun.metrics.baseline_status?.mode === 'live_model' && 'LIVE MODEL'}
                  {activeRun.metrics.baseline_status?.mode === 'stored_baseline' && 'STORED BASELINE'}
                  {activeRun.metrics.baseline_status?.mode === 'estimated_offline' && 'ESTIMATED OFFLINE FIXTURE'}
                </span>
              </div>
            </div>

            <p className="baseline-description">
              {activeRun.metrics.baseline_status?.description ||
                'Comparative assessment evaluating multi-agent grounded synthesis against ungrounded single-model generation.'}
            </p>

            <div className="comparison-table-wrap">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Evaluation Metric</th>
                    <th scope="col">Neuralyn Multi-Agent</th>
                    <th scope="col">Single-Model Baseline</th>
                    <th scope="col">Improvement</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th scope="row">Citation Recall</th>
                    <td>
                      <strong>{(activeRun.metrics.citation_recall * 100).toFixed(1)}%</strong>
                    </td>
                    <td>
                      {activeRun.metrics.baseline_citation_recall != null
                        ? `${(activeRun.metrics.baseline_citation_recall * 100).toFixed(1)}%`
                        : '—'}
                    </td>
                    <td>
                      {activeRun.metrics.baseline_citation_recall != null ? (
                        <span className="improvement-tag positive">
                          +{((activeRun.metrics.citation_recall - activeRun.metrics.baseline_citation_recall) * 100).toFixed(1)}%
                        </span>
                      ) : (
                        '—'
                      )}
                    </td>
                  </tr>
                  <tr>
                    <th scope="row">Hallucination Exposure Rate</th>
                    <td>
                      <strong>{((1 - activeRun.metrics.hallucination_rejection_rate) * 100).toFixed(1)}%</strong>
                    </td>
                    <td>
                      {activeRun.metrics.baseline_hallucination_rate != null
                        ? `${(activeRun.metrics.baseline_hallucination_rate * 100).toFixed(1)}%`
                        : '—'}
                    </td>
                    <td>
                      {activeRun.metrics.baseline_hallucination_rate != null ? (
                        <span className="improvement-tag positive">
                          -{((activeRun.metrics.baseline_hallucination_rate - (1 - activeRun.metrics.hallucination_rejection_rate)) * 100).toFixed(1)}%
                        </span>
                      ) : (
                        '—'
                      )}
                    </td>
                  </tr>
                  <tr>
                    <th scope="row">Pipeline Latency</th>
                    <td>{activeRun.metrics.pipeline_latency_seconds.toFixed(2)}s</td>
                    <td>
                      {activeRun.metrics.baseline_latency_seconds != null
                        ? `${activeRun.metrics.baseline_latency_seconds.toFixed(2)}s`
                        : 'Unmeasured (offline)'}
                    </td>
                    <td>
                      <span className="improvement-tag neutral">Comprehensive multi-agent pipeline</span>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div className="heuristic-disclaimer">
              <strong>Grounding Validity Notice:</strong> Evaluation metrics calculate deterministic keyword
              and citation graph overlap against reference truth statements and verified source snippets.
              They indicate evidence adherence and deceptive-claim rejection, but do not imply absolute
              calibrated real-world truth or replace human expert domain review.
            </div>
          </div>

          {activeRun.provider_comparisons && activeRun.provider_comparisons.length > 0 && (
            <div className="data-panel provider-comparison-panel">
              <div className="section-heading">
                <div>
                  <span className="eyebrow">MULTI-PROVIDER BENCHMARK</span>
                  <h2>Model &amp; Provider Comparison</h2>
                </div>
                <span className="provider-pill">
                  {activeRun.provider_comparisons[0]?.mode === 'live_model' ? 'Live Run' : 'Estimated Offline'}
                </span>
              </div>
              <div className="analytics-table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Provider</th>
                      <th>Model</th>
                      <th>Structured Validity</th>
                      <th>Citation Recall</th>
                      <th>Citation Precision</th>
                      <th>Evidence Coverage</th>
                      <th>Hallucination Rejection</th>
                      <th>Latency</th>
                      <th>Failure Rate</th>
                      <th>Tokens</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeRun.provider_comparisons.map((entry) => (
                      <tr key={`${entry.provider}-${entry.model}`}>
                        <td><span className="provider-pill">{entry.provider}</span></td>
                        <th scope="row">{entry.model}</th>
                        <td>{(entry.structured_validity_rate * 100).toFixed(1)}%</td>
                        <td>{(entry.citation_recall * 100).toFixed(1)}%</td>
                        <td>{(entry.citation_precision * 100).toFixed(1)}%</td>
                        <td>{(entry.evidence_coverage * 100).toFixed(1)}%</td>
                        <td>{(entry.hallucination_rejection_rate * 100).toFixed(1)}%</td>
                        <td>{entry.avg_latency_seconds.toFixed(2)}s</td>
                        <td>{(entry.failure_rate * 100).toFixed(1)}%</td>
                        <td>{entry.total_tokens}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Individual Agent Evaluations Panel */}
          <div className="data-panel agent-eval-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">AGENT PERFORMANCE</span>
                <h2>Individual Five-Agent Diagnostics</h2>
              </div>
            </div>

            <p className="agent-eval-copy">
              Individual stage evaluation across the five specialized agents: Research, Analysis, Critic, Fact Checker, and Decision.
            </p>

            <div className="agent-eval-grid">
              {aggregateAgentStats.map((agent) => (
                <div key={agent.name} className="agent-eval-card">
                  <div className="agent-eval-header">
                    <strong>{AGENT_DISPLAY_NAMES[agent.name] || agent.name}</strong>
                    <span className="agent-pass-pill">{agent.passRate} pass</span>
                  </div>
                  <div className="agent-stat-row">
                    <span>Evaluated runs:</span>
                    <strong>{agent.runs}</strong>
                  </div>
                  <div className="agent-stat-row">
                    <span>Mean execution:</span>
                    <strong>{agent.avgTime}s</strong>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Test Case Inspection Section */}
          <div className="data-panel case-inspection-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">CASE DRILLDOWN</span>
                <h2>Benchmark Test Case Results ({filteredCases.length})</h2>
              </div>
            </div>

            {/* Category Filter Pills & Search */}
            <div className="case-filter-toolbar">
              <div className="category-pills">
                {availableCategories.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    className={`filter-pill ${categoryFilter === cat ? 'active' : ''}`}
                    onClick={() => setCategoryFilter(cat)}
                  >
                    {cat.toUpperCase()}
                  </button>
                ))}
              </div>

              <div className="case-search-box">
                <input
                  type="search"
                  className="search-input"
                  placeholder="Filter cases by question or ID..."
                  value={caseSearch}
                  onChange={(e) => setCaseSearch(e.target.value)}
                  aria-label="Filter benchmark cases"
                />
              </div>
            </div>

            {/* Filtered Cases List */}
            {filteredCases.length === 0 ? (
              <p className="empty-inline">No benchmark test cases match the selected filters.</p>
            ) : (
              <div className="case-list">
                {filteredCases.map((caseItem) => {
                  const isExpanded = expandedCaseId === caseItem.case_id;
                  return (
                    <article key={caseItem.case_id} className={`case-card ${caseItem.status}`}>
                      <div
                        className="case-card-header"
                        onClick={() => setExpandedCaseId(isExpanded ? null : caseItem.case_id)}
                        role="button"
                        tabIndex={0}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            setExpandedCaseId(isExpanded ? null : caseItem.case_id);
                          }
                        }}
                        aria-expanded={isExpanded}
                      >
                        <div className="case-header-left">
                          <span className="case-category-tag">{caseItem.category.toUpperCase()}</span>
                          <span className="case-id-tag"><code>{caseItem.case_id}</code></span>
                          <h3 className="case-question">{caseItem.question}</h3>
                        </div>

                        <div className="case-header-right">
                          <span className={`case-status-badge ${caseItem.status}`}>
                            {caseItem.status.toUpperCase()}
                          </span>
                          <span className="case-toggle-icon">{isExpanded ? '▲' : '▼'}</span>
                        </div>
                      </div>

                      {/* Summary Metrics Chips */}
                      <div className="case-metrics-chips">
                        <span className="metric-chip">
                          Recall: <b>{(caseItem.citation_recall * 100).toFixed(0)}%</b>
                        </span>
                        <span className="metric-chip">
                          Precision: <b>{(caseItem.citation_precision * 100).toFixed(0)}%</b>
                        </span>
                        <span className="metric-chip">
                          Rejection: <b>{(caseItem.hallucination_rejection_rate * 100).toFixed(0)}%</b>
                        </span>
                        <span className="metric-chip">
                          Supported Claims: <b>{caseItem.supported_claims_count}</b>
                        </span>
                        <span className="metric-chip">
                          Cited Sources: <b>{caseItem.cited_source_ids?.length || 0}</b>
                        </span>
                        <span className="metric-chip">
                          Latency: <b>{caseItem.latency_seconds.toFixed(2)}s</b>
                        </span>
                      </div>

                      {/* Expandable Case Detail */}
                      {isExpanded && (
                        <div className="case-detail-content">
                          <div className="case-answer-block">
                            <h4>Neuralyn Synthesized Answer</h4>
                            <p className="answer-text">{caseItem.neuralyn_final_answer}</p>
                          </div>

                          {caseItem.baseline_answer && (
                            <div className="case-answer-block baseline">
                              <h4>Single-Model Baseline Output ({caseItem.baseline_mode})</h4>
                              <p className="answer-text">{caseItem.baseline_answer}</p>
                            </div>
                          )}

                          {caseItem.cited_source_ids && caseItem.cited_source_ids.length > 0 && (
                            <div className="case-sources-block">
                              <h4>Cited Sources</h4>
                              <div className="source-id-pills">
                                {caseItem.cited_source_ids.map((sid) => (
                                  <span key={sid} className="source-pill">
                                    [{sid}]
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                          {/* Agent evaluations for this case */}
                          {caseItem.agent_evaluations && caseItem.agent_evaluations.length > 0 && (
                            <div className="case-agents-block">
                              <h4>Agent Diagnostic Breakdown</h4>
                              <div className="case-agents-list">
                                {caseItem.agent_evaluations.map((ae) => (
                                  <div key={ae.agent_name} className="case-agent-item">
                                    <div className="case-agent-top">
                                      <strong>{AGENT_DISPLAY_NAMES[ae.agent_name] || ae.agent_name}</strong>
                                      <span className={`agent-status-tag ${ae.status}`}>{ae.status}</span>
                                      <small>{ae.execution_time_seconds.toFixed(3)}s</small>
                                    </div>
                                    <p className="case-agent-summary">{ae.output_summary}</p>
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      )}
                    </article>
                  );
                })}
              </div>
            )}
          </div>
        </>
      )}
    </section>
  );
}
