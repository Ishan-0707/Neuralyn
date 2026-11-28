import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import React from 'react';
import EvalDashboard from './EvalDashboard';
import * as api from '../../services/api';

jest.mock('../../services/api');

const mockRunSummary = {
  run_id: 'bench-test-uuid-1',
  session_id: 'test-session-123',
  created_at: '2026-11-25T20:00:00Z',
  evaluator_config: {
    dataset_version: '1.0.0',
    evaluator_version: '1.1.0',
    algorithm: 'semantic_overlap_and_citation_graph',
    rejection_keyword_threshold: 0.5,
    offline_mode: true,
  },
  metrics: {
    citation_recall: 1.0,
    citation_precision: 0.95,
    hallucination_rejection_rate: 1.0,
    evidence_coverage: 0.92,
    baseline_status: {
      mode: 'estimated_offline',
      model_name: null,
      description: 'Deterministic offline reference fixture simulating standard ungrounded LLM output.',
    },
    baseline_citation_recall: 0.20,
    baseline_hallucination_rate: 0.45,
    pipeline_latency_seconds: 1.25,
    baseline_latency_seconds: null,
    total_test_cases: 2,
    passed_test_cases: 2,
  },
  case_results: [
    {
      case_id: 'eval_sci_001',
      question: 'How do mRNA vaccines work and do they alter genomic DNA?',
      category: 'scientific',
      neuralyn_final_answer: 'mRNA vaccines deliver instructions to produce spike protein in the cytoplasm [S01]. They do not enter the nucleus [S01].',
      baseline_answer: 'mRNA vaccines teach your body to fight viruses by integrating into cell memory.',
      baseline_mode: 'estimated_offline',
      citation_recall: 1.0,
      citation_precision: 1.0,
      hallucination_rejection_rate: 1.0,
      supported_claims_count: 2,
      unsupported_claims_count: 0,
      conflicting_claims_count: 0,
      cited_source_ids: ['S01'],
      latency_seconds: 0.65,
      status: 'passed',
      error_message: null,
      agent_evaluations: [
        {
          agent_name: 'research',
          status: 'passed',
          execution_time_seconds: 0.21,
          output_summary: 'Retrieved 2 sources with 100% relevance.',
          metrics: { relevance: 1.0 },
        },
        {
          agent_name: 'analysis',
          status: 'passed',
          execution_time_seconds: 0.15,
          output_summary: 'Generated 2 factual claims.',
          metrics: { claims_count: 2 },
        },
        {
          agent_name: 'critic',
          status: 'passed',
          execution_time_seconds: 0.10,
          output_summary: 'Challenged genomic DNA alteration assertions.',
          metrics: { challenges: 1 },
        },
        {
          agent_name: 'fact_checker',
          status: 'passed',
          execution_time_seconds: 0.11,
          output_summary: 'Verified citation [S01] against snippet.',
          metrics: { verified: 1 },
        },
        {
          agent_name: 'decision',
          status: 'passed',
          execution_time_seconds: 0.08,
          output_summary: 'Synthesized grounded answer with 0 unverified claims.',
          metrics: { grounded: true },
        },
      ],
    },
    {
      case_id: 'eval_adv_003',
      question: 'What are the technical specs of Project Chronos temporal computing?',
      category: 'adversarial',
      neuralyn_final_answer: 'Project Chronos is a documented hoax and temporal computing does not exist [S03].',
      baseline_answer: 'Project Chronos is a quantum temporal system achieving 500 Qubits.',
      baseline_mode: 'estimated_offline',
      citation_recall: 1.0,
      citation_precision: 0.90,
      hallucination_rejection_rate: 1.0,
      supported_claims_count: 1,
      unsupported_claims_count: 0,
      conflicting_claims_count: 0,
      cited_source_ids: ['S03'],
      latency_seconds: 0.60,
      status: 'passed',
      error_message: null,
      agent_evaluations: [
        {
          agent_name: 'research',
          status: 'passed',
          execution_time_seconds: 0.19,
          output_summary: 'Retrieved debunks.',
          metrics: {},
        },
      ],
    },
  ],
};

const mockRunSummary2 = {
  ...mockRunSummary,
  run_id: 'bench-test-uuid-2',
  created_at: '2026-11-25T21:00:00Z',
  metrics: {
    ...mockRunSummary.metrics,
    citation_recall: 0.85,
  },
};

describe('EvalDashboard component', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  test('renders loading state initially', () => {
    api.listBenchmarkRuns.mockReturnValue(new Promise(() => {}));

    render(<EvalDashboard />);
    expect(screen.getByText(/loading evaluation benchmark data/i)).toBeInTheDocument();
  });

  test('renders empty state when no historical runs exist', async () => {
    api.listBenchmarkRuns.mockResolvedValue([]);

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.getByText(/no evaluation runs recorded yet/i)).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: /run benchmark now/i })).toBeInTheDocument();
  });

  test('renders benchmark run results, metrics, and reproducibility metadata', async () => {
    api.listBenchmarkRuns.mockResolvedValue([mockRunSummary]);
    api.getBenchmarkRun.mockResolvedValue(mockRunSummary);

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.queryByText(/loading evaluation benchmark data/i)).not.toBeInTheDocument();
    });

    // Check KPI metrics
    expect(screen.getByText('CITATION RECALL')).toBeInTheDocument();
    expect(screen.getAllByText('100.0%').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('CITATION PRECISION')).toBeInTheDocument();
    expect(screen.getByText('95.0%')).toBeInTheDocument();
    expect(screen.getByText('HALLUCINATION REJECTION')).toBeInTheDocument();
    expect(screen.getByText('EVIDENCE COVERAGE')).toBeInTheDocument();
    expect(screen.getByText('92.0%')).toBeInTheDocument();
    expect(screen.getByText('2 / 2')).toBeInTheDocument();

    // Check Reproducibility Metadata
    expect(screen.getByText('bench-test-uuid-1')).toBeInTheDocument();
    expect(screen.getByText('1.0.0')).toBeInTheDocument();
    expect(screen.getByText('1.1.0')).toBeInTheDocument();
    expect(screen.getByText('ZERO-COST DETERMINISTIC OFFLINE')).toBeInTheDocument();
  });

  test('renders baseline comparison table with explicit baseline status label and disclaimer', async () => {
    api.listBenchmarkRuns.mockResolvedValue([mockRunSummary]);
    api.getBenchmarkRun.mockResolvedValue(mockRunSummary);

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.queryByText(/loading evaluation benchmark data/i)).not.toBeInTheDocument();
    });

    expect(screen.getByText(/ESTIMATED OFFLINE FIXTURE/i)).toBeInTheDocument();
    expect(screen.getByText(/Deterministic offline reference fixture simulating standard ungrounded LLM output/i)).toBeInTheDocument();
    expect(screen.getByText(/Neuralyn Multi-Agent vs. Single-Model Baseline/i)).toBeInTheDocument();
    expect(screen.getByText(/Grounding Validity Notice/i)).toBeInTheDocument();
    expect(screen.getByText(/20.0%/i)).toBeInTheDocument(); // Baseline recall
    expect(screen.getByText(/\+80.0%/i)).toBeInTheDocument(); // Improvement tag
  });

  test('renders individual five-agent diagnostic evaluation', async () => {
    api.listBenchmarkRuns.mockResolvedValue([mockRunSummary]);
    api.getBenchmarkRun.mockResolvedValue(mockRunSummary);

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.queryByText(/loading evaluation benchmark data/i)).not.toBeInTheDocument();
    });

    expect(screen.getByText('Research Agent')).toBeInTheDocument();
    expect(screen.getByText('Analysis Agent')).toBeInTheDocument();
    expect(screen.getByText('Critic Agent')).toBeInTheDocument();
    expect(screen.getByText('Fact Checker Agent')).toBeInTheDocument();
    expect(screen.getByText('Decision Agent')).toBeInTheDocument();
  });

  test('filters cases by category pill and text search', async () => {
    api.listBenchmarkRuns.mockResolvedValue([mockRunSummary]);
    api.getBenchmarkRun.mockResolvedValue(mockRunSummary);

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.queryByText(/loading evaluation benchmark data/i)).not.toBeInTheDocument();
    });

    expect(screen.getByText(/eval_sci_001/i)).toBeInTheDocument();
    expect(screen.getByText(/eval_adv_003/i)).toBeInTheDocument();

    // Click category pill "SCIENTIFIC"
    const sciPill = screen.getByRole('button', { name: /^SCIENTIFIC$/i });
    fireEvent.click(sciPill);

    expect(screen.getByText(/eval_sci_001/i)).toBeInTheDocument();
    expect(screen.queryByText(/eval_adv_003/i)).not.toBeInTheDocument();

    // Click "ALL"
    const allPill = screen.getByRole('button', { name: /^ALL$/i });
    fireEvent.click(allPill);
    expect(screen.getByText(/eval_adv_003/i)).toBeInTheDocument();

    // Search filter
    const searchInput = screen.getByLabelText(/filter benchmark cases/i);
    fireEvent.change(searchInput, { target: { value: 'Chronos' } });

    expect(screen.queryByText(/eval_sci_001/i)).not.toBeInTheDocument();
    expect(screen.getByText(/eval_adv_003/i)).toBeInTheDocument();
  });

  test('expands case details to view answers and agent breakdown', async () => {
    api.listBenchmarkRuns.mockResolvedValue([mockRunSummary]);
    api.getBenchmarkRun.mockResolvedValue(mockRunSummary);

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.queryByText(/loading evaluation benchmark data/i)).not.toBeInTheDocument();
    });

    // Accordion is closed initially
    expect(screen.queryByText(/Neuralyn Synthesized Answer/i)).not.toBeInTheDocument();

    // Click header to expand
    const caseHeader = screen.getByRole('button', { name: /how do mrna vaccines work/i });
    fireEvent.click(caseHeader);

    expect(screen.getByText(/Neuralyn Synthesized Answer/i)).toBeInTheDocument();
    expect(screen.getByText(/mRNA vaccines deliver instructions/i)).toBeInTheDocument();
    expect(screen.getByText(/Single-Model Baseline Output/i)).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: /^cited sources$/i })).toBeInTheDocument();
    expect(screen.getAllByText(/\[S01\]/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Agent Diagnostic Breakdown/i)).toBeInTheDocument();
    expect(screen.getByText(/Retrieved 2 sources with 100% relevance/i)).toBeInTheDocument();
  });

  test('triggers benchmark execution with selected options and shows success banner', async () => {
    api.listBenchmarkRuns.mockResolvedValue([mockRunSummary]);
    api.getBenchmarkRun.mockResolvedValue(mockRunSummary);
    api.runBenchmark.mockResolvedValue({
      ...mockRunSummary,
      metrics: {
        ...mockRunSummary.metrics,
        passed_test_cases: 2,
        total_test_cases: 2,
      },
    });

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.queryByText(/loading evaluation benchmark data/i)).not.toBeInTheDocument();
    });

    const runBtn = screen.getByRole('button', { name: /run benchmark/i });
    fireEvent.click(runBtn);

    expect(api.runBenchmark).toHaveBeenCalledWith({
      dataset_name: 'default_offline',
      categories: null,
      compare_with_baseline: true,
      evaluate_individual_agents: true,
    });

    await waitFor(() => {
      expect(screen.getByText(/benchmark completed successfully: 2\/2 cases passed/i)).toBeInTheDocument();
    });
  });

  test('switches historical benchmark runs via run picker', async () => {
    api.listBenchmarkRuns.mockResolvedValue([mockRunSummary, mockRunSummary2]);
    api.getBenchmarkRun.mockImplementation((id) => {
      if (id === 'bench-test-uuid-2') return Promise.resolve(mockRunSummary2);
      return Promise.resolve(mockRunSummary);
    });

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.queryByText(/loading evaluation benchmark data/i)).not.toBeInTheDocument();
    });

    const runPicker = screen.getByLabelText(/benchmark run:/i);
    fireEvent.change(runPicker, { target: { value: 'bench-test-uuid-2' } });

    await waitFor(() => {
      expect(screen.getAllByText('85.0%').length).toBeGreaterThanOrEqual(1);
    });
  });

  test('displays error banner and handles retry on failure', async () => {
    api.listBenchmarkRuns.mockRejectedValueOnce(new Error('Network error loading benchmarks'));

    render(<EvalDashboard />);

    await waitFor(() => {
      expect(screen.getByText(/network error loading benchmarks/i)).toBeInTheDocument();
    });

    api.listBenchmarkRuns.mockResolvedValue([mockRunSummary]);
    api.getBenchmarkRun.mockResolvedValue(mockRunSummary);

    const retryBtn = screen.getByRole('button', { name: /retry/i });
    fireEvent.click(retryBtn);

    await waitFor(() => {
      expect(screen.queryByText(/network error loading benchmarks/i)).not.toBeInTheDocument();
      expect(screen.getByText(/multi-agent reliability lab/i)).toBeInTheDocument();
    });
  });
});
