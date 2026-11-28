import { render, screen, waitFor, fireEvent } from '@testing-library/react';
import React from 'react';
import QuotaUsageMeter from './QuotaUsageMeter';
import * as api from '../../services/api';

jest.mock('../../services/api');

describe('QuotaUsageMeter component', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  test('renders loading state initially', () => {
    api.getQuotaStatus.mockReturnValue(new Promise(() => {}));
    api.getUsageSummary.mockReturnValue(new Promise(() => {}));

    render(<QuotaUsageMeter />);
    expect(screen.getByText(/loading resource status/i)).toBeInTheDocument();
  });

  test('renders quota list and provider summary when data is loaded', async () => {
    api.getQuotaStatus.mockResolvedValue({
      session_id: 'test-session',
      is_exhausted: false,
      quotas: [
        {
          provider: 'gemini',
          resource_category: 'request',
          limit: 1500,
          window: 'day',
          used: 15,
          remaining: 1485,
        },
        {
          provider: 'tavily',
          resource_category: 'search',
          limit: 100,
          window: 'day',
          used: 5,
          remaining: 95,
        },
      ],
    });

    api.getUsageSummary.mockResolvedValue([
      {
        provider: 'gemini',
        operation: 'generate_response',
        resource_category: 'request',
        total_records: 15,
        total_actual: 500,
        total_estimated: 0,
        total_reserved: 15,
      },
    ]);

    render(<QuotaUsageMeter />);

    await waitFor(() => {
      expect(screen.queryByText(/loading resource status/i)).not.toBeInTheDocument();
    });

    expect(screen.getByText(/gemini \/ request/i)).toBeInTheDocument();
    expect(screen.getByText(/15 \/ 1,500/i)).toBeInTheDocument();
    expect(screen.getByText(/1,485 remaining/i)).toBeInTheDocument();
    expect(screen.getByText(/Provider Operations Breakdown/i)).toBeInTheDocument();
    expect(screen.getByText('generate_response')).toBeInTheDocument();
  });

  test('displays warning banner when budget is exhausted', async () => {
    api.getQuotaStatus.mockResolvedValue({
      session_id: 'exhaust-session',
      is_exhausted: true,
      quotas: [
        {
          provider: 'gemini',
          resource_category: 'request',
          limit: 10,
          window: 'day',
          used: 10,
          remaining: 0,
        },
      ],
    });

    api.getUsageSummary.mockResolvedValue([]);

    render(<QuotaUsageMeter />);

    await waitFor(() => {
      expect(screen.getByText(/Resource Limit Warning/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/0 remaining/i)).toBeInTheDocument();
  });

  test('displays error banner when loading fails', async () => {
    api.getQuotaStatus.mockRejectedValue(new Error('Network error loading quotas'));
    api.getUsageSummary.mockResolvedValue([]);

    render(<QuotaUsageMeter />);

    await waitFor(() => {
      expect(screen.getByText(/Network error loading quotas/i)).toBeInTheDocument();
    });
  });
});
