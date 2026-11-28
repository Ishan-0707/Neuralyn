import React from 'react';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import MemoryList from './MemoryList';
import MemoryCard from './MemoryCard';
import Memory from '../../pages/Memory';
import * as memoryService from '../../services/memoryService';

jest.mock('../../services/memoryService');

describe('Memory Components & Management UI', () => {
  const sampleMemories = [
    {
      id: 'mem_1',
      category: 'user_context',
      content: 'User prefers concise responses with LaTeX math notation.',
      confidence: 0.95,
      status: 'active',
      conversation_id: 10,
      plan_id: null,
      execution_id: null,
      document_id: null,
      created_at: '2026-11-25T10:00:00Z',
      last_accessed_at: '2026-11-25T12:00:00Z',
      update_history: [],
    },
    {
      id: 'mem_2',
      category: 'research',
      content: 'Solid-state batteries demonstrate higher energy density than conventional Li-ion.',
      confidence: 0.88,
      status: 'active',
      conversation_id: 12,
      plan_id: 'plan_batt_001',
      execution_id: 'exec_batt_002',
      document_id: 'doc_batt_003',
      created_at: '2026-11-25T11:00:00Z',
      last_accessed_at: null,
      update_history: [
        {
          updated_at: '2026-11-25T11:30:00Z',
          previous_content: 'Solid-state batteries might have high energy density.',
          reason: 'Verified with experimental benchmarks',
        },
      ],
    },
  ];

  beforeEach(() => {
    jest.clearAllMocks();
  });

  test('MemoryCard renders content, category tag, and confidence', () => {
    const onDelete = jest.fn();
    const onUpdate = jest.fn();

    render(
      <MemoryCard
        memory={sampleMemories[0]}
        onDelete={onDelete}
        onUpdate={onUpdate}
      />
    );

    expect(screen.getByText('USER CONTEXT')).toBeInTheDocument();
    expect(screen.getByText('95% conf')).toBeInTheDocument();
    expect(
      screen.getByText('User prefers concise responses with LaTeX math notation.')
    ).toBeInTheDocument();
  });

  test('MemoryCard inspect details toggles source attribution and update history', () => {
    render(
      <MemoryCard
        memory={sampleMemories[1]}
        onDelete={jest.fn()}
        onUpdate={jest.fn()}
      />
    );

    const inspectBtn = screen.getByText('Inspect details & sources');
    fireEvent.click(inspectBtn);

    // Source attribution
    expect(screen.getByText('Source Attribution:')).toBeInTheDocument();
    expect(screen.getByText('Research Plan: plan_batt_001')).toBeInTheDocument();
    expect(screen.getByText('Execution: exec_batt_002')).toBeInTheDocument();
    expect(screen.getByText('Document: doc_batt_003')).toBeInTheDocument();
    expect(screen.getByText('Conversation #12')).toBeInTheDocument();

    // Update history
    expect(screen.getByText('Update History:')).toBeInTheDocument();
    expect(
      screen.getByText(/Verified with experimental benchmarks/)
    ).toBeInTheDocument();

    // Toggle hide
    fireEvent.click(screen.getByText('Hide details'));
    expect(screen.queryByText('Source Attribution:')).not.toBeInTheDocument();
  });

  test('MemoryCard allows inline editing and submits update', async () => {
    const onUpdate = jest.fn().mockResolvedValue(true);

    render(
      <MemoryCard
        memory={sampleMemories[0]}
        onDelete={jest.fn()}
        onUpdate={onUpdate}
      />
    );

    const editBtn = screen.getByText('Edit');
    fireEvent.click(editBtn);

    const textarea = screen.getByRole('textbox');
    expect(textarea.value).toBe(sampleMemories[0].content);

    fireEvent.change(textarea, {
      target: { value: 'User prefers Python and KaTeX notation.' },
    });

    const saveBtn = screen.getByText('Save');
    await React.act(async () => {
      fireEvent.click(saveBtn);
    });

    expect(onUpdate).toHaveBeenCalledWith('mem_1', {
      content: 'User prefers Python and KaTeX notation.',
      category: 'user_context',
      status: 'active',
      update_reason: 'User manual edit',
    });
  });

  test('MemoryCard delete button triggers onDelete', () => {
    const onDelete = jest.fn();

    render(
      <MemoryCard
        memory={sampleMemories[0]}
        onDelete={onDelete}
      />
    );

    const deleteBtn = screen.getByRole('button', { name: /delete memory/i });
    fireEvent.click(deleteBtn);

    expect(onDelete).toHaveBeenCalledWith('mem_1');
  });

  test('MemoryList renders category pills and search box', () => {
    const onCategoryChange = jest.fn();
    const onSearchChange = jest.fn();

    render(
      <MemoryList
        memories={sampleMemories}
        category="all"
        onCategoryChange={onCategoryChange}
        search=""
        onSearchChange={onSearchChange}
        onDelete={jest.fn()}
        onUpdate={jest.fn()}
      />
    );

    expect(screen.getByText('All Categories')).toBeInTheDocument();
    expect(screen.getByText('Research')).toBeInTheDocument();

    // Click category filter
    fireEvent.click(screen.getByText('Research'));
    expect(onCategoryChange).toHaveBeenCalledWith('research');

    // Type search
    const searchInput = screen.getByRole('searchbox');
    fireEvent.change(searchInput, { target: { value: 'battery' } });
    expect(onSearchChange).toHaveBeenCalledWith('battery');
  });

  test('MemoryList renders conflict warning banner when conflicts present', () => {
    const conflicts = [
      {
        memory_1: sampleMemories[0],
        memory_2: sampleMemories[1],
        conflict_reason: 'Opposing preferences detected on topic formatting.',
      },
    ];

    render(
      <MemoryList
        memories={sampleMemories}
        conflicts={conflicts}
        onDelete={jest.fn()}
        onUpdate={jest.fn()}
      />
    );

    expect(screen.getByText('CONFLICTING MEMORIES DETECTED')).toBeInTheDocument();
    expect(
      screen.getByText('Opposing preferences detected on topic formatting.')
    ).toBeInTheDocument();
  });

  test('MemoryList renders empty state when memory list is empty', () => {
    render(
      <MemoryList
        memories={[]}
        category="all"
        search=""
        onDelete={jest.fn()}
      />
    );

    expect(screen.getByText('NO STORED CONTEXT')).toBeInTheDocument();
    expect(screen.getByText('Your session memory is clear.')).toBeInTheDocument();
  });

  test('Memory page integrates useMemory, loads memories, and displays page lede', async () => {
    memoryService.listSemanticMemories.mockResolvedValue(sampleMemories);
    memoryService.getMemoryConflicts.mockResolvedValue({ conflicts: [] });
    memoryService.getSyncStatus.mockResolvedValue({ pending_or_failed: 0, conversations: [] });

    render(<Memory />);

    expect(screen.getByText('Loading session memory')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/What Neuralyn/i)).toBeInTheDocument();
      expect(screen.getByText('USER CONTEXT')).toBeInTheDocument();
      expect(screen.getByText('RESEARCH')).toBeInTheDocument();
    });
  });
});
