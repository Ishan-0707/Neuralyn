import { request } from './api';
import {
  approveResearchPlan,
  executeResearchPlan,
  generateResearchPlan,
  getConversationResearchPlan,
  getResearchPlan,
  updateResearchPlan,
} from './chatService';

jest.mock('./api', () => ({
  request: jest.fn(),
}));

describe('research plan API contract', () => {
  beforeEach(() => {
    request.mockReset();
  });

  it('uses the plan generation and update contracts', () => {
    const generation = {
      query: 'question',
      project_id: 7,
      generation_request_id: '123e4567-e89b-42d3-a456-426614174000',
    };
    const update = { expected_version: 1, title: 'Updated', tasks: [] };
    generateResearchPlan(generation);
    updateResearchPlan('plan/id', update);

    expect(request).toHaveBeenNthCalledWith(1, '/chat/plan', {
      method: 'POST',
      body: JSON.stringify(generation),
    });
    expect(request).toHaveBeenNthCalledWith(2, '/chat/plans/plan%2Fid', {
      method: 'PATCH',
      body: JSON.stringify(update),
    });
  });

  it('uses versioned approval contract without exposing execution controls', () => {
    const approval = { expected_version: 3 };
    approveResearchPlan('plan-id', approval);

    expect(request).toHaveBeenNthCalledWith(1, '/chat/plans/plan-id/approve', {
      method: 'POST',
      body: JSON.stringify(approval),
    });
  });

  it('posts execution request with expected_version to dedicated execute endpoint', () => {
    executeResearchPlan('plan-123', { expected_version: 2 });
    expect(request).toHaveBeenCalledWith('/chat/plans/plan-123/execute', {
      method: 'POST',
      body: JSON.stringify({ expected_version: 2 }),
    });
  });

  it('loads plans by identifier and conversation without execution controls', () => {
    getResearchPlan('plan-id');
    getConversationResearchPlan(19);

    expect(request).toHaveBeenNthCalledWith(1, '/chat/plans/plan-id');
    expect(request).toHaveBeenNthCalledWith(2, '/chat/conversations/19/plan');
  });
});
