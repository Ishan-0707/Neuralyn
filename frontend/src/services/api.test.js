import { request, SESSION_KEY } from './api';

function response(status, body, retryAfter) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: (name) => (name === 'Retry-After' ? retryAfter : null) },
    json: async () => body,
  };
}

beforeEach(() => {
  window.localStorage.clear();
  window.localStorage.setItem(SESSION_KEY, JSON.stringify({
    access_token: 'valid-test-token',
    expires_at: Math.floor(Date.now() / 1000) + 3600,
  }));
});

test('preserves Retry-After and gives 429 a safe actionable message', async () => {
  global.fetch = jest.fn().mockResolvedValue(response(429, { detail: 'private backend detail' }, '12'));

  await expect(request('/chat/history')).rejects.toMatchObject({
    message: 'Neuralyn is limiting requests. Try again in 12 seconds.',
    status: 429,
    retryAfter: 12,
    retryable: false,
  });
});

test.each([
  [413, 'This request is too large. Shorten it and try again.'],
  [502, 'The research request failed. You can retry this question.'],
  [503, 'Neuralyn is temporarily unavailable. Try again shortly.'],
  [504, 'This research request took too long. You can retry it.'],
])('maps HTTP %s to a safe user-facing error', async (status, message) => {
  global.fetch = jest.fn().mockResolvedValue(response(status, { detail: 'private backend detail' }));

  await expect(request('/chat/')).rejects.toMatchObject({ status, message });
});

test('retains structured pipeline failure data without exposing other details', async () => {
  const pipeline = { status: 'failed', research: { status: 'failed' } };
  global.fetch = jest.fn().mockResolvedValue(response(502, {
    detail: { message: 'private backend detail', pipeline },
  }));

  await expect(request('/chat/')).rejects.toMatchObject({
    message: 'The research request failed. You can retry this question.',
    pipeline,
  });
});

test('replaces an expired session once and retries without exposing the token', async () => {
  window.localStorage.setItem(SESSION_KEY, JSON.stringify({
    access_token: 'expired-test-token',
    expires_at: Math.floor(Date.now() / 1000) + 3600,
  }));
  global.fetch = jest.fn((url, options) => {
    if (url.endsWith('/chat/session')) {
      return Promise.resolve(response(200, {
        access_token: 'replacement-test-token',
        expires_at: Math.floor(Date.now() / 1000) + 3600,
      }));
    }
    if (options.headers.Authorization === 'Bearer expired-test-token') {
      return Promise.resolve(response(401, { detail: 'Invalid session token.' }));
    }
    return Promise.resolve(response(200, []));
  });

  await expect(request('/chat/history')).resolves.toEqual([]);
  expect(global.fetch).toHaveBeenCalledTimes(3);
  expect(JSON.parse(window.localStorage.getItem(SESSION_KEY)).access_token).toBe('replacement-test-token');
});

test('rejects an unreadable successful response with a safe message', async () => {
  global.fetch = jest.fn().mockResolvedValue({
    ok: true,
    status: 200,
    headers: { get: () => null },
    json: async () => { throw new SyntaxError('database secret'); },
  });

  await expect(request('/chat/')).rejects.toMatchObject({
    message: 'Neuralyn returned an unreadable response.',
  });
});