import { request, runBenchmark, listBenchmarkRuns, getBenchmarkRun } from './api';

export const getAnalytics = (projectId = null) => request(
  `/chat/analytics${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ''}`,
);

export { runBenchmark, listBenchmarkRuns, getBenchmarkRun };
