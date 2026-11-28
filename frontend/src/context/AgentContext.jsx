import { createContext, useState } from 'react';

export const AgentContext = createContext(null);

export function AgentProvider({ children }) {
  const [latestPipeline, setLatestPipeline] = useState(null);

  return (
    <AgentContext.Provider value={{ latestPipeline, setLatestPipeline }}>
      {children}
    </AgentContext.Provider>
  );
}