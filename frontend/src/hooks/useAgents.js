import { useContext } from 'react';
import { AgentContext } from '../context/AgentContext';

export function useAgents() {
  const context = useContext(AgentContext);
  if (!context) throw new Error('useAgents must be used inside AgentProvider.');
  return context;
}