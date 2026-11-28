import { request } from './api';

export const getConversationPipeline = (conversationId) => request(`/chat/history/${conversationId}`);