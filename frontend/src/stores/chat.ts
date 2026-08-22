import { create } from 'zustand'

import type { PaperRef } from '@/lib/paper'
import type { Thread } from '@/types/api'

export interface UIMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  metrics?: Record<string, number>
  status?: string | null
  createdAt?: string
  streaming?: boolean
  error?: string
}

interface ChatState {
  threads: Thread[]
  activeThreadId: string | null
  messages: UIMessage[]
  isStreaming: boolean
  selectedPaper: PaperRef | null

  setThreads: (threads: Thread[]) => void
  setActiveThreadId: (id: string | null) => void
  setMessages: (messages: UIMessage[]) => void
  addMessage: (message: UIMessage) => void
  updateMessage: (id: string, patch: Partial<UIMessage>) => void
  setIsStreaming: (value: boolean) => void
  setSelectedPaper: (paper: PaperRef | null) => void
  reset: () => void
}

export const useChat = create<ChatState>()((set) => ({
  threads: [],
  activeThreadId: null,
  messages: [],
  isStreaming: false,
  selectedPaper: null,

  setThreads: (threads) => set({ threads }),
  setActiveThreadId: (activeThreadId) => set({ activeThreadId }),
  setMessages: (messages) => set({ messages }),
  addMessage: (message) => set((state) => ({ messages: [...state.messages, message] })),
  updateMessage: (id, patch) =>
    set((state) => ({
      messages: state.messages.map((message) =>
        message.id === id ? { ...message, ...patch } : message,
      ),
    })),
  setIsStreaming: (isStreaming) => set({ isStreaming }),
  setSelectedPaper: (selectedPaper) => set({ selectedPaper }),
  reset: () =>
    set({
      threads: [],
      activeThreadId: null,
      messages: [],
      isStreaming: false,
      selectedPaper: null,
    }),
}))
