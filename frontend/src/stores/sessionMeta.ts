import { create } from 'zustand'
import { persist } from 'zustand/middleware'

// The backend exposes create/list/messages for threads but no rename, reorder,
// or delete endpoints. These features are therefore kept as a client-side
// overlay persisted in localStorage, merged over the server list in the
// Sidebar. Deleting here "hides" a thread locally; it is not removed server-side.
interface SessionMetaState {
  order: string[]
  titles: Record<string, string>
  hidden: string[]

  setOrder: (order: string[]) => void
  renameThread: (threadId: string, title: string) => void
  hideThread: (threadId: string) => void
  clearMeta: () => void
}

export const useSessionMeta = create<SessionMetaState>()(
  persist(
    (set) => ({
      order: [],
      titles: {},
      hidden: [],

      setOrder: (order) => set({ order }),
      renameThread: (threadId, title) =>
        set((state) => ({ titles: { ...state.titles, [threadId]: title } })),
      hideThread: (threadId) =>
        set((state) => ({ hidden: Array.from(new Set([...state.hidden, threadId])) })),
      clearMeta: () => set({ order: [], titles: {}, hidden: [] }),
    }),
    { name: 'deepresearch.sessions' },
  ),
)
