import { create } from 'zustand'
import { persist } from 'zustand/middleware'

export type Theme = 'light' | 'dark' | 'system'

// Model selection is a client-side preference only: the backend resolves its
// planner/synthesizer models from environment variables (OPENAI_MODEL etc.) and
// exposes no endpoint to switch models at runtime.
export const AVAILABLE_MODELS = [
  { value: 'server', label: 'Server default' },
  { value: 'MiniMax-M2.5-highspeed', label: 'MiniMax M2.5 (highspeed)' },
  { value: 'Qwen/Qwen2.5-72B-Instruct', label: 'Qwen2.5 72B Instruct' },
] as const

interface SettingsState {
  theme: Theme
  model: string
  setTheme: (theme: Theme) => void
  setModel: (model: string) => void
}

export const useSettings = create<SettingsState>()(
  persist(
    (set) => ({
      theme: 'system',
      model: 'server',
      setTheme: (theme) => set({ theme }),
      setModel: (model) => set({ model }),
    }),
    { name: 'deepresearch.settings' },
  ),
)
