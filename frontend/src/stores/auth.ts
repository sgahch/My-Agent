import { create } from 'zustand'

import {
  clearStoredUser,
  clearToken,
  getStoredUser,
  getToken,
  setStoredUser,
  setToken,
} from '@/lib/authStorage'
import type { AuthResponse, User } from '@/types/api'

interface AuthState {
  token: string | null
  user: User | null
  setAuth: (auth: AuthResponse) => void
  clearAuth: () => void
}

export const useAuth = create<AuthState>()((set) => ({
  token: getToken(),
  user: getStoredUser(),

  setAuth: ({ session_token, user }) => {
    setToken(session_token)
    setStoredUser(user)
    set({ token: session_token, user })
  },

  clearAuth: () => {
    clearToken()
    clearStoredUser()
    set({ token: null, user: null })
  },
}))
