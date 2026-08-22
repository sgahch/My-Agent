import { useCallback } from 'react'
import { useNavigate } from 'react-router-dom'

import { api } from '@/services/api'
import { useAuth } from '@/stores/auth'
import { useChat } from '@/stores/chat'

export function useLogout() {
  const clearAuth = useAuth((state) => state.clearAuth)
  const resetChat = useChat((state) => state.reset)
  const navigate = useNavigate()

  return useCallback(async () => {
    try {
      await api.logout()
    } catch {
      // Best-effort: clear the local session even if the server is unreachable.
    }
    clearAuth()
    resetChat()
    navigate('/login', { replace: true })
  }, [clearAuth, resetChat, navigate])
}
