import { getToken } from '@/lib/authStorage'
import type {
  AuthResponse,
  ChatMessage,
  HealthPayload,
  Thread,
  User,
} from '@/types/api'

// Empty string => same-origin requests, which the Vite dev server proxies to
// the backend (see vite.config.ts). Set this to the backend origin for a
// production build.
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

function authHeaders(): Record<string, string> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' }
  const token = getToken()
  if (token) headers.Authorization = `Bearer ${token}`
  return headers
}

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown }
    if (typeof data?.detail === 'string') return data.detail
    if (data?.detail !== undefined) return JSON.stringify(data.detail)
    return res.statusText || `HTTP ${res.status}`
  } catch {
    return res.statusText || `HTTP ${res.status}`
  }
}

export async function errorFromResponse(res: Response): Promise<ApiError> {
  return new ApiError(res.status, await parseErrorDetail(res))
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, init)
  if (!res.ok) throw await errorFromResponse(res)
  return (await res.json()) as T
}

export const api = {
  checkHealth: (): Promise<HealthPayload> => request<HealthPayload>('/health'),

  register: (input: {
    username: string
    password: string
    display_name?: string
    email?: string
  }): Promise<AuthResponse> =>
    request<AuthResponse>('/auth/register', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify(input),
    }),

  login: (input: { username: string; password: string }): Promise<AuthResponse> =>
    request<AuthResponse>('/auth/login', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify(input),
    }),

  logout: (): Promise<{ status: string }> =>
    request<{ status: string }>('/auth/logout', { method: 'POST', headers: authHeaders() }),

  me: (): Promise<User> => request<User>('/auth/me', { headers: authHeaders() }),

  listThreads: (): Promise<Thread[]> =>
    request<Thread[]>('/v1/threads', { headers: authHeaders() }),

  createThread: (title?: string): Promise<Thread> =>
    request<Thread>('/v1/threads', {
      method: 'POST',
      headers: authHeaders(),
      body: JSON.stringify({ title: title ?? 'New chat' }),
    }),

  getThreadMessages: (threadId: string): Promise<ChatMessage[]> =>
    request<ChatMessage[]>(`/v1/threads/${threadId}/messages`, {
      headers: authHeaders(),
    }),
}

/**
 * Opens the SSE stream. Returns the raw response so the caller (useSSE) can
 * iterate the body incrementally; a non-2xx response is surfaced as an
 * ApiError by the caller via errorFromResponse.
 */
export async function streamChat(
  query: string,
  threadId: string | null,
  signal?: AbortSignal,
): Promise<Response> {
  return fetch(`${API_BASE_URL}/v1/chat/stream`, {
    method: 'POST',
    headers: authHeaders(),
    body: JSON.stringify({ query, thread_id: threadId }),
    signal,
  })
}
