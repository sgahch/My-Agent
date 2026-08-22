// Types mirroring the FastAPI response models in the backend (main.py), not the
// (slightly different) prose spec. Field names are matched exactly.

export interface User {
  user_id: string
  username: string
  display_name: string | null
  email: string | null
  created_at: string
}

export interface AuthResponse {
  user: User
  session_token: string
  expires_at: string
}

export interface Thread {
  thread_id: string
  title: string
  created_at: string
  updated_at: string
  last_query: string | null
  message_count: number
}

export type MessageRole = 'user' | 'assistant'

export interface ChatMessage {
  message_id: string
  thread_id: string
  user_id: string
  role: MessageRole
  content: string
  metrics: Record<string, number>
  status: string | null
  created_at: string
}

export interface HealthPayload {
  status: string
  service: string
  registration_open: boolean
}

// --- Server-Sent Events (POST /v1/chat/stream) -------------------------------

export interface SSEStatusEvent {
  stage: string
  label: string
  state: 'running' | 'complete' | 'error' | (string & {})
  detail?: string
}

export interface SSEUpdateEvent {
  node: string
  label: string
  detail?: string
}

export interface SSEAnswerEvent {
  answer: string
}

export interface SSEFinalEvent {
  thread_id: string
  answer: string
  metrics: Record<string, number>
  status: string
}

export interface SSEErrorEvent {
  detail: string
}

export type SSEEventName = 'status' | 'update' | 'answer' | 'final' | 'error'
