import { useCallback, useRef, useState } from 'react'

import { errorFromResponse, streamChat } from '@/services/api'
import type {
  SSEAnswerEvent,
  SSEErrorEvent,
  SSEEventName,
  SSEFinalEvent,
  SSEStatusEvent,
  SSEUpdateEvent,
} from '@/types/api'

export interface SSEHandlers {
  onStatus?: (event: SSEStatusEvent) => void
  onUpdate?: (event: SSEUpdateEvent) => void
  onAnswer?: (event: SSEAnswerEvent) => void
  onFinal?: (event: SSEFinalEvent) => void
  onError?: (event: SSEErrorEvent) => void
  onConnectionError?: (error: Error) => void
  onDone?: () => void
}

export interface StreamParams {
  query: string
  threadId: string | null
  handlers: SSEHandlers
  /** Max reconnection attempts before surfacing a network error. */
  maxRetries?: number
}

interface SSEFrame {
  event: SSEEventName
  data: unknown
}

function parseBlock(block: string): SSEFrame | null {
  let event: SSEEventName = 'update'
  const dataLines: string[] = []

  for (const rawLine of block.split('\n')) {
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine
    if (!line || line.startsWith(':')) continue
    if (line.startsWith('event:')) {
      event = line.slice(6).trim() as SSEEventName
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trim())
    }
  }

  if (dataLines.length === 0) return null
  const raw = dataLines.join('\n')
  let data: unknown = raw
  try {
    data = JSON.parse(raw)
  } catch {
    /* non-JSON data is kept as raw text */
  }
  return { event, data }
}

async function* parseSSE(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<SSEFrame> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  const drain = function* (chunk: string): Generator<SSEFrame> {
    buffer += chunk
    let separator: number
    while ((separator = buffer.indexOf('\n\n')) !== -1) {
      const block = buffer.slice(0, separator)
      buffer = buffer.slice(separator + 2)
      const frame = parseBlock(block)
      if (frame) yield frame
    }
  }

  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      yield* drain(decoder.decode(value, { stream: true }))
    }
    // Flush any remaining text and a possible trailing (unterminated) block.
    yield* drain(decoder.decode())
    if (buffer.trim()) {
      const frame = parseBlock(buffer)
      if (frame) yield frame
    }
  } finally {
    reader.releaseLock()
  }
}

function dispatch(handlers: SSEHandlers, event: SSEEventName, data: unknown): void {
  switch (event) {
    case 'status':
      handlers.onStatus?.(data as SSEStatusEvent)
      break
    case 'update':
      handlers.onUpdate?.(data as SSEUpdateEvent)
      break
    case 'answer':
      handlers.onAnswer?.(data as SSEAnswerEvent)
      break
    case 'final':
      handlers.onFinal?.(data as SSEFinalEvent)
      break
    case 'error':
      handlers.onError?.(data as SSEErrorEvent)
      break
  }
}

export function useSSE() {
  const abortRef = useRef<AbortController | null>(null)
  const [isStreaming, setIsStreaming] = useState(false)

  const stream = useCallback(async (params: StreamParams): Promise<void> => {
    const { query, threadId, handlers, maxRetries = 2 } = params
    const controller = new AbortController()
    abortRef.current = controller
    setIsStreaming(true)

    // We only reconnect when the connection drops *before* the first event.
    // Once the agent is streaming we must not re-POST: that would re-run the
    // whole query server-side and duplicate work.
    let receivedEvent = false

    try {
      for (let attempt = 0; attempt <= maxRetries; attempt++) {
        if (controller.signal.aborted) return

        try {
          const response = await streamChat(query, threadId, controller.signal)
          if (!response.ok) throw await errorFromResponse(response)
          if (!response.body) throw new Error('Streaming response has no body')

          for await (const frame of parseSSE(response.body)) {
            receivedEvent = true
            dispatch(handlers, frame.event, frame.data)
          }
          handlers.onDone?.()
          return
        } catch (error) {
          if (controller.signal.aborted) return

          const isApiError = error instanceof Error && error.name === 'ApiError'
          const canRetry = !isApiError && !receivedEvent && attempt < maxRetries
          if (!canRetry) {
            handlers.onConnectionError?.(
              error instanceof Error ? error : new Error(String(error)),
            )
            return
          }

          // Exponential backoff: 1s, 2s, ... capped at 8s.
          const delay = Math.min(1000 * 2 ** attempt, 8000)
          await new Promise((resolve) => setTimeout(resolve, delay))
        }
      }
    } finally {
      setIsStreaming(false)
      abortRef.current = null
    }
  }, [])

  const abort = useCallback(() => {
    abortRef.current?.abort()
  }, [])

  return { stream, abort, isStreaming }
}
