import { useEffect, useRef } from 'react'

import { ChatMessage } from '@/components/chat/ChatMessage'
import type { AgentStep } from '@/components/chat/ThinkingSteps'
import { useChat } from '@/stores/chat'

interface MessageListProps {
  steps?: AgentStep[]
}

export function MessageList({ steps }: MessageListProps) {
  const messages = useChat((state) => state.messages)
  const endRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages])

  if (messages.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 text-center">
        <h2 className="text-2xl font-semibold tracking-tight">DeepResearch</h2>
        <p className="max-w-md text-sm text-muted-foreground">
          描述你的研究任务。代理会检索 arXiv、查询本地文献库，并给出有依据的综合回答。
        </p>
      </div>
    )
  }

  return (
    <div className="flex flex-col gap-5">
      {messages.map((message) => (
        <ChatMessage
          key={message.id}
          message={message}
          steps={message.streaming ? steps : undefined}
        />
      ))}
      <div ref={endRef} className="h-px" />
    </div>
  )
}
