import { useCallback, useEffect, useMemo, useState } from 'react'
import { Menu, X } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { toast } from 'sonner'

import { ChatInput } from '@/components/chat/ChatInput'
import { MessageList } from '@/components/chat/MessageList'
import {
  AGENT_STAGES,
  type AgentStep,
  type StepState,
} from '@/components/chat/ThinkingSteps'
import { Sidebar } from '@/components/sidebar/Sidebar'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Sheet, SheetContent, SheetTitle, SheetTrigger } from '@/components/ui/sheet'
import { useSSE } from '@/hooks/useSSE'
import { uid } from '@/lib/utils'
import { ApiError, api } from '@/services/api'
import { useAuth } from '@/stores/auth'
import { useChat } from '@/stores/chat'
import type { SSEStatusEvent, SSEUpdateEvent } from '@/types/api'

function PaperDetail({
  onClose,
}: {
  onClose: () => void
}) {
  const paper = useChat((state) => state.selectedPaper)
  if (!paper) return null
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between border-b p-4">
        <h3 className="text-sm font-semibold">论文详情</h3>
        <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close panel">
          <X className="h-4 w-4" />
        </Button>
      </div>
      <ScrollArea className="flex-1">
        <div className="space-y-4 p-4">
          <p className="text-base font-medium leading-snug">{paper.title}</p>
          <div className="flex flex-wrap gap-1.5">
            {paper.source && <Badge variant="secondary" className="font-mono">{paper.source}</Badge>}
            {paper.year && <Badge variant="outline">{paper.year}</Badge>}
            {paper.score > 0 && <Badge variant="outline">score {paper.score.toFixed(2)}</Badge>}
          </div>
          <p className="text-sm leading-relaxed text-muted-foreground">
            当前后端仅返回标题、来源、年份与相关性分数，未提供摘要与全文元数据。完整摘要需对单篇论文发起解读请求。
          </p>
        </div>
      </ScrollArea>
    </div>
  )
}

export default function ChatPage() {
  const navigate = useNavigate()
  const clearAuth = useAuth((state) => state.clearAuth)
  const { stream, abort, isStreaming } = useSSE()

  const threads = useChat((state) => state.threads)
  const activeThreadId = useChat((state) => state.activeThreadId)
  const selectedPaper = useChat((state) => state.selectedPaper)
  const setThreads = useChat((state) => state.setThreads)
  const setActiveThreadId = useChat((state) => state.setActiveThreadId)
  const setMessages = useChat((state) => state.setMessages)
  const addMessage = useChat((state) => state.addMessage)
  const updateMessage = useChat((state) => state.updateMessage)
  const setSelectedPaper = useChat((state) => state.setSelectedPaper)

  const [stepStates, setStepStates] = useState<Record<string, StepState>>({})
  const [sheetOpen, setSheetOpen] = useState(false)

  const steps: AgentStep[] = useMemo(
    () =>
      AGENT_STAGES.map((stage) => ({
        ...stage,
        state: stepStates[stage.key] ?? 'pending',
      })),
    [stepStates],
  )

  const activeThreadTitle = useMemo(
    () => threads.find((thread) => thread.thread_id === activeThreadId)?.title ?? '新对话',
    [threads, activeThreadId],
  )

  const handle401 = useCallback(() => {
    clearAuth()
    toast.error('会话已过期，请重新登录')
    navigate('/login', { replace: true })
  }, [clearAuth, navigate])

  const refreshThreads = useCallback(async () => {
    try {
      setThreads(await api.listThreads())
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) handle401()
      else toast.error(error instanceof Error ? error.message : '加载会话列表失败')
    }
  }, [setThreads, handle401])

  useEffect(() => {
    void refreshThreads()
  }, [refreshThreads])

  useEffect(() => {
    if (!activeThreadId) {
      setMessages([])
      return
    }
    let cancelled = false
    api
      .getThreadMessages(activeThreadId)
      .then((messages) => {
        if (cancelled) return
        setMessages(
          messages.map((message) => ({
            id: message.message_id,
            role: message.role,
            content: message.content,
            metrics: message.metrics,
            status: message.status,
            createdAt: message.created_at,
          })),
        )
      })
      .catch((error) => {
        if (cancelled) return
        if (error instanceof ApiError && error.status === 401) handle401()
        else toast.error(error instanceof Error ? error.message : '加载消息失败')
      })
    return () => {
      cancelled = true
    }
  }, [activeThreadId, setMessages, handle401])

  const completeAll = useCallback(() => {
    setStepStates(
      Object.fromEntries(AGENT_STAGES.map((stage) => [stage.key, 'complete'])) as Record<
        string,
        StepState
      >,
    )
  }, [])

  const handleStatus = useCallback((event: SSEStatusEvent) => {
    setStepStates((prev) => ({
      ...prev,
      preflight: event.state === 'complete' ? 'complete' : 'active',
    }))
  }, [])

  const handleUpdate = useCallback((event: SSEUpdateEvent) => {
    setStepStates((prev) => {
      const next = { ...prev }
      const index = AGENT_STAGES.findIndex((stage) => stage.key === event.node)
      for (let i = 0; i < index; i++) next[AGENT_STAGES[i].key] = 'complete'
      if (index >= 0) next[event.node] = 'active'
      return next
    })
  }, [])

  const handleSubmit = useCallback(
    async (query: string) => {
      const assistantId = uid()
      addMessage({ id: uid(), role: 'user', content: query })
      addMessage({ id: assistantId, role: 'assistant', content: '', streaming: true })
      setStepStates({})
      setSelectedPaper(null)

      await stream({
        query,
        threadId: activeThreadId,
        handlers: {
          onStatus: handleStatus,
          onUpdate: handleUpdate,
          onAnswer: (event) => updateMessage(assistantId, { content: event.answer }),
          onFinal: (event) => {
            updateMessage(assistantId, {
              content: event.answer,
              status: event.status,
              metrics: event.metrics,
              streaming: false,
            })
            if (!activeThreadId) setActiveThreadId(event.thread_id)
            completeAll()
            void refreshThreads()
          },
          onError: (event) => {
            updateMessage(assistantId, { error: event.detail, streaming: false })
            setStepStates((prev) => {
              const next = { ...prev }
              for (const [key, state] of Object.entries(next)) {
                if (state === 'active') next[key] = 'error'
              }
              return next
            })
          },
          onConnectionError: (error) => {
            toast.error(error.message)
            updateMessage(assistantId, { error: error.message, streaming: false })
          },
          onDone: () => {
            updateMessage(assistantId, { streaming: false })
            completeAll()
          },
        },
      })
    },
    [
      stream,
      activeThreadId,
      addMessage,
      updateMessage,
      setActiveThreadId,
      setSelectedPaper,
      refreshThreads,
      completeAll,
      handleStatus,
      handleUpdate,
    ],
  )

  return (
    <div className="flex h-screen w-full overflow-hidden bg-background">
      {/* Left navigation (desktop) */}
      <aside className="hidden w-72 shrink-0 border-r md:block">
        <Sidebar />
      </aside>

      {/* Middle chat */}
      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center gap-2 border-b px-4">
          <Sheet open={sheetOpen} onOpenChange={setSheetOpen}>
            <SheetTrigger asChild>
              <Button variant="ghost" size="icon" className="md:hidden" aria-label="Open menu">
                <Menu className="h-5 w-5" />
              </Button>
            </SheetTrigger>
            <SheetContent side="left" className="w-80 p-0">
              <SheetTitle className="sr-only">会话导航</SheetTitle>
              <Sidebar onNavigate={() => setSheetOpen(false)} />
            </SheetContent>
          </Sheet>
          <h1 className="min-w-0 flex-1 truncate text-sm font-semibold">
            {activeThreadTitle}
          </h1>
          {isStreaming && (
            <Badge variant="secondary" className="animate-pulse">
              生成中…
            </Badge>
          )}
        </header>

        <ScrollArea className="min-h-0 flex-1">
          <div className="mx-auto max-w-3xl px-4 py-6">
            <MessageList steps={steps} />
          </div>
        </ScrollArea>

        <ChatInput onSubmit={handleSubmit} onStop={abort} isStreaming={isStreaming} />
      </main>

      {/* Right paper detail panel (optional) */}
      {selectedPaper && (
        <aside className="hidden w-80 shrink-0 border-l lg:block">
          <PaperDetail onClose={() => setSelectedPaper(null)} />
        </aside>
      )}
    </div>
  )
}
