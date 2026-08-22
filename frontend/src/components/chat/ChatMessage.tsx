import { useMemo } from 'react'
import { motion } from 'framer-motion'
import { AlertCircle } from 'lucide-react'

import { Markdown } from '@/components/markdown/Markdown'
import { PaperCard } from '@/components/papers/PaperCard'
import { StreamingText } from '@/components/chat/StreamingText'
import { ThinkingSteps, type AgentStep } from '@/components/chat/ThinkingSteps'
import { formatMetricLabel, formatMetricValue } from '@/lib/format'
import { parsePaperReferences } from '@/lib/paper'
import { useChat, type UIMessage } from '@/stores/chat'

function MetricsFooter({ metrics }: { metrics: Record<string, number> }) {
  const entries = Object.entries(metrics)
  if (entries.length === 0) return null
  return (
    <div className="mt-3 flex flex-wrap gap-2">
      {entries.map(([key, value]) => (
        <div
          key={key}
          className="rounded-md border bg-muted/40 px-2 py-1 text-[11px] text-muted-foreground"
        >
          <span className="font-medium text-foreground">{formatMetricLabel(key)}</span>{' '}
          <span className="font-mono">{formatMetricValue(value)}s</span>
        </div>
      ))}
    </div>
  )
}

interface ChatMessageProps {
  message: UIMessage
  steps?: AgentStep[]
}

export function ChatMessage({ message, steps }: ChatMessageProps) {
  const setSelectedPaper = useChat((state) => state.setSelectedPaper)
  const isUser = message.role === 'user'

  const papers = useMemo(
    () => (message.streaming ? [] : parsePaperReferences(message.content)),
    [message.streaming, message.content],
  )

  if (isUser) {
    return (
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.2 }}
        className="flex justify-end"
      >
        <div className="max-w-[85%] rounded-2xl rounded-br-md bg-primary/10 px-4 py-2.5 text-sm leading-relaxed">
          <p className="whitespace-pre-wrap break-words">{message.content}</p>
        </div>
      </motion.div>
    )
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="flex flex-col"
    >
      {steps && steps.length > 0 && <ThinkingSteps steps={steps} />}

      {message.error ? (
        <div className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 p-3 text-sm text-destructive">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span className="break-words">{message.error}</span>
        </div>
      ) : (
        <div className="prose prose-slate dark:prose-invert max-w-none text-sm leading-relaxed">
          {message.streaming ? (
            <StreamingText text={message.content} />
          ) : (
            <Markdown>{message.content}</Markdown>
          )}
        </div>
      )}

      {papers.length > 0 && (
        <div className="mt-3 space-y-2">
          <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
            相关论文
          </p>
          {papers.map((paper, index) => (
            <PaperCard key={`${paper.title}-${index}`} paper={paper} onSelect={setSelectedPaper} />
          ))}
        </div>
      )}

      {!message.streaming && message.metrics && (
        <MetricsFooter metrics={message.metrics} />
      )}
    </motion.div>
  )
}
