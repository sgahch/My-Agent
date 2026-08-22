import { useEffect, useRef, useState } from 'react'

import { Markdown } from '@/components/markdown/Markdown'

interface StreamingTextProps {
  text: string
  intervalMs?: number
  charsPerTick?: number
}

/**
 * Typewriter reveal over the incoming SSE text. `text` keeps growing from the
 * backend; we lag behind by revealing a few characters per tick so the answer
 * appears to be typed. On completion the parent swaps to a full <Markdown>.
 */
export function StreamingText({
  text,
  intervalMs = 16,
  charsPerTick = 3,
}: StreamingTextProps) {
  const [count, setCount] = useState(0)
  const targetRef = useRef(0)
  targetRef.current = text.length

  useEffect(() => {
    const id = setInterval(() => {
      setCount((current) => {
        const target = targetRef.current
        if (current >= target) return current
        return Math.min(current + charsPerTick, target)
      })
    }, intervalMs)
    return () => clearInterval(id)
  }, [intervalMs, charsPerTick])

  return <Markdown>{text.slice(0, count)}</Markdown>
}
