import { useEffect, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter'
import { oneDark, oneLight } from 'react-syntax-highlighter/dist/esm/styles/prism'
import rehypeKatex from 'rehype-katex'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'

import { cn } from '@/lib/utils'
import { useSettings } from '@/stores/settings'

function useIsDark(): boolean {
  const theme = useSettings((state) => state.theme)
  const [isDark, setIsDark] = useState(() =>
    typeof document !== 'undefined'
      ? document.documentElement.classList.contains('dark')
      : false,
  )

  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')
    const apply = () => setIsDark(theme === 'dark' || (theme === 'system' && media.matches))
    apply()
    media.addEventListener('change', apply)
    return () => media.removeEventListener('change', apply)
  }, [theme])

  return isDark
}

interface MarkdownProps {
  children: string
}

export function Markdown({ children }: MarkdownProps) {
  const isDark = useIsDark()

  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex]}
      components={{
        // Render block code via the code component (with a language class); we
        // drop the wrapping <pre> to avoid a <div> nested inside <pre>.
        pre: ({ children }) => <>{children}</>,
        code({ className, children, node: _node, ...rest }) {
          const match = /language-(\w+)/.exec(className ?? '')
          const text = String(children).replace(/\n$/, '')
          const isBlock = Boolean(match) || text.includes('\n')

          if (isBlock) {
            return (
              <SyntaxHighlighter
                style={isDark ? oneDark : oneLight}
                language={match?.[1] ?? 'text'}
                PreTag="div"
                customStyle={{
                  margin: 0,
                  borderRadius: '0.5rem',
                  fontSize: '0.8rem',
                  background: 'transparent',
                }}
              >
                {text}
              </SyntaxHighlighter>
            )
          }

          return (
            <code
              className={cn(
                'rounded bg-muted px-1.5 py-0.5 font-mono text-[0.85em] text-foreground',
                className,
              )}
              {...rest}
            >
              {children}
            </code>
          )
        },
      }}
    >
      {children}
    </ReactMarkdown>
  )
}
