import { useState } from 'react'
import { motion } from 'framer-motion'
import { ChevronDown, FileText } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Card } from '@/components/ui/card'
import { cn } from '@/lib/utils'
import type { PaperRef } from '@/lib/paper'

interface PaperCardProps {
  paper: PaperRef
  abstract?: string
  onSelect?: (paper: PaperRef) => void
}

export function PaperCard({ paper, abstract, onSelect }: PaperCardProps) {
  const [expanded, setExpanded] = useState(false)

  return (
    <Card className="group cursor-pointer transition-colors hover:border-primary/40">
      <button
        type="button"
        className="w-full p-3 text-left"
        onClick={() => onSelect?.(paper)}
      >
        <div className="flex items-start gap-2.5">
          <FileText className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
          <div className="min-w-0 flex-1">
            <p className="text-sm font-medium leading-snug text-foreground group-hover:text-primary">
              {paper.title}
            </p>
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
              {paper.source && (
                <Badge variant="secondary" className="font-mono text-[10px]">
                  {paper.source}
                </Badge>
              )}
              {paper.year && (
                <Badge variant="outline" className="text-[10px]">
                  {paper.year}
                </Badge>
              )}
              {paper.score > 0 && (
                <span className="text-[10px] font-medium text-muted-foreground">
                  score {paper.score.toFixed(2)}
                </span>
              )}
            </div>
          </div>
        </div>
      </button>

      <div className="border-t px-3">
        <button
          type="button"
          className="flex w-full items-center justify-between py-1.5 text-xs text-muted-foreground hover:text-foreground"
          onClick={() => setExpanded((value) => !value)}
        >
          <span>摘要</span>
          <ChevronDown
            className={cn('h-3.5 w-3.5 transition-transform', expanded && 'rotate-180')}
          />
        </button>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            className="overflow-hidden pb-2"
          >
            <p className="text-xs leading-relaxed text-muted-foreground">
              {abstract ??
                '该结果未提供摘要。后端仅返回标题、来源、年份与相关性分数；完整摘要需对论文单独调用解读。'}
            </p>
          </motion.div>
        )}
      </div>
    </Card>
  )
}
