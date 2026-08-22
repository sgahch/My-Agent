import { Check, Circle, Loader2, X } from 'lucide-react'

import { cn } from '@/lib/utils'

export type StepState = 'pending' | 'active' | 'complete' | 'error'

export interface AgentStep {
  key: string
  label: string
  state: StepState
}

// Canonical order of the backend LangGraph nodes plus the preflight stage
// (see agent.py: memory_router -> planner -> executor -> tools -> observer ->
// synthesizer -> memory_writer). Chitchat/clarify runs only preflight + final.
export const AGENT_STAGES: AgentStep[] = [
  { key: 'preflight', label: 'Preflight', state: 'pending' },
  { key: 'memory_router', label: 'Memory', state: 'pending' },
  { key: 'planner', label: 'Planner', state: 'pending' },
  { key: 'executor', label: 'Executor', state: 'pending' },
  { key: 'tools', label: 'Tools', state: 'pending' },
  { key: 'observer', label: 'Observer', state: 'pending' },
  { key: 'synthesizer', label: 'Synthesize', state: 'pending' },
  { key: 'memory_writer', label: 'Store', state: 'pending' },
]

function StatusIcon({ state }: { state: StepState }) {
  switch (state) {
    case 'complete':
      return <Check className="h-3 w-3" />
    case 'active':
      return <Loader2 className="h-3 w-3 animate-spin" />
    case 'error':
      return <X className="h-3 w-3" />
    default:
      return <Circle className="h-3 w-3" />
  }
}

interface ThinkingStepsProps {
  steps: AgentStep[]
}

export function ThinkingSteps({ steps }: ThinkingStepsProps) {
  return (
    <div className="flex items-center gap-0.5 overflow-x-auto pb-1">
      {steps.map((step, index) => (
        <div key={step.key} className="flex shrink-0 items-center">
          {index > 0 && (
            <div
              className={cn(
                'h-px w-4',
                step.state !== 'pending' ? 'bg-primary' : 'bg-border',
              )}
            />
          )}
          <div
            className={cn(
              'flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium',
              step.state === 'complete' && 'bg-primary/10 text-primary',
              step.state === 'active' && 'bg-primary/15 text-primary',
              step.state === 'error' && 'bg-destructive/10 text-destructive',
              step.state === 'pending' && 'bg-muted text-muted-foreground',
            )}
          >
            <StatusIcon state={step.state} />
            <span>{step.label}</span>
          </div>
        </div>
      ))}
    </div>
  )
}
