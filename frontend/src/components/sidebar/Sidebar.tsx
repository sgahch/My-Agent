import { useMemo, useState } from 'react'
import {
  DndContext,
  PointerSensor,
  closestCenter,
  useSensor,
  useSensors,
  type DragEndEvent,
} from '@dnd-kit/core'
import {
  SortableContext,
  arrayMove,
  useSortable,
  verticalListSortingStrategy,
} from '@dnd-kit/sortable'
import { CSS } from '@dnd-kit/utilities'
import { GripVertical, LogOut, Plus, Search, Settings } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { toast } from 'sonner'

import { Avatar, AvatarFallback } from '@/components/ui/avatar'
import { Button } from '@/components/ui/button'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuTrigger,
} from '@/components/ui/context-menu'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import { useLogout } from '@/hooks/useLogout'
import { cn } from '@/lib/utils'
import { useAuth } from '@/stores/auth'
import { useChat } from '@/stores/chat'
import { useSessionMeta } from '@/stores/sessionMeta'
import type { Thread } from '@/types/api'

interface SortableThreadItemProps {
  thread: Thread
  title: string
  active: boolean
  onSelect: () => void
  onRename: () => void
  onDelete: () => void
}

function SortableThreadItem({
  thread,
  title,
  active,
  onSelect,
  onRename,
  onDelete,
}: SortableThreadItemProps) {
  const { attributes, listeners, setNodeRef, transform, transition, isDragging } =
    useSortable({ id: thread.thread_id })
  const style = { transform: CSS.Transform.toString(transform), transition }

  return (
    <div ref={setNodeRef} style={style} className={cn(isDragging && 'opacity-50')}>
      <ContextMenu>
        <ContextMenuTrigger asChild>
          <button
            type="button"
            onClick={onSelect}
            className={cn(
              'group flex w-full items-center gap-1.5 rounded-md px-2 py-2 text-sm transition-colors',
              active
                ? 'bg-accent text-accent-foreground'
                : 'text-foreground hover:bg-accent/60',
            )}
          >
            <span
              {...attributes}
              {...listeners}
              className="shrink-0 cursor-grab text-muted-foreground opacity-60 transition-opacity hover:opacity-100 active:cursor-grabbing"
            >
              <GripVertical className="h-4 w-4" />
            </span>
            <span className="min-w-0 flex-1 truncate text-left">{title}</span>
            {thread.message_count > 0 && (
              <span className="shrink-0 text-xs text-muted-foreground">
                {thread.message_count}
              </span>
            )}
          </button>
        </ContextMenuTrigger>
        <ContextMenuContent className="w-44">
          <ContextMenuItem onClick={onRename}>重命名</ContextMenuItem>
          <ContextMenuItem
            onClick={onDelete}
            className="text-destructive focus:text-destructive"
          >
            删除
          </ContextMenuItem>
        </ContextMenuContent>
      </ContextMenu>
    </div>
  )
}

function RenameDialog({
  thread,
  onClose,
  onRename,
}: {
  thread: Thread | null
  onClose: () => void
  onRename: (id: string, title: string) => void
}) {
  return (
    <Dialog
      open={thread !== null}
      onOpenChange={(next) => {
        if (!next) onClose()
      }}
    >
      <DialogContent className="sm:max-w-sm">
        <DialogHeader>
          <DialogTitle>重命名会话</DialogTitle>
        </DialogHeader>
        <RenameForm
          key={thread?.thread_id ?? 'none'}
          thread={thread}
          onRename={(id, nextTitle) => {
            onRename(id, nextTitle)
            onClose()
          }}
        />
      </DialogContent>
    </Dialog>
  )
}

function RenameForm({
  thread,
  onRename,
}: {
  thread: Thread | null
  onRename: (id: string, title: string) => void
}) {
  const [value, setValue] = useState(thread?.title ?? '')

  if (!thread) return null
  return (
    <form
      className="flex flex-col gap-3"
      onSubmit={(event) => {
        event.preventDefault()
        const next = value.trim()
        if (next) onRename(thread.thread_id, next)
      }}
    >
      <Input
        autoFocus
        value={value}
        onChange={(event) => setValue(event.target.value)}
        placeholder="会话标题"
      />
      <div className="flex justify-end gap-2">
        <Button type="submit" size="sm">
          保存
        </Button>
      </div>
    </form>
  )
}

interface SidebarProps {
  onNavigate?: () => void
}

export function Sidebar({ onNavigate }: SidebarProps) {
  const navigate = useNavigate()
  const logout = useLogout()
  const user = useAuth((state) => state.user)

  const threads = useChat((state) => state.threads)
  const activeThreadId = useChat((state) => state.activeThreadId)
  const setActiveThreadId = useChat((state) => state.setActiveThreadId)
  const setMessages = useChat((state) => state.setMessages)
  const setSelectedPaper = useChat((state) => state.setSelectedPaper)

  const order = useSessionMeta((state) => state.order)
  const titles = useSessionMeta((state) => state.titles)
  const hidden = useSessionMeta((state) => state.hidden)
  const setOrder = useSessionMeta((state) => state.setOrder)
  const renameThread = useSessionMeta((state) => state.renameThread)
  const hideThread = useSessionMeta((state) => state.hideThread)

  const [query, setQuery] = useState('')
  const [renaming, setRenaming] = useState<Thread | null>(null)

  const sorted = useMemo(() => {
    const visible = threads.filter((thread) => !hidden.includes(thread.thread_id))
    const filtered = query
      ? visible.filter((thread) =>
          (titles[thread.thread_id] ?? thread.title)
            .toLowerCase()
            .includes(query.toLowerCase()),
        )
      : visible

    return [...filtered].sort((a, b) => {
      const indexA = order.indexOf(a.thread_id)
      const indexB = order.indexOf(b.thread_id)
      if (indexA !== -1 && indexB !== -1) return indexA - indexB
      if (indexA !== -1) return -1
      if (indexB !== -1) return 1
      return b.updated_at.localeCompare(a.updated_at)
    })
  }, [threads, hidden, titles, order, query])

  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 6 } }),
  )

  const selectThread = (id: string) => {
    setSelectedPaper(null)
    setActiveThreadId(id)
    onNavigate?.()
  }

  const startNewChat = () => {
    setSelectedPaper(null)
    setActiveThreadId(null)
    setMessages([])
    onNavigate?.()
  }

  const handleDragEnd = (event: DragEndEvent) => {
    const { active, over } = event
    if (!over || active.id === over.id) return
    const oldIndex = sorted.findIndex((thread) => thread.thread_id === active.id)
    const newIndex = sorted.findIndex((thread) => thread.thread_id === over.id)
    if (oldIndex === -1 || newIndex === -1) return
    setOrder(arrayMove(sorted, oldIndex, newIndex).map((thread) => thread.thread_id))
  }

  const handleDelete = (thread: Thread) => {
    hideThread(thread.thread_id)
    if (activeThreadId === thread.thread_id) {
      setActiveThreadId(null)
      setMessages([])
    }
    toast('会话已隐藏（仅本地，后端未提供删除接口）')
  }

  const openSettings = () => {
    navigate('/settings')
    onNavigate?.()
  }

  return (
    <TooltipProvider>
      <div className="flex h-full flex-col">
        <div className="space-y-2 p-3">
          <Button className="w-full" onClick={startNewChat}>
            <Plus className="h-4 w-4" />
            新对话
          </Button>
          <div className="relative">
            <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-muted-foreground" />
            <Input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="搜索会话…"
              className="pl-8"
            />
          </div>
        </div>

        <ScrollArea className="min-h-0 flex-1">
          <div className="space-y-0.5 px-2 pb-2">
            <DndContext
              sensors={sensors}
              collisionDetection={closestCenter}
              onDragEnd={handleDragEnd}
            >
              <SortableContext
                items={sorted.map((thread) => thread.thread_id)}
                strategy={verticalListSortingStrategy}
              >
                {sorted.map((thread) => (
                  <SortableThreadItem
                    key={thread.thread_id}
                    thread={thread}
                    title={titles[thread.thread_id] ?? thread.title}
                    active={activeThreadId === thread.thread_id}
                    onSelect={() => selectThread(thread.thread_id)}
                    onRename={() => setRenaming(thread)}
                    onDelete={() => handleDelete(thread)}
                  />
                ))}
              </SortableContext>
            </DndContext>
            {sorted.length === 0 && (
              <p className="px-2 py-6 text-center text-sm text-muted-foreground">
                {query ? '没有匹配的会话' : '暂无会话，点击“新对话”开始'}
              </p>
            )}
          </div>
        </ScrollArea>

        <div className="flex items-center gap-2 border-t p-3">
          <Avatar>
            <AvatarFallback className="bg-primary/15 text-primary">
              {(user?.username ?? 'U').slice(0, 2).toUpperCase()}
            </AvatarFallback>
          </Avatar>
          <div className="min-w-0 flex-1">
            <p className="truncate text-sm font-medium">{user?.username ?? 'User'}</p>
            <p className="truncate text-xs text-muted-foreground">
              {user?.display_name ?? user?.email ?? ''}
            </p>
          </div>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button variant="ghost" size="icon" onClick={openSettings} aria-label="Settings">
                <Settings className="h-4 w-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>设置</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button variant="ghost" size="icon" onClick={() => void logout()} aria-label="Log out">
                <LogOut className="h-4 w-4" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>退出登录</TooltipContent>
          </Tooltip>
        </div>

        <RenameDialog
          thread={renaming}
          onClose={() => setRenaming(null)}
          onRename={renameThread}
        />
      </div>
    </TooltipProvider>
  )
}
