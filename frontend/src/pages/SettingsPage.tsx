import { ArrowLeft, LogOut } from 'lucide-react'
import { useNavigate } from 'react-router-dom'

import { Button } from '@/components/ui/button'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { useLogout } from '@/hooks/useLogout'
import { useAuth } from '@/stores/auth'
import { AVAILABLE_MODELS, useSettings, type Theme } from '@/stores/settings'

const THEME_OPTIONS: { value: Theme; label: string }[] = [
  { value: 'system', label: '跟随系统' },
  { value: 'light', label: '浅色' },
  { value: 'dark', label: '深色' },
]

export default function SettingsPage() {
  const navigate = useNavigate()
  const logout = useLogout()
  const user = useAuth((state) => state.user)
  const theme = useSettings((state) => state.theme)
  const setTheme = useSettings((state) => state.setTheme)
  const model = useSettings((state) => state.model)
  const setModel = useSettings((state) => state.setModel)

  return (
    <div className="min-h-screen bg-background">
      <header className="flex h-14 items-center gap-2 border-b px-4">
        <Button variant="ghost" size="icon" onClick={() => navigate('/chat')} aria-label="Back">
          <ArrowLeft className="h-5 w-5" />
        </Button>
        <h1 className="text-sm font-semibold">设置</h1>
        <div className="flex-1" />
        <Button variant="ghost" size="sm" onClick={() => void logout()}>
          <LogOut className="h-4 w-4" />
          退出登录
        </Button>
      </header>

      <main className="mx-auto max-w-2xl space-y-6 p-6">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">账户</CardTitle>
            <CardDescription>当前登录的账户信息</CardDescription>
          </CardHeader>
          <CardContent className="space-y-1 text-sm">
            <p>
              用户名：<span className="font-medium">{user?.username ?? '—'}</span>
            </p>
            {user?.display_name && <p>显示名：{user.display_name}</p>}
            {user?.email && <p>邮箱：{user.email}</p>}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">外观</CardTitle>
            <CardDescription>主题偏好会保存在本地，并感知系统设置</CardDescription>
          </CardHeader>
          <CardContent>
            <Select
              value={theme}
              onValueChange={(value) => setTheme(value as Theme)}
            >
              <SelectTrigger className="w-full">
                <SelectValue placeholder="选择主题" />
              </SelectTrigger>
              <SelectContent>
                {THEME_OPTIONS.map((option) => (
                  <SelectItem key={option.value} value={option.value}>
                    {option.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">模型</CardTitle>
            <CardDescription>
              模型选择仅为客户端偏好。后端实际使用的 planner/synthesizer 模型由服务端环境变量（
              <code className="font-mono text-xs">OPENAI_MODEL</code> 等）决定，无法在运行时切换。
            </CardDescription>
          </CardHeader>
          <CardContent>
            <Select value={model} onValueChange={setModel}>
              <SelectTrigger className="w-full">
                <SelectValue placeholder="选择模型" />
              </SelectTrigger>
              <SelectContent>
                {AVAILABLE_MODELS.map((option) => (
                  <SelectItem key={option.value} value={option.value}>
                    {option.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </CardContent>
        </Card>
      </main>
    </div>
  )
}
