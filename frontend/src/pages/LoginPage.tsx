import { useEffect, useState, type FormEvent } from 'react'
import { motion } from 'framer-motion'
import { Loader2, Sparkles } from 'lucide-react'
import { useNavigate } from 'react-router-dom'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { api } from '@/services/api'
import { useAuth } from '@/stores/auth'
import { cn } from '@/lib/utils'

type Mode = 'login' | 'register'

export default function LoginPage() {
  const navigate = useNavigate()
  const token = useAuth((state) => state.token)
  const setAuth = useAuth((state) => state.setAuth)

  const [mode, setMode] = useState<Mode>('login')
  const [registrationOpen, setRegistrationOpen] = useState(false)
  const [loading, setLoading] = useState(false)

  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [email, setEmail] = useState('')

  useEffect(() => {
    if (token) navigate('/chat', { replace: true })
  }, [token, navigate])

  useEffect(() => {
    api
      .checkHealth()
      .then((health) => setRegistrationOpen(health.registration_open))
      .catch(() => setRegistrationOpen(false))
  }, [])

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setLoading(true)
    try {
      const auth =
        mode === 'login'
          ? await api.login({ username, password })
          : await api.register({
              username,
              password,
              display_name: displayName.trim() || undefined,
              email: email.trim() || undefined,
            })
      setAuth(auth)
      navigate('/chat', { replace: true })
    } catch (error) {
      const message = error instanceof Error ? error.message : '请求失败'
      toast.error(message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-slate-950 bg-[radial-gradient(ellipse_at_top,_hsl(189_94%_43%/0.15),_transparent_60%)] p-4">
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
        className="w-full max-w-sm"
      >
        <Card className="border-white/10 bg-slate-900/70 shadow-2xl backdrop-blur">
          <CardHeader className="items-center text-center">
            <div className="mb-1 flex h-11 w-11 items-center justify-center rounded-xl bg-primary/15">
              <Sparkles className="h-5 w-5 text-primary" />
            </div>
            <CardTitle className="text-slate-50">DeepResearch</CardTitle>
            <CardDescription className="text-slate-400">
              登录你的研究工作区
            </CardDescription>
          </CardHeader>

          <CardContent>
            <div className="mb-4 grid grid-cols-2 gap-1 rounded-lg bg-slate-950/60 p-1">
              <button
                type="button"
                onClick={() => setMode('login')}
                className={cn(
                  'rounded-md py-1.5 text-sm font-medium transition-colors',
                  mode === 'login' ? 'bg-slate-800 text-slate-50' : 'text-slate-400',
                )}
              >
                登录
              </button>
              <button
                type="button"
                onClick={() => setMode('register')}
                disabled={!registrationOpen}
                className={cn(
                  'rounded-md py-1.5 text-sm font-medium transition-colors',
                  mode === 'register' ? 'bg-slate-800 text-slate-50' : 'text-slate-400',
                  !registrationOpen && 'cursor-not-allowed opacity-50',
                )}
              >
                注册
              </button>
            </div>

            {mode === 'register' && !registrationOpen && (
              <p className="mb-3 text-xs text-slate-500">
                注册已关闭：站点已存在账号，请使用登录。
              </p>
            )}

            <form onSubmit={handleSubmit} className="space-y-3">
              <Input
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                placeholder="用户名"
                autoComplete="username"
                required
                className="border-white/10 bg-slate-950/60 text-slate-50 placeholder:text-slate-500"
              />
              <Input
                type="password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                placeholder="密码（至少 8 位）"
                autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                required
                minLength={8}
                className="border-white/10 bg-slate-950/60 text-slate-50 placeholder:text-slate-500"
              />
              {mode === 'register' && (
                <>
                  <Input
                    value={displayName}
                    onChange={(event) => setDisplayName(event.target.value)}
                    placeholder="显示名（可选）"
                    className="border-white/10 bg-slate-950/60 text-slate-50 placeholder:text-slate-500"
                  />
                  <Input
                    type="email"
                    value={email}
                    onChange={(event) => setEmail(event.target.value)}
                    placeholder="邮箱（可选）"
                    className="border-white/10 bg-slate-950/60 text-slate-50 placeholder:text-slate-500"
                  />
                </>
              )}

              <Button
                type="submit"
                disabled={loading}
                className="w-full bg-gradient-to-r from-cyan-500 to-blue-500 font-semibold hover:from-cyan-400 hover:to-blue-400"
              >
                {loading && <Loader2 className="h-4 w-4 animate-spin" />}
                {mode === 'login' ? '登录' : '创建账号'}
              </Button>
            </form>
          </CardContent>
        </Card>
      </motion.div>
    </div>
  )
}
