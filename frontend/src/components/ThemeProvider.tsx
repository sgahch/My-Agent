import { useEffect, type ReactNode } from 'react'

import { useSettings } from '@/stores/settings'

export function ThemeProvider({ children }: { children: ReactNode }) {
  const theme = useSettings((state) => state.theme)

  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)')

    const apply = () => {
      const isDark = theme === 'dark' || (theme === 'system' && media.matches)
      document.documentElement.classList.toggle('dark', isDark)
    }

    apply()
    media.addEventListener('change', apply)
    return () => media.removeEventListener('change', apply)
  }, [theme])

  return <>{children}</>
}
