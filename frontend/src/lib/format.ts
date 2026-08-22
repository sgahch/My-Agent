/** Format a UTC timestamp ("YYYY-MM-DD HH:MM:SS") from the backend as relative time. */
export function formatRelativeTime(isoLike: string | null | undefined): string {
  if (!isoLike) return ''
  // Backend stores "YYYY-MM-DD HH:MM:SS" (UTC). Make it parseable by JS.
  const normalized = isoLike.replace(' ', 'T') + 'Z'
  const date = new Date(normalized)
  if (Number.isNaN(date.getTime())) return isoLike

  const seconds = Math.round((date.getTime() - Date.now()) / 1000)
  const abs = Math.abs(seconds)
  const formatter = new Intl.RelativeTimeFormat('en', { numeric: 'auto' })

  if (abs < 60) return formatter.format(seconds, 'second')
  if (abs < 3600) return formatter.format(Math.round(seconds / 60), 'minute')
  if (abs < 86400) return formatter.format(Math.round(seconds / 3600), 'hour')
  if (abs < 2592000) return formatter.format(Math.round(seconds / 86400), 'day')
  return formatter.format(Math.round(seconds / 2592000), 'month')
}

/** "04_Synthesizer_Final" -> "Synthesizer Final". */
export function formatMetricLabel(name: string): string {
  const withoutIndex = name.replace(/^\d+_/, '')
  return withoutIndex.replace(/_/g, ' ')
}

export function formatMetricValue(value: number): string {
  if (Number.isInteger(value)) return String(value)
  return value.toFixed(2)
}
