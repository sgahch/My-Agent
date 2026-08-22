// The synthesizer answers embed search results in two textual formats (see
// SEARCH_RESULT_PATTERN / FORMATTED_RESULT_PATTERN in the backend agent.py).
// We parse them so the frontend can render citation cards instead of raw lines.

export interface PaperRef {
  title: string
  source: string
  year: string
  score: number
}

const SEARCH_RESULT_RE =
  /^\d+\.\s+(?<title>.*?)\s+\|\s+source=(?<source>[^|]+)\s+\|\s+year=(?<year>[^|]+)\s+\|\s+score=(?<score>[0-9.]+)/gm

const FORMATTED_RESULT_RE =
  /^\d+\.\s+(?<title>.*?)\s+\((?<year>[^,]+),\s+source:\s+(?<source>[^,]+),\s+score:\s+(?<score>[0-9.]+)\)/gm

function toNumber(raw: string): number {
  const value = Number.parseFloat(raw)
  return Number.isFinite(value) ? value : 0
}

export function parsePaperReferences(text: string): PaperRef[] {
  const results: PaperRef[] = []
  const seen = new Set<string>()

  const push = (match: RegExpExecArray) => {
    const title = (match.groups?.title ?? '').trim()
    const source = (match.groups?.source ?? '').trim()
    const year = (match.groups?.year ?? '').trim()
    const score = toNumber(match.groups?.score ?? '0')
    if (!title) return
    const key = `${title}|${source}|${year}`
    if (seen.has(key)) return
    seen.add(key)
    results.push({ title, source, year, score })
  }

  for (const match of text.matchAll(SEARCH_RESULT_RE)) push(match)
  if (results.length) return results
  for (const match of text.matchAll(FORMATTED_RESULT_RE)) push(match)
  return results
}
