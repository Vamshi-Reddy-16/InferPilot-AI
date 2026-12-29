import type { CacheStats, ChatResponse, MetricsSummary, Model, ProviderStatus, RequestRow, RouteResponse } from '../types'

const json = async <T>(path: string, options?: RequestInit): Promise<T> => {
  const response = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...(options?.headers ?? {}) } })
  if (!response.ok) throw new Error(`${response.status}: ${await response.text()}`)
  return response.json() as Promise<T>
}

export const api = {
  health: () => json<{ status: string; version: string }>('/health'),
  metrics: () => json<MetricsSummary>('/v1/metrics/summary'),
  providers: () => json<ProviderStatus[]>('/v1/providers'),
  models: () => json<Model[]>('/v1/models'),
  cache: () => json<CacheStats>('/v1/cache/stats'),
  requests: (limit = 50, offset = 0) => json<RequestRow[]>(`/v1/requests?limit=${limit}&offset=${offset}`),
  route: (payload: Record<string, unknown>) => json<RouteResponse>('/v1/route', { method: 'POST', body: JSON.stringify(payload) }),
  chat: (payload: Record<string, unknown>) => json<ChatResponse>('/v1/chat/completions', { method: 'POST', body: JSON.stringify(payload) }),
  invalidateCache: (token: string) => json<CacheStats>('/v1/cache', { method: 'DELETE', headers: { 'X-Cache-Admin-Token': token } }),
}

export async function streamChat(payload: Record<string, unknown>, onToken: (token: string) => void, signal: AbortSignal): Promise<void> {
  const response = await fetch('/v1/chat/completions', { method: 'POST', signal, headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' }, body: JSON.stringify({ ...payload, stream: true }) })
  if (!response.ok || !response.body) throw new Error(`${response.status}: ${await response.text()}`)
  const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ''
  while (true) {
    const { value, done } = await reader.read(); if (done) break
    buffer += decoder.decode(value, { stream: true })
    const events = buffer.split('\n\n'); buffer = events.pop() ?? ''
    for (const event of events) {
      const line = event.split('\n').find((item) => item.startsWith('data: ')); if (!line) continue
      const data = line.slice(6); if (data === '[DONE]') return
      try { const parsed = JSON.parse(data) as { choices?: Array<{ delta?: { content?: string } }> }; onToken(parsed.choices?.[0]?.delta?.content ?? '') } catch { /* ignore malformed event */ }
    }
  }
}
