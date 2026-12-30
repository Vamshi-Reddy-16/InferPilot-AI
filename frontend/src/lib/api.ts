import type { BenchmarkReport, CacheStats, ChatResponse, MetricsSummary, MlStatus, Model, ProviderStatus, RequestRow, RouteResponse, TimeBucket } from '../types'

let apiKey: string | null = typeof window !== 'undefined' ? window.sessionStorage.getItem('inferpilot_api_key') : null

export const auth = {
  get: () => apiKey,
  set: (value: string) => { apiKey = value.trim(); window.sessionStorage.setItem('inferpilot_api_key', apiKey) },
  clear: () => { apiKey = null; window.sessionStorage.removeItem('inferpilot_api_key') },
}

const json = async <T>(path: string, options?: RequestInit): Promise<T> => {
  const response = await fetch(path, { ...options, headers: { 'Content-Type': 'application/json', ...(apiKey ? { 'X-API-Key': apiKey } : {}), ...(options?.headers ?? {}) } })
  if (!response.ok) throw new Error(`${response.status}: ${await response.text()}`)
  return response.json() as Promise<T>
}

export const api = {
  health: () => json<{ status: string; version: string }>('/health'),
  metrics: () => json<MetricsSummary>('/v1/metrics/summary'),
  timeseries: () => json<TimeBucket[]>('/v1/metrics/timeseries?hours=24&bucket_minutes=60'),
  providers: () => json<ProviderStatus[]>('/v1/providers'),
  models: () => json<Model[]>('/v1/models'),
  cache: () => json<CacheStats>('/v1/cache/stats'),
  requests: (limit = 50, offset = 0) => json<RequestRow[]>(`/v1/requests?limit=${limit}&offset=${offset}`),
  reports: () => json<BenchmarkReport[]>('/v1/benchmarks/reports'),
  mlStatus: () => json<MlStatus>('/v1/ml/status'),
  route: (payload: Record<string, unknown>) => json<RouteResponse>('/v1/route', { method: 'POST', body: JSON.stringify(payload) }),
  chat: (payload: Record<string, unknown>) => json<ChatResponse>('/v1/chat/completions', { method: 'POST', body: JSON.stringify(payload) }),
  invalidateCache: (token: string) => json<CacheStats>('/v1/cache', { method: 'DELETE', headers: { 'X-Cache-Admin-Token': token } }),
}

export async function streamChat(payload: Record<string, unknown>, onToken: (token: string) => void, signal: AbortSignal): Promise<void> {
  const response = await fetch('/v1/chat/completions', { method: 'POST', signal, headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream', ...(apiKey ? { 'X-API-Key': apiKey } : {}) }, body: JSON.stringify({ ...payload, stream: true }) })
  if (!response.ok || !response.body) throw new Error(`${response.status}: ${await response.text()}`)
  const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ''
  while (true) {
    const { value, done } = await reader.read(); if (done) break
    buffer += decoder.decode(value, { stream: true })
    const events = buffer.split('\n\n'); buffer = events.pop() ?? ''
    for (const event of events) {
      const line = event.split('\n').find((item) => item.startsWith('data: ')); if (!line) continue
      const data = line.slice(6); if (data === '[DONE]') return
      let parsed: { choices?: Array<{ delta?: { content?: string } }>; error?: { code?: string; message?: string } }
      try {
        parsed = JSON.parse(data) as {
          choices?: Array<{ delta?: { content?: string } }>
          error?: { code?: string; message?: string }
        }
      } catch {
        continue
      }
      if (parsed.error) {
        throw new Error(`${parsed.error.code ?? 'provider'}: ${parsed.error.message ?? 'stream failed'}`)
      }
      onToken(parsed.choices?.[0]?.delta?.content ?? '')
    }
  }
}
