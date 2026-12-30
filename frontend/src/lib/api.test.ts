import { describe, expect, it, vi } from 'vitest'
import { normalizeMetrics, streamChat } from './api'

describe('streamChat', () => {
  it('normalizes direct and wrapped telemetry responses without inventing empty metrics', () => {
    expect(normalizeMetrics({ data: { requests: 0, successes: 0, failures: 0, success_rate: null, average_latency_ms: null, total_estimated_cost_usd: 0, attempts: 0 } })).toMatchObject({ requests: 0, empty: true, success_rate: null, average_latency_ms: null, total_estimated_cost_usd: 0 })
    expect(normalizeMetrics({ requests: 4, successful_requests: 3, failed_requests: 1, avg_latency_ms: 120, estimated_cost_usd: 0.01, provider_attempts: 5 })).toMatchObject({ requests: 4, successes: 3, failures: 1, average_latency_ms: 120, total_estimated_cost_usd: 0.01, attempts: 5, empty: false })
  })

  it('delivers SSE text deltas and ignores malformed events', async () => {
    const chunks = [
      new TextEncoder().encode('data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'),
      new TextEncoder().encode('data: not-json\n\ndata: {"choices":[{"delta":{"content":" world"}}]}\n\ndata: [DONE]\n\n'),
    ]
    const response = new Response(new ReadableStream({
      pull(controller) {
        const chunk = chunks.shift()
        if (chunk) controller.enqueue(chunk)
        else controller.close()
      },
    }), { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response))
    const tokens: string[] = []

    await streamChat({ messages: [{ role: 'user', content: 'hi' }] }, (token) => tokens.push(token), new AbortController().signal)

    expect(tokens).toEqual(['hello', ' world'])
    vi.unstubAllGlobals()
  })

  it('surfaces non-success responses', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('quota exhausted', { status: 429 })))
    await expect(streamChat({}, () => undefined, new AbortController().signal)).rejects.toThrow('429: quota exhausted')
    vi.unstubAllGlobals()
  })

  it('surfaces sanitized SSE error events', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(
      'data: {"error":{"code":"provider","message":"provider request failed"}}\n\ndata: [DONE]\n\n',
      { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
    )))
    await expect(streamChat({}, () => undefined, new AbortController().signal)).rejects.toThrow(
      'provider: provider request failed',
    )
    vi.unstubAllGlobals()
  })
})
