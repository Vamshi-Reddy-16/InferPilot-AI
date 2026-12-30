import { describe, expect, it, vi } from 'vitest'
import { streamChat } from './api'

describe('streamChat', () => {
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
