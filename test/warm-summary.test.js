import { describe, expect, it } from 'vitest'
import { createWarmSummary } from '../src/warm-summary.js'
import { apply } from '../src/index.js'

const msg = (id, chars = 35, role = 'user') => ({ id, role, content: [{ type: 'text', text: 'x'.repeat(chars) }] })
const instruction = { role: 'user', content: [{ type: 'text', text: 'summarize' }] }
const route = { provider: 'pin', model: 'm' }
const stop = { type: 'finish', reason: { kind: 'stop' } }
const usage = (inputTokens, cacheReadTokens) => ({ type: 'usage', usage: { inputTokens, cacheReadTokens, outputTokens: 5 } })
/** A session whose chat holds these messages, in the shape each dsh version has. */
const session = (messages, { effort = 'high', header = route, old = false } = {}) => {
  const events = messages.map((m) => (m.role === 'user' ? { type: 'user/message', data: m } : { type: 'tool/result', data: { message: m } }))
  return { requestHeader: () => ({ config: { ...header, reasoningEffort: effort } }), surface: { nodes: events.map((_, i) => i) }, ...(old ? { events } : { eventAt: (i) => events[i] }) }
}
const chat = ['s', 'u1', 't1', 'u2', 't2'].map((id) => msg(id, 35, id.startsWith('t') ? 'tool' : 'user'))

function setup({ messages = chat, current = messages, window = 32768, request = {}, chunks = [usage(100), stop], ...rest } = {}) {
  const s = session(current, rest)
  const warm = createWarmSummary({ sessionOf: (id) => (id === 's1' ? s : undefined), windowOf: async () => window })
  const answered = { ...route, sessionId: 's1', messages, ...request }
  for (const c of chunks) warm.remember(answered, c)
  const summary = (extra = {}) => ({ ...route, sessionId: 's1', purpose: 'compaction', maxTokens: 8192, messages: [...messages.slice(0, 3), instruction], ...extra })
  return { warm, summary, run: async (extra) => { const o = summary(extra); await warm.warm(o); return o } }
}
const dshOwn = [...chat.slice(0, 3), instruction]

describe('warm summary', () => {
  for (const old of [false, true]) {
    it(`sends the last answered request with the chat's effort and dsh's instruction (${old ? 'dsh 0.1' : 'dsh 0.2 and later'})`, async () => {
      const o = await setup({ old }).run()
      expect(o.messages).toEqual([...chat, instruction])
      expect(o.reasoningEffort).toBe('high')
      expect(o.maxTokens).toBe(8192)
    })
  }
  it('sends the long version of a tool result that dsh has just shortened', async () => {
    const shortened = chat.map((m) => (m.id === 't1' ? msg('t1', 5, 'tool') : m))
    const o = await setup({ current: shortened }).run({ messages: [...shortened.slice(0, 3), instruction] })
    expect(o.messages[2]).toBe(chat[2])
    const long = [chat[0], chat[1], msg('t1', 9000, 'tool'), msg('u2', 2000)]
    const cut = long.map((m) => (m.id === 't1' ? msg('t1', 500, 'tool') : m))
    expect((await setup({ messages: long, current: cut }).run({ messages: [...cut.slice(0, 3), instruction] })).messages.length).toBe(5)
  })
  it('keeps an effort the caller chose, and sets none when the chat has none', async () => {
    expect((await setup().run({ reasoningEffort: 'low' })).reasoningEffort).toBe('low')
    expect('reasoningEffort' in await setup({ effort: undefined, header: route }).run()).toBe(true)
    const s = createWarmSummary({ sessionOf: () => ({ requestHeader: () => ({ config: route }) }), windowOf: async () => 1000 })
    const o = { ...route, sessionId: 's1', messages: dshOwn }
    await s.warm(o)
    expect('reasoningEffort' in o).toBe(false)
  })
  it('only matches the effort when no request was answered yet, as after a restart', async () => {
    for (const chunks of [[], [usage(100), { type: 'finish', reason: { kind: 'error' } }], [{ type: 'finish', reason: { kind: 'aborted' } }]]) {
      const o = await setup({ chunks }).run()
      expect(o.messages).toEqual(dshOwn)
      expect(o.reasoningEffort).toBe('high')
    }
  })
  it('does not remember titles, reviews or summaries', async () => {
    expect((await setup({ request: { purpose: 'session-title' } }).run()).messages).toEqual(dshOwn)
  })
  it('changes nothing when another model writes the summary', async () => {
    const o = await setup().run({ model: 'small' })
    expect(o.messages).toEqual(dshOwn)
    expect(o.reasoningEffort).toBeUndefined()
  })
  it('keeps dsh\'s messages when the chat was compacted since that request', async () => {
    const own = [chat[0], msg('checkpoint'), instruction]
    expect((await setup({ current: [chat[0], msg('checkpoint'), chat[4]] }).run({ messages: own })).messages).toEqual(own)
  })
  it('does not bring back messages the user rewound', async () => {
    expect((await setup({ current: chat.slice(0, 4) }).run()).messages).toEqual(dshOwn)
  })
  it('keeps dsh\'s messages when the whole chat would leave too little room for the summary', async () => {
    const messages = [...chat.slice(0, 2), msg('t1', 35000, 'tool'), ...chat.slice(3)]   // about 10,040 tokens
    const at = async (window, maxTokens, chunks) => (await setup({ messages, window, chunks }).run({ maxTokens })).messages.length === 6
    expect(await at(10040 + 4096 + 8192 + 20, 8192)).toBe(true)
    expect(await at(10040 + 4096 + 8192 - 20, 8192)).toBe(false)
    expect(await at(10040 + 4096 + 16384 + 20, 65536, [stop])).toBe(true)      // 16K is enough for a summary
    expect(await at(40000, 8192, [usage(20000, 8000), stop])).toBe(false)     // the server counted more than the estimate
    expect(await at(NaN, 8192)).toBe(false)
  })
  it('keeps dsh\'s messages when they are less than half of the chat', async () => {
    const recent = (chars) => [msg('s', 90000, 'system'), msg('u1', 1000), msg('t1', 1000, 'tool'), msg('u2', chars)]
    const at = async (chars) => (await setup({ messages: recent(chars), window: 200000 }).run()).messages.length
    expect(await at(1900)).toBe(5)
    expect(await at(2100)).toBe(4)
  })
  it('counts tools and images towards the room', async () => {
    const image = [...chat.slice(0, 4), { id: 't2', role: 'tool', content: [{ type: 'image' }] }]
    expect((await setup({ messages: image, window: 4096 + 8192 + 1000 }).run()).messages.length).toBe(4)
    expect((await setup({ window: 4096 + 8192 + 1000 }).run({ tools: [{ name: 'a', description: 'x'.repeat(3500) }] })).messages.length).toBe(4)
    expect((await setup({ window: 4096 + 8192 + 1000 }).run()).messages.length).toBe(6)
  })
  it('never throws, on a frozen request or an unreadable session', async () => {
    const { warm, summary } = setup()
    await expect(warm.warm(Object.freeze(summary()))).resolves.toBeUndefined()
    await expect(warm.warm({ ...summary(), sessionId: 'unknown' })).resolves.toBeUndefined()
    await expect(warm.warm({})).resolves.toBeUndefined()
  })
  it('leaves the summaries of a session to dsh once an edited one did not work', async () => {
    const error = (code) => ({ kind: 'error', failure: { code } })
    const bad = [[{ kind: 'max-tokens' }, true], [{ kind: 'tool-calls' }, true], [error('CONTEXT_WINDOW_EXCEEDED'), false], [error('SERVER'), false], [error('IMAGE_OFFLOAD_REQUIRED'), false], [{ kind: 'stop' }, false]]
    for (const chunks of [undefined, []]) {   // the longer messages, or only the effort
      for (const [reason, wrote] of [...bad, [{ kind: 'stop' }, true], [{ kind: 'aborted' }, false]]) {
        const { warm, run } = setup({ chunks })
        warm.onEnd(await run(), reason, wrote)
        const o = await run()
        const works = reason.kind === 'aborted' || (reason.kind === 'stop' && wrote)
        expect(o.reasoningEffort, JSON.stringify([reason, wrote])).toBe(works ? 'high' : undefined)
        if (!works) expect(o.messages).toEqual(dshOwn)
      }
    }
  })
  it('leaves the summary to dsh when the server just said the context is full, because a failure there ends the turn', async () => {
    const { warm, run } = setup()
    const next = { ...route, sessionId: 's1', messages: chat }
    warm.remember(next, { type: 'finish', reason: { kind: 'error', failure: { code: 'CONTEXT_WINDOW_EXCEEDED' } } })
    const o = await run()
    expect(o.messages).toEqual(dshOwn)
    expect(o.reasoningEffort).toBeUndefined()
    warm.remember(next, stop)
    expect((await run()).messages.length).toBe(6)
  })
  it('ignores a failure of a request it did not edit', async () => {
    const { warm, run, summary } = setup()
    warm.onEnd(summary(), { kind: 'max-tokens' }, true)
    expect((await run()).messages.length).toBe(6)
  })
  it('forgets a closed session', async () => {
    const { warm, run } = setup()
    warm.forget('s1')
    expect((await run()).messages).toEqual(dshOwn)
  })
})

describe('warm summary in the plugin', () => {
  function plugin(config, chunks = [usage(100), { type: 'text-delta', index: 0, text: 'ok' }, stop]) {
    const listeners = {}
    const s = session(chat)
    const ctx = {
      on: (n, fn) => { (listeners[n] ??= []).push(fn) }, effect: () => {}, get: (n) => (n === 'sessions' ? { get: () => s } : undefined),
      logger: { info: () => {}, warn: () => {}, exporter: () => {} }, commands: { register: () => {} }, tokenMeter: {},
      llm: { resolveModelInfo: async () => ({ context: { contextWindow: 32768 } }) },
    }
    apply(ctx, { checkCompactionConfig: false, ...config })
    return async (options) => { for await (const c of listeners['llm/stream'][0](options, async function* () { yield* chunks })) void c; return options }
  }
  for (const pauseFailedCompaction of [true, false]) {
    it(`edits the summary request, with the pause ${pauseFailedCompaction ? 'on' : 'off'}`, async () => {
      const send = plugin({ pauseFailedCompaction })
      await send({ ...route, sessionId: 's1', messages: chat })
      const o = await send({ ...route, sessionId: 's1', purpose: 'compaction', maxTokens: 8192, messages: [...dshOwn] })
      expect(o.messages).toEqual([...chat, instruction])
      expect(o.reasoningEffort).toBe('high')
    })
  }
  for (const [what, chunk] of [['only reasoning', { type: 'reasoning-delta', index: 0, text: 'hm' }], ['only blank text', { type: 'text-delta', index: 0, text: '\n\n' }]]) it(`goes back to dsh after a summary with ${what} in it`, async () => {
    const send = plugin({}, [chunk, stop])
    for (const expected of ['high', undefined]) {
      const o = await send({ ...route, sessionId: 's1', purpose: 'compaction', maxTokens: 8192, messages: [...dshOwn] })
      expect(o.reasoningEffort).toBe(expected)
    }
  })
  it('can be turned off', async () => {
    const send = plugin({ reuseCacheForSummaries: false })
    await send({ ...route, sessionId: 's1', messages: chat })
    const o = await send({ ...route, sessionId: 's1', purpose: 'compaction', maxTokens: 8192, messages: [...dshOwn] })
    expect(o.messages).toEqual(dshOwn)
    expect(o.reasoningEffort).toBeUndefined()
  })
})
