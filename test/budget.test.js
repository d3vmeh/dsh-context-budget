import { describe, expect, it, vi } from 'vitest'
import { pauseAdvice } from '../src/pause.js'
import {
  Config, RateMeter, apply, compactCostMs, evaluate, routedTarget, selectRange, validateConfig,
} from '../src/index.js'

function fakeCtx(measurement = { totalTokens: 0, nodes: [] }) {
  const listeners = {}
  const commands = []
  const disposers = []
  const services = {}
  const ctx = {
    get: (key) => services[key],
    on: (event, cb) => { listeners[event] = cb },
    effect: (setup) => { disposers.push(setup()) },
    logger: { info: vi.fn(), warn: vi.fn(), exporter: vi.fn() },
    tokenMeter: { measure: vi.fn(() => measurement) },
    commands: { register: vi.fn((def) => { commands.push(def) }) },
  }
  return { ctx, services, listeners, commands, measurement, dispose: () => { for (const d of disposers.splice(0)) d?.() } }
}

function fakeAgent({ provider = 'p', id = 'session-abcdef1234', nodes = [1], compaction = { compactRegion: vi.fn(async () => ({ shadowedSeqs: [1], shadowedTokenCount: 5 })) } } = {}) {
  return {
    id,
    session: {
      requestHeader: () => ({ config: { provider, model: 'm' } }),
      surface: { nodes, replaceGeneration: 0 },
    },
    ctx: { get: (key) => (key === 'compaction' ? compaction ?? undefined : undefined) },
    compaction,
  }
}

/** Run the llm/stream listener over `chunks`, advancing fake time by `firstChunkAfterMs` before the first chunk. */
async function stream(listener, options, chunks, firstChunkAfterMs, now) {
  async function* next() {
    for (const [i, chunk] of chunks.entries()) {
      if (i === 0) now.t += firstChunkAfterMs
      yield chunk
    }
  }
  const out = []
  for await (const c of listener(options, next)) out.push(c)
  return out
}

const usage = (inputTokens, cacheReadTokens) => ({ type: 'usage', usage: { inputTokens, outputTokens: 1, cacheReadTokens } })
const finish = { type: 'finish', reason: { kind: 'stop' } }
const setup = (providers, measurement, balanced = () => true) => {
  const f = fakeCtx(measurement)
  const now = { t: 1000 }
  apply(f.ctx, { providers }, { now: () => now.t, balanced })
  return { ...f, now, streamL: f.listeners['llm/stream'], stepL: f.listeners['agent/pre-step'] }
}
const textOf = async (command, agent) => (await command.handler({ agent, rawInput: '' })).text
const next = vi.fn(async () => ({ kind: 'enter', messages: [] }))
const signal = () => new AbortController().signal

describe('RateMeter', () => {
  it('ignores small samples and averages the rest as tokens per ms', () => {
    const m = new RateMeter(3)
    expect(m.add(500, 1000)).toBe(false)
    expect(m.rate).toBeUndefined()
    expect(m.add(4000, 2000)).toBe(true)
    expect(m.add(2000, 2000)).toBe(true)
    expect(m.rate).toBeCloseTo(6000 / 4000)
    expect(m.count).toBe(2)
  })

  it('drops the oldest sample past the ring size', () => {
    const m = new RateMeter(2)
    m.add(1000, 1000); m.add(2000, 1000); m.add(3000, 1000)
    expect(m.count).toBe(2)
    expect(m.rate).toBeCloseTo(5000 / 2000)
  })
})

describe('evaluate', () => {
  const cfg = { hardCeilingTokens: 100, maxTtftMs: 1000, maxColdPrefillMs: 5000 }
  it('is quiet when nothing trips', () => {
    expect(evaluate(cfg, 100, 1000, 1)).toBeUndefined()
  })
  it('reports the ceiling first', () => {
    expect(evaluate(cfg, 101, 5000, 0.001).check).toBe('ceiling')
  })
  it('reports observed ttft', () => {
    expect(evaluate(cfg, 50, 1001, undefined).check).toBe('observed')
  })
  it('reports predicted cold prefill only with a rate', () => {
    expect(evaluate(cfg, 50, undefined, undefined)).toBeUndefined()
    expect(evaluate(cfg, 50, undefined, 0.001).check).toBe('predicted')
  })
  it('skips unconfigured checks', () => {
    expect(evaluate({ maxTtftMs: 1000 }, 1e9, undefined, 0.0001)).toBeUndefined()
  })
})

describe('compactCostMs', () => {
  it('is (total + retain) / rate, undefined without a rate', () => {
    expect(compactCostMs(100000, 16000, 0.068)).toBeCloseTo(116000 / 0.068)
    expect(compactCostMs(100000, 16000, undefined)).toBeUndefined()
  })
})

describe('routedTarget', () => {
  it('reads the session request header', () => {
    expect(routedTarget({ requestHeader: () => ({ config: { provider: 'b', model: 'm2' } }) })).toEqual({ provider: 'b', model: 'm2' })
    expect(routedTarget({ requestHeader: () => undefined })).toBeUndefined()
    expect(routedTarget({ requestHeader: () => ({ config: { provider: '', model: 'm' } }) })).toBeUndefined()
  })
})

describe('selectRange', () => {
  const nodes = [1, 2, 3, 4, 5, 6].map((seq) => ({ seq, tokens: 10 }))
  const session = { surface: { nodes: [1, 2, 3, 4, 5, 6] } }
  it('keeps the tail and backs up to a balanced boundary', () => {
    const balanced = (s, seq) => seq !== 4
    expect(selectRange(session, { nodes }, 25, balanced)).toEqual({ start: 1, end: 2 })
  })
  it('leaves the system message at the head out of the range (dsh 0.2.2 and 0.3.0 protect it)', () => {
    const eventAt = (seq) => ({ seq, type: seq === 1 ? 'system/message' : 'user/message' })
    const withHead = { ...session, eventAt }
    expect(selectRange(withHead, { nodes }, 25, () => true)).toEqual({ start: 2, end: 3 })
    expect(selectRange(withHead, { nodes }, 50, () => true)).toBeNull()                     // only the system message is left
    expect(selectRange(withHead, { nodes }, 25, (s, seq) => seq <= 2)).toBeNull()           // backs up to the system message
    expect(selectRange({ ...session, eventAt: () => ({ type: 'user/message' }) }, { nodes }, 25, () => true)).toEqual({ start: 1, end: 3 })
  })
  it('returns null when the tail keeps everything or the surface is stale', () => {
    expect(selectRange(session, { nodes }, 60, () => true)).toBeNull()
    expect(() => selectRange({ surface: { nodes: [1, 2] } }, { nodes }, 10, () => true)).toThrow(/surface/)
  })
})

describe('Config', () => {
  it('defaults retainTokens and action', () => {
    expect(Config({ providers: { p: { hardCeilingTokens: 5 } } }).providers.p).toEqual({ hardCeilingTokens: 5, retainTokens: 16000, action: 'warn' })
  })
  it('rejects a bad action and a provider with no check', () => {
    expect(() => Config({ providers: { p: { hardCeilingTokens: 5, action: 'x' } } })).toThrow()
    expect(() => validateConfig({ providers: { p: { retainTokens: 1 } } })).toThrow(/no check/)
  })
})

describe('llm/stream measurement', () => {
  it('records rate from ttft and uncached tokens, passes chunks through', async () => {
    const { streamL, stepL, now, ctx } = setup({ p: { maxColdPrefillMs: 1 } })
    const chunks = [{ type: 'text-delta', text: 'x' }, usage(5000, 1000), finish]
    const out = await stream(streamL, { provider: 'p', model: 'm', sessionId: 's1' }, chunks, 2000, now)
    expect(out).toEqual(chunks)
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 10, nodes: [] })
    await stepL({ agent: fakeAgent({ id: 's1' }), signal: signal() }, next)
    expect(ctx.logger.info.mock.calls[0][0]).toMatch(/^context-budget: p session=s1 predicted: cold prefill/)
  })

  it('ignores unlisted providers and streams without usage', async () => {
    const { streamL, stepL, now, ctx } = setup({ p: { maxColdPrefillMs: 1 } })
    await stream(streamL, { provider: 'other' }, [finish], 5000, now)
    await stream(streamL, { provider: 'p', model: 'm' }, [finish], 5000, now)
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 1e9, nodes: [] })
    await stepL({ agent: fakeAgent(), signal: signal() }, next)
    expect(ctx.logger.info).not.toHaveBeenCalled()
  })

  it('does not measure compaction summary requests', async () => {
    const { streamL, stepL, now, ctx } = setup({ p: { maxTtftMs: 1000, maxColdPrefillMs: 1 } })
    await stream(streamL, { provider: 'p', model: 'm', sessionId: 'session-abcdef1234', purpose: 'compaction' }, [usage(5000, 0), finish], 9000, now)
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 1e9, nodes: [] })
    await stepL({ agent: fakeAgent(), signal: signal() }, next)
    expect(ctx.logger.info).not.toHaveBeenCalled()
  })

  it('uses inputTokens as the uncached count without subtracting cache reads', async () => {
    const { streamL, now, ctx, commands } = setup({ p: { maxColdPrefillMs: 1 } })
    await stream(streamL, { provider: 'p', model: 'm', sessionId: 's1' }, [usage(5000, 3000), finish], 2000, now)
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 1, nodes: [] })
    expect(await textOf(commands[0], fakeAgent())).toMatch(/measured rate: 2500 tok\/s/)
  })

  it('keeps the speed of each model apart on a route that serves several', async () => {
    const { streamL, stepL, now, ctx, commands } = setup({ p: { maxColdPrefillMs: 600000 } })
    for (let i = 0; i < 8; i += 1) await stream(streamL, { provider: 'p', model: 'small-fast', sessionId: 's-small' }, [usage(5000, 0), finish], 5000, now)   // 1000 tok/s
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 100000, nodes: [] })
    expect(await textOf(commands[0], fakeAgent())).toMatch(/measured rate: no samples yet/)
    await stream(streamL, { provider: 'p', model: 'm', sessionId: 'session-abcdef1234' }, [usage(7000, 0), finish], 100000, now)   // 70 tok/s
    await stepL({ agent: fakeAgent(), signal: signal() }, next)
    expect(ctx.logger.info.mock.calls.at(-1)[0]).toMatch(/predicted: cold prefill 23\.8 min > 10\.0 min/)
  })

  it('does not take a title request, or any other side request, for the reply of the chat', async () => {
    const { streamL, stepL, now, ctx, commands } = setup({ p: { maxTtftMs: 30000 } })
    const agent = fakeAgent()
    await stepL({ agent, signal: signal() }, next)
    await stream(streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [usage(2000, 0), finish], 4000, now)
    // dsh asks for a title with the chat's session id; on one slot it waits behind the reply
    await stream(streamL, { provider: 'p', model: 'm', sessionId: agent.id, purpose: 'session-title' }, [usage(2000, 0), finish], 45000, now)
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.info).not.toHaveBeenCalled()
    expect(await textOf(commands[0], agent)).toMatch(/\(1 sample\)/)
  })

  it('counts the wait for the server only from when dsh-llm-gate let the request go', async () => {
    const { streamL, stepL, now, ctx, commands } = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent()
    await stepL({ agent, signal: signal() }, next)
    const options = { provider: 'p', model: 'm', sessionId: agent.id }
    // context-budget was installed first, so the gate holds the request inside next(): 8 minutes queued, 20 s to the first token
    async function* gated() { now.t += 480000; (globalThis[Symbol.for('dsh-llm-gate.dispatched')] ??= new WeakMap()).set(options, now.t); now.t += 20000; yield usage(6000, 0); yield finish }
    for await (const c of streamL(options, gated)) void c
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.info).not.toHaveBeenCalled()
    expect(await textOf(commands[0], agent)).toMatch(/last ttft: 20 s/)
    expect(await textOf(commands[0], agent)).toMatch(/measured rate: 300 tok\/s/)
  })

  it('does not hold the one slow reply after a /compact against maxTtftMs', async () => {
    const f = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent({ nodes: [1, 2, 3, 4, 5, 6] })
    await f.stepL({ agent, signal: signal() }, next)
    // /compact between turns: a summary took the place of most messages, and the server reads it once from the start
    agent.session.surface.nodes = [9, 5, 6]
    agent.session.surface.replaceGeneration = 1
    await f.stepL({ agent, signal: signal() }, next)
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 200000, f.now)
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info).not.toHaveBeenCalled()
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 200000, f.now)
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info.mock.calls.map(([line]) => line).join('\n')).toMatch(/observed: last ttft 200 s/)
  })
  it('keeps that allowance when the first try after the compaction fails and dsh sends the request again', async () => {
    const f = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent({ nodes: [1, 2, 3, 4, 5, 6] })
    await f.stepL({ agent, signal: signal() }, next)
    agent.session.surface.nodes = [9, 5, 6]
    agent.session.surface.replaceGeneration = 1
    await f.stepL({ agent, signal: signal() }, next)
    const options = { provider: 'p', model: 'm', sessionId: agent.id }
    await stream(f.streamL, options, [{ type: 'finish', reason: { kind: 'error', failure: { code: 'SERVER', message: '503' } } }], 300, f.now)
    await stream(f.streamL, options, [finish], 200000, f.now)   // the retry is the one read of the new context
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info).not.toHaveBeenCalled()
  })
  it('allows one slow reply when dsh shortens a tool result early in the chat, or rebuilds the system prompt', async () => {
    const f = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent({ nodes: [1, 2, 3, 4, 5, 6] })
    await f.stepL({ agent, signal: signal() }, next)
    // one for one, but everything after the changed message has to be read again
    agent.session.surface.nodes = [1, 7, 3, 4, 5, 6]
    agent.session.surface.replaceGeneration = 1
    await f.stepL({ agent, signal: signal() }, next)
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 200000, f.now)
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info).not.toHaveBeenCalled()
  })
  it('still watches the time to the first token while dsh only shortens the newest tool results', async () => {
    const f = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent({ nodes: [1, 2, 3, 4, 5, 6] })
    await f.stepL({ agent, signal: signal() }, next)
    // near the end of the chat: the server keeps almost everything it had read
    agent.session.surface.nodes = [1, 2, 3, 4, 5, 10, 11]
    agent.session.surface.replaceGeneration = 1
    await f.stepL({ agent, signal: signal() }, next)
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 200000, f.now)
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info.mock.calls.map(([line]) => line).join('\n')).toMatch(/observed: last ttft 200 s/)
  })
  it('does not take a request that never got an answer for a slow one', async () => {
    const f = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent()
    await f.stepL({ agent, signal: signal() }, next)
    // ten minutes in dsh-llm-gate's queue, then its timeout: the server never saw the request
    const failed = { type: 'finish', reason: { kind: 'error', failure: { code: 'QUEUE_TIMEOUT', message: 'queue timeout after 600000ms' } } }
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [usage(0, 0), failed], 600000, f.now)
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [{ type: 'finish', reason: { kind: 'aborted' } }], 240000, f.now)
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info).not.toHaveBeenCalled()
    expect(await textOf(f.commands[0], agent)).toMatch(/last ttft: none yet/)
  })
  it('does take a request for slow that the server let run into a timeout', async () => {
    const f = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent()
    await f.stepL({ agent, signal: signal() }, next)
    // the server read for five minutes and dsh gave up: no token, but the wait is real and longer than the limit
    const timedOut = { type: 'finish', reason: { kind: 'error', failure: { code: 'TIMEOUT', message: 'pi-ai stream idle timeout after 300000ms' } } }
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [usage(0, 0), timedOut], 300000, f.now)
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info.mock.calls.map(([line]) => line).join('\n')).toMatch(/observed: last ttft 300 s > 180 s/)
    expect(await textOf(f.commands[0], agent)).toMatch(/no samples yet/)
  })
  it('measures a reply that came back empty after the server read the whole prompt', async () => {
    const f = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent()
    await f.stepL({ agent, signal: signal() }, next)
    const empty = { type: 'finish', reason: { kind: 'error', failure: { code: 'EMPTY_RESPONSE', message: 'model "m" returned a completed response with no content' } } }
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [usage(90000, 0), empty], 240000, f.now)
    expect(await textOf(f.commands[0], agent)).toMatch(/last ttft: 240 s/)
    expect(await textOf(f.commands[0], agent)).toMatch(/\(1 sample\)/)
  })
  it('measures a reply that started and then failed', async () => {
    const f = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent()
    await f.stepL({ agent, signal: signal() }, next)
    const cut = { type: 'finish', reason: { kind: 'error', failure: { code: 'TRANSPORT', message: 'terminated' } } }
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [{ type: 'text-delta', text: 'x' }, usage(0, 0), cut], 20000, f.now)
    expect(await textOf(f.commands[0], agent)).toMatch(/last ttft: 20 s/)
  })
  it("does not hold the reply after its own compaction against maxTtftMs", async () => {
    const measurement = { totalTokens: 10, nodes: [{ seq: 1, tokens: 400 }, { seq: 2, tokens: 400 }, { seq: 3, tokens: 400 }] }
    const f = setup({ p: { hardCeilingTokens: 5, maxTtftMs: 180000, retainTokens: 100, action: 'compact' } }, measurement)
    const agent = fakeAgent({ nodes: [1, 2, 3] })
    agent.compaction.compactRegion.mockImplementation(async () => { agent.session.surface.nodes = [9, 3]; agent.session.surface.replaceGeneration += 1; return { shadowedSeqs: [1, 2], shadowedTokenCount: 800 } })
    await f.stepL({ agent, signal: signal() }, next)
    expect(agent.compaction.compactRegion).toHaveBeenCalledTimes(1)
    f.ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 1, nodes: [{ seq: 9, tokens: 1 }, { seq: 3, tokens: 1 }] })
    f.ctx.logger.info.mockClear()
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 200000, f.now)   // the cold read of what it just compacted
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info).not.toHaveBeenCalled()
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 200000, f.now)   // and the reply after it counts again
    await f.stepL({ agent, signal: signal() }, next)
    expect(f.ctx.logger.info.mock.calls.map(([line]) => line).join('\n')).toMatch(/observed: last ttft 200 s/)
  })
  it('ignores a time from dsh-llm-gate that is older than this request', async () => {
    const { streamL, stepL, now, commands } = setup({ p: { maxTtftMs: 180000 } })
    const agent = fakeAgent()
    await stepL({ agent, signal: signal() }, next)
    const options = { provider: 'p', model: 'm', sessionId: agent.id };
    (globalThis[Symbol.for('dsh-llm-gate.dispatched')] ??= new WeakMap()).set(options, now.t - 50000)
    await stream(streamL, options, [usage(6000, 0), finish], 20000, now)
    expect(await textOf(commands[0], agent)).toMatch(/last ttft: 20 s/)
  })
  it('forgets what it kept for a session that is gone', async () => {
    const f = setup({ p: { maxTtftMs: 1000 } })
    const agent = fakeAgent()
    await f.stepL({ agent, signal: signal() }, next)
    await stream(f.streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 5000, f.now)
    expect(await textOf(f.commands[0], agent)).toMatch(/last ttft: 5 s/)
    f.listeners['session/disposed']({ id: agent.id })
    expect(await textOf(f.commands[0], agent)).toMatch(/last ttft: none yet/)
  })
  it('forgets an observed ttft once the surface generation changes', async () => {
    const { streamL, stepL, now, ctx } = setup({ p: { maxTtftMs: 1000 } })
    const agent = fakeAgent()
    await stepL({ agent, signal: signal() }, next)                       // records generation 0 for this step
    await stream(streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 5000, now)
    agent.session.surface.replaceGeneration = 1                            // the surface was rewritten
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.info).not.toHaveBeenCalled()
    await stream(streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [finish], 5000, now)
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.info.mock.calls[0][0]).toMatch(/observed: last ttft 5 s/)
  })

  it('records the last ttft per session even when the stream errors later', async () => {
    const { streamL, stepL, now, ctx } = setup({ p: { maxTtftMs: 1000 } })
    const agent = fakeAgent({ id: 'session-zz' })
    await stepL({ agent, signal: signal() }, next)
    async function* next2() { now.t += 3000; yield { type: 'text-delta', text: 'x' }; throw new Error('boom') }
    await expect((async () => { for await (const c of streamL({ provider: 'p', model: 'm', sessionId: 'session-zz' }, next2)) void c })()).rejects.toThrow('boom')
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.info.mock.calls[0][0]).toMatch(/observed: last ttft 3 s > 1 s/)
  })
})

describe('agent/pre-step decision', () => {
  it('does nothing below the ceiling, warns above it, calls next either way', async () => {
    next.mockClear()
    const { stepL, ctx } = setup({ p: { hardCeilingTokens: 100 } })
    const agent = fakeAgent()
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 100, nodes: [] })
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.info).not.toHaveBeenCalled()
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 101, nodes: [] })
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.info.mock.calls[0][0]).toMatch(/ceiling: 101 tokens > ceiling 100 .*compacting now n\/a/)
    expect(agent.compaction.compactRegion).not.toHaveBeenCalled()
    expect(next).toHaveBeenCalledTimes(2)
  })

  it('compact mode calls compactRegion with the selected range and logs the outcome', async () => {
    const nodes = [1, 2, 3, 4]
    const { stepL, ctx } = setup({ p: { hardCeilingTokens: 10, retainTokens: 10, action: 'compact' } })
    const agent = fakeAgent({ nodes })
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 40, nodes: nodes.map((seq) => ({ seq, tokens: 10 })) })
    await stepL({ agent, signal: signal() }, next)
    expect(agent.compaction.compactRegion).toHaveBeenCalledWith(1, 3, agent, expect.any(AbortSignal))
    expect(ctx.logger.info.mock.calls.at(-1)[0]).toMatch(/compacted 1 items \(~5 tokens\)/)
  })

  it('compact mode finds the engine a web preset keeps in its own scope', async () => {
    const nodes = [1, 2, 3, 4]
    const { stepL, ctx, services } = setup({ p: { hardCeilingTokens: 10, retainTokens: 10, action: 'compact' } })
    const engine = { compactRegion: vi.fn(async () => ({ shadowedSeqs: [1, 2], shadowedTokenCount: 7 })) }
    const agent = fakeAgent({ nodes, compaction: null })                    // agent.ctx cannot see it
    services.agentPresets = { serviceFor: (a, key) => (a === agent && key === 'compaction' ? engine : undefined) }
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 40, nodes: nodes.map((seq) => ({ seq, tokens: 10 })) })
    await stepL({ agent, signal: signal() }, next)
    expect(engine.compactRegion).toHaveBeenCalledWith(1, 3, agent, expect.any(AbortSignal))
    expect(ctx.logger.warn).not.toHaveBeenCalled()
  })

  it('compact mode survives a failing compaction and a preset without compaction', async () => {
    next.mockClear()
    const nodes = [1, 2, 3, 4]
    const failing = { compactRegion: vi.fn(async () => { throw new Error('busy') }) }
    const { stepL, ctx } = setup({ p: { hardCeilingTokens: 10, retainTokens: 10, action: 'compact' } })
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 40, nodes: nodes.map((seq) => ({ seq, tokens: 10 })) })
    await stepL({ agent: fakeAgent({ nodes, compaction: failing }), signal: signal() }, next)
    expect(ctx.logger.warn.mock.calls[0][0]).toMatch(/compaction failed: busy; continuing/)
    await stepL({ agent: fakeAgent({ nodes, compaction: null }), signal: signal() }, next)
    expect(ctx.logger.warn.mock.calls[1][0]).toMatch(/no compaction engine/)
    expect(next).toHaveBeenCalledTimes(2)
  })

  it('reports one check per step, ceiling before observed before predicted', async () => {
    const { streamL, stepL, now, ctx } = setup({ p: { hardCeilingTokens: 10, maxTtftMs: 1, maxColdPrefillMs: 1 } })
    const agent = fakeAgent()
    await stepL({ agent, signal: signal() }, next)
    await stream(streamL, { provider: 'p', model: 'm', sessionId: agent.id }, [usage(5000, 0), finish], 5000, now)
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 11, nodes: [] })
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.info).toHaveBeenCalledTimes(1)
    expect(ctx.logger.info.mock.calls[0][0]).toMatch(/ ceiling: /)
  })

  it('compact mode backs the cut up to a balanced boundary', async () => {
    const nodes = [1, 2, 3, 4]
    const { stepL, ctx } = setup({ p: { hardCeilingTokens: 10, retainTokens: 10, action: 'compact' } }, undefined, (s, seq) => seq !== 4)
    const agent = fakeAgent({ nodes })
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 40, nodes: nodes.map((seq) => ({ seq, tokens: 10 })) })
    await stepL({ agent, signal: signal() }, next)
    expect(agent.compaction.compactRegion).toHaveBeenCalledWith(1, 2, agent, expect.any(AbortSignal))
  })

  it('warns only once per agent about a preset without compaction', async () => {
    const nodes = [1, 2, 3, 4]
    const { stepL, ctx } = setup({ p: { hardCeilingTokens: 10, retainTokens: 10, action: 'compact' } })
    const agent = fakeAgent({ nodes, compaction: null })
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 40, nodes: nodes.map((seq) => ({ seq, tokens: 10 })) })
    await stepL({ agent, signal: signal() }, next)
    await stepL({ agent, signal: signal() }, next)
    expect(ctx.logger.warn).toHaveBeenCalledTimes(1)
  })

  it('ignores aborted signals, unlisted providers, and sessions without a header', async () => {
    const { stepL, ctx } = setup({ p: { hardCeilingTokens: 1 } })
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 100, nodes: [] })
    const aborted = new AbortController(); aborted.abort()
    await stepL({ agent: fakeAgent(), signal: aborted.signal }, next)
    await stepL({ agent: fakeAgent({ provider: 'other' }), signal: signal() }, next)
    const noHeader = fakeAgent(); noHeader.session.requestHeader = () => undefined
    await stepL({ agent: noHeader, signal: signal() }, next)
    expect(ctx.logger.info).not.toHaveBeenCalled()
  })
})

describe('/context-budget command and exporter', () => {
  it('prints measurements with the compact-now estimate', async () => {
    const { streamL, now, ctx, commands } = setup({ p: { hardCeilingTokens: 100, maxColdPrefillMs: 60000, retainTokens: 20 } })
    await stream(streamL, { provider: 'p', model: 'm', sessionId: 'session-abcdef1234' }, [usage(2000, 0), finish], 1000, now)
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 150, nodes: [] })
    const text = await textOf(commands[0], fakeAgent())
    expect(commands[0].name).toBe('context-budget')
    expect(text).toContain('context: 150 tokens')
    expect(text).toMatch(/ceiling 100.*\[TRIP\]/)
    expect(text).toMatch(/measured rate: 2000 tok\/s \(1 sample\)/)
    expect(text).toMatch(/compact now: ~0.0 min/)
    expect(text).toContain('action: warn')
  })

  it('reports an unconfigured provider and missing samples', async () => {
    const { ctx, commands } = setup({ p: { hardCeilingTokens: 100 } })
    ctx.tokenMeter.measure.mockReturnValue({ totalTokens: 5, nodes: [] })
    expect(await textOf(commands[0], fakeAgent({ provider: 'other' }))).toMatch(/No limits are set for this provider/)
    expect(await textOf(commands[0], fakeAgent())).toMatch(/no samples yet/)
  })

  it('asks for warnings, which dsh 0.1 does not send to an exporter by default', () => {
    const { ctx } = fakeCtx()
    apply(ctx, { providers: {} })
    expect(ctx.logger.exporter.mock.calls[0][0].levels).toEqual({ default: 2 })
  })
  it('prints only its own log lines, on stderr and never on stdout', () => {
    const { ctx, dispose } = fakeCtx(); apply(ctx, { providers: { p: { hardCeilingTokens: 1 } } })
    const [exporter] = ctx.logger.exporter.mock.calls[0]
    const err = vi.spyOn(process.stderr, 'write').mockImplementation((_line, done) => { done?.(); return true })
    const out = vi.spyOn(process.stdout, 'write').mockImplementation(() => true)
    const log = vi.spyOn(console, 'log').mockImplementation(() => {})
    try {
      exporter.export({ args: ['context-budget: p x'] })
      exporter.export({ args: ['other-plugin: hello'] })
      exporter.export({ args: [new Error('not a string')] })
      expect(err.mock.calls.map(([line]) => line)).toEqual(['context-budget: p x\n'])
      expect(out).not.toHaveBeenCalled()
      expect(log).not.toHaveBeenCalled()
    } finally { err.mockRestore(); out.mockRestore(); log.mockRestore(); dispose() }
  })

  it('survives a closed stderr pipe, and listens for its error only while a line of its own is on its way', async () => {
    await new Promise((resolve) => setImmediate(resolve))   // lines of earlier tests have settled
    const before = process.stderr.listenerCount('error')
    const { ctx, dispose } = fakeCtx(); apply(ctx, { providers: { p: { hardCeilingTokens: 1 } } })
    const [exporter] = ctx.logger.exporter.mock.calls[0]
    const callbacks = []
    const finish = (error) => callbacks.shift()(error)
    const err = vi.spyOn(process.stderr, 'write').mockImplementation((_line, done) => { callbacks.push(done); return true })
    try {
      exporter.export({ args: ['context-budget: p x'] })
      exporter.export({ args: ['context-budget: p x'] })
      expect(process.stderr.listenerCount('error')).toBe(before + 1)
      finish(new Error('write EPIPE'))
      // Node emits the error one tick after it has called back, so the listener has to outlive the callback.
      await new Promise((resolve) => process.nextTick(resolve))
      expect(process.stderr.listenerCount('error')).toBe(before + 1)
      expect(() => process.stderr.emit('error', new Error('write EPIPE'))).not.toThrow()
      // The second line is still on its way, so the listener stays after the first one is done.
      await new Promise((resolve) => setImmediate(resolve))
      expect(process.stderr.listenerCount('error')).toBe(before + 1)
      const last = callbacks.shift()
      last(new Error('write EPIPE')); last(new Error('write EPIPE'))   // a wrapper around stderr may call back twice
      await new Promise((resolve) => setImmediate(resolve))
      // dsh's own stderr writes fail as they do without the plugin.
      expect(process.stderr.listenerCount('error')).toBe(before)
      exporter.export({ args: ['context-budget: p x'] })   // and the next line of the plugin is covered again
      expect(process.stderr.listenerCount('error')).toBe(before + 1)
      callbacks.shift()(null)
      await new Promise((resolve) => setImmediate(resolve))
      expect(process.stderr.listenerCount('error')).toBe(before)
      err.mockImplementation(() => { throw new Error('closed') })
      expect(() => exporter.export({ args: ['context-budget: p x'] })).not.toThrow()
      expect(process.stderr.listenerCount('error')).toBe(before)
    } finally { err.mockRestore(); dispose() }
  })
  it('still listens one tick after the write of a single line has called back, which is when Node reports the error', async () => {
    await new Promise((resolve) => setImmediate(resolve))
    const before = process.stderr.listenerCount('error')
    const { ctx, dispose } = fakeCtx(); apply(ctx, { providers: { p: { hardCeilingTokens: 1 } } })
    const [exporter] = ctx.logger.exporter.mock.calls[0]
    let done
    const err = vi.spyOn(process.stderr, 'write').mockImplementation((_line, callback) => { done = callback; return true })
    try {
      exporter.export({ args: ['context-budget: p x'] })
      done(new Error('write EPIPE'))
      await new Promise((resolve) => process.nextTick(resolve))
      expect(process.stderr.listenerCount('error')).toBe(before + 1)
      await new Promise((resolve) => setImmediate(resolve))
      expect(process.stderr.listenerCount('error')).toBe(before)
    } finally { err.mockRestore(); dispose() }
  })
})

describe('v0.2: per-sample timestamp and cache state', () => {
  it('RateMeter stores at and warm, and evicts them with the ring', () => {
    const m = new RateMeter(2)
    m.add(1000, 1000, { at: 111, warm: true })
    m.add(2000, 1000, { at: 222, warm: false })
    m.add(3000, 1000, { at: 333 })
    expect(m.samples).toEqual([
      { uncached: 2000, ttftMs: 1000, at: 222, warm: false },
      { uncached: 3000, ttftMs: 1000, at: 333, warm: false },
    ])
  })
  it('a request with cache reads is a warm sample, without is cold', async () => {
    const { streamL, commands, now } = setup({ p: { hardCeilingTokens: 100000 } })
    await stream(streamL, { provider: 'p', model: 'm', sessionId: 'session-abcdef1234' }, [usage(4000, 500), finish], 2000, now)
    now.t += 600000
    await stream(streamL, { provider: 'p', model: 'm', sessionId: 'session-abcdef1234' }, [usage(8000), finish], 3000, now)
    now.t += 120000
    const text = await textOf(commands[0], fakeAgent())
    const lines = text.split('\n').filter((l) => l.includes('tok in'))
    expect(lines).toHaveLength(2)
    expect(lines[0]).toContain('8000 tok in 3 s')
    expect(lines[0]).toContain('cold')
    expect(lines[0]).toContain('2 min ago')
    expect(lines[1]).toContain('4000 tok in 2 s')
    expect(lines[1]).toContain('warm')
    expect(lines[1]).toContain('12 min ago')
  })
  it('no sample lines when there are no samples', async () => {
    const { commands } = setup({ p: { hardCeilingTokens: 100000 } })
    const text = await textOf(commands[0], fakeAgent())
    expect(text).toContain('no samples yet')
    expect(text).not.toContain('tok in')
  })
})

describe('package', () => {
  it('accepts the dsh versions it was checked against', async () => {
    const { readFile } = await import('node:fs/promises')
    const { default: semver } = await import('semver')
    const pkg = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'))
    const range = pkg.peerDependencies['@deepseek-ai/dsh-compaction']
    // dsh skips a plugin at startup when its dsh peer range rejects the running version
    for (const version of ['0.1.1-rc.2', '0.2.0-rc.2', '0.2.2-rc.5', '0.3.0-rc.4']) {
      expect(semver.satisfies(version, range, { includePrerelease: true })).toBe(true)
    }
  })
})

describe('compaction config warnings', () => {
  const pressureLine = 'step compaction failed: compaction-basic: pin/pin-b reserves 1024 completion tokens and 65536 headroom tokens of its 32768-token context window, leaving no pressure budget; reduce the effective request maxTokens or compaction headroomTokens, or configure a larger adapter model contextWindow; continuing the turn'
  const settle = () => new Promise((r) => setTimeout(r, 0))
  const exporterOf = (ctx) => ctx.logger.exporter.mock.calls[0][0]
  async function* one() { yield { type: 'finish', reason: { kind: 'stop' } } }
  const drainStream = async (it) => { const out = []; for await (const c of it) out.push(c); return out }
  const descriptors = (models) => [{ ns: 'llm-pi-ai', value: { providers: { pin: { models } } } }]

  it('defaults to on', () => {
    expect(Config({}).checkCompactionConfig).toBe(true)
  })
  it('relays compaction-basic config errors once per route and model, in plain words', async () => {
    const { ctx } = fakeCtx()
    apply(ctx, {}, { relayDelayMs: 0 })
    const exp = exporterOf(ctx)
    exp.export({ name: 'basic-compaction-engine', type: 'warn', args: [pressureLine] })
    exp.export({ name: 'basic-compaction-engine', type: 'warn', args: [pressureLine] })
    exp.export({ name: 'basic-compaction-engine', type: 'warn', args: ['step compaction failed: pi-ai stream idle timeout after 300000ms; continuing the turn'] })
    await settle()
    const lines = ctx.logger.info.mock.calls.map((c) => c[0]).filter((l) => l.includes('compaction is off'))
    expect(lines).toHaveLength(1)
    expect(lines[0]).toContain('headroomTokens: 4096')
  })
  it('warns once when a model runs on the 1,000,000 default window', async () => {
    const { ctx, services, listeners } = fakeCtx()
    services.settings = { describe: () => descriptors([{ id: 'm' }]) }
    ctx.llm = { resolveModelInfo: vi.fn(async () => ({ context: { contextWindow: 1000000 } })) }
    apply(ctx, {})
    const chunks = await drainStream(listeners['llm/stream']({ provider: 'pin', model: 'm' }, one))
    await drainStream(listeners['llm/stream']({ provider: 'pin', model: 'm' }, one))
    await settle()
    expect(chunks).toEqual([{ type: 'finish', reason: { kind: 'stop' } }])
    expect(ctx.logger.info.mock.calls.filter((c) => c[0].includes('declares no contextWindow'))).toHaveLength(1)
    expect(ctx.llm.resolveModelInfo).toHaveBeenCalledTimes(1)
  })
  it('says nothing for a declared window and never breaks the stream when the check fails', async () => {
    const { ctx, services, listeners } = fakeCtx()
    services.settings = { describe: () => descriptors([{ id: 'm', contextWindow: 131072 }]) }
    ctx.llm = { resolveModelInfo: vi.fn(async () => ({ context: { contextWindow: 131072 } })) }
    apply(ctx, {})
    await drainStream(listeners['llm/stream']({ provider: 'pin', model: 'm' }, one))
    ctx.llm.resolveModelInfo = vi.fn(async () => { throw new Error('boom') })
    const chunks = await drainStream(listeners['llm/stream']({ provider: 'pin', model: 'other' }, one))
    await settle()
    expect(chunks).toHaveLength(1)
    expect(ctx.logger.info.mock.calls.filter((c) => c[0].includes('declares no contextWindow'))).toHaveLength(0)
  })
  it('does neither when checkCompactionConfig is false', async () => {
    const { ctx, services, listeners } = fakeCtx()
    services.settings = { describe: () => descriptors([{ id: 'm' }]) }
    ctx.llm = { resolveModelInfo: vi.fn(async () => ({ context: { contextWindow: 1000000 } })) }
    apply(ctx, { checkCompactionConfig: false })
    exporterOf(ctx).export({ name: 'basic-compaction-engine', type: 'warn', args: [pressureLine] })
    await drainStream(listeners['llm/stream']({ provider: 'pin', model: 'm' }, one))
    await settle()
    expect(ctx.logger.info).not.toHaveBeenCalled()
    expect(ctx.llm.resolveModelInfo).not.toHaveBeenCalled()
  })
})

describe('compaction that starts too early', () => {
  const settle = () => new Promise((r) => setTimeout(r, 0))
  const next = async () => ({ kind: 'enter' })
  const policy = (extra = {}) => ({ auto: true, headroomTokens: 65536, thresholdRatio: 0.8, modelPolicies: [], ...extra })
  function start({ config = policy(), plugin = {}, window = 131072, maxTokens = 32768, web = true, defaultMaxTokens } = {}) {
    const f = fakeCtx()
    f.ctx.llm = { resolveModelInfo: vi.fn(async () => ({ context: { contextWindow: window }, defaultMaxTokens })) }
    const agent = fakeAgent({ compaction: web ? null : { config } })
    agent.session.requestHeader = () => ({ config: { provider: 'p', model: 'm', ...(maxTokens !== null && { maxTokens }) } })
    if (web) f.services.agentPresets = { serviceFor: () => ({ config }) }
    apply(f.ctx, plugin, { relayDelayMs: 0 })
    const step = async () => { await f.listeners['agent/pre-step']({ agent, signal: signal() }, next); await settle() }
    const lines = (part) => () => f.ctx.logger.info.mock.calls.map((c) => c[0]).filter((l) => l.includes(part))
    return { ...f, agent, step, said: lines('dsh compacts'), off: lines('compaction is off') }
  }
  it.each([true, false])('warns once per model, for a provider without an entry (web preset: %s)', async (web) => {
    const f = start({ web })
    await f.step(); await f.step()
    expect(f.said()).toHaveLength(1)
    expect(f.said()[0]).toMatch(/p\/m at about 32768 tokens/)
  })
  it('leaves the size of summaries alone when another model writes them', async () => {
    const other = { summarizationProvider: 'q', summarizationModel: 'big' }
    for (const config of [policy({ headroomTokens: 4096, retainTail: false, minSummaryTokens: 16384, ...other }), policy({ headroomTokens: 4096, retainTail: false, minSummaryTokens: 16384, summarizationProvider: '', modelPolicies: [{ provider: 'p', model: 'm', ...other }] })]) {
      const f = start({ window: 32768, maxTokens: 4096, config })
      await f.step()
      expect([...f.said(), ...f.off()]).toHaveLength(0)
    }
    const same = start({ window: 32768, maxTokens: 4096, config: policy({ headroomTokens: 4096, maxTokens: 16384, retainTail: false, minSummaryTokens: 16384, summarizationProvider: '' }) })
    await same.step()
    expect(same.off()).toHaveLength(1)
  })
  // dsh 0.4's resolved config: every policy carries maxTokens and minSummaryTokens
  const v04 = (extra = {}) => policy({ headroomTokens: 32768, thresholdRatio: 0.9, maxTokens: 65536, minSummaryTokens: 16384, retainTail: false, ...extra })
  it('reads what dsh 0.4 added: the least and the most a summary gets, and that no messages are kept after it', async () => {
    const small = { provider: 'p', model: 'm', headroomTokens: 4096, thresholdRatio: 0.8, maxTokens: 7168, retainTail: false, retainRatio: 0.9, minSummaryTokens: 7168 }
    const f = start({ window: 32768, maxTokens: 4096, config: v04({ modelPolicies: [small] }) })
    await f.step(); await f.step()
    expect(f.off()).toHaveLength(1)
    expect(f.off()[0]).toMatch(/compaction is off for p\/m\. dsh would compact at 26214 of its 32768 tokens, which leaves a summary at most 4915 tokens, and it wants at least 7168 \(minSummaryTokens\)/)
    expect(f.off()[0]).toMatch(/minSummaryTokens: 2457\n {2}minSummaryTokens is new in dsh 0\.4/)
  })
  it('knows that dsh 0.4 keeps nothing after the summary unless retainTail is set', async () => {
    const quiet = start({ config: v04({ retainTokens: 100000 }) })
    await quiet.step()
    expect(quiet.off()).toHaveLength(0)
    const kept = start({ config: v04({ retainTail: true, retainTokens: 100000 }) })
    await kept.step()
    expect(kept.off()).toHaveLength(1)
    expect(kept.off()[0]).toMatch(/less than the 100000 it keeps after compacting/)
  })
  it('checks the size of summaries again when a model takes them back from the summary model set for all', async () => {
    const own = { provider: 'p', model: 'm', summarizationProvider: '', maxTokens: 16384, minSummaryTokens: 16384 }
    const f = start({ window: 32768, maxTokens: 4096, config: v04({ headroomTokens: 4096, summarizationProvider: 'q', summarizationModel: 'big', modelPolicies: [own] }) })
    await f.step()
    expect(f.off()).toHaveLength(1)
  })
  it("prints the pause dsh 0.4 keeps itself, which it only writes to its hidden log", async () => {
    const err = vi.spyOn(process.stderr, 'write').mockImplementation((_line, done) => { done?.(); return true })
    try {
      const f = start()
      const exp = f.ctx.logger.exporter.mock.calls[0][0]
      exp.export({ args: ['step compaction is paused after 3 consecutive failures until a compaction succeeds or the model changes'] })
      exp.export({ args: ['step compaction is paused because the summary request does not fit the context window until a compaction succeeds or the model changes'] })
      exp.export({ args: ['step compaction failed: something else; continuing the turn'] })
      const lines = err.mock.calls.map((c) => c[0])
      expect(lines).toHaveLength(2)
      expect(lines[0]).toBe('context-budget: dsh has paused its own compaction: it counted 3 failed tries in a row, and a try this plugin stopped counts as one. It starts again after a compaction that works (/compact, or the one dsh runs when the server says the context is full) or while you use another model.\n')
      expect(lines[1]).toMatch(/its own compaction: a summary request did not fit in the context window\. It starts again/)
      // only dsh's own line, whole
      exp.export({ args: ['basic-compaction-engine step compaction is paused after 3 consecutive failures until a compaction succeeds'] })
      exp.export({ args: ['step compaction is paused after 3 consecutive failures'] })
      expect(err.mock.calls).toHaveLength(2)
      const line = 'step compaction is paused after 3 consecutive failures until a compaction succeeds or the model changes'
      // it belongs to both features, so it takes both switches to silence it
      for (const [plugin, printed] of [[{ checkCompactionConfig: false }, 3], [{ pauseFailedCompaction: false }, 4], [{ checkCompactionConfig: false, pauseFailedCompaction: false }, 4]]) {
        start({ plugin }).ctx.logger.exporter.mock.calls[0][0].export({ args: [line] })
        expect(err.mock.calls).toHaveLength(printed)
      }
    } finally { err.mockRestore() }
  })
  it("uses the model's own limit for summaries and not the one set for all models", async () => {
    const own = { provider: 'p', model: 'm', maxTokens: 16384, minSummaryTokens: 16384 }
    const f = start({ config: v04({ maxTokens: 4096, minSummaryTokens: 4096, modelPolicies: [own] }) })
    await f.step()
    expect(f.off()).toHaveLength(0)
    const tight = start({ config: v04({ modelPolicies: [{ ...own, maxTokens: 8192, minSummaryTokens: 8192, headroomTokens: 8192, thresholdRatio: 1 }] }) })
    await tight.step()
    expect(tight.off()[0]).toMatch(/leaves a summary at most 6144 tokens, and it wants at least 8192/)
  })
  it('does not count the reply reserve on dsh 0.4, and still does on older versions', async () => {
    const now = start({ window: 131072, maxTokens: 100000, config: v04() })
    await now.step()
    expect(now.off()).toHaveLength(0)
    expect(now.said()).toHaveLength(0)
    const before = start({ window: 131072, maxTokens: 100000, config: policy({ headroomTokens: 32768 }) })
    await before.step()
    expect(before.off()).toHaveLength(1)
  })
  it("stays quiet when dsh 0.4's hidden log reports what the plugin has already explained, and speaks when it has not", async () => {
    const line = 'step compaction failed: compaction-basic: p/m compacts at 58368 tokens of its 65536-token context window, which leaves a summary at most 5376 output tokens, fewer than minSummaryTokens (5760); raise compaction headroomTokens, lower thresholdRatio, or lower minSummaryTokens; continuing the turn'
    const f = start({ window: 65536, maxTokens: 8192, config: v04({ headroomTokens: 7168, maxTokens: 14336, minSummaryTokens: 5760 }) })
    await f.step()
    f.ctx.logger.exporter.mock.calls[0][0].export({ args: [line] })
    await settle(); await settle()
    expect(f.off()).toHaveLength(1)
    expect(f.off()[0]).toMatch(/minSummaryTokens: 2688\n/)
    const blind = start({ config: undefined })   // an engine the plugin cannot read
    blind.services.agentPresets = { serviceFor: () => ({}) }
    blind.ctx.logger.exporter.mock.calls[0][0].export({ args: [line] })
    await settle(); await settle()
    expect(blind.off()).toHaveLength(1)
    expect(blind.off()[0]).toMatch(/dsh would compact at 58368 of its 65536 tokens[\s\S]*minSummaryTokens: 2688\n/)
  })
  it("uses the model's own policy and the default reply reserve", async () => {
    const own = start({ config: policy({ modelPolicies: [{ provider: 'p', model: 'm', headroomTokens: 4096 }] }) })
    await own.step()
    expect(own.said()).toHaveLength(0)
    const byDefault = start({ maxTokens: null, defaultMaxTokens: 32768 })
    await byDefault.step()
    expect(byDefault.said()).toHaveLength(1)
  })
  it('is quiet when switched off, without automatic compaction, for another engine and on dsh 0.1', async () => {
    for (const o of [{ plugin: { checkCompactionConfig: false } }, { config: policy({ auto: false }) }, { config: undefined }, { config: { auto: true, thresholdRatio: 0.8, modelPolicies: [] } }]) {
      const f = start(o)
      if ('config' in o && o.config === undefined) f.services.agentPresets = { serviceFor: () => ({}) }
      await f.step()
      expect(f.said()).toHaveLength(0)
    }
  })
  it('says in the pause message which advice only holds up to dsh 0.3', () => {
    expect(pauseAdvice({ tag: 'p session=1' })).toMatch(/Run \/compact once the turn is over, or give the model more room: a larger contextWindow if the server has it, fewer tools, or a smaller maxTokens \(that one only counts up to dsh 0\.3\)\./)
  })
  it('never holds up or breaks the step', async () => {
    const f = start(); f.ctx.llm.resolveModelInfo = vi.fn(() => { throw new Error('boom') })
    await expect(f.listeners['agent/pre-step']({ agent: f.agent, signal: signal() }, next)).resolves.toEqual({ kind: 'enter' })
    await settle()
    expect(f.said()).toHaveLength(0)
  })
  it('gives the same answer in /context-budget, for the desktop app without a terminal', async () => {
    const f = start()
    expect(await textOf(f.commands[0], f.agent)).toMatch(/No limits are set[\s\S]*dsh compacts p\/m at about 32768/)
    expect(await textOf(f.commands[0], f.agent)).not.toMatch(/\n\s*context-budget: dsh/)
  })
  it("reads each session's own preset, so a fixed one is shown as fixed", async () => {
    const f = start()
    const fixed = fakeAgent({ id: 'session-fixed' })
    fixed.session.requestHeader = f.agent.session.requestHeader
    const good = policy({ modelPolicies: [{ provider: 'p', model: 'm', headroomTokens: 12288 }] })
    f.services.agentPresets = { serviceFor: (agent) => ({ config: agent === fixed ? good : policy() }) }
    await f.step()
    expect(await textOf(f.commands[0], fixed)).not.toMatch(/dsh compacts/)
    expect(await textOf(f.commands[0], f.agent)).toMatch(/dsh compacts/)
  })
  it('still warns when the first session was fine or the first check failed', async () => {
    const f = start()
    f.services.agentPresets = { serviceFor: () => ({ config: policy({ headroomTokens: 4096 }) }) }
    await f.step()
    f.services.agentPresets = { serviceFor: () => ({ config: policy() }) }
    const resolve = f.ctx.llm.resolveModelInfo
    f.ctx.llm.resolveModelInfo = vi.fn(async () => { throw new Error('boom') })
    await f.step()
    expect(f.said()).toHaveLength(0)
    f.ctx.llm.resolveModelInfo = resolve
    await f.step(); await f.step()
    expect(f.said()).toHaveLength(1)
  })
  it('counts a model without maxTokens as reserving nothing, as dsh does', async () => {
    const f = start({ window: 100000, maxTokens: null })
    await f.step()
    expect(f.said()[0]).toMatch(/at about 34464 tokens/)
  })
  it('does not mix two models when the model changes during the check', async () => {
    const f = start(); const old = f.agent.session.requestHeader()
    f.ctx.llm.resolveModelInfo = vi.fn(async () => { f.agent.session.requestHeader = () => ({ config: { provider: 'p', model: 'other', maxTokens: 60000 } }); return { context: { contextWindow: 131072 } } })
    f.agent.session.requestHeader = () => old
    await f.step()
    expect(f.said()[0]).toMatch(/p\/m at about 32768/)
  })
  const offLine = (reserved, headroom, window) => `step compaction failed: compaction-basic: p/m reserves ${reserved} completion tokens and ${headroom} headroom tokens of its ${window}-token context window, leaving no pressure budget; x; continuing the turn`
  const all = (f) => f.ctx.logger.info.mock.calls.map((c) => c[0])
  it("says it once when dsh's own log reports the same problem", async () => {
    const f = start({ window: 32768, maxTokens: 16384 })
    f.ctx.logger.exporter.mock.calls[0][0].export({ args: [offLine(16384, 65536, 32768)] })
    await f.step()
    f.ctx.logger.exporter.mock.calls[0][0].export({ args: [offLine(16384, 65536, 32768)] })
    await settle(); await settle()
    expect(all(f).filter((l) => l.includes('compaction is off'))).toHaveLength(1)
  })
  it('gives one answer when dsh rejects retainTokens because of the headroom', async () => {
    const f = start({ window: 88000, maxTokens: 16384, config: policy({ retainRatio: 0.16 }) })
    await f.step()
    f.ctx.logger.exporter.mock.calls[0][0].export({ args: ['step compaction failed: BasicCompactionConfig: p/m retainTokens (11458) must be less than threshold tokens 6080; continuing the turn'] })
    await settle(); await settle()
    expect(all(f)).toHaveLength(1)
    expect(all(f)[0]).toMatch(/compaction is off[\s\S]*headroomTokens: 8952/)
  })
  it('shows a missing contextWindow there too', async () => {
    const f = start({ window: 1000000 })
    f.services.settings = { describe: () => [{ ns: 'llm-pi-ai', value: { providers: { p: { models: [{ id: 'm' }] } } } }] }
    expect(await textOf(f.commands[0], f.agent)).toMatch(/declares no contextWindow/)
  })
})

describe('first line of /context-budget', () => {
  // The web and desktop app show only this line until it is clicked.
  const policy = (extra = {}) => ({ auto: true, headroomTokens: 65536, thresholdRatio: 0.8, retainRatio: 0.16, modelPolicies: [], ...extra })
  async function firstLine({ config = policy(), plugin = {}, window = 131072, maxTokens = 32768, undeclared = false, total = 100, pause = false, header = true, broken = false } = {}) {
    const f = fakeCtx({ totalTokens: total, nodes: [] })
    f.ctx.llm = { resolveModelInfo: async () => ({ context: { contextWindow: window } }) }
    f.services.agentPresets = { serviceFor: () => ({ config: config ?? undefined }) }
    if (undeclared) f.services.settings = { describe: () => [{ ns: 'llm-pi-ai', value: { providers: { p: { models: [{ id: 'm' }] } } } }] }
    if (broken) f.services.settings = { describe: () => { throw new Error('x') } }
    apply(f.ctx, plugin)
    const agent = fakeAgent()
    agent.session.requestHeader = () => (header ? { config: { provider: 'p', model: 'm', maxTokens } } : undefined)
    if (pause) {
      const send = (type, data = {}) => f.listeners['session/event']({ id: agent.id }, { type, data })
      const request = async (purpose) => { for await (const _ of f.listeners['llm/stream']({ provider: 'p', model: 'm', purpose, sessionId: agent.id, messages: [{ role: 'user', content: 'h'.repeat(500) }, { role: 'user', content: 'x' }] }, async function* () { yield finish })) { /* drain */ } }
      for (let i = 0; i < 3; i += 1) { send('compaction/start', { turn: 1 }); await request('compaction'); send('compaction/end', { turn: 1, error: 'summary is not smaller than the shadowed content (3 >= 2)' }); send('step/start'); await request(); send('step/end') }
    }
    const text = await textOf(f.commands[0], agent)
    return { first: text.split('\n')[0], text }
  }
  const fine = { window: 262144 }
  it('names a setting that needs fixing', async () => {
    expect((await firstLine()).first).toBe('1 setting to fix for m: dsh compacts it when its window is only 25% full.')
    expect((await firstLine({ window: 32768, maxTokens: 16384 })).first).toBe('1 setting to fix for m: compaction is off.')
    expect((await firstLine({ window: 1000000, undeclared: true })).first).toBe('1 setting to fix for m: it has no contextWindow.')
  })
  it('names a limit that was passed and a pause', async () => {
    const plugin = { providers: { p: { hardCeilingTokens: 50 } } }
    expect((await firstLine({ ...fine, plugin })).first).toBe('Over your limit: 100 tokens > ceiling 50.')
    expect((await firstLine({ ...fine, pause: true })).first).toBe('Compaction is paused, it was not helping.')
    expect((await firstLine({ plugin, pause: true })).first).toBe('1 setting to fix for m: dsh compacts it when its window is only 25% full. Over your limit: 100 tokens > ceiling 50. Compaction is paused, it was not helping.')
  })
  it('gives the all-clear only after it has checked', async () => {
    expect((await firstLine(fine)).first).toBe('No compaction setting to fix for m.')
    expect((await firstLine({ ...fine, plugin: { providers: { p: { hardCeilingTokens: 500 } } } })).first).toBe('Within your limits. No compaction setting to fix for m.')
    // Switched off, another engine, no automatic compaction, dsh 0.1 (no headroom).
    for (const o of [{ plugin: { checkCompactionConfig: false } }, { config: null }, { config: policy({ auto: false }) }, { config: policy({ headroomTokens: undefined }) }]) {
      expect((await firstLine({ ...fine, ...o })).first).toBe('No limits are set for p.')
    }
  })
  it('says that a new session has nothing to check yet', async () => {
    for (const plugin of [{}, { providers: { p: { hardCeilingTokens: 50 } } }]) {
      expect((await firstLine({ plugin, header: false })).text).toBe('Nothing to check yet. Send a message first.')
    }
  })
  it('does not call something within a limit that was not measured', async () => {
    const at = (p) => firstLine({ ...fine, plugin: { providers: { p } } }).then((r) => r.first)
    expect(await at({ maxColdPrefillMs: 1000 })).toBe('Speed not measured yet. No compaction setting to fix for m.')
    expect(await at({ maxTtftMs: 1000 })).toBe('Speed not measured yet. No compaction setting to fix for m.')
    expect(await at({ hardCeilingTokens: 500, maxTtftMs: 1000 })).toBe('Within your token ceiling, speed not measured yet. No compaction setting to fix for m.')
  })
  it('keeps a problem it found when another check fails', async () => {
    expect((await firstLine({ broken: true })).first).toMatch(/^1 setting to fix for m/)
  })
  it('keeps the full report below, without saying things twice', async () => {
    const { text } = await firstLine()
    expect(text).toMatch(/\n\n.*No limits are set for this provider/s)
    expect(text).toMatch(/dsh compacts p\/m at about 32768 tokens/)
    expect((await firstLine({ ...fine, pause: true })).text).toMatch(/\/compact still works/)
  })
})

describe('pausing compaction that does not help', () => {
  const messages = [{ role: 'system', content: 's' }, { role: 'user', content: 'h'.repeat(500) }, { role: 'user', content: 'summarize' }]
  const drainStream = async (it) => { const out = []; for await (const c of it) out.push(c); return out }
  const request = (f, sessionId) => drainStream(f.listeners['llm/stream']({ provider: 'p', model: 'm', sessionId, messages }, async function* () { yield { type: 'finish', reason: { kind: 'stop' } } }))
  /** Compact before `n` steps, each summary failing; returns the chunks each summary request got. */
  async function run(f, n, sessionId = 'session-abcdef1234') {
    const session = { id: sessionId }
    const send = (type, data = {}) => f.listeners['session/event']?.(session, { type, data })
    const server = vi.fn(async function* () { yield { type: 'finish', reason: { kind: 'stop' } } })
    const out = []
    for (let i = 0; i < n; i += 1) {
      send('compaction/start', { turn: 1 })
      out.push(await drainStream(f.listeners['llm/stream']({ provider: 'p', model: 'm', purpose: 'compaction', sessionId, messages }, server)))
      send('compaction/end', { turn: 1, error: 'summary is not smaller than the shadowed content (347 estimated framed tokens >= 49)' })
      send('step/start'); await request(f, sessionId); send('step/end')
    }
    return { out, server, send }
  }
  const said = (f, text) => f.ctx.logger.info.mock.calls.map((c) => c[0]).filter((l) => l.includes(text))

  it('is on by default, without a providers entry, and answers with an error chunk', async () => {
    expect(Config({}).pauseFailedCompaction).toBe(true)
    const f = fakeCtx(); apply(f.ctx, {})
    const { out, server } = await run(f, 5)
    expect(server).toHaveBeenCalledTimes(2)
    expect(out[2]).toEqual([{ type: 'finish', reason: { kind: 'error', failure: { code: 'COMPACTION_PAUSED', message: expect.stringContaining('/compact') } } }])
    const lines = said(f, 'Pausing')
    expect(lines).toHaveLength(1)
    expect(lines[0]).toMatch(/^context-budget: p session=abcdef12 compaction ran on 2 steps in a row without helping \(summary is not smaller/)
  })
  it('does nothing when pauseFailedCompaction is false', async () => {
    const f = fakeCtx(); apply(f.ctx, { pauseFailedCompaction: false })
    const { server } = await run(f, 5)
    expect(server).toHaveBeenCalledTimes(5)
    expect(said(f, 'Pausing')).toHaveLength(0)
  })
  it('shows the pause in /context-budget, also for a provider that is not guarded', async () => {
    const f = fakeCtx(); apply(f.ctx, {})
    const agent = fakeAgent()
    expect(await textOf(f.commands[0], agent)).not.toMatch(/paused/)
    await run(f, 3)
    expect(await textOf(f.commands[0], agent)).toMatch(/No limits are set[\s\S]*compaction: paused/)
  })
  it('hears the still-above-threshold log line even with checkCompactionConfig off', async () => {
    const f = fakeCtx(); apply(f.ctx, { checkCompactionConfig: false })
    const session = { id: 's' }; const send = (type, data = {}) => f.listeners['session/event'](session, { type, data })
    const server = vi.fn(async function* () { yield { type: 'finish', reason: { kind: 'stop' } } })
    for (let i = 0; i < 4; i += 1) {
      send('compaction/start', { turn: 1 })
      const [chunk] = await drainStream(f.listeners['llm/stream']({ provider: 'p', model: 'm', purpose: 'compaction', sessionId: 's', messages }, server))
      if (chunk.reason.kind === 'error') { send('compaction/end', { turn: 1, error: 'x' }) } else {
        send('compaction/end', { turn: 1 })
        f.ctx.logger.exporter.mock.calls[0][0].export({ args: ['step compaction failed: compaction still above threshold after 2 compaction attempts (9 estimated tokens >= threshold 5); continuing the turn'] })
      }
      send('step/start'); await request(f, 's'); send('step/end')
    }
    expect(server).toHaveBeenCalledTimes(2)
  })
  it("pauses the plugin's own compaction when its check still trips afterwards, without repeating the failure", async () => {
    const f = setup({ p: { hardCeilingTokens: 10, retainTokens: 0, action: 'compact' } }, { totalTokens: 100, nodes: [{ seq: 1, tokens: 50 }, { seq: 2, tokens: 50 }] })
    const server = vi.fn(async function* () { yield { type: 'finish', reason: { kind: 'stop' } } })
    const agent = fakeAgent({ nodes: [1, 2] })
    const send = (type, data = {}) => f.listeners['session/event']({ id: agent.id }, { type, data })
    agent.compaction.compactRegion = vi.fn(async () => {
      send('compaction/start', { turn: 1 })
      const [chunk] = await drainStream(f.streamL({ provider: 'p', model: 'm', purpose: 'compaction', sessionId: agent.id, messages }, server))
      if (chunk.reason.kind === 'error') { send('compaction/end', { turn: 1, error: chunk.reason.failure.message }); throw Object.assign(new Error(chunk.reason.failure.message), { code: chunk.reason.failure.code }) }
      send('compaction/end', { turn: 1 })
      return { shadowedSeqs: [1], shadowedTokenCount: 5 }
    })
    for (let i = 0; i < 5; i += 1) { await f.stepL({ agent, signal: signal() }, next); send('step/start'); await request(f, agent.id); send('step/end') }
    expect(server).toHaveBeenCalledTimes(2)
    expect(said(f, 'Pausing')).toHaveLength(1)
    expect(f.ctx.logger.warn.mock.calls.filter((c) => c[0].includes('compaction failed'))).toHaveLength(0)
  })
  it("does not hold back dsh's own compaction because the plugin's own is paused", async () => {
    const f = setup({ p: { hardCeilingTokens: 10, retainTokens: 0, action: 'compact' } }, { totalTokens: 100, nodes: [{ seq: 1, tokens: 50 }, { seq: 2, tokens: 50 }] })
    const agent = fakeAgent({ nodes: [1, 2] }); const own = vi.fn(); const dsh = vi.fn()
    const send = (type, data = {}) => f.listeners['session/event']({ id: agent.id }, { type, data })
    const summary = async (server) => {
      send('compaction/start', { turn: 1 })
      const [chunk] = await drainStream(f.streamL({ provider: 'p', model: 'm', purpose: 'compaction', sessionId: agent.id, messages }, async function* () { server(); yield { type: 'finish', reason: { kind: 'stop' } } }))
      send('compaction/end', chunk.reason.kind === 'error' ? { turn: 1, error: chunk.reason.failure.message } : { turn: 1 })
      if (chunk.reason.kind === 'error') throw Object.assign(new Error('x'), { code: chunk.reason.failure.code })
      return { shadowedSeqs: [1], shadowedTokenCount: 5 }
    }
    agent.compaction.compactRegion = () => summary(own)
    for (let i = 0; i < 5; i += 1) { await f.stepL({ agent, signal: signal() }, next); await summary(dsh); send('step/start'); await request(f, agent.id); send('step/end') }
    expect(own).toHaveBeenCalledTimes(2)
    expect(dsh).toHaveBeenCalledTimes(5)
    expect(said(f, 'Pausing')[0]).toMatch(/hardCeilingTokens/)
  })
  it('drops what it knows about a session when dsh disposes it', async () => {
    const f = fakeCtx(); apply(f.ctx, {})
    await run(f, 3)
    f.listeners['session/disposed']({ id: 'session-abcdef1234' })
    expect(await textOf(f.commands[0], fakeAgent())).not.toMatch(/paused/)
  })
  it('a broken event never reaches the session', () => {
    const f = fakeCtx(); apply(f.ctx, {})
    expect(() => f.listeners['session/event'](undefined, undefined)).not.toThrow()
  })
})
