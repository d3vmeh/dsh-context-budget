import { describe, expect, it, vi } from 'vitest'
import { PAUSED_CODE, createPause } from '../src/pause.js'

const ev = (type, data = {}) => ({ type, data })
const history = (chars) => [
  { role: 'system', content: 's'.repeat(50000) },
  { role: 'user', content: [{ type: 'text', text: 'h'.repeat(chars) }] },
  { role: 'user', content: 'the summary instruction' },
]
const TRUNCATED = 'summarization truncated at the token cap (incomplete checkpoint)'
const SMALL = 'summary is not smaller than the shadowed content (347 estimated framed tokens >= 49)'

function rig(options = {}) {
  const report = vi.fn()
  const pause = createPause({ report, ...options })
  const on = (id = 's1') => {
    const session = { id }
    const send = (type, data) => pause.onEvent(session, ev(type, data))
    /** One compaction; returns whether its summary request reached the server. */
    const compact = ({ chars = 1000, error, turn = 1, finish } = {}) => {
      send('compaction/start', { turn })
      const failure = pause.intercept({ purpose: 'compaction', sessionId: id, provider: 'p', model: 'm', messages: history(chars) })
      if (failure === undefined && finish) pause.onSummaryEnd(id, finish)
      send('compaction/end', failure ? { turn, error: failure.message } : error ? { turn, error } : { turn })
      return failure === undefined
    }
    const request = () => pause.intercept({ sessionId: id, provider: 'p', model: 'm', messages: history(1000) })
    const step = () => { send('step/start'); request(); send('step/end') }
    return { send, compact, request, step, paused: () => pause.isPaused(id) }
  }
  return { pause, report, on }
}

describe('createPause', () => {
  it('lets two failing steps through, then stops sending the same summary', () => {
    const { on, report } = rig(); const s = on()
    s.send('turn/start'); s.step()
    const sent = []
    for (let i = 0; i < 6; i += 1) { sent.push(s.compact({ error: SMALL })); s.step() }
    expect(sent).toEqual([true, true, false, false, false, false])
    expect(report).toHaveBeenCalledTimes(1)
    expect(report.mock.calls[0][0]).toMatchObject({ provider: 'p', sessionId: 's1', reason: SMALL })
  })

  it('answers a paused request with a coded failure', () => {
    const { on, pause } = rig(); const s = on()
    for (let i = 0; i < 2; i += 1) { s.compact({ error: SMALL }); s.step() }
    s.send('compaction/start', { turn: 1 })
    expect(pause.intercept({ purpose: 'compaction', sessionId: 's1', messages: history(1000) })).toMatchObject({ code: PAUSED_CODE, message: expect.stringContaining('/compact') })
  })

  it('pauses when each step has a success and a failure (context still over the limit)', () => {
    const { on, report } = rig(); const s = on()
    const sent = []
    for (let i = 0; i < 4; i += 1) { sent.push(s.compact({ chars: 4000 }), s.compact({ chars: 500, error: SMALL })); s.step() }
    expect(sent).toEqual([true, true, true, true, false, false, false, false])
    expect(report.mock.calls[0][0].reason).toMatch(/still over/)
  })

  it('pauses when only the log says the context is still over the threshold', () => {
    const { on, pause } = rig(); const s = on()
    const sent = []
    for (let i = 0; i < 4; i += 1) {
      sent.push(s.compact())
      if (sent.at(-1)) pause.onLog('step compaction failed: compaction still above threshold after 2 compaction attempts (9 estimated tokens >= threshold 5); continuing the turn')
      s.step()
    }
    expect(sent).toEqual([true, true, false, false])
  })

  it('pauses a model switch that fails on every turn', () => {
    const { on } = rig(); const s = on()
    s.send('turn/start'); s.step(); s.send('turn/end')
    const sent = []
    for (let i = 0; i < 4; i += 1) { s.send('turn/start'); sent.push(s.compact({ error: TRUNCATED })); s.send('turn/end') }
    expect(sent).toEqual([true, true, false, false])
  })

  it('does not let a pause that ordinary compaction earned block a model switch twice', () => {
    const { on, report } = rig({ retryAfterBlockedSwitch: true }); const s = on()
    s.send('turn/start'); s.step()
    for (let i = 0; i < 2; i += 1) { s.compact({ error: SMALL }); s.step() }
    s.send('turn/end', { reason: { kind: 'completed' } })
    // The user picks another model. Its limits are different, so the compaction for the switch may well work.
    const failedSwitch = { reason: { kind: 'error', error: { code: 'MODEL_SWITCH_COMPACTION_FAILED' } } }
    s.send('turn/start')
    expect(s.compact()).toBe(false)
    s.send('turn/end', failedSwitch)
    s.send('turn/start')
    expect(s.compact()).toBe(true)
    expect(report).toHaveBeenCalledTimes(1)   // and it does not announce the pause a second time
  })
  it('gives one try, not a fresh start: if the user stays on the old model, one more summary is all it costs', () => {
    const { on } = rig({ retryAfterBlockedSwitch: true }); const s = on()
    s.send('turn/start'); s.step()
    for (let i = 0; i < 2; i += 1) { s.compact({ error: SMALL }); s.step() }
    s.send('turn/end', { reason: { kind: 'completed' } })
    s.send('turn/start'); s.compact()
    s.send('turn/end', { reason: { kind: 'error', error: { code: 'MODEL_SWITCH_COMPACTION_FAILED' } } })
    s.send('turn/start')
    const sent = []
    for (let i = 0; i < 4; i += 1) { sent.push(s.compact({ error: SMALL })); s.step() }
    expect(sent).toEqual([true, false, false, false])
  })
  it('gives that try only after a switch that was blocked, not after any other turn', () => {
    const { on } = rig({ retryAfterBlockedSwitch: true }); const s = on()
    s.send('turn/start'); s.step()
    for (let i = 0; i < 2; i += 1) { s.compact({ error: SMALL }); s.step() }
    expect(s.compact()).toBe(false)
    s.send('turn/end', { reason: { kind: 'error', error: { code: 'SERVER' } } })
    s.send('turn/start')
    expect(s.compact()).toBe(false)
  })
  it('still gives it when the last failed compaction before the pause ended its turn for another reason', () => {
    const { on } = rig({ retryAfterBlockedSwitch: true }); const s = on()
    s.send('turn/start'); s.step()
    s.compact({ error: SMALL }); s.step()
    s.compact({ error: SMALL }); s.send('turn/end', { reason: { kind: 'cancelled' } })   // the user stopped before the request
    const failedSwitch = { reason: { kind: 'error', error: { code: 'MODEL_SWITCH_COMPACTION_FAILED' } } }
    s.send('turn/start'); expect(s.compact()).toBe(false); s.send('turn/end', failedSwitch)
    s.send('turn/start'); expect(s.compact()).toBe(true)
  })
  it("leaves the plugin's own early compaction paused when a switch fails", () => {
    const { on } = rig(); const s = on()
    s.send('turn/start'); s.step()
    for (let i = 0; i < 2; i += 1) { s.compact({ error: SMALL }); s.step() }
    expect(s.compact()).toBe(false)
    s.send('turn/end', { reason: { kind: 'error', error: { code: 'MODEL_SWITCH_COMPACTION_FAILED' } } })
    s.send('turn/start')
    expect(s.compact()).toBe(false)
  })
  it('keeps a switch paused that failed on its own, turn after turn', () => {
    const { on } = rig({ retryAfterBlockedSwitch: true }); const s = on()
    const failedSwitch = { reason: { kind: 'error', error: { code: 'MODEL_SWITCH_COMPACTION_FAILED' } } }
    const sent = []
    for (let i = 0; i < 6; i += 1) { s.send('turn/start'); sent.push(s.compact({ error: SMALL })); s.send('turn/end', failedSwitch) }
    expect(sent).toEqual([true, true, false, false, false, false])
  })
  it('pauses a failing model switch on dsh 0.2.2, which compacts after the step has opened', () => {
    const { on } = rig(); const s = on()
    s.send('turn/start'); s.step(); s.send('turn/end')
    const sent = []
    for (let i = 0; i < 4; i += 1) { s.send('turn/start'); s.send('step/start'); sent.push(s.compact({ error: TRUNCATED })); s.send('step/end'); s.send('turn/end', { reason: { kind: 'error' } }) }
    expect(sent).toEqual([true, true, false, false])
  })

  it('is not reset by a retry of the same request', () => {
    const { on } = rig(); const s = on()
    for (let i = 0; i < 2; i += 1) { s.compact({ error: SMALL }); s.send('step/start'); s.request(); s.request(); s.send('step/end') }
    expect(s.compact()).toBe(false)
  })

  it('never pauses an engine whose compactions succeed on every step', () => {
    const { on } = rig(); const s = on()
    for (let i = 0; i < 8; i += 1) { expect(s.compact()).toBe(true); s.step() }
  })

  it('does not count a success that was followed by an unrelated log line', () => {
    const { on, pause } = rig(); const s = on()
    for (let i = 0; i < 4; i += 1) { expect(s.compact()).toBe(true); pause.onLog('compaction (step pressure): shadowed 3 surface nodes'); s.step() }
  })

  it('tries again when the history has doubled, for the whole step, then waits for double again', () => {
    const { on, report } = rig(); const s = on()
    for (let i = 0; i < 2; i += 1) { s.compact({ chars: 1000, error: SMALL }); s.step() }
    expect(s.compact({ chars: 1500 })).toBe(false); s.step()
    expect(s.compact({ chars: 2500 })).toBe(true)
    expect(s.compact({ chars: 100, error: SMALL })).toBe(true); s.step()
    expect(s.compact({ chars: 4000 })).toBe(false); s.step()
    expect(s.compact({ chars: 5500 })).toBe(true)
    expect(report).toHaveBeenCalledTimes(1)
  })

  it('starts over after a step that needed no compaction', () => {
    const { on } = rig(); const s = on()
    for (let i = 0; i < 3; i += 1) { s.compact({ error: SMALL }); s.step() }
    expect(s.paused()).toBe(true)
    s.step()
    expect(s.paused()).toBe(false)
    expect(s.compact({ error: SMALL })).toBe(true)
  })

  it('keeps the count across turns', () => {
    const { on } = rig(); const s = on()
    s.send('turn/start'); s.step()
    for (let i = 0; i < 2; i += 1) { s.compact({ error: SMALL }); s.step() }
    s.send('turn/end'); s.send('turn/start')
    expect(s.compact()).toBe(false)
  })

  it('always lets a manual compaction through and clears the pause when it works', () => {
    const { on } = rig(); const s = on()
    for (let i = 0; i < 3; i += 1) { s.compact({ error: SMALL }); s.step() }
    s.send('turn/end')
    expect(s.compact({ turn: null, error: SMALL })).toBe(true)
    expect(s.paused()).toBe(true)
    expect(s.compact({ turn: null })).toBe(true)
    expect(s.paused()).toBe(false)
  })

  it('always lets overflow recovery through', () => {
    const { on } = rig(); const s = on()
    for (let i = 0; i < 3; i += 1) { s.compact({ error: SMALL }); s.step() }
    s.send('step/start'); s.request()
    expect(s.compact({ chars: 10 })).toBe(true)
    s.send('step/end')
    expect(s.paused()).toBe(false)
  })

  it.each(['503: Loading model', 'connect ECONNREFUSED 127.0.0.1:8081', 'pi-ai stream idle timeout after 300000ms', 'user stop'])('does not count a request that failed for another reason: %s', (error) => {
    const { on, report } = rig(); const s = on()
    for (let i = 0; i < 6; i += 1) { expect(s.compact({ error })).toBe(true); s.step() }
    for (let i = 0; i < 6; i += 1) { s.send('turn/start'); expect(s.compact({ error })).toBe(true); s.send('turn/end', { reason: { kind: 'error' } }) }
    expect(report).not.toHaveBeenCalled()
  })

  it('keeps the count through a server error in between', () => {
    const { on } = rig(); const s = on()
    for (const error of [SMALL, '503: Loading model', SMALL]) { expect(s.compact({ error })).toBe(true); s.step() }
    expect(s.compact()).toBe(false)
  })

  it('counts a summary request that is itself too large for the model', () => {
    const { on } = rig(); const s = on(); const finish = { kind: 'error', failure: { code: 'CONTEXT_WINDOW_EXCEEDED', message: 'x' } }
    const sent = []
    for (let i = 0; i < 3; i += 1) { sent.push(s.compact({ error: 'prompt too long', finish })); s.step() }
    expect(sent).toEqual([true, true, false])
  })

  it('tries once after five skipped steps even if the history barely grows', () => {
    const { on, report } = rig(); const s = on(); const sent = []
    for (let i = 0; i < 24; i += 1) { sent.push(s.compact({ error: SMALL })); s.step() }
    expect(sent.map((x, i) => (x ? i : -1)).filter((i) => i >= 0)).toEqual([0, 1, 7, 13, 19])
    expect(report).toHaveBeenCalledTimes(1)
  })

  it('forgets a session that was disposed', () => {
    const { on, pause } = rig(); const s = on()
    s.compact({ error: SMALL }); s.step(); s.send('turn/end')
    expect(pause.size()).toBe(1)
    pause.forget('s1')
    expect(pause.size()).toBe(0)
  })

  it('does not count a turn the user stopped after its compaction worked', () => {
    const { on } = rig(); const s = on()
    for (let i = 0; i < 5; i += 1) { s.send('turn/start'); expect(s.compact()).toBe(true); s.send('turn/end', { reason: { kind: 'aborted' } }) }
  })

  it('does not take another failed turn for a failed switch', () => {
    const { on } = rig(); const s = on()
    for (let i = 0; i < 5; i += 1) { s.send('turn/start'); s.send('step/start'); expect(s.compact()).toBe(true); s.send('step/end'); s.send('turn/end', { reason: { kind: 'error', error: { code: 'QUEUE_TIMEOUT' } } }) }
  })

  it('counts a summary that came back without text', () => {
    const { on } = rig(); const s = on(); const sent = []
    for (let i = 0; i < 3; i += 1) { sent.push(s.compact({ error: 'summarization produced no text summary content' })); s.step() }
    expect(sent).toEqual([true, true, false])
  })

  it('counts a turn that failed before its step although each summary worked', () => {
    const { on } = rig(); const s = on(); const sent = []
    for (let i = 0; i < 3; i += 1) { s.send('turn/start'); sent.push(s.compact()); s.send('turn/end', { reason: { kind: 'error', error: { code: 'MODEL_SWITCH_COMPACTION_FAILED' } } }) }
    expect(sent).toEqual([true, true, false])
  })

  it('keeps sessions apart', () => {
    const { on } = rig(); const a = on('a'); const b = on('b')
    for (let i = 0; i < 3; i += 1) { a.compact({ error: SMALL }); a.step() }
    expect(a.paused()).toBe(true)
    expect(b.compact({ error: SMALL })).toBe(true)
  })

  it('counts a step the plugin marked itself', () => {
    const { on, pause } = rig(); const s = on()
    const sent = []
    for (let i = 0; i < 3; i += 1) { sent.push(s.compact()); pause.markNotHelped('s1'); s.step() }
    expect(sent).toEqual([true, true, false])
  })

  it('ignores ordinary requests and keeps no state for idle sessions', () => {
    const { on, pause } = rig(); const s = on()
    expect(pause.intercept({ sessionId: 's1', messages: history(10) })).toBeUndefined()
    expect(pause.intercept({ purpose: 'compaction', messages: history(10) })).toBeUndefined()
    s.send('turn/start'); s.step(); s.send('turn/end')
    expect(pause.size()).toBe(0)
  })
})
