import { describe, expect, it } from 'vitest'
import { checkSettings, compactionAdvice, isDefaultWindow, parseCompactionFailure, suggestedHeadroom, windowAdvice } from '../src/config-check.js'

// Exact texts from dsh 0.3.0 dsh-compaction-basic, as logged: "step compaction failed: <message>; continuing the turn"
const wrap = (m) => `step compaction failed: ${m}; continuing the turn`
const pressure = wrap('compaction-basic: pin/pin-b reserves 1024 completion tokens and 65536 headroom tokens of its 32768-token context window, leaving no pressure budget; reduce the effective request maxTokens or compaction headroomTokens, or configure a larger adapter model contextWindow')
const message = wrap("compaction-basic: pin/qwen/q3 reserves 40000 completion tokens of its 32768-token context window, leaving no message budget; configure the adapter model's contextWindow above the effective request maxTokens")
const retain = wrap('BasicCompactionConfig: pin/pin-a retainTokens (30000) must be less than threshold tokens 20000')
const capacity = wrap('compaction-basic: no context capacity for pin/pin-a; configure contextWindow on that adapter model')

describe('parseCompactionFailure', () => {
  it('reads the four config errors', () => {
    expect(parseCompactionFailure(pressure)).toEqual({ kind: 'pressure', route: 'pin', model: 'pin-b', reserved: 1024, headroom: 65536, window: 32768 })
    expect(parseCompactionFailure(message)).toEqual({ kind: 'message', route: 'pin', model: 'qwen/q3', reserved: 40000, window: 32768 })
    expect(parseCompactionFailure(retain)).toEqual({ kind: 'retain', route: 'pin', model: 'pin-a', retain: 30000, threshold: 20000 })
    expect(parseCompactionFailure(capacity)).toEqual({ kind: 'capacity', route: 'pin', model: 'pin-a' })
  })
  it('reads model ids with spaces', () => {
    const spaced = wrap('compaction-basic: pin/My Model 7B reserves 1024 completion tokens and 65536 headroom tokens of its 32768-token context window, leaving no pressure budget; reduce it')
    expect(parseCompactionFailure(spaced)).toMatchObject({ route: 'pin', model: 'My Model 7B', window: 32768 })
  })
  it('ignores summary failures and anything else', () => {
    expect(parseCompactionFailure(wrap('pi-ai stream idle timeout after 300000ms'))).toBeUndefined()
    expect(parseCompactionFailure('something else')).toBeUndefined()
    expect(parseCompactionFailure(undefined)).toBeUndefined()
  })
})

describe('suggestedHeadroom', () => {
  it('is an eighth of the room between 4096 and 16384, and a quarter of it on tiny windows', () => {
    expect(suggestedHeadroom(131072, 32768)).toBe(12288)
    expect(suggestedHeadroom(262144, 32768)).toBe(16384)
    expect(suggestedHeadroom(32768, 16384)).toBe(4096)
    expect(suggestedHeadroom(32768, 20000)).toBe(3192)
    expect(suggestedHeadroom(8192, 6144)).toBe(512)
  })
  // compaction-basic's own constraints (resolveCompactSpec, defaults thresholdRatio 0.8, retainRatio 0.16)
  const valid = (window, reserved, headroom) => {
    const messageBudget = window - reserved
    const pressure = messageBudget - headroom
    const threshold = Math.floor(Math.min(window * 0.8, pressure))
    const retain = Math.floor(messageBudget * 0.16)
    return messageBudget > 0 && pressure > 0 && retain < threshold
  }
  it('always gives a headroom compaction-basic accepts', () => {
    for (const window of [4096, 8192, 16384, 32768, 65536, 98304, 131072, 262144]) {
      for (const share of [0.05, 0.25, 0.5, 0.75, 0.9]) {
        const reserved = Math.floor(window * share)
        expect(valid(window, reserved, suggestedHeadroom(window, reserved)), `${window}/${reserved}`).toBe(true)
      }
    }
  })
})

describe('compactionAdvice', () => {
  it('pressure: says compaction is off and gives the modelPolicies entry and where it goes', () => {
    const t = compactionAdvice(parseCompactionFailure(pressure))
    expect(t.startsWith('context-budget: ')).toBe(true)
    expect(t).toContain('pin/pin-b')
    expect(t).toContain('compaction is off')
    expect(t).toMatch(/already.*entry for this model.*edit/s)
    expect(t).toContain('- provider: pin\n')
    expect(t).toContain('model: pin-b\n')
    expect(t).toContain('headroomTokens: 4096')
    expect(t).not.toContain('.agent-presets')
    expect(t).toContain('https://github.com/d3vmeh/dsh-context-budget#changing-dshs-compaction-settings')
    expect(t).not.toContain('maxTokens to')
  })
  it('pressure with maxTokens eating the window also suggests lowering maxTokens', () => {
    const t = compactionAdvice({ kind: 'pressure', route: 'r', model: 'm', reserved: 28000, headroom: 65536, window: 32768 })
    expect(t).toContain('lower the model\'s maxTokens to 8192')
    expect(t).toContain('headroomTokens: 1192')
  })
  it('message: lowers maxTokens, and adds headroom when the default would still not fit', () => {
    const small = compactionAdvice(parseCompactionFailure(message))
    expect(small).toContain('lower the model\'s maxTokens to 8192')
    expect(small).toContain('headroomTokens: 4096')
    const big = compactionAdvice({ kind: 'message', route: 'r', model: 'm', reserved: 300000, window: 262144 })
    expect(big).toContain('lower the model\'s maxTokens to 65536')
    expect(big).not.toContain('headroomTokens')
  })
  it('retain tells the user to edit the one entry and drop retainRatio', () => {
    const r = compactionAdvice(parseCompactionFailure(retain))
    expect(r).toContain('retainTokens: 10000')
    expect(r).toContain('remove retainRatio')
  })
  it('capacity points at the row that serves the route', () => {
    expect(compactionAdvice(parseCompactionFailure(capacity))).toContain('contextWindow')
    expect(compactionAdvice(parseCompactionFailure(capacity))).toContain('serves this route')
  })
})

describe('headroom advice keeps summaries long enough', () => {
  // On dsh 0.2 and later headroomTokens is also the longest a summary can be, unless maxTokens is set next to it.
  it('always sets maxTokens together with headroomTokens', () => {
    for (const p of [{ window: 32768, reserved: 16384 }, { window: 131072, reserved: 120000 }, { window: 65536, reserved: 8192 }]) {
      const t = compactionAdvice({ kind: 'pressure', route: 'r', model: 'm', headroom: 65536, ...p })
      const [, headroom, maxTokens] = /headroomTokens: (\d+)\n\s+maxTokens: (\d+)/.exec(t).map(Number)
      expect(maxTokens).toBeGreaterThanOrEqual(headroom)
      expect(maxTokens).toBeLessThanOrEqual(p.reserved + headroom)
    }
    expect(compactionAdvice(parseCompactionFailure(message))).toMatch(/headroomTokens: 4096\n\s+maxTokens: 11264/)
  })
})

describe('checkSettings', () => {
  const base = { route: 'r', model: 'm', window: 131072, reserved: 32768, headroom: 65536, ratio: 0.8, retainRatio: 0.16 }
  const check = (o = {}) => checkSettings({ ...base, ...o })
  it('warns when headroom starts compaction before the window is half full, and says what the new setting gives', () => {
    const { kind, text } = check()
    expect(kind).toBe('early')
    expect(text).toMatch(/^context-budget: dsh compacts r\/m at about 32768 tokens, when its 131072-token window is only 25% full/)
    expect(text).toMatch(/headroomTokens: 12288\n\s+maxTokens: 16384/)
    expect(text).toMatch(/about 86016 tokens \(66%\)/)
    expect(text).not.toMatch(/lower the model's maxTokens/)
  })
  it('leaves the reply out when nothing is kept for it', () => {
    const { text } = check({ window: 100000, reserved: 0 })
    expect(text).toMatch(/It keeps 65536 free as compaction headroom\./)
    expect(check({ window: 60000, reserved: 0 }).text).toMatch(/Its 60000-token window minus 65536 compaction headroom leaves nothing/)
  })
  it('also points at maxTokens when that takes a large part of the window', () => {
    expect(check({ window: 262144, reserved: 131072 }).text).toMatch(/lower the model's maxTokens/)
  })
  it('is quiet from half the window on, and when the user chose a low ratio', () => {
    expect(check({ window: 262144, reserved: 65536 })).toBeUndefined()
    expect(check({ window: 262144, headroom: 16384, ratio: 0.45 })).toBeUndefined()
  })
  it('gives one message when headroom leaves less than compaction keeps', () => {
    // dsh rejects this with a retainTokens error; a smaller retainTokens would make it compact at 6080 tokens.
    const { kind, text } = check({ window: 88000, reserved: 16384 })
    expect(kind).toBe('off')
    expect(text).toMatch(/compaction is off for r\/m/)
    expect(text).toMatch(/headroomTokens: 8952/)
    expect(text).not.toMatch(/retainTokens:|dsh compacts/)
  })
  const fields = (text) => Object.fromEntries([...text.matchAll(/^ {8}(\w+): (\d+)$/gm)].map((m) => [m[1], Number(m[2])]))
  it('lowers retainTokens too when the new trigger would still be below it', () => {
    const first = check({ window: 32768, reserved: 16384, retainTokens: 16000 })
    expect(fields(first.text)).toEqual({ headroomTokens: 4096, maxTokens: 16384, retainTokens: 6144 })
    expect(first.text).toMatch(/remove retainRatio/)
    const applied = check({ window: 32768, reserved: 16384, retainTokens: 16000, headroom: 4096 })
    expect(applied.kind).toBe('off')
    expect(fields(applied.text).retainTokens).toBe(6144)
  })
  it('solves the problem in one round', () => {
    for (const ratio of [0.5, 0.8, 1]) for (const retain of [{ retainRatio: 0.16 }, { retainTokens: 16000 }, { retainTokens: 60000 }]) {
      for (const window of [16384, 32768, 65536, 88000, 100000, 131072, 262144]) for (const reserved of [0, 4096, window / 4, window / 2, window, window * 2].map(Math.floor)) {
        const settings = { window, reserved, ratio, retainRatio: undefined, ...retain }
        const found = check(settings)
        if (found === undefined) continue
        const f = fields(found.text)
        const lowered = /Fix: lower the model's maxTokens to (\d+)/.exec(found.text)
        const after = { ...settings, ...(lowered && { reserved: Number(lowered[1]) }), ...(f.headroomTokens && { headroom: f.headroomTokens }), ...(f.retainTokens && { retainTokens: f.retainTokens, retainRatio: undefined }) }
        const name = JSON.stringify(settings)
        expect(check(after), name).toBeUndefined()
        if (f.maxTokens) expect(Math.floor(Math.min(window * ratio, window - after.reserved - after.headroom)) + f.maxTokens, name).toBeLessThanOrEqual(window)
      }
    }
  })
  it('finds the settings dsh rejects, each with its own fix', () => {
    expect(check({ window: 32768, reserved: 16384 })).toMatchObject({ kind: 'off', text: expect.stringMatching(/leaves nothing[\s\S]*headroomTokens: 4096/) })
    expect(check({ window: 32768, reserved: 40000 })).toMatchObject({ kind: 'off', text: expect.stringMatching(/lower the model's maxTokens to 8192/) })
    expect(check({ window: 262144, headroom: 16384, retainTokens: 230000 })).toMatchObject({ kind: 'off', text: expect.stringMatching(/retainTokens: 104857/) })
    expect(check({ window: undefined })).toMatchObject({ kind: 'off', text: expect.stringMatching(/does not know its context window/) })
  })
  it('knows that dsh 0.1 has no headroom', () => {
    expect(check({ headroom: undefined })).toBeUndefined()
  })
  it('never suggests something dsh would reject or that leaves no room for the summary', () => {
    for (const window of [8192, 16384, 32768, 65536, 80000, 88000, 100000, 131072, 200000, 262144, 1048576]) {
      for (const reserved of [0, 1024, window / 8, window / 4, window / 2, window * 0.9, window - 1].map(Math.floor)) {
        const found = check({ window, reserved })
        const m = /headroomTokens: (\d+)\n\s+maxTokens: (\d+)/.exec(found?.text ?? '')
        if (!m) continue
        const kept = /maxTokens to (\d+)/.exec(found.text) && !/Otherwise/.test(found.text) && found.kind === 'off' ? Math.min(reserved, Number(/maxTokens to (\d+)/.exec(found.text)[1])) : reserved
        const [headroom, longest] = [Number(m[1]), Number(m[2])]
        const trigger = Math.floor(Math.min(window * 0.8, window - kept - headroom))
        const name = `${window}/${reserved}`
        expect(trigger, name).toBeGreaterThan(Math.floor((window - kept) * 0.16))
        expect(trigger + longest, name).toBeLessThanOrEqual(window)
        expect(longest, name).toBeGreaterThanOrEqual(Math.min(headroom, 4096))
      }
    }
  })
  it('lets a summary be longer than a small headroom when there is space', () => {
    expect(Number(/maxTokens: (\d+)/.exec(check({ window: 65000, reserved: 0 }).text)[1])).toBeGreaterThan(8000)
  })
})

describe('dsh 0.4 leaves old messages out of a summary that has too little room', () => {
  const base = { route: 'r', model: 'm', window: 32768, reserved: 4096, headroom: 4096, ratio: 0.8, retainTokens: 0, minSummary: 7168 }
  const check = (o = {}) => checkSettings({ ...base, ...o })
  // dsh 0.4: a summary needs 4/3 of minSummaryTokens free, and 131072 more than that is not reached here
  const needs = (min) => Math.ceil(min * 4 / 3)
  it('warns about settings that fit dsh 0.3, and gives the one line to add', () => {
    const { kind, short, text } = check()
    expect(kind).toBe('shortened')
    expect(short).toBe('dsh can leave the oldest messages out of its summaries')
    expect(text).toMatch(/^context-budget: when dsh compacts r\/m, it can leave the oldest messages out of the summary\. It wants room for a summary of 7168 tokens \(minSummaryTokens\), and there is not enough at that point\./)
    expect(text).toMatch(/model: m\n\s+minSummaryTokens: 3072$/)
  })
  it('says nothing on older versions, which have no such setting', () => {
    expect(check({ minSummary: undefined })).toBeUndefined()
    expect(checkSettings({ ...base, headroom: 65536, minSummary: undefined }).text).not.toMatch(/minSummaryTokens/)
  })
  it('is quiet when there is room', () => {
    expect(check({ minSummary: 3072 })).toBeUndefined()
    expect(check({ window: 262144, headroom: 65536, reserved: 32768, minSummary: 16384 })).toBeUndefined()
  })
  it('is quiet when a summary just fits', () => {
    // the advice of 0.5.0 for a 128K window: 26214 free, 21846 plus the instruction needed
    expect(check({ window: 131072, reserved: 8192, headroom: 15360, minSummary: 16384 })).toBeUndefined()
    expect(check({ minSummary: 5952 })).toBeUndefined()      // 7936 of 8192
    expect(check({ minSummary: 6000 })?.kind).toBe('shortened')
  })
  it('counts the messages dsh keeps after the summary as room, because they are not part of the request', () => {
    expect(check({ minSummary: 5500, headroom: 4096, retainTokens: 4000 })).toBeUndefined()
    expect(check({ minSummary: 7168, headroom: 4096, retainTokens: 1000 })?.kind).toBe('shortened')
    expect(check({ minSummary: 7168, headroom: 4096, retainTokens: 4000 })).toBeUndefined()
  })
  it('never leaves a minimum above the maxTokens it suggests', () => {
    expect(check({ window: 131072, reserved: 32768, headroom: 65536, minSummary: 20000 }).text).toMatch(/maxTokens: 16384\n\s+minSummaryTokens: 16384/)
  })
  it('adds the setting to its other advice only when dsh would need it', () => {
    expect(check({ headroom: 65536, minSummary: 16384 }).text).toMatch(/headroomTokens: 4096\n\s+maxTokens: 7168\n\s+minSummaryTokens: 3072/)
    expect(check({ window: 131072, reserved: 32768, headroom: 65536, minSummary: 16384 }).text).not.toMatch(/minSummaryTokens/)
  })
  it('always suggests settings that leave room for the whole history plus some growth', () => {
    for (const window of [16384, 32768, 40960, 65536, 100000, 131072, 200000, 262144]) for (const reserved of [0, 2048, 4096, 8192, 16384, 32768]) for (const headroom of [65536, 16384, 4096]) for (const minSummary of [16384, 4096]) {
      const found = checkSettings({ ...base, window, reserved, headroom, minSummary })
      if (found === undefined || reserved >= window) continue
      const value = (name) => Number(new RegExp(`${name}: (\\d+)`).exec(found.text)?.[1] ?? NaN)
      if (Number.isNaN(value('headroomTokens')) && Number.isNaN(value('minSummaryTokens'))) continue
      const kept = /lower the model's maxTokens to (\d+)/.exec(found.text), used = kept && found.text.includes('takes up all of') ? Number(kept[1]) : reserved
      const trigger = Math.min(window * 0.8, window - used - (value('headroomTokens') || headroom))
      const min = value('minSummaryTokens') || Math.min(16384, value('maxTokens') || 16384)
      expect(needs(min), JSON.stringify({ window, reserved, headroom, minSummary, text: found.text })).toBeLessThanOrEqual((window - trigger) * 0.75)
      if (value('maxTokens')) expect(min).toBeLessThanOrEqual(value('maxTokens'))
    }
  })
})

describe('isDefaultWindow', () => {
  const d = (route) => [{ ns: 'llm-pi-ai', value: { providers: { pin: route } } }]
  it('is true only for an undeclared model at exactly 1,000,000', () => {
    expect(isDefaultWindow({ descriptors: d({ models: [{ id: 'm' }] }), provider: 'pin', model: 'm', resolvedWindow: 1000000 })).toBe(true)
    expect(isDefaultWindow({ descriptors: d({ defaultContextWindow: 1000000, models: [{ id: 'm' }] }), provider: 'pin', model: 'm', resolvedWindow: 1000000 })).toBe(true)
  })
  it('is false when the model, the route or the catalog sets a window', () => {
    expect(isDefaultWindow({ descriptors: d({ models: [{ id: 'm', contextWindow: 1000000 }] }), provider: 'pin', model: 'm', resolvedWindow: 1000000 })).toBe(false)
    expect(isDefaultWindow({ descriptors: d({ defaultContextWindow: 131072, models: [{ id: 'm' }] }), provider: 'pin', model: 'm', resolvedWindow: 131072 })).toBe(false)
    expect(isDefaultWindow({ descriptors: d({ models: [{ id: 'm' }] }), provider: 'pin', model: 'm', resolvedWindow: 262144 })).toBe(false)
    expect(isDefaultWindow({ descriptors: d({ models: [{ id: 'other' }] }), provider: 'pin', model: 'm', resolvedWindow: 1000000 })).toBe(false)
    expect(isDefaultWindow({ descriptors: undefined, provider: 'pin', model: 'm', resolvedWindow: 1000000 })).toBe(false)
  })
})

describe('windowAdvice', () => {
  it('names the route and model and the line to add to the existing row', () => {
    const t = windowAdvice('pin', 'm')
    expect(t.startsWith('context-budget: ')).toBe(true)
    expect(t).toContain('pin/m')
    expect(t).toContain('1,000,000')
    expect(t).toContain('contextWindow:')
    expect(t).toContain('existing "- id: llm-pi-ai" row')
  })
})
