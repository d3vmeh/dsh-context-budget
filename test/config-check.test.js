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
  it('does not call a headroom too large that it then suggests itself', () => {
    const { text } = check({ window: 32769, reserved: 32768, headroom: 4096, ratio: 0.5 })
    expect(text).toMatch(/lower the model's maxTokens to 8192/)
    expect(text).not.toMatch(/too large for this window|headroomTokens/)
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

// dsh 0.4 since 0.4.0-alpha.2, ported from dsh-compaction-basic 0.4.0-rc.1 (resolveCompactSpec, fittedOutputCap)
const fitted = (maxTokens, window, input) => { const room = window - input; return Math.min(maxTokens, Math.floor(room - Math.min(32768, room / 4))) }
function dsh04({ window, reserved, headroom, ratio, summaryMax, minSummary, retainTokens, retainRatio }) {
  const budget = window - headroom
  if (budget <= 0) return { error: 'pressure' }
  const threshold = Math.floor(Math.min(window * ratio, budget))
  if (minSummary !== undefined) {   // undefined here: another model writes the summaries
    const cap = fitted(summaryMax, window, threshold)
    if (cap < minSummary) return { error: 'summary', threshold, cap }
  }
  let retain = retainTokens   // 0 here: retainTail is off
  if (retain === undefined) {
    if (window - reserved <= 0) return { error: 'message' }
    retain = Math.floor((window - reserved) * retainRatio)
  }
  if (retain > 0 && retain >= threshold) return { error: 'retain', retain, threshold }
  return { threshold }
}
const fieldsOf = (text) => Object.fromEntries([...text.matchAll(/^ {8}(\w+): (\d+)$/gm)].map((m) => [m[1], Number(m[2])]))

describe('dsh 0.4: the reply reserve no longer moves the trigger, and a summary has to fit above it', () => {
  // dsh 0.4 defaults: headroom 32768, ratio 0.9, summaries up to 65536 and at least 16384, nothing kept after the summary
  const base = { route: 'r', model: 'm', window: 131072, reserved: 32768, headroom: 32768, ratio: 0.9, retainTokens: 0, summaryMax: 65536, minSummary: 16384, dsh04: true }
  const check = (o = {}) => checkSettings({ ...base, ...o })
  it('is quiet with the default settings on a window that has room for them', () => {
    expect(check()).toBeUndefined()
    expect(check({ window: 65536, reserved: 8192 })).toBeUndefined()   // compacts at exactly half
    expect(check({ window: 262144 })).toBeUndefined()
  })
  it('does not count the reply reserve', () => {
    expect(check({ reserved: 100000 })).toBeUndefined()
    expect(check({ reserved: 200000 })).toBeUndefined()   // dsh lowers the limit of such a request itself
    expect(checkSettings({ ...base, reserved: 100000, headroom: 32768, ratio: 0.8, dsh04: false })?.kind).toBe('off')
  })
  it('finds the three settings that switched compaction off in the live runs on 0.4.0-rc.1', () => {
    // what 0.5.2 itself advised for a 64K window with replies up to 8192
    const a = check({ window: 65536, reserved: 8192, headroom: 7168, summaryMax: 14336, minSummary: 5760 })
    expect(a.kind).toBe('off')
    expect(a.short).toBe('compaction is off')
    expect(a.text).toMatch(/^context-budget: compaction is off for r\/m\. dsh would compact at 58368 of its 65536 tokens, which leaves a summary at most 5376 tokens, and it wants at least 5760 \(minSummaryTokens\)\./)
    expect(fieldsOf(a.text)).toEqual({ minSummaryTokens: 2688 })
    // what 0.4.1 to 0.5.0 advised for a 128K window
    const b = check({ reserved: 8192, headroom: 15360, summaryMax: 16384, minSummary: 16384 })
    expect(b.text).toMatch(/compact at 115712 of its 131072 tokens, which leaves a summary at most 11520 tokens, and it wants at least 16384/)
    expect(fieldsOf(b.text)).toEqual({ minSummaryTokens: 5760 })
    // and for a 32K window
    expect(fieldsOf(check({ window: 32768, reserved: 4096, headroom: 4096, summaryMax: 16384, minSummary: 16384 }).text)).toEqual({ minSummaryTokens: 1536 })
  })
  it('is quiet once that line is added', () => {
    expect(check({ window: 65536, reserved: 8192, headroom: 7168, summaryMax: 14336, minSummary: 2688 })).toBeUndefined()
    expect(check({ window: 32768, reserved: 4096, headroom: 4096, summaryMax: 7168, minSummary: 3072 })).toBeUndefined()   // 0.5.1's advice for 32K
  })
  it('gives a larger headroom when the room is too small for any useful summary', () => {
    const { kind, text } = check({ window: 32768, headroom: 2048, ratio: 1, summaryMax: 4096, minSummary: 4096 })
    expect(kind).toBe('off')
    expect(fieldsOf(text)).toEqual({ headroomTokens: 8192, maxTokens: 6144, minSummaryTokens: 3072 })
  })
  it('leaves the size of summaries alone when another model writes them', () => {
    expect(check({ window: 65536, headroom: 7168, summaryMax: 14336, minSummary: undefined })).toBeUndefined()
  })
  it('says compaction is off when the default headroom is as large as the window', () => {
    const { kind, text } = check({ window: 32768, reserved: 4096 })
    expect(kind).toBe('off')
    expect(text).toMatch(/^context-budget: compaction is off for r\/m\. Its 32768-token window minus 32768 compaction headroom leaves nothing/)
    expect(text).not.toMatch(/reserved for the reply|lower the model's maxTokens/)
    expect(fieldsOf(text)).toEqual({ headroomTokens: 8192, maxTokens: 6144, minSummaryTokens: 3072 })
  })
  it('warns when the default headroom starts compaction before the window is half full', () => {
    const { kind, text } = check({ window: 40000, reserved: 8192 })
    expect(kind).toBe('early')
    expect(text).toMatch(/^context-budget: dsh compacts r\/m at about 7232 tokens, when its 40000-token window is only 18% full\. It keeps 32768 free as compaction headroom\./)
    expect(text).not.toMatch(/maxTokens\)|lower the model's maxTokens/)
    expect(fieldsOf(text)).toEqual({ headroomTokens: 10000, maxTokens: 7500, minSummaryTokens: 3750 })
    expect(text).toMatch(/about 30000 tokens \(75%\)/)
    expect(check({ window: 40000, headroom: 10000, summaryMax: 7500, minSummary: 3750 })).toBeUndefined()
  })
  it('keeps the old rules for messages kept after the summary (retainTail)', () => {
    const kept = check({ headroom: 16384, summaryMax: 8192, minSummary: 4096, retainTokens: 120000 })
    expect(kept.kind).toBe('off')
    expect(kept.text).toMatch(/less than the 120000 it keeps after compacting/)
    expect(check({ ratio: 0.5, retainTokens: 70000 }).text).toMatch(/retainTokens: 32768/)
    // a share of the window minus the reply reserve: the one place dsh 0.4 still reads it
    expect(check({ window: 32768, reserved: 40000, headroom: 8192, summaryMax: 6144, minSummary: 3072, retainTokens: undefined, retainRatio: 0.16 }).text).toMatch(/lower the model's maxTokens to 8192/)
    expect(check({ window: 32768, reserved: 40000, headroom: 8192, summaryMax: 6144, minSummary: 3072 })).toBeUndefined()
  })
  const grid = function* () {
    for (const window of [4096, 16384, 32768, 40000, 65536, 100000, 131072, 262144, 1048576]) for (const reserved of [0, 4096, 16384, 32768, window]) {
      for (const headroom of [2048, 4096, 7168, 15360, 32768, 65536]) for (const ratio of [0.5, 0.8, 0.9, 1]) {
        for (const [summaryMax, minSummary] of [[65536, 16384], [headroom, Math.min(16384, headroom)], [16384, 16384], [14336, 5760], [7168, 3072], [16384, undefined]]) {
          for (const retain of [{ retainTokens: 0 }, { retainTokens: 16000 }, { retainTokens: undefined, retainRatio: 0.16 }]) yield { ...base, window, reserved, headroom, ratio, summaryMax, minSummary, ...retain }
        }
      }
    }
  }
  it('says compaction is off exactly when dsh 0.4 refuses the settings', () => {
    let refused = 0
    for (const facts of grid()) {
      const dsh = dsh04(facts)
      if (dsh.error) refused++
      expect(checkSettings(facts)?.kind === 'off', JSON.stringify(facts)).toBe(dsh.error !== undefined)
    }
    expect(refused).toBeGreaterThan(100)
  })
  it('gives settings that dsh 0.4 accepts, in one round', () => {
    let fixed = 0
    for (const facts of grid()) {
      const found = checkSettings(facts)
      if (found === undefined) continue
      const f = fieldsOf(found.text), lowered = /Fix: lower the model's maxTokens to (\d+)/.exec(found.text)
      const after = {
        ...facts,
        ...(lowered && { reserved: Number(lowered[1]) }),
        ...(f.headroomTokens && { headroom: f.headroomTokens }),
        ...(f.maxTokens && { summaryMax: f.maxTokens }),
        ...(f.minSummaryTokens && { minSummary: f.minSummaryTokens }),
        ...(f.retainTokens && { retainTokens: f.retainTokens, retainRatio: undefined }),
      }
      const name = JSON.stringify({ facts, text: found.text })
      if (after.minSummary !== undefined) expect(after.minSummary, name).toBeLessThanOrEqual(after.summaryMax)   // dsh refuses to load otherwise
      expect(dsh04(after).error, name).toBeUndefined()
      expect(checkSettings(after), name).toBeUndefined()
      fixed++
    }
    expect(fixed).toBeGreaterThan(100)
  })
  it('leaves a summary room for a history that has grown past the trigger', () => {
    for (const facts of grid()) {
      const f = fieldsOf(checkSettings(facts)?.text ?? '')
      if (!f.minSummaryTokens) continue
      const after = { ...facts, headroom: f.headroomTokens ?? facts.headroom, summaryMax: f.maxTokens ?? facts.summaryMax }
      const { threshold } = dsh04({ ...after, minSummary: f.minSummaryTokens, retainTokens: 0 })
      const grown = threshold + Math.floor((facts.window - threshold) / 3)
      expect(fitted(after.summaryMax, facts.window, grown), JSON.stringify(facts)).toBeGreaterThanOrEqual(f.minSummaryTokens)
    }
  })
  it('says that minSummaryTokens has to go again on dsh 0.3, whenever it names that setting', () => {
    const back = /minSummaryTokens is new in dsh 0\.4\. Take that line out again if you go back to dsh 0\.3, which refuses it\./
    expect(check({ window: 32768 }).text).toMatch(back)
    expect(check({ window: 40000 }).text).toMatch(back)
    expect(check({ window: 65536, headroom: 7168, summaryMax: 14336, minSummary: 5760 }).text).toMatch(back)
    expect(check({ ratio: 0.5, retainTokens: 70000 }).text).not.toMatch(/dsh 0\.3/)
  })
  it('leaves the hint about the reply reserve out, however large that is', () => {
    expect(check({ window: 32768, reserved: 30000 }).text).not.toMatch(/reply reserve|lower the model's maxTokens/)
  })
  it('works out what is kept after the summary from the window minus the reply reserve, as dsh does', () => {
    // 80% of 24576 is below the new trigger of 24576, 80% of 32768 would not be
    expect(fieldsOf(check({ window: 32768, reserved: 8192, retainTokens: undefined, retainRatio: 0.8 }).text)).toEqual({ headroomTokens: 8192, maxTokens: 6144, minSummaryTokens: 3072 })
    expect(fieldsOf(check({ window: 32768, reserved: 0, retainTokens: undefined, retainRatio: 0.8 }).text)).toMatchObject({ retainTokens: 12288 })
  })
  it('names a summary that would not fit as the second problem, and not a headroom that is too large', () => {
    const { text } = check({ reserved: 131072, headroom: 8192, summaryMax: 16384, minSummary: 16384, retainTokens: undefined, retainRatio: 0.16 })
    expect(text).toMatch(/lower the model's maxTokens to 32768/)
    expect(text).toMatch(/A summary of 16384 tokens \(minSummaryTokens\) would not fit above the point where dsh compacts either\./)
    expect(text).not.toMatch(/too large for this window/)
  })
  it('names the summary first when dsh would also compact early, as dsh does', () => {
    const big = { reserved: 32768, window: 32768, retainTokens: undefined, retainRatio: 0.16 }
    const { text } = check({ ...big, headroom: 1024, ratio: 0.45, summaryMax: 16384, minSummary: 16384 })
    expect(text).toMatch(/A summary of 16384 tokens \(minSummaryTokens\) would not fit/)
    expect(text).not.toMatch(/too large for this window/)
    // a summary that just fits is not named: 3/4 of the 16384 that stay free
    expect(check({ ...big, window: 65536, reserved: 65536, headroom: 16384, summaryMax: 12288, minSummary: 12288 }).text).not.toMatch(/would not fit|too large/)
    expect(check({ ...big, window: 65536, reserved: 65536, headroom: 16384, summaryMax: 12289, minSummary: 12289 }).text).toMatch(/A summary of 12289 tokens/)
  })
  it('never names minSummaryTokens for older versions, which refuse the setting', () => {
    for (const window of [16384, 32768, 65536, 131072]) for (const reserved of [0, 4096, 16384, 32768, window]) for (const headroom of [4096, 65536]) {
      expect(checkSettings({ route: 'r', model: 'm', window, reserved, headroom, ratio: 0.8, retainRatio: 0.16 })?.text ?? '').not.toMatch(/minSummaryTokens/)
    }
  })
})

describe('the config errors dsh 0.4 added', () => {
  const summary = wrap('compaction-basic: room/room-m compacts at 58368 tokens of its 65536-token context window, which leaves a summary at most 5376 output tokens, fewer than minSummaryTokens (5760); raise compaction headroomTokens, lower thresholdRatio, or lower minSummaryTokens')
  const pressure04 = wrap('compaction-basic: pin/pin-b keeps 32768 headroom tokens free of its 32768-token context window, leaving no pressure budget; reduce compaction headroomTokens or configure a larger adapter model contextWindow')
  const message04 = wrap("compaction-basic: pin/pin-b reserves 40000 completion tokens of its 32768-token context window, leaving no message budget for retainRatio; configure the adapter model's contextWindow above the effective request maxTokens, or set retainTokens")
  it('reads them', () => {
    expect(parseCompactionFailure(summary)).toEqual({ kind: 'summary', route: 'room', model: 'room-m', threshold: 58368, window: 65536, cap: 5376, minSummary: 5760, dsh04: true })
    expect(parseCompactionFailure(pressure04)).toEqual({ kind: 'pressure', route: 'pin', model: 'pin-b', reserved: 0, headroom: 32768, window: 32768, dsh04: true })
    expect(parseCompactionFailure(message04)).toEqual({ kind: 'message', route: 'pin', model: 'pin-b', reserved: 40000, window: 32768, dsh04: true })
  })
  it('explains a summary that does not fit with the one line to add', () => {
    const t = compactionAdvice(parseCompactionFailure(summary))
    expect(t).toMatch(/^context-budget: compaction is off for room\/room-m\. dsh would compact at 58368 of its 65536 tokens, which leaves a summary at most 5376 tokens, and it wants at least 5760 \(minSummaryTokens\)\. The context will grow until the server refuses it\./)
    expect(fieldsOf(t)).toEqual({ minSummaryTokens: 2688 })
    expect(t).toContain('- provider: room\n')
  })
  it('explains a headroom as large as the window with settings for dsh 0.4', () => {
    const t = compactionAdvice(parseCompactionFailure(pressure04))
    expect(t).toMatch(/compaction is off for pin\/pin-b\. Its 32768-token window minus 32768 compaction headroom leaves nothing/)
    expect(fieldsOf(t)).toEqual({ headroomTokens: 8192, maxTokens: 6144, minSummaryTokens: 3072 })
  })
  it('assumes the defaults of dsh 0.4 when the log line is all it has', () => {
    // with dsh 0.3's ratio of 0.8 the trigger would be lower and the minimum 16384
    const t = compactionAdvice(parseCompactionFailure(wrap('compaction-basic: pin/pin-b keeps 300000 headroom tokens free of its 262144-token context window, leaving no pressure budget; reduce it')))
    expect(fieldsOf(t)).toEqual({ headroomTokens: 32768, maxTokens: 16384, minSummaryTokens: 12288 })
  })
  it('explains a reply reserve larger than the window, and the default headroom when that would not fit either', () => {
    const t = compactionAdvice(parseCompactionFailure(message04))
    expect(t).toMatch(/lower the model's maxTokens to 8192/)
    expect(t).toMatch(/The 32768-token compaction headroom is too large for this window too/)
    expect(fieldsOf(t)).toMatchObject({ headroomTokens: 8192, maxTokens: 6144, minSummaryTokens: 3072 })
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
