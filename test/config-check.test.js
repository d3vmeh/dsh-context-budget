import { describe, expect, it } from 'vitest'
import { compactionAdvice, isDefaultWindow, parseCompactionFailure, suggestedHeadroom, windowAdvice } from '../src/config-check.js'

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
  it('is 4096 when there is room, a quarter of the room otherwise', () => {
    expect(suggestedHeadroom(131072, 32768)).toBe(4096)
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
    expect(t).toContain('one entry for this provider and model')
    expect(t).toContain('- provider: pin\n')
    expect(t).toContain('model: pin-b\n')
    expect(t).toContain('headroomTokens: 4096')
    expect(t).toContain('.agent-presets/<id>/agent.cordis.yml')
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
