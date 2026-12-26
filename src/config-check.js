// Plain-language fixes for compaction config errors that dsh only writes to its in-memory log,
// for routes whose context window silently defaults to 1,000,000 tokens, and for compaction that starts
// long before the window is full.

const DSH_DEFAULT_WINDOW = 1000000
const FAILED = 'step compaction failed: '
const DSH_DEFAULT_HEADROOM = 65536
const DSH_DEFAULT_RATIO = 0.8
const DSH_DEFAULT_RETAIN = 0.16
const DROP_RATIO = ' (and remove retainRatio from it if it has one)'
const LEAST_ROOM = 2048   // below this, only a smaller maxTokens helps
// Where the setting goes depends on the dsh version, and a wrong patch can empty a preset: too long for a message.
const HOW_TO = 'https://github.com/d3vmeh/dsh-context-budget#changing-dshs-compaction-settings'
const LONGEST_SUMMARY = 16384
// dsh 0.4 (from 0.4.0-alpha.2) compacts at min(window * ratio, window - headroom): the reply reserve no longer
// counts. In return a summary has to fit above that point, or dsh switches automatic compaction off.
const DSH04_DEFAULT_HEADROOM = 32768
const DSH04_DEFAULT_RATIO = 0.9
const LEAST_SUMMARY = 1024   // a shorter summary is not worth having: then suggest more headroom
/** dsh 0.4's fittedOutputCap: what a summary can get when the request is `input` tokens long. */
const summaryCap = (maxTokens, window, input) => {
  const room = window - input
  return Math.min(maxTokens ?? Infinity, Math.floor(room - Math.min(32768, room / 4)))
}

const target = (key) => {
  const slash = key.indexOf('/')
  return slash > 0 ? { route: key.slice(0, slash), model: key.slice(slash + 1) } : undefined
}

/** The compaction-basic config error inside a "step compaction failed:" log line, or undefined. */
export function parseCompactionFailure(text) {
  if (typeof text !== 'string' || !text.startsWith(FAILED)) return undefined
  const m = text.slice(FAILED.length)
  let hit = /^compaction-basic: (.+?) reserves (\d+) completion tokens and (\d+) headroom tokens of its (\d+)-token context window, leaving no pressure budget/.exec(m)
  if (hit) return { kind: 'pressure', ...target(hit[1]), reserved: Number(hit[2]), headroom: Number(hit[3]), window: Number(hit[4]) }
  hit = /^compaction-basic: (.+?) keeps (\d+) headroom tokens free of its (\d+)-token context window, leaving no pressure budget/.exec(m)
  if (hit) return { kind: 'pressure', ...target(hit[1]), reserved: 0, headroom: Number(hit[2]), window: Number(hit[3]), dsh04: true }
  hit = /^compaction-basic: (.+?) compacts at (\d+) tokens of its (\d+)-token context window, which leaves a summary at most (-?\d+) output tokens, fewer than minSummaryTokens \((\d+)\)/.exec(m)
  if (hit) return { kind: 'summary', ...target(hit[1]), threshold: Number(hit[2]), window: Number(hit[3]), cap: Number(hit[4]), minSummary: Number(hit[5]), dsh04: true }
  hit = /^compaction-basic: (.+?) reserves (\d+) completion tokens of its (\d+)-token context window, leaving no message budget( for retainRatio)?/.exec(m)
  if (hit) return { kind: 'message', ...target(hit[1]), reserved: Number(hit[2]), window: Number(hit[3]), ...(hit[4] && { dsh04: true }) }
  hit = /^BasicCompactionConfig: (.+?) retainTokens \((\d+)\) must be less than threshold tokens (\d+)/.exec(m)
  if (hit) return { kind: 'retain', ...target(hit[1]), retain: Number(hit[2]), threshold: Number(hit[3]) }
  hit = /^compaction-basic: no context capacity for (.+?);/.exec(m)
  if (hit) return { kind: 'capacity', ...target(hit[1]) }
  return undefined
}

/** Headroom that leaves compaction room to work: an eighth of what is left, between 4096 and 16384. */
export function suggestedHeadroom(window, reserved) {
  const room = window - reserved
  // On a tiny window, a quarter of the room keeps the trigger well above what compaction-basic retains (16% by default).
  return room >= 16384 ? Math.min(16384, Math.max(4096, Math.floor(room / 8))) : Math.max(1, Math.floor(room / 4))
}
/** The same for dsh 0.4, where the headroom is all that stays free: a quarter of the window, at most dsh's own default. */
const suggestedHeadroom04 = (window) => Math.max(1, Math.min(DSH04_DEFAULT_HEADROOM, Math.floor(window / 4)))

// dsh refuses a second modelPolicies entry for the same provider and model.
const policy = (route, model, fields, extra = '') => [
  `  Give dsh's compaction these settings (how: ${HOW_TO}).`,
  `  If there is already an entry for this model, edit that one${extra}:`,
  `    modelPolicies:`,
  `      - provider: ${route}`,
  `        model: ${model}`,
  ...Object.entries(fields).map(([field, value]) => `        ${field}: ${value}`),
  ...(fields.minSummaryTokens === undefined ? [] : [`  minSummaryTokens is new in dsh 0.4. Take that line out again if you go back to dsh 0.3, which refuses it.`]),
]
/**
 * Settings for dsh 0.4. The summary gets three quarters of the headroom, which is what dsh allows at the trigger.
 * minSummaryTokens is half of that, so a history that has grown past the trigger still gets a whole summary. It is
 * always named: dsh refuses to load a minimum above maxTokens, and an entry may already have a larger one.
 */
const headroomFields04 = ({ window, reserved = 0, ratio = DSH04_DEFAULT_RATIO, retainTokens, retainRatio }) => {
  const headroomTokens = suggestedHeadroom04(window)
  const trigger = Math.floor(Math.min(window * ratio, window - headroomTokens))
  const maxTokens = Math.min(LONGEST_SUMMARY, Math.max(1, Math.floor(headroomTokens * 3 / 4)))
  // dsh 0.4 keeps nothing after the summary unless retainTail is set
  const retain = retainTokens ?? (retainRatio === undefined ? 0 : Math.floor((window - reserved) * retainRatio))
  return {
    headroomTokens,
    maxTokens,
    minSummaryTokens: Math.max(1, Math.min(maxTokens, Math.floor((window - trigger) * 3 / 8))),
    ...(retain >= trigger && { retainTokens: Math.floor(trigger / 2) }),
  }
}

/** Without maxTokens, dsh would also use the headroom as the longest a summary can be. Give it the space that is free then. */
const headroomFields = (p) => {
  if (p.dsh04) return headroomFields04(p)
  const { window, reserved, ratio = DSH_DEFAULT_RATIO, retainTokens, retainRatio = DSH_DEFAULT_RETAIN } = p
  const headroomTokens = suggestedHeadroom(window, reserved)
  const trigger = Math.floor(Math.min(window * ratio, window - reserved - headroomTokens))
  const maxTokens = Math.min(LONGEST_SUMMARY, Math.max(headroomTokens, window - trigger - 1024))
  const retain = retainTokens ?? Math.floor((window - reserved) * retainRatio)
  return {
    headroomTokens,
    maxTokens,
    // dsh refuses to keep as much as it compacts at.
    ...(retain >= trigger && { retainTokens: Math.floor(trigger / 2) }),
  }
}
const headroomPolicy = (p, fields = headroomFields(p)) => policy(p.route, p.model, fields, fields.retainTokens === undefined ? '' : DROP_RATIO)
const MAXTOKENS_WHERE = `under that model in the existing "- id: llm-pi-ai" row of your profile's cordis.patch.yml (or in the agent preset, if it sets maxTokens itself)`

/** The message for one parsed compaction config error. */
export function compactionAdvice(p) {
  const name = `${p.route}/${p.model}`
  if (p.kind === 'summary') {
    const least = Math.floor((p.window - p.threshold) * 3 / 8)   // half of what dsh allows a summary at the trigger
    const fields = least >= LEAST_SUMMARY && !p.early ? { minSummaryTokens: least, ...(p.lowerRetain !== undefined && { retainTokens: p.lowerRetain }) } : headroomFields(p)
    return [
      `context-budget: compaction is off for ${name}. dsh would compact at ${p.threshold} of its ${p.window} tokens, which leaves a summary at most ${p.cap} tokens, and it wants at least ${p.minSummary} (minSummaryTokens). The context will grow until the server refuses it.`,
      ...policy(p.route, p.model, fields, fields.retainTokens === undefined ? '' : DROP_RATIO),
    ].join('\n')
  }
  const reserved = p.dsh04 ? 0 : p.reserved   // dsh 0.4 does not take the reply reserve off the trigger
  if (p.kind === 'pressure' && (p.dsh04 || p.window - reserved >= LEAST_ROOM)) {
    const lines = [
      `context-budget: compaction is off for ${name}. Its ${p.window}-token window${reserved > 0 ? ` minus ${reserved} reserved for the reply` : ''} minus ${p.headroom} compaction headroom leaves ${p.left === undefined ? 'nothing' : `${p.left}, less than the ${p.retain} it keeps after compacting`}, so the context will grow until the server refuses it.`,
    ]
    if (!p.dsh04 && p.window - reserved < 8192) {
      lines.push(`  The reply reserve takes most of the window. The simplest fix is to lower the model's maxTokens to ${Math.floor(p.window / 4)} ${MAXTOKENS_WHERE}. Otherwise:`)
    }
    return [...lines, ...headroomPolicy(p)].join('\n')
  }
  if (p.kind === 'message' || p.kind === 'pressure') {
    const lowered = Math.floor(p.window / 4)
    const lines = [`context-budget: compaction is off for ${name}. Its maxTokens (${p.reserved}) takes up all of its ${p.window}-token window. Fix: lower the model's maxTokens to ${lowered} ${MAXTOKENS_WHERE}.`]
    // dsh warns once per route per run, so name the next problem now if the default headroom would still not fit.
    const headroom = p.headroom ?? (p.dsh04 ? DSH04_DEFAULT_HEADROOM : DSH_DEFAULT_HEADROOM)
    const trigger = Math.min(p.window * (p.ratio ?? (p.dsh04 ? DSH04_DEFAULT_RATIO : DSH_DEFAULT_RATIO)), p.window - (p.dsh04 ? 0 : lowered) - headroom)
    const short = p.dsh04 && p.minSummary !== undefined && summaryCap(p.summaryMax, p.window, Math.floor(trigger)) < p.minSummary
    const large = trigger < p.window / 2 || trigger <= (p.retainTokens ?? (p.window - lowered) * (p.retainRatio ?? DSH_DEFAULT_RETAIN))
    if (short || large) {
      // A summary that does not fit is what dsh reports first, also when it would compact early.
      lines.push(short ? `  A summary of ${p.minSummary} tokens (minSummaryTokens) would not fit above the point where dsh compacts either.` : `  The ${headroom}-token compaction headroom is too large for this window too.`)
      lines.push(...headroomPolicy({ ...p, reserved: lowered }))
    }
    return lines.join('\n')
  }
  if (p.kind === 'retain') {
    return [
      `context-budget: compaction is off for ${name}. It is set to keep ${p.retain} tokens after compacting, but it only compacts at ${p.threshold}.`,
      ...policy(p.route, p.model, { retainTokens: Math.floor(p.threshold / 2) }, DROP_RATIO),
    ].join('\n')
  }
  return `context-budget: compaction is off for ${name}: dsh does not know its context window. Fix: add contextWindow (the server's real context size) to that model in the provider row that serves this route (for llm-pi-ai routes, under the model in the existing "- id: llm-pi-ai" row of your profile's cordis.patch.yml).`
}

/** The message for a model that dsh compacts too early. */
function earlyAdvice(facts) {
  const { route, model, window, headroom, ratio, trigger } = facts
  const reserved = facts.dsh04 ? 0 : facts.reserved
  const percent = (tokens) => Math.round((tokens / window) * 100)
  const fields = headroomFields(facts)
  const after = Math.floor(Math.min(window * ratio, window - reserved - fields.headroomTokens))
  const lines = [`context-budget: dsh compacts ${route}/${model} at about ${trigger} tokens, when its ${window}-token window is only ${percent(trigger)}% full. It keeps ${reserved > 0 ? `${reserved} free for the reply (maxTokens) and another ${headroom}` : `${headroom} free`} as compaction headroom.`]
  if (reserved > window / 4) lines.push(`  If you don't need replies that long, lower the model's maxTokens ${MAXTOKENS_WHERE}.`)
  lines.push(...headroomPolicy(facts, fields), `  With that it would compact at about ${after} tokens (${percent(after)}%).`)
  return lines.join('\n')
}

/**
 * The one thing to change in how dsh compacts a model, or undefined when it is fine. Follows
 * compaction-basic's resolveCompactSpec: trigger = min(window * ratio, window - reserved - headroom), and on
 * dsh 0.4 (`dsh04`) min(window * ratio, window - headroom) with a summary of `minSummary` tokens fitting above it.
 */
export function checkSettings(facts) {
  const { window, reserved, headroom, ratio, retainTokens, retainRatio, minSummary, summaryMax, dsh04 } = facts
  if (![reserved, headroom, ratio].every(Number.isFinite)) return undefined   // dsh 0.1 has no headroom
  const off = (failure) => ({ kind: 'off', short: 'compaction is off', text: compactionAdvice({ ...facts, ...failure }) })
  if (!Number.isFinite(window)) return off({ kind: 'capacity' })
  // dsh 0.4 reads the reply reserve only to work out a retainRatio
  if (reserved >= window && (!dsh04 || retainTokens === undefined)) return off({ kind: 'message' })
  const byRoom = window - (dsh04 ? 0 : reserved) - headroom
  if (byRoom <= 0) return off({ kind: 'pressure' })
  const trigger = Math.floor(Math.min(window * ratio, byRoom))
  const retain = retainTokens ?? Math.floor((window - reserved) * (retainRatio ?? 0))
  const headroomDecides = byRoom < window * ratio
  // Once the headroom is as small as suggested, only the reply reserve is left, and that is the user's choice.
  const early = headroomDecides && trigger < window / 2 && headroom > (dsh04 ? suggestedHeadroom04(window) : suggestedHeadroom(window, reserved))
  if (dsh04 && minSummary !== undefined) {
    const cap = summaryCap(summaryMax, window, trigger)
    if (cap < minSummary) return off({ kind: 'summary', threshold: trigger, cap, early, ...(retain >= trigger && { lowerRetain: Math.floor(trigger / 2) }) })
  }
  if (retain >= trigger) return off(headroomDecides ? { kind: 'pressure', left: trigger, retain } : { kind: 'retain', retain, threshold: trigger })
  if (early) {
    return {
      kind: 'early',
      short: `dsh compacts it when its window is only ${Math.round((trigger / window) * 100)}% full`,
      text: earlyAdvice({ ...facts, trigger }),
    }
  }
  return undefined
}

/** True when an llm-pi-ai model declares no window and dsh fell back to its 1,000,000 default. */
export function isDefaultWindow({ descriptors, provider, model, resolvedWindow }) {
  if (resolvedWindow !== DSH_DEFAULT_WINDOW || !Array.isArray(descriptors)) return false
  const route = descriptors.find((d) => d?.ns === 'llm-pi-ai')?.value?.providers?.[provider]
  const entry = Array.isArray(route?.models) ? route.models.find((m) => m?.id === model) : undefined
  if (entry === undefined || entry.contextWindow !== undefined) return false
  return (route.defaultContextWindow ?? DSH_DEFAULT_WINDOW) === DSH_DEFAULT_WINDOW
}

/** The message for a model running on dsh's default window. */
export function windowAdvice(provider, model) {
  return [
    `context-budget: ${provider}/${model} declares no contextWindow, so dsh assumes 1,000,000 tokens and compaction will not start before the server's real limit.`,
    `  Fix: add contextWindow under that model in the existing "- id: llm-pi-ai" row of your profile's cordis.patch.yml (do not add a second llm-pi-ai row):`,
    `        models:`,
    `          - id: ${model}`,
    `            contextWindow: 131072   # your server's real context size`,
  ].join('\n')
}
