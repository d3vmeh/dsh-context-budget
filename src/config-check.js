// Plain-language fixes for compaction config errors that dsh only writes to its in-memory log,
// and for routes whose context window silently defaults to 1,000,000 tokens.

const DSH_DEFAULT_WINDOW = 1000000
const FAILED = 'step compaction failed: '
const DSH_DEFAULT_HEADROOM = 65536
const PRESET_FILE = '~/.dsh/.agent-presets/<id>/agent.cordis.yml'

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
  hit = /^compaction-basic: (.+?) reserves (\d+) completion tokens of its (\d+)-token context window, leaving no message budget/.exec(m)
  if (hit) return { kind: 'message', ...target(hit[1]), reserved: Number(hit[2]), window: Number(hit[3]) }
  hit = /^BasicCompactionConfig: (.+?) retainTokens \((\d+)\) must be less than threshold tokens (\d+)/.exec(m)
  if (hit) return { kind: 'retain', ...target(hit[1]), retain: Number(hit[2]), threshold: Number(hit[3]) }
  hit = /^compaction-basic: no context capacity for (.+?);/.exec(m)
  if (hit) return { kind: 'capacity', ...target(hit[1]) }
  return undefined
}

/** Headroom that leaves compaction room to work: dsh's own small-window example, or a quarter of what is left. */
export function suggestedHeadroom(window, reserved) {
  const room = window - reserved
  // A quarter of the room keeps the trigger well above what compaction-basic retains (16% by default).
  return room >= 16384 ? 4096 : Math.max(1, Math.floor(room / 4))
}

// dsh refuses a second modelPolicies entry for the same provider and model, so say "add or edit".
const policy = (route, model, field, value, extra = '') => [
  `  In the @deepseek-ai/dsh-compaction-basic row of your agent preset (${PRESET_FILE};`,
  `  copy a shipped preset there first), add or edit the one entry for this provider and model${extra}:`,
  `    modelPolicies:`,
  `      - provider: ${route}`,
  `        model: ${model}`,
  `        ${field}: ${value}`,
]
const MAXTOKENS_WHERE = `under that model in the existing "- id: llm-pi-ai" row of your profile's cordis.patch.yml (or in the agent preset, if it sets maxTokens itself)`

/** The message for one parsed compaction config error. */
export function compactionAdvice(p) {
  const name = `${p.route}/${p.model}`
  if (p.kind === 'pressure') {
    const lines = [
      `context-budget: compaction is off for ${name}. Its ${p.window}-token window minus ${p.reserved} reserved for the reply minus ${p.headroom} compaction headroom leaves nothing, so the context will grow until the server refuses it.`,
    ]
    if (p.window - p.reserved < 8192) {
      lines.push(`  The reply reserve takes most of the window. The simplest fix is to lower the model's maxTokens to ${Math.floor(p.window / 4)} ${MAXTOKENS_WHERE}. Otherwise:`)
    }
    return [...lines, ...policy(p.route, p.model, 'headroomTokens', suggestedHeadroom(p.window, p.reserved))].join('\n')
  }
  if (p.kind === 'message') {
    const lowered = Math.floor(p.window / 4)
    const lines = [`context-budget: compaction is off for ${name}. Its maxTokens (${p.reserved}) is as large as its ${p.window}-token window. Fix: lower the model's maxTokens to ${lowered} ${MAXTOKENS_WHERE}.`]
    // dsh warns once per route per run, so name the next problem now if the default headroom would still not fit.
    if (p.window - lowered - DSH_DEFAULT_HEADROOM <= 0) {
      lines.push(`  The default 65,536-token compaction headroom will not fit this window either.`)
      lines.push(...policy(p.route, p.model, 'headroomTokens', suggestedHeadroom(p.window, lowered)))
    }
    return lines.join('\n')
  }
  if (p.kind === 'retain') {
    return [
      `context-budget: compaction is off for ${name}. It is set to keep ${p.retain} tokens after compacting, but it only compacts at ${p.threshold}.`,
      ...policy(p.route, p.model, 'retainTokens', Math.floor(p.threshold / 2), ' (and remove retainRatio from it if it has one)'),
    ].join('\n')
  }
  return `context-budget: compaction is off for ${name}: dsh does not know its context window. Fix: add contextWindow (the server's real context size) to that model in the provider row that serves this route (for llm-pi-ai routes, under the model in the existing "- id: llm-pi-ai" row of your profile's cordis.patch.yml).`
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
