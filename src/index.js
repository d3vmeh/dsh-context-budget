import z from '@deepseek-ai/schemastery'
import { toolPairingBalancedBefore } from '@deepseek-ai/dsh-compaction'
import { checkSettings, compactionAdvice, isDefaultWindow, parseCompactionFailure, windowAdvice } from './config-check.js'
import { PAUSED_CODE, createPause, dshPausedAdvice, pauseAdvice } from './pause.js'
import { createWarmSummary } from './warm-summary.js'

export const name = 'context-budget'
export const inject = ['llm', 'tokenMeter', 'commands']

export const MIN_SAMPLE_TOKENS = 1000
const RING_SIZE = 8

const providerSchema = z.object({
  hardCeilingTokens: z.number().step(1).min(1),
  maxTtftMs: z.number().min(1),
  maxColdPrefillMs: z.number().min(1),
  retainTokens: z.number().step(1).min(0).default(16000),
  action: z.union(['warn', 'compact']).default('warn'),
})

export const Config = z.object({
  providers: z.dict(providerSchema).default({}),
  checkCompactionConfig: z.boolean().default(true),
  pauseFailedCompaction: z.boolean().default(true),
  reuseCacheForSummaries: z.boolean().default(true),
})

export function validateConfig(config) {
  for (const [provider, c] of Object.entries(config.providers ?? {})) {
    if (c.hardCeilingTokens === undefined && c.maxTtftMs === undefined && c.maxColdPrefillMs === undefined) {
      throw new Error(`context-budget: provider "${provider}" sets no check (hardCeilingTokens, maxTtftMs or maxColdPrefillMs)`)
    }
  }
}

/** Rolling prefill-rate samples for one provider: tokens the server had to read per ms of wait. */
export class RateMeter {
  constructor(size = RING_SIZE) {
    this.size = size
    this.samples = []
  }

  add(uncached, ttftMs, extra = {}) {
    if (!(uncached >= MIN_SAMPLE_TOKENS) || !(ttftMs > 0)) return false
    this.samples.push({ uncached, ttftMs, at: extra.at, warm: extra.warm === true })
    if (this.samples.length > this.size) this.samples.shift()
    return true
  }

  get count() {
    return this.samples.length
  }

  get rate() {
    if (this.samples.length === 0) return undefined
    let tokens = 0
    let ms = 0
    for (const s of this.samples) { tokens += s.uncached; ms += s.ttftMs }
    return tokens / ms
  }
}

/** Provider and model of the session's current request header. */
export function routedTarget(session) {
  const config = session.requestHeader()?.config
  if (!config?.provider || !config.model) return undefined
  return { provider: config.provider, model: config.model }
}

/** First check that trips, in order ceiling, observed, predicted; undefined when none. */
export function evaluate(cfg, total, lastTtftMs, rate) {
  if (cfg.hardCeilingTokens !== undefined && total > cfg.hardCeilingTokens) {
    return { check: 'ceiling', detail: `${total} tokens > ceiling ${cfg.hardCeilingTokens}` }
  }
  if (cfg.maxTtftMs !== undefined && lastTtftMs !== undefined && lastTtftMs > cfg.maxTtftMs) {
    return { check: 'observed', detail: `last ttft ${sec(lastTtftMs)} > ${sec(cfg.maxTtftMs)}` }
  }
  if (cfg.maxColdPrefillMs !== undefined && rate !== undefined && total / rate > cfg.maxColdPrefillMs) {
    return { check: 'predicted', detail: `cold prefill ${min(total / rate)} > ${min(cfg.maxColdPrefillMs)}` }
  }
  return undefined
}

/** Rough cost of compacting now: the summary prompt prefills cold, then the retained context prefills cold again. */
export function compactCostMs(total, retainTokens, rate) {
  return rate === undefined ? undefined : (total + retainTokens) / rate
}

/**
 * Same selection compaction-basic makes: keep the most recent `retainTokens`,
 * then back the cut up to a tool-pairing boundary. `balanced` is injectable for tests.
 */
export function selectRange(session, measurement, retainTokens, balanced = toolPairingBalancedBefore) {
  const priced = measurement.nodes
  const surface = session.surface.nodes
  if (priced.length === 0) return null
  if (surface.length !== priced.length || surface.some((seq, i) => seq !== priced[i].seq)) {
    throw new Error('context-budget: token-meter surface does not match the session surface')
  }
  // Newer dsh (seen in 0.2.2 and 0.3.0) keeps the system prompt as the first node and does not let it be compacted.
  const first = session.eventAt?.(surface[0])?.type === 'system/message' ? 1 : 0
  let accumulated = 0
  let keepFrom = priced.length
  for (let i = priced.length - 1; i >= 0; i -= 1) {
    accumulated += priced[i].tokens
    keepFrom = i
    if (accumulated >= retainTokens) break
  }
  while (keepFrom > first && !balanced(session, surface[keepFrom])) keepFrom -= 1
  if (keepFrom <= first) return null
  return { start: surface[first], end: surface[keepFrom - 1] }
}

const sec = (ms) => `${(ms / 1000).toFixed(0)} s`
const min = (ms) => `${(ms / 60000).toFixed(1)} min`

const shortId = (id) => String(id).replace(/^session-/, '').slice(0, 8)
const errorMessage = (e) => (e instanceof Error ? e.message : String(e))
const tokPerSec = (rate) => (rate === undefined ? 'n/a' : `${Math.round(rate * 1000)} tok/s`)
const minutes = (ms) => (ms === undefined ? 'n/a' : `~${(ms / 60000).toFixed(1)} min`)
const age = (deltaMs) => {
  if (!(deltaMs >= 0)) return 'age unknown'
  if (deltaMs < 60000) return `${Math.round(deltaMs / 1000)} s ago`
  if (deltaMs < 3600000) return `${Math.round(deltaMs / 60000)} min ago`
  return `${(deltaMs / 3600000).toFixed(1)} h ago`
}

// stdout carries dsh's answer in headless mode and its protocol with --json, ACP and the SDK, so lines go to stderr.
// A write to a closed stderr pipe (a tee that died) comes back as an 'error' event, which ends dsh when nobody listens.
// Listen only while a line of ours is on its way, so dsh's own writes behave as they do without this plugin.
const swallow = () => {}
let writing = 0
const written = () => { if (--writing === 0) process.stderr.off('error', swallow) }
function print(line) {
  if (writing++ === 0) process.stderr.on('error', swallow)
  // Node reports a failed write to the callback first and emits the error on the next tick, before any setImmediate.
  let once = () => { once = () => {}; setImmediate(written) }
  try { process.stderr.write(`${line}\n`, () => once()) } catch { once = () => {}; written() }
}

// dsh-llm-gate notes here when a request left its queue.
const DISPATCHED = Symbol.for('dsh-llm-gate.dispatched')
const GATE_CODES = new Set(['QUEUE_TIMEOUT', 'QUEUE_FULL', 'GATE_DISPOSED'])

export function apply(ctx, config = {}, internals = {}) {
  validateConfig(config)
  const now = internals.now ?? Date.now
  const balanced = internals.balanced ?? toolPairingBalancedBefore
  const providers = Object.fromEntries(Object.entries(config.providers ?? {}).map(([k, c]) => [k, { retainTokens: 16000, action: 'warn', ...c }]))
  const meters = new Map()
  const lastTtft = new Map()   // session id -> { ttft, gen }: observed TTFT and the surface generation it was measured on
  const stepGen = new Map()    // session id -> { gen, nodes }: the surface, generation and messages, at the start of the current step
  const freshContext = new Set() // sessions whose context was rewritten: the next reply reads it from the start, once
  const warnedNoCompaction = new Set()
  // One meter per model: a route can serve several, and they read at different speeds.
  const meterFor = (provider, model) => {
    const key = `${provider}/${model}`
    let m = meters.get(key)
    if (m === undefined) { m = new RateMeter(); meters.set(key, m) }
    return m
  }

  const checking = config?.checkCompactionConfig !== false
  const relayed = new Set()    // route/model keys already explained
  const windowChecked = new Set()
  const told = new Set()       // settings advice already printed
  const checks = new Set()     // settings checks still running
  const pausing = config?.pauseFailedCompaction !== false
  const newPause = (own) => createPause({
    retryAfterBlockedSwitch: !own,
    report: ({ provider, sessionId, reason }) => ctx.logger.info(pauseAdvice({ tag: `${provider} session=${shortId(sessionId)}`, reason, own })),
  })
  // Tracked apart, so that a limit set too low here never holds back dsh's own compaction.
  const dshPause = newPause(false)
  const ownPause = newPause(true)
  const compacting = new Set()   // ids of sessions this plugin is compacting right now
  const warmSummary = config?.reuseCacheForSummaries === false ? undefined : createWarmSummary({
    sessionOf: (id) => ctx.get('sessions')?.get(id),
    windowOf: async (provider, model) => (await ctx.llm.resolveModelInfo(provider, model))?.context?.contextWindow,
  })

  // The dsh host keeps plugin logs in memory only; print just this plugin's lines. compaction-basic's
  // own config errors land in the same buffer and are never shown, so explain them here too.
  ctx.logger.exporter({
    levels: { default: 2 },   // dsh 0.1 leaves warnings out unless asked
    export: (message) => {
      const line = message.args?.[0]
      if (typeof line !== 'string') return
      if (line.startsWith('context-budget:')) { print(line); return }
      if (pausing) dshPause.onLog(line)
      // dsh 0.4 stops asking for summaries by itself and says so only here.
      const stopped = /^step compaction is paused (because the summary request does not fit the context window|after (\d+) consecutive failures) until/.exec(line)
      if (stopped && (checking || pausing)) print(dshPausedAdvice(stopped[2]))
      if (checking) {
        const failure = parseCompactionFailure(line)
        if (failure === undefined) return
        const key = `${failure.kind}|${failure.route}/${failure.model}`
        if (relayed.has(key)) return
        relayed.add(key)
        // The plugin's own check sees all settings, so it explains this better. Speak up only if it did not.
        setTimeout(async () => {
          await Promise.allSettled([...checks])
          if (!told.has(`off|${failure.route}/${failure.model}`)) ctx.logger.info(compactionAdvice(failure))
        }, internals.relayDelayMs ?? 200)
      }
    },
  })

  // A model that declares no contextWindow runs on dsh's 1,000,000 default, so compaction never starts.
  function windowProblem(provider, model, info) {
    const descriptors = ctx.get('settings')?.describe?.()
    return isDefaultWindow({ descriptors, provider, model, resolvedWindow: info?.context?.contextWindow }) ? windowAdvice(provider, model) : undefined
  }
  async function checkWindow(provider, model) {
    try {
      const text = windowProblem(provider, model, await ctx.llm.resolveModelInfo(provider, model))
      if (text !== undefined) ctx.logger.info(text)
    } catch { /* the check is advice only */ }
  }

  // Web presets keep their engine in a private scope that agent.ctx cannot see; headless mounts it in the open.
  const engineOf = (agent) => ctx.get('agentPresets')?.serviceFor(agent, 'compaction') ?? agent.ctx.get('compaction')

  /** What this agent's compaction engine will do with its current model. Throws when that cannot be known. */
  async function settingsOf(agent) {
    const target = routedTarget(agent.session)
    const config = engineOf(agent)?.config
    if (target === undefined || config === undefined || config.auto === false) return undefined
    const { provider, model } = target
    const { maxTokens } = agent.session.requestHeader().config   // read before waiting: the model can change
    const own = config.modelPolicies?.find((p) => p.provider === provider && p.model === model)
    const info = await ctx.llm.resolveModelInfo(provider, model)
    const retention = own?.retainTokens === undefined && own?.retainRatio === undefined ? config : own
    const facts = {
      route: provider,
      model,
      window: info?.context?.contextWindow,
      reserved: maxTokens ?? info?.defaultMaxTokens ?? 0,
      headroom: own?.headroomTokens ?? config.headroomTokens,   // unset on dsh 0.1, which has no headroom
      ratio: own?.thresholdRatio ?? config.thresholdRatio,
      // dsh 0.4 only keeps messages after the summary when asked to
      ...((own?.retainTail ?? config.retainTail) === false ? { retainTokens: 0 } : { retainTokens: retention.retainTokens, retainRatio: retention.retainRatio }),
      // dsh 0.4 has this setting. From 0.4.0-alpha.2 on it also leaves the reply reserve out of the trigger; alpha.1 is treated the same.
      dsh04: config.minSummaryTokens !== undefined,
      // The least and the most a summary gets. They count in the window of the model that writes it.
      minSummary: (own?.summarizationProvider ?? config.summarizationProvider) ? undefined : own?.minSummaryTokens ?? config.minSummaryTokens,
      summaryMax: own?.maxTokens ?? config.maxTokens,
    }
    return { facts, info, problem: checkSettings(facts) }
  }

  /** Print what is wrong with the compaction settings, once per model and settings. */
  async function checkAgent(agent) {
    try {
      const { facts, problem } = await settingsOf(agent) ?? {}
      if (problem === undefined) return
      const name = `${facts.route}/${facts.model}`
      const key = `${name}|${Object.values(facts).join('|')}`
      if (told.has(key)) return
      told.add(key)
      told.add(`${problem.kind}|${name}`)
      ctx.logger.info(problem.text)
    } catch { /* the check is advice only */ }
  }

  function onSessionEvent(session, event) {
    const automatic = event.type.startsWith('compaction/') && event.data.turn !== null
    if (!automatic || compacting.has(String(session.id))) ownPause.onEvent(session, event)
    if (!automatic || !compacting.has(String(session.id))) dshPause.onEvent(session, event)
  }

  /** Pass a summary request on, or answer it with an error while compaction is paused. */
  async function* summarize(options, next) {
    const pause = compacting.has(String(options.sessionId)) ? ownPause : dshPause
    const failure = pausing ? pause.intercept(options) : undefined
    if (failure !== undefined) {
      yield { type: 'finish', reason: { kind: 'error', failure } }
      return
    }
    await warmSummary?.warm(options)
    let wroteText = false
    for await (const chunk of next()) {
      if (chunk.type === 'text-delta' && chunk.text?.trim()) wroteText = true
      if (chunk.type === 'finish') {
        pause.onSummaryEnd(options.sessionId, chunk.reason)
        warmSummary?.onEnd(options, chunk.reason, wroteText)
      }
      yield chunk
    }
  }

  if (pausing) {
    ctx.on('session/event', (session, event) => {
      try { onSessionEvent(session, event) } catch { /* never disturb the session log */ }
    })
  }
  ctx.on('session/disposed', (session) => {
    const id = String(session?.id)
    warmSummary?.forget(session?.id)
    ownPause.forget(session?.id)
    dshPause.forget(session?.id)
    for (const perSession of [lastTtft, stepGen, freshContext, warnedNoCompaction]) perSession.delete(id)
  })

  ctx.on('llm/stream', async function* (options, next) {
    if (checking && typeof options?.provider === 'string' && typeof options?.model === 'string') {
      const key = `${options.provider}/${options.model}`
      if (!windowChecked.has(key)) {
        windowChecked.add(key)
        checkWindow(options.provider, options.model)
      }
    }
    if (options.purpose === 'compaction') return yield* summarize(options, next)
    if (pausing) {
      ownPause.intercept(options)
      dshPause.intercept(options)
    }
    // Only the chat's own requests are measured. Summaries are one-off, and a title or review request
    // carries the chat's session id but waits behind its reply.
    if (providers[options.provider] === undefined || options.purpose !== undefined) {
      for await (const chunk of next()) {
        warmSummary?.remember(options, chunk)
        yield chunk
      }
      return
    }
    let t0 = now()
    let ttft
    let usage
    let answered = false   // the server sent something of its own
    let failure            // how the request failed: 'aborted', or the code of the error
    try {
      for await (const chunk of next()) {
        if (ttft === undefined) {
          // Installed before dsh-llm-gate, this listener runs outside it: the wait for a slot is not the server's.
          const sent = globalThis[DISPATCHED]?.get(options)
          if (sent > t0) t0 = sent
          ttft = now() - t0
        }
        if (chunk.type === 'finish') {
          const kind = chunk.reason?.kind
          failure = kind === 'aborted' ? 'aborted' : kind === 'error' ? String(chunk.reason.failure?.code) : undefined
        } else if (chunk.type !== 'usage') answered = true
        if (chunk.type === 'usage') usage = chunk.usage
        warmSummary?.remember(options, chunk)
        yield chunk
      }
    } finally {
      try {
        const id = options.sessionId === undefined ? undefined : String(options.sessionId)
        // A reply that came back empty still made the server read the prompt: its usage says how much.
        if (failure !== undefined && !answered && !(usage?.inputTokens > 0)) {
          // The server sent nothing of its own; dsh adds the usage and finish chunks itself. A request that was
          // stopped, or that dsh-llm-gate refused in its queue, says nothing about the server. One that the
          // server let run past the limit does: it took at least that long.
          const waited = failure !== 'aborted' && !GATE_CODES.has(failure) && ttft > providers[options.provider].maxTtftMs
          if (waited && id !== undefined && !freshContext.has(id)) lastTtft.set(id, { ttft, gen: stepGen.get(id)?.gen })
        } else if (ttft !== undefined) {
          if (id !== undefined && !freshContext.delete(id)) lastTtft.set(id, { ttft, gen: stepGen.get(id)?.gen })
          // dsh reports inputTokens already net of cache reads.
          if (usage !== undefined) {
            // cacheReadTokens is only set when > 0: present means the server reused its prompt cache.
            meterFor(options.provider, options.model).add(usage.inputTokens, ttft, { at: t0, warm: (usage.cacheReadTokens ?? 0) > 0 })
          }
        }
      } catch (error) {
        ctx.logger.warn(`context-budget: measurement failed: ${errorMessage(error)}`)
      }
    }
  })

  const generation = (agent) => agent.session.surface?.replaceGeneration
  const surfaceOf = (agent) => ({ gen: generation(agent), nodes: [...(agent.session.surface?.nodes ?? [])] })
  /**
   * Whether the server has to read most of the context again: a message in the first half of what it had read
   * is gone or replaced. That is so after a summary, a rebuilt system prompt, or the first time dsh shortens old
   * tool results. Shortening the newest result, or new messages at the end, leaves its cache as good as whole.
   */
  const rewritten = (before, after) => {
    if (before === undefined || before.gen === after.gen) return false
    const at = before.nodes.findIndex((seq, i) => after.nodes[i] !== seq)
    return at !== -1 && at < before.nodes.length / 2
  }

  function observedTtft(agent) {
    const record = lastTtft.get(String(agent.id))
    return record !== undefined && record.gen === generation(agent) ? record.ttft : undefined
  }

  function inspect(agent) {
    const target = routedTarget(agent.session)
    const cfg = target === undefined ? undefined : providers[target.provider]
    if (cfg === undefined) return undefined
    const measurement = ctx.tokenMeter.measure(agent.session)
    const meter = meterFor(target.provider, target.model)
    return {
      target, cfg, measurement,
      total: measurement.totalTokens,
      rate: meter.rate,
      samples: meter.count,
      lastTtftMs: observedTtft(agent),
      tag: `${target.provider} session=${shortId(agent.id)}`,
    }
  }

  async function compact(agent, view, signal) {
    const compaction = engineOf(agent)
    if (compaction === undefined) {
      if (!warnedNoCompaction.has(agent.id)) {
        warnedNoCompaction.add(agent.id)
        ctx.logger.warn(`context-budget: ${view.tag} no compaction engine in this agent's preset; warning only`)
      }
      return
    }
    try {
      const range = selectRange(agent.session, view.measurement, view.cfg.retainTokens, balanced)
      if (range === null) { ctx.logger.info(`context-budget: ${view.tag} nothing compactable`); return }
      const id = String(agent.id)
      compacting.add(id)
      let result
      try { result = await compaction.compactRegion(range.start, range.end, agent, signal) } finally { compacting.delete(id) }
      lastTtft.delete(id)
      // The reply of this step reads the new context from the start. Note it here, where it happened.
      freshContext.add(id)
      stepGen.set(id, surfaceOf(agent))
      ctx.logger.info(`context-budget: ${view.tag} compacted ${result.shadowedSeqs.length} items (~${result.shadowedTokenCount} tokens)`)
      if (evaluate(view.cfg, ctx.tokenMeter.measure(agent.session).totalTokens, undefined, view.rate) !== undefined) ownPause.markNotHelped(agent.id)
    } catch (error) {
      if (error?.code === PAUSED_CODE) return   // already reported once
      ctx.logger.warn(`context-budget: ${view.tag} compaction failed: ${errorMessage(error)}; continuing`)
    }
  }

  ctx.on('agent/pre-step', async ({ agent, signal }, next) => {
    if (checking) {
      // Not awaited: the step does not wait for advice.
      const check = checkAgent(agent)
      checks.add(check)
      check.finally(() => checks.delete(check))
    }
    try {
      if (!signal.aborted) {
        const id = String(agent.id)
        // A rewritten context, whoever rewrote it, makes the next reply slow once. That is not what maxTtftMs is for.
        const surface = surfaceOf(agent)
        if (rewritten(stepGen.get(id), surface)) freshContext.add(id)
        stepGen.set(id, surface)
        const view = inspect(agent)
        const hit = view === undefined ? undefined : evaluate(view.cfg, view.total, view.lastTtftMs, view.rate)
        if (hit !== undefined) {
          const cost = minutes(compactCostMs(view.total, view.cfg.retainTokens, view.rate))
          ctx.logger.info(`context-budget: ${view.tag} ${hit.check}: ${hit.detail} (${view.total} tokens, rate ${tokPerSec(view.rate)}, compacting now ${cost})`)
          if (view.cfg.action === 'compact') await compact(agent, view, signal)
        }
      }
    } catch (error) {
      ctx.logger.warn(`context-budget: ${errorMessage(error)}`)
    }
    return next()
  })

  /** The settings advice for this session, worked out now. The desktop app has no terminal to print it to. */
  async function settingsNow(agent) {
    const none = { checked: false, shorts: [], texts: [] }
    if (!checking) return none
    try {
      const { facts, info, problem } = await settingsOf(agent) ?? {}
      if (facts === undefined) return none
      let noWindow
      try { noWindow = windowProblem(facts.route, facts.model, info) } catch { /* keep what was found */ }
      return {
        checked: Number.isFinite(facts.headroom),   // dsh 0.1 has none, so there is nothing to compare
        shorts: [problem?.short, noWindow && 'it has no contextWindow'].filter(Boolean),
        texts: [problem?.text, noWindow].filter(Boolean).map((text) => text.replace('context-budget: ', '')),
      }
    } catch { return none }
  }

  /** Only for a session that passed no limit. The speed limits need a measurement first. */
  function withinLimits({ cfg, rate, lastTtftMs }) {
    const unmeasured = (cfg.maxTtftMs !== undefined && lastTtftMs === undefined) || (cfg.maxColdPrefillMs !== undefined && rate === undefined)
    if (!unmeasured) return 'Within your limits'
    return cfg.hardCeilingTokens === undefined ? 'Speed not measured yet' : 'Within your token ceiling, speed not measured yet'
  }

  /** The web and desktop app show only the start of a command's output until it is clicked. */
  function headline({ provider, model }, view, settings, paused) {
    const parts = []
    const hit = view === undefined ? undefined : evaluate(view.cfg, view.total, view.lastTtftMs, view.rate)
    if (settings.shorts.length > 0) parts.push(`${settings.shorts.length} setting${settings.shorts.length === 1 ? '' : 's'} to fix for ${model}: ${settings.shorts.join(', ')}`)
    if (hit !== undefined) parts.push(`Over your limit: ${hit.detail}`)
    if (paused !== undefined) parts.push(paused)
    if (parts.length === 0) {
      if (view !== undefined) parts.push(withinLimits(view))
      if (settings.checked) parts.push(`No compaction setting to fix for ${model}`)
      else if (view === undefined) parts.push(`No limits are set for ${provider}`)
    }
    return `${parts.join('. ')}.`
  }

  async function fullReport(agent) {
    const target = routedTarget(agent.session)
    if (target === undefined) return 'Nothing to check yet. Send a message first.'
    const settings = await settingsNow(agent)
    const [paused, still] = dshPause.isPaused(agent.id) ? ['Compaction is paused, it was not helping', '/compact still works']
      : ownPause.isPaused(agent.id) ? ['Early compaction is paused, it was not helping', "dsh's own compaction still runs"] : []
    const first = headline(target, inspect(agent), settings, paused)
    return [first, report(agent) + (paused === undefined ? '' : `\n  compaction: paused (${still})`), ...settings.texts].join('\n\n')
  }

  function report(agent) {
    const view = inspect(agent)
    if (view === undefined) return 'No limits are set for this provider (it has no entry under providers), so its speed is not measured.'
    const { cfg, total, rate, samples, lastTtftMs, target } = view
    const meter = meterFor(target.provider, target.model)
    const trip = (cond) => (cond ? '   [TRIP]' : '')
    const lines = [`context-budget (${target.provider} / ${target.model})`]
    lines.push(`  context: ${total} tokens${cfg.hardCeilingTokens === undefined ? '' : `   ceiling ${cfg.hardCeilingTokens}${trip(total > cfg.hardCeilingTokens)}`}`)
    if (cfg.maxTtftMs !== undefined) lines.push(`  last ttft: ${lastTtftMs === undefined ? 'none yet' : sec(lastTtftMs)}   limit ${sec(cfg.maxTtftMs)}${trip(lastTtftMs !== undefined && lastTtftMs > cfg.maxTtftMs)}`)
    lines.push(`  measured rate: ${rate === undefined ? 'no samples yet' : `${tokPerSec(rate)} (${samples} sample${samples === 1 ? '' : 's'})`}`)
    for (const s of [...meter.samples].reverse()) {
      lines.push(`    ${age(now() - s.at)}   ${s.uncached} tok in ${sec(s.ttftMs)}   ${s.warm ? 'warm' : 'cold'}`)
    }
    if (cfg.maxColdPrefillMs !== undefined) lines.push(`  predicted cold: ${rate === undefined ? 'n/a' : minutes(total / rate).replace('~', '')}   limit ${min(cfg.maxColdPrefillMs)}${trip(rate !== undefined && total / rate > cfg.maxColdPrefillMs)}`)
    lines.push(`  compact now: ${minutes(compactCostMs(total, cfg.retainTokens, rate))}   (retain ${cfg.retainTokens})`)
    lines.push(`  action: ${cfg.action}`)
    return lines.join('\n')
  }

  ctx.commands.register({
    name: 'context-budget',
    description: 'Show context budget measurements for this session',
    handler: async (invocation) => ({ kind: 'success', text: await fullReport(invocation.agent) }),
  })
}
