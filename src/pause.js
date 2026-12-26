// dsh does not remember a compaction that did not help, so it pays for the same summary before every
// step. This tracks compactions per session and stops the summary requests while they keep not helping.

export const PAUSED_CODE = 'COMPACTION_PAUSED'
const PAUSE_AFTER = 2
const RETRY_AFTER_SKIPS = 5
// Only these prove that summarizing this history is pointless. A server that is down, a timeout or a
// stopped turn says nothing about the summary, so those neither count nor clear the count.
const POINTLESS = /summary is not smaller than the shadowed content|summarization truncated at the token cap|summarization produced no text/
const STILL_OVER = /^step compaction failed: (compaction still above threshold|no safe compaction range)/
const OVER_LIMIT = 'the context is still over the limit afterwards'
const PAUSED_MESSAGE = `context-budget paused compaction because it ran on ${PAUSE_AFTER} steps in a row without helping. Run /compact or start a new session`

/** Size of the history a summary request covers, without the system prompt and the closing instruction. */
function historySize(messages) {
  let size = 0
  for (const m of (messages ?? []).slice(0, -1)) if (m?.role !== 'system') size += JSON.stringify(m?.content ?? '').length
  return size
}

/** `retryAfterBlockedSwitch`: for dsh's own compaction, which also runs when the user picks another model. */
export function createPause({ report, retryAfterBlockedSwitch = false }) {
  // streak: steps in a row whose compaction did not help. size: largest history that did not help.
  // skipped: steps skipped since the last real attempt.
  // The rest is about the automatic compactions since the last step's model request. That request is the
  // dividing line: overflow recovery runs after it, inside the same step. Everything else runs before it,
  // but dsh 0.2 opens the step before a model-switch compaction and 0.3 after.
  const sessions = new Map()
  let lastEnded

  const newGap = { wanted: false, helpless: false, succeeded: false, otherError: false, blocked: false, retry: false, tried: 0 }
  const stateOf = (id) => {
    let s = sessions.get(id)
    if (s === undefined) { s = { streak: 0, size: 0, skipped: 0, inStep: false, requested: false, ...newGap }; sessions.set(id, s) }
    return s
  }
  const clear = (s) => { s.streak = 0; s.size = 0; s.skipped = 0; s.paused = false; s.reason = undefined; s.forSwitch = false }
  /** `forSwitch`: the compaction was for a model switch, which ends the turn when it fails. */
  const countStep = (s, forSwitch) => {
    if (s.succeeded) s.reason = OVER_LIMIT
    s.forSwitch = forSwitch
    s.streak += 1
    s.size = Math.max(s.size, s.tried)
    s.skipped = 0
  }

  function onEvent(session, event) {
    const id = String(session.id)
    switch (event.type) {
      case 'turn/start':
      case 'step/end':
      case 'step/start': {
        const s = stateOf(id)
        s.inStep = event.type === 'step/start'
        s.requested = false
        return
      }
      case 'turn/end': {
        const s = stateOf(id)
        // A failed model switch ends the turn before its request goes out.
        const failedSwitch = event.data.reason?.error?.code === 'MODEL_SWITCH_COMPACTION_FAILED'
        const switchFailed = s.wanted && !s.otherError && !s.blocked && failedSwitch
        if (s.helpless || switchFailed) countStep(s, failedSwitch)
        // The other model has other limits, and a pause that ordinary compaction earned says nothing about them.
        // So the next compaction is tried for real, as after enough skipped steps. The pause itself stays.
        else if (retryAfterBlockedSwitch && s.blocked && failedSwitch && !s.forSwitch) s.skipped = RETRY_AFTER_SKIPS
        else if (s.blocked) s.skipped += 1
        Object.assign(s, newGap, { inStep: false, requested: false })
        if (s.streak === 0) sessions.delete(id)
        return
      }
      case 'compaction/start': {
        const s = stateOf(id)
        // Manual compaction belongs to no turn.
        s.automatic = event.data.turn !== null && !s.requested
        s.tooLarge = false
        if (s.automatic) s.wanted = true
        return
      }
      case 'compaction/end': {
        const s = stateOf(id)
        const { error } = event.data
        if (!s.automatic) {
          if (error === undefined) clear(s)
        } else if (error === undefined) {
          s.succeeded = true
          lastEnded = id
        } else if (s.tooLarge || POINTLESS.test(String(error))) {
          s.helpless = true
          s.reason = String(error)
        } else {
          s.otherError = true
        }
      }
    }
  }

  /** The step's own model request goes out: judge the compactions that ran before it. */
  function onRequest(s) {
    if (!s.inStep || s.requested) return
    if (s.helpless) countStep(s, false)
    else if (s.blocked) s.skipped += 1
    else if (!s.otherError) clear(s)
    Object.assign(s, newGap, { requested: true })
  }

  /** The failure to answer a summary request with, or undefined to let the request through. */
  function intercept(options) {
    if (options?.sessionId === undefined) return undefined
    const id = String(options.sessionId)
    const s = sessions.get(id)
    if (s === undefined) return undefined
    if (options.purpose === undefined) onRequest(s)
    if (options.purpose !== 'compaction' || !s.automatic) return undefined
    const size = historySize(options.messages)
    if (s.streak >= PAUSE_AFTER && !s.retry) {
      if (size < s.size * 2 && s.skipped < RETRY_AFTER_SKIPS) {
        s.blocked = true
        if (!s.paused) {
          s.paused = true
          report({ provider: options.provider, sessionId: id, reason: s.reason })
        }
        return { message: PAUSED_MESSAGE, code: PAUSED_CODE }
      }
      s.retry = true
    }
    s.tried = Math.max(s.tried, size)
    return undefined
  }

  /** How a summary request ended. One that is itself too large for the model will be too large next time. */
  function onSummaryEnd(id, reason) {
    const s = sessions.get(String(id))
    if (s !== undefined && reason?.kind === 'error' && reason.failure?.code === 'CONTEXT_WINDOW_EXCEEDED') s.tooLarge = true
  }

  function markNotHelped(id) {
    const s = sessions.get(String(id))
    if (s?.wanted) s.helpless = true
  }

  /** compaction-basic reports a total that stays too high only in its log, right after the compaction it is about. */
  function onLog(line) {
    if (lastEnded !== undefined && STILL_OVER.test(line)) markNotHelped(lastEnded)
  }

  return {
    onEvent, intercept, onSummaryEnd, markNotHelped, onLog,
    isPaused: (id) => sessions.get(String(id))?.paused === true,
    forget: (id) => sessions.delete(String(id)),
    size: () => sessions.size,
  }
}

/** The terminal message for a new pause. `own`: the plugin's early compaction, not dsh's. */
export function pauseAdvice({ tag, reason, own = false }) {
  const why = `ran on ${PAUSE_AFTER} steps in a row without helping (${reason ?? 'unknown reason'})`
  const lines = own
    ? [
        `context-budget: ${tag} its own compaction ${why}. Pausing it for now; dsh's compaction still runs.`,
        `  Raise the limit that tripped (hardCeilingTokens, maxTtftMs or maxColdPrefillMs) or lower retainTokens. The system prompt and tools count towards the limit and cannot be compacted.`,
      ]
    : [
        `context-budget: ${tag} compaction ${why}. Pausing it for now.`,
        `  Run /compact once the turn is over, or give the model more room: a larger contextWindow if the server has it, fewer tools, or a smaller maxTokens (that one only counts up to dsh 0.3).`,
      ]
  return [...lines, `  To turn this off, set pauseFailedCompaction: false on context-budget.`].join('\n')
}

/** The terminal message for the pause dsh 0.4 keeps itself. `failures`: undefined when one summary request was too large. */
export function dshPausedAdvice(failures) {
  const why = failures === undefined ? 'a summary request did not fit in the context window' : `it counted ${failures} failed tries in a row, and a try this plugin stopped counts as one`
  return `context-budget: dsh has paused its own compaction: ${why}. It starts again after a compaction that works (/compact, or the one dsh runs when the server says the context is full) or while you use another model.`
}
