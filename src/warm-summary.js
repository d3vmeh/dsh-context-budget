// A server can only reuse its prompt cache for a request that starts exactly like an earlier one. dsh's summary
// request does not: it leaves out the reasoning effort, uses tool results it has just shortened, and stops before
// the recent messages. This sends the last answered request again instead, with dsh's instruction at the end.

const CHARS_PER_TOKEN = 3.5   // dsh's own rough rate for the room left in the window
const IMAGE_CHARS = 4800
const MARGIN = 4096
const ENOUGH_FOR_A_SUMMARY = 16384

const idOf = (event) => (event?.type === 'user/message' ? event.data : event?.data?.message)?.id

function chars(content) {
  if (typeof content === 'string') return content.length
  if (!Array.isArray(content)) return 0
  return content.reduce((n, b) => n + (b?.type === 'image' ? IMAGE_CHARS : Array.isArray(b?.content) ? chars(b.content) : typeof b?.text === 'string' ? b.text.length : JSON.stringify(b ?? '').length), 0)
}

const sizeOf = (messages) => messages.reduce((n, m) => n + chars(m.content), 0)

export function createWarmSummary({ sessionOf, windowOf }) {
  const answered = new Map()   // session id -> the last request the model answered
  const counts = new WeakMap() // request options -> prompt tokens the server counted
  const full = new Set()       // sessions whose last request did not fit
  const edited = new WeakSet() // summary requests that are not as dsh made them
  const failed = new Set()     // sessions where an edited request did not work

  /** Watch the chunks of a normal request. */
  function remember(options, chunk) {
    if (options.purpose !== undefined || options.sessionId === undefined) return
    if (chunk.type === 'usage') {
      const u = chunk.usage
      counts.set(options, (u?.inputTokens ?? 0) + (u?.cacheReadTokens ?? 0) + (u?.cacheWriteTokens ?? 0))
    } else if (chunk.type === 'finish') {
      const { sessionId, provider, model, messages } = options
      const { kind, failure } = chunk.reason ?? {}
      if (failure?.code === 'CONTEXT_WINDOW_EXCEEDED') full.add(String(sessionId))
      if (kind === 'error' || kind === 'aborted') return
      full.delete(String(sessionId))
      answered.set(String(sessionId), { provider, model, messages, prompt: counts.get(options) ?? 0 })
    }
  }

  /** The messages to summarize instead of dsh's, or undefined to keep those. */
  async function replay({ provider, model, sessionId, messages, tools, maxTokens }, session) {
    const last = answered.get(String(sessionId))
    if (last === undefined || last.provider !== provider || last.model !== model) return undefined
    const sent = new Set(last.messages.map((m) => m.id))
    if (!messages.slice(0, -1).every((m) => sent.has(m.id))) return undefined   // compacted since
    const eventAt = typeof session.eventAt === 'function' ? (seq) => session.eventAt(seq) : (seq) => session.events[seq]   // dsh 0.1 has only events
    const current = new Set(session.surface.nodes.map((seq) => idOf(eventAt(seq))))
    if (!last.messages.every((m) => current.has(m.id))) return undefined   // rewound since
    // A summary of the whole chat would not fit in place of a small part of it. Measured before dsh shortened anything.
    const wanted = new Set(messages.map((m) => m.id))
    const chat = last.messages.filter((m) => m.role !== 'system')
    if (sizeOf(chat.filter((m) => wanted.has(m.id))) * 2 < sizeOf(chat)) return undefined
    const room = await windowOf(provider, model) - MARGIN
    const estimate = (sizeOf(last.messages) + JSON.stringify(tools ?? '').length) / CHARS_PER_TOKEN
    // dsh shortens the limit to fit its estimate, but the server refuses a request that does not fit its own count.
    const fits = room - estimate >= Math.min(maxTokens, ENOUGH_FOR_A_SUMMARY) && (last.prompt === 0 || room - last.prompt >= maxTokens)
    return fits ? [...last.messages, messages.at(-1)] : undefined
  }

  /** Edit a summary request in place. On any doubt it stays as dsh made it. */
  async function warm(options) {
    const id = String(options.sessionId)
    if (failed.has(id) || full.has(id)) return   // when it did not fit, a failed summary ends the turn: take no risk
    try {
      const session = sessionOf(options.sessionId)
      const used = session.requestHeader()?.config
      if (used?.provider !== options.provider || used.model !== options.model) return
      if (options.reasoningEffort === undefined && used.reasoningEffort !== undefined) {
        options.reasoningEffort = used.reasoningEffort
        edited.add(options)
      }
      const messages = await replay(options, session)
      if (messages === undefined) return
      options.messages = messages
      edited.add(options)
    } catch { /* keep dsh's request */ }
  }

  /**
   * How a summary request ended. dsh's own request may still work where an edited one failed: it is shorter, and
   * without the effort the model may think less. So the session's next summaries are left to dsh.
   */
  function onEnd(options, reason, wroteText) {
    const fine = reason?.kind === 'aborted' || (reason?.kind === 'stop' && wroteText)
    if (edited.has(options) && !fine) failed.add(String(options.sessionId))
  }

  function forget(id) {
    for (const known of [answered, full, failed]) known.delete(String(id))
  }

  return { remember, warm, onEnd, forget }
}
