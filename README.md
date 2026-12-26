# dsh-context-budget

A [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) plugin that keeps a local model's context at a size your GPU handles well. 

dsh compacts a conversation when it reaches a fixed fraction of the model's declared context window. On local hardware the declared window is not very practical. For example, a 27B model that advertises 256K may read prompts at 300 tokens per second when the context is small and at 70 tokens per second past 100K. So a turn could take a few seconds to start early in the conversation, but later in the same session take half an hour. Also, the GPU may hang before the window is full. This plugin measures how expensive the context has become and warns or compacts early before that point.

## What it checks

Before every agent step, for each guarded provider route:

| Check | Setting | Trips when |
|---|---|---|
| Hard ceiling | `hardCeilingTokens` | the context is larger than this many tokens |
| Observed slowness | `maxTtftMs` | the last reply on this context took longer than this before its first token |
| Predicted slowness | `maxColdPrefillMs` | context size divided by the measured prefill rate exceeds this (the wait if the server's prompt cache were lost) |

Any configured check can be tripped. If you leave the check unset, it is skipped. The prefill rate is measured per model, on each request of the chat, from the time to the first chunk and the uncached prompt tokens the server reported.

## Install

```
dsh plugin --profile web add dsh-context-budget
```

In the desktop app, install `dsh-context-budget` from the Plugins page instead.

Then in `~/.dsh/profiles/web/cordis.patch.yml` (`profiles/desktop` for the desktop app). A new file ends with a line that is only `[]`. Replace that line, because dsh won't start if there is anything after it.

```yaml
- id: context-budget
  config:
    providers:
      llamacpp:
        hardCeilingTokens: 110000    # optional
        maxTtftMs: 180000            # optional, 3 minutes
        maxColdPrefillMs: 600000     # optional, 10 minutes
        retainTokens: 24000          # kept verbatim when compacting (default 16000)
        action: warn                 # warn (default) or compact
```

The provider key is the route name from your dsh settings. Each provider entry needs at least one check. After installing the plugin, restart dsh and open a new session. 

Check the composed config with `dsh --profile web --dump-config` (this doesn't work for the desktop profile).

## What it does when a check trips

- `warn`: prints one line to the dsh terminal (on stderr), naming the check and the current values, as well as an estimate of what compacting now would cost:

  ```
  context-budget: llamacpp session=d1e4be82 predicted: cold prefill 24.1 min > 10.0 min (98200 tokens, rate 68 tok/s, compacting now ~30.0 min)
  ```

- `compact`: prints the same line, then asks dsh's compaction engine to summarize everything except the system prompt and the most recent `retainTokens`, cut at a tool-call boundary. The outcome is printed too (`compacted N items (~T tokens)` or `compaction failed: ...; continuing`). The step always continues.

Compaction itself is costly on local runs, because the server may have to read the whole summary prompt and then the rewritten context from scratch. The `compacting now` estimate shows that worst case. When the summary can reuse the prompt cache (see below) it costs less. A lower ceiling with a larger `retainTokens` usually costs less overall than many small compactions.

The desktop app has no terminal, so you won't see any of these lines there. Type `/context-budget` in a session instead.

## `/context-budget`

Type it in a session to see the current values, and any compaction setting that needs fixing for the model you're using:

```
Over your limit: 152340 tokens > ceiling 110000.

context-budget (llamacpp / qwen3.8-long)
  context: 152340 tokens   ceiling 110000   [TRIP]
  last ttft: 124 s   limit 180 s
  measured rate: 68 tok/s (3 samples)
    3 min ago   8400 tok in 124 s   cold
    12 min ago   2100 tok in 31 s   warm
    41 min ago   12800 tok in 188 s   cold
  predicted cold: 37.4 min   limit 10.0 min   [TRIP]
  compact now: ~43.3 min   (retain 24000)
  action: warn
```

The first line tells you if something needs attention: a setting to fix, a limit you passed, or paused compaction. dsh shows only the start of the output at first, so click it to see the rest.

Each sample line shows when it was measured, how many uncached tokens the server had to read, the wait for the first token, and whether the server answered partly from its prompt cache (warm) or read everything fresh (cold). Warm samples have flattering timings; the list makes that visible.

## Compaction settings that don't fit your model

dsh's own compaction has default settings that don't always work for local models. The plugin checks them once per model and prints what to change. This needs no configuration.

- **Compaction never runs because the window is too small.** Up to dsh 0.3, dsh keeps 65,536 tokens free as headroom, on top of the space for the reply (the model's `maxTokens`). On a 32K or 64K window that leaves nothing, so dsh turns compaction off and only notes it in its internal log. The same can happen on windows up to around 110K, depending on `maxTokens`. dsh 0.4 keeps 32,768 free and no longer counts the reply, so there it only happens on windows up to 32K.
- **Compaction starts too early.** On a larger window the same headroom can make dsh compact long before it needs to. For example, on dsh 0.3 with a 131K window and `maxTokens: 32768` it starts at about 32K tokens, when the window is only 25% full. You get this message when compaction would start before the window is half full.
- **Compaction is off because a summary wouldn't fit (dsh 0.4).** dsh 0.4 only compacts a model if a summary of at least `minSummaryTokens` fits in the space that is still free when compaction starts (dsh only counts three quarters of that space). With a small headroom it doesn't fit, and dsh turns compaction off for that model and only notes it in its internal log. Settings that worked on dsh 0.3 can run into this after you update. The plugin gives you a value that fits.
- **The model has no `contextWindow`.** dsh then assumes 1,000,000 tokens and waits for a limit your server never reaches. The plugin prints the line to add under that model in your profile's existing `- id: llm-pi-ai` row.

The first three show up at the second step of a session, or whenever you type `/context-budget` after that. To turn these messages off, set `checkCompactionConfig: false` on `context-budget`.

## Changing dsh's compaction settings

The messages above give you a few lines like these to add to dsh's compaction:

```yaml
modelPolicies:
  - provider: llamacpp
    model: qwen3.8-long
    headroomTokens: 12288
    maxTokens: 16384
    minSummaryTokens: 4608   # dsh 0.4 only
```

The numbers here are only an example. Use the ones the plugin printed for your model, because values that work for one window or dsh version can turn compaction off on another.

`maxTokens` here is the longest a summary can be. If you leave it out, dsh uses `headroomTokens` for that too, and a small headroom would cut your summaries off. On dsh 0.4 it would turn compaction off.

`minSummaryTokens` is only for dsh 0.4, where most messages have that line and some have no other. Older versions don't know the setting, and you couldn't start a session with that preset anymore. If you go back to dsh 0.3, take the line out again.

Where these lines go depends on your dsh version.

**dsh 0.2 and later, web and desktop.** Compaction is part of each agent preset, so you need your own copy of a preset. If you already have one in your `cordis.patch.yml`, you only need steps 3 and 4.

1. Open the `standard` preset for your version on GitHub, for example [0.3.0-rc.4](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.3.0-rc.4/packages/bundle/web-app/presets/standard.patch.yml), and copy the whole file to the end of `~/.dsh/profiles/web/cordis.patch.yml` (`profiles/desktop` for the desktop app).
2. In your copy, change `id: preset-standard` to `id: preset-local` and `id: standard` to `id: local`, and add `name: Local` below that.
3. Find the `compaction-basic` row in your copy and add a `config` to it:

   ```yaml
                 - id: compaction-basic
                   name: '@deepseek-ai/dsh-compaction-basic'
                   config:
                     modelPolicies:
                       - provider: llamacpp
                         model: qwen3.8-long
                         headroomTokens: 12288
                         maxTokens: 16384
                         minSummaryTokens: 4608   # dsh 0.4 only
   ```

4. Restart dsh and pick the Local preset for a new session. You can also make it the default in Settings.

Don't use a short `- id: compaction-basic` or `- id: preset-standard` row for this. The first one has no effect in the web and desktop apps, and the second one replaces the whole preset, so you would lose its tools. Your copy also doesn't change when you update dsh, so make a new one after an update.

**dsh headless.** There a short row in `~/.dsh/profiles/headless/cordis.patch.yml` is enough:

```yaml
- id: compaction-basic
  config:
    modelPolicies:
      - provider: llamacpp
        model: qwen3.8-long
        headroomTokens: 12288
        maxTokens: 16384
        minSummaryTokens: 4608   # dsh 0.4 only
```

**dsh 0.1.** Presets are files in `~/.dsh/.agent-presets/<id>/agent.cordis.yml`, and the `config` goes under the `compaction-basic` row in there. dsh 0.1 doesn't have `headroomTokens`, so leave that line out. dsh 0.2 and later don't read that folder anymore.

## Summaries that reuse the prompt cache

When dsh compacts, it sends the conversation to the model again and asks for a summary. The server should already have most of that in its prompt cache, but it often reads everything again, which can take minutes on a local model. That happens because the summary request doesn't start the same way as your last one:

- dsh leaves out the reasoning effort. Qwen models put it at the very start of the prompt, so nothing after it can be reused.
- dsh shortens long tool results right before the summary.
- dsh leaves out the most recent messages, and some servers can't go back to an earlier point in a conversation.

The plugin sends your last request again with dsh's summary instruction at the end, so the server only has to read the instruction. In my test sessions with Qwen4-35B on a Strix Halo, the server read 150 tokens for a summary instead of 21,000 to 29,000. On a slower setup or in a longer conversation, that re-read is what makes compaction take minutes.

If the whole conversation wouldn't leave enough room for the summary, the plugin keeps dsh's shorter version and only sets the reasoning effort. It does the same right after a restart, or when dsh only summarizes a small part of the conversation.

It leaves the summary request alone if you use a different model for summaries, or when the server has just said the context is full. If a changed request ever fails, dsh's own requests are used for the rest of that session.

dsh still decides when to compact and which recent messages to keep. Since the model now sees those recent messages too, the summary may repeat a little of them. If your chat uses a high reasoning effort, the model may also think before it writes the summary, and that counts towards the summary's `maxTokens`.

dsh 0.4 builds its summary requests this way itself, so there the plugin rarely has anything to change.

This is on for every provider. To turn it off, set `reuseCacheForSummaries: false` on `context-budget`.

## Compaction that keeps running without helping

Sometimes compaction runs but does not free enough space. Up to dsh 0.3, dsh does not remember that, so it asks the model for another summary before the next step, and the one after that. On a local model each of those requests can cost minutes, and it may push your conversation out of the server's prompt cache. It happens when:

- the summary is no smaller than the messages it would replace, gets cut off, or comes back empty
- the context is still over dsh's limit after a summary, often because the system prompt and tools already fill most of it (up to dsh 0.3 the reply reserve, `maxTokens`, counts too)
- you switch to a model with a smaller window and the compaction needed for the switch keeps failing

After two steps in a row like this, the plugin stops the summary requests for that session and prints the reason:

```
context-budget: llamacpp session=d1e4be82 compaction ran on 2 steps in a row without helping (summary is not smaller than the shadowed content (347 estimated framed tokens >= 49)). Pausing it for now.
```

It tries again once the history to summarize has doubled or after 5 skipped steps, and starts over after a step that needed no compaction. A server error, a timeout or a turn you stopped does not count. `/compact` is never paused, and neither is the compaction dsh runs when the server says the context is full. `/context-budget` shows when compaction is paused.

dsh 0.4 has a pause of its own. After three failed tries in a row, or one where the summary request doesn't fit in the window, it stops asking for summaries. Every failed try counts there, also a server error and a try this plugin stopped. dsh starts again after a compaction that works (`/compact`, or the one it runs when the server says the context is full), while you use another model, or after a restart. So on dsh 0.4 a pause doesn't end after 5 skipped steps. dsh only notes its pause in its internal log, so the plugin prints a line when that happens. `/context-budget` doesn't show dsh's own pause.

With `action: compact`, the plugin's own early compaction is paused the same way if the limit still trips afterwards. dsh's compaction keeps running in that case.

While dsh's compaction is paused, the context can grow past the point where dsh would normally compact. To turn the pause off, set `pauseFailedCompaction: false` on `context-budget`. It applies to every provider and needs no other configuration.

## Notes

- Works with any provider dsh streams from since nothing talks to the model server directly. Measurements come from dsh's own usage reports and wall-clock timing.
- The plugin runs beside dsh's `compaction-basic`, which keeps its own threshold. Setting a per-model `thresholdRatio` there gives you a static ceiling with no plugin. The plugin adds the measured checks and the cost estimate.
- Only the chat's own requests are measured, not summaries or chat titles. The first reply after a compaction is not held against `maxTtftMs`, because the server reads the new context from the start once, so one compaction does not trigger another. The same goes for the reply after dsh shortens old tool results early in the chat.
- The rate is kept per model, so two models on one route don't mix. Time a request spends waiting in dsh-llm-gate's queue is not counted (from dsh-llm-gate 0.2.1), and a request that is stopped or refused before the server answers is not counted at all.
- If compaction was paused while you were on one model and you then switch to another, the first try to switch can fail with a message about the pause. Try again, and the compaction for the switch runs for real.
- If the session's agent preset has no compaction engine, `compact` behaves as `warn` (logged once per session).
- Log lines are printed only when a check trips, a compaction setting needs fixing or compaction is paused. Otherwise the plugin prints nothing.

## License

MIT
