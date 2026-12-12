# Parallax Architecture (`@parallax/*`)

Current implemented architecture on `main`.

## 1. Workspace Layout

```text
├── apps/
│   ├── server/                 # @parallax/server — Hono + Node 22 + SQLite WAL + pi-agent-core/pi-ai 1.8.0
│   │   └── src/
│   │       ├── app.ts          # Hono RPC root (AppType), security middleware, async memory queue
│   │       ├── db/             # WAL connection, 4 PRAGMAs, migrations 0001–0012 (immutable)
│   │       ├── lib/            # Errors, Valibot validator, SSRF/proxy outbound helper, ST book codec, TaskTracker
│   │       └── features/
│   │           ├── providers/  # Provider profiles, two-stage /probe, 6 slot bindings (incl. rerank), faux dev provider
│   │           ├── characters/ # SillyTavern V1/V2/V3 PNG & JSON import/export, user personas
│   │           ├── sessions/   # Message tree (parent_id / active_leaf_id), Swipe/Fork/Loop-Fork/Edit
│   │           ├── prompts/    # 3-tier PromptCompiler, macros, token budget, prefix hash ring buffer, static-lore lock, golden-prompt
│   │           ├── lorebooks/  # ST keyword/regex (re2js) evaluator, unified BM25F+RSF retriever, optional /v1/rerank client, unified SQLite enriched index & embeddings, hybrid-search wrapper
│   │           ├── memory/     # Tree-temporal memories, holders firewall & supersedes helpers, RRF retrieval, consolidation/extraction, 3D PCA projection
│   │           └── runtime/    # pi-client, json-guard, think-splitter, turn-runner, read-only archivist-tools, Pi-native tool-retrieval wrapper & replay hooks
│   └── web/                    # @parallax/web — Vite 8 + React 19 + TanStack Router + Tailwind v4
│       └── src/features/
│           ├── workspace/      # Statically imported /app 2D workspace (Observatory Almanac dark UI)
│           ├── landing-3d/     # Lazy-only (/) 3D showcase with keep-alive route switching (read-only)
│           └── memory-3d/      # Lazy-only (/app Memory cosmos tab) 3D star map (read-only)
├── packages/
│   └── shared/                 # @parallax/shared — Valibot schemas, SSE frames, shared DTOs
└── scripts/verify.ps1          # Node 22, typecheck, oxlint (--deny-warnings), vitest, build, 3D isolation
```

## 2. Single-Writer SQLite Table Ownership (`0001–0012`)

Connections set `journal_mode = WAL`, `busy_timeout = 5000`, `synchronous = NORMAL`, and `foreign_keys = ON` outside transactions. Writes run in `< 5ms` `BEGIN IMMEDIATE` blocks without network/LLM/embedding I/O. Only the owning slice writes its tables:

| Feature | Owned Tables / Virtual Indexes | Notes |
|---|---|---|
| `providers` | `provider_profiles`, `model_slot_bindings` | Slots (`0012`): `chat \| director \| memory \| embedding \| rerank \| image`. `director` backs offline index enrichment with `director -> memory -> chat` fallback; `rerank` is optional and supported on `openai-compatible` / `faux`. |
| `characters` | `characters`, `user_personas` | Lossless V1/V2/V3 JSON/PNG payload round-trip via `raw_card_json`. |
| `sessions` | `sessions`, `message_nodes` | Tree (`parent_id`), `active_leaf_id`, `loop_count`, `metadata_json` (includes `toolExchanges` up to 4 native exchanges & `retrievedTrace`), `sampling_params_json` (includes `toolRetrievalArm`, `toolIncludeStKeywords`, `memoryExtractionEnabled`, `staticLoreLock`; legacy read-only `semanticLoreEnabled`/`disableSemanticLore`), `state_snapshot_json` (legacy read-only), `episode_summary`, `memory_extracted_at`. |
| `prompts` | `prompt_presets`, `prompt_blocks` | Ordered blocks with `expectedVersion` (`412`) optimistic locking. Redacted wire-prefix SHA-256 ring buffer lives in memory only (`64` sessions × `2` turns). |
| `lorebooks` | `lorebooks`, `lorebook_entries`, `lorebook_entry_embeddings`, `lorebook_entries_fts` | ST rule columns (`constant`, `keys`, `secondary_keys`, `selective_logic`, `re2js`, `sticky`, 1-hop recursion, `depth`), `static_prefix_mode` (`auto \| always \| never`), relational float32 embeddings (`ON DELETE CASCADE`, `content_hash`), and `fts5 trigram` synced via triggers (`0010`). Indexed via `TaskTracker` + `POST /api/lorebooks/:id/reindex`; optional LLM-enriched metadata and embeddings are unified in `lorebook_entry_embeddings` (`0011`, via `POST /api/lorebooks/:id/enrich-index`, never queried on the passive hot path), with one-time startup migration from legacy `lore-enriched-index.json` caches if present. |
| `memory` | `memories`, `memories_fts`, `memories_vec`, `memory_edges` | Append-only ancestry-scoped rows with `epistemic_type` (`fact \| belief \| lie`), `holders_json`, `is_loop_carryover`, and branch-scoped `supersedes` / associative edges. Retrieval fuses `sqlite-vec`/exact cosine + unified continuous-IDF BM25 (`scorePlainDocumentsBm25` shared with lorebooks, fixing 2-char CJK entity recall) + FTS5 trigram fallback + fail-closed branch-scoped damped `Epistemic PPR` (`epistemic-ppr.ts`, strictly over post-firewall & non-superseded subgraphs) + zero-migration `ancestryNodeIds` narrative timeline recency & chronological epistemic injection. |

## 3. Current Turn Pipeline

1. **Stream Mutex**: `TurnRunner` keeps one active stream per session (`AbortController` + generation fence); concurrent sends return `409 SESSION_STREAM_ACTIVE`.
2. **Deterministic Prompt Assembly (`golden-prompt.ts` + `compiler.ts`)**:
   - Resolves unique ancestry `root -> active_leaf_id`.
   - Applies session-locked small-book static promotion (`resolveStaticLoreSelection`, `auto` cap `min(8_000, floor(effectiveBudget * 0.22))` in uncalibrated raw tokens, excluding `at_depth`).
   - Evaluates remaining enabled lorebooks with deterministic ST keyword/regex/sticky rules (`0ms`, zero remote embedding calls).
   - Probes the verbatim history window (default soft budget `65,536` tokens, root-anchored 4-turn / 8-message chunk drop on overflow). Queries passive ancestry memories (unified BM25 + vector + fail-closed damped `Epistemic PPR` + narrative timeline ordering, `forActorFirewall: true` except `impersonate`) **only** when history overflows or durable (`is_global`, `is_loop_carryover`, manual) memories exist.
   - Emits a single leading byte-stable `SystemMessage` (`staticSystemPrefix`), verbatim prior history (`<think>` stripped), and wraps the final `UserMessage` with `<context_reference>` and `<post_history_directives>`.
3. **Streaming & Recovery (`turn-runner.ts`)**:
   - Splits native reasoning and inline `<think>` tags into `thinking_delta`, persists `metadata_json.thinking` and `metadata_json.reasoningTokens` (accounting for `pi-ai` `Usage.output` already including `Usage.reasoning`).
   - Retries at most once with `thinkingLevel: "off"` when `length` (or `stop` with reasoning) yields zero visible prose deltas; maps optional `thinkingBudgetTokens` per adapter with a single `400/422` downgrade retry.
4. **Post-Turn Background Memory Maintenance (`app.ts`)**:
   - On confirmed turn advancement, unless `session.samplingParams.memoryExtractionEnabled === false`, queues serialized extraction (`SingleShotJsonMemorySteward` behind `json-guard.ts` + lenient element decoding with fail-closed `holders`) and chunk `episode_summary` distillation.
5. **Pi-Native Tool Retrieval (`runtime/archivist-tools.ts` + `runtime/tool-retrieval.ts`)**:
   - Opt-in per session via `samplingParams.toolRetrievalArm` (`st_keyword` default | `catalog_read` | `rewritten_hybrid` | `catalog_plus_search`) with complementary `samplingParams.toolIncludeStKeywords` defaulting to `true` on tool arms (`false` disables ST keyword injection for ablation).
   - For catalog arms, `findLowCompressionAutoBookIds` also promotes enabled `staticPrefixMode = "auto"` books (`<= 12,000` raw tokens with full-to-catalog ratio `< 2.5×`, still bounded by the `35%` safety cap).
   - Wraps `read_entry(kind, id, windowRadius?, charOffset?)` (returning macro-expanded entry body / turn excerpt directly in `toolResult.content` with explicit Unicode code-point slice and `charOffset` continuation notice when truncated) and `search_archive(query, scope?, limit?, mustInclude?)` (`forActorFirewall: true` hardcoded, lorebook default `limit = 10` up to `15`, `memory`/`past_turns` capped at `6` under `scope = "all"`, `4_000ms` active embedding timeout, OpenAI-compatible `RETRIEVAL_QUERY` instruction formatting for `qwen3-(?:vl-)?embedding-*`).
   - Both enriched search and `hybridSearchLorebooks` share the single-core `lorebooks/bm25f-retriever.ts` engine: multi-field Okapi BM25F (`title / aliases / summary / content`, ICU `Intl.Segmenter("zh-CN")`, metadata/body weights `2:1`, shared length normalization `b = 0.5`, weight-balanced CJK 2-grams scored by their own document frequency and Laplace `1/(U+1)` query-IDF coverage gating, non-CJK adjacent phrase pairs), full-body SHA-256 snapshot caching (`WeakMap` content-pointer guard), zero-copy `Float32Array` exact cosine with robust median/MAD tail gating (`max(floor, median + z*1.4826*MAD)` with fixed `z = 2.5` active / `2.85` passive for `N >= 15`, mean/std fallback on zero MAD, absolute floor alone for smaller samples), lower-bound anchored continuous RSF fusion (`alpha = 0.20`; `rrf` / `dbsf` selectable), relevance-intersected `mustInclude` with soft fallback, and full-body KWIC snippets (sum distinct matched IDF per window, using occurrence count only for ties). Active `hybridSearchLorebooks` aligns `DEFAULT_LORE_MIN_COSINE` (`0.38`) and runs short queries (`<= 4` chars) lexically first, falling back to remote embeddings on zero lexical hits.
   - When the optional `rerank` slot is bound and `>= 2` candidates exist (or a lone non-`lexicalStrong` vector-only hit appears without strict `mustInclude`), `lorebooks/reranker.ts` requests scores for all candidates (up to `40` documents, `<= 650` code points each, header then distinct KWIC evidence then opening text) via `POST /rerank` (`3_500ms` timeout, `0` retries, SSRF/proxy-checked, fail-open to Stage-1 order). Unit-interval scores must clear `max(0.15, 0.28 × peak)` (absolute floor only for strict `mustInclude`); peak `< 0.35` flags weak hits. Order survivors by `score × (1 + 1 / stage1Rank)` (one-based) before taking the caller’s limit. Raw model scores remain unchanged; unbounded logits bypass both gating and fusion.
   - Appends the byte-stable retrieval policy (and up to `150` 1-line `<lorebook_catalog>` entries using mute-stable short codes `L01..L##`, sorting character-bound books ahead of global books and excluding constant/promoted/muted entries) into `staticSystemPrefix`; `read_entry` resolves short codes, unique exact titles, or canonical entry IDs back to canonical `entry.id`.
   - Enforces `maxRounds = 2` with split caps (`maxSearchCalls = 4`, `maxReadCalls = 6`), forces `toolChoice: "none"` via `wrapStreamFnForToolBudget` once exhausted (preserving wire tool declarations for KV caching, with `prepareNextTurn` `tools: []` fallback), persists `assistant(toolCall)` (keeping same-model `thoughtSignature`) + `toolResult` slices in `metadata_json.toolExchanges` (plus `retrievedTrace`), batch-folds stale historical results on fixed 4-turn block boundaries past `12` turns via `transformContext` (preserving consecutive-turn KV prefixes, alongside immediate muted-entry scrubbing), flattens history via `convertToLlm` when tools are inactive/downgraded, and retries once without tools (restoring ST keyword triggers) on `400/422/404` `tools_unsupported` rejections before emitting text.

## 4. `Pi 1.8.0` Primitives Relevant to Experiments
- `pi-ai`'s internal `transformMessages` (`dist/api/transform-messages.js`) already handles cross-provider `toolCallId` normalization, cross-model `thoughtSignature` / `thinking` stripping (while keeping same-model signatures verbatim), orphaned `toolCall` synthetic closure, and errored/aborted turn skipping.
- `pi-agent-core` exposes `runAgentLoop` (`toolExecution: "parallel"`), `transformContext` (for folding muted/expired historical `toolResult` bodies), `convertToLlm` (for flattening tool traces if falling back to a `tools_unsupported` model), and `prepareRequest` / `prepareNextTurn` (for optional per-step model or `thinkingLevel` overrides).

## 5. API, SSE & Security Contracts
- Errors use `{ error: { code, message, requestId }, serverNowMs }` (`412` stale version vs `409` active stream).
- `POST /api/sessions/:id/turns` streams SSE (`meta | thinking_delta | delta | tool_call | tool_result | done | error`) with `15s` `: ping` heartbeats and upstream abort on client disconnect.
- Embedded production CSP forbids remote scripts/connections/frames (`default-src 'self'`).
- 2D workspace stays statically imported at `/app`; `three` / `@react-three/*` remain isolated to lazy `landing-3d/**` and `memory-3d/**`.
