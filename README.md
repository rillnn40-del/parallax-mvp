# Parallax

Local-first interactive roleplay workspace built with branching conversations, SillyTavern-compatible cards and lorebooks, optional read-only archive lookup tools, and branch-scoped structured memory.

## Features
- **Branching Conversations**: Tree-structured message history (`parent_id` / `active_leaf_id`) supporting swipe, fork, loop-fork, edit, continue, impersonate, and streaming SSE output with reasoning splitting.
- **Cards, Personas & Presets**: Lossless import/export for SillyTavern V1/V2/V3 PNG and JSON character cards, reusable user personas, and ordered prompt presets with optimistic locking.
- **Lorebooks & Optional Tool Retrieval**: Deterministic keyword, regex (`re2js`), sticky, and recursion rules on the hot path, paired with SQLite hybrid search (FTS5 trigram + embeddings), optional enriched indexing, and opt-in Pi-native read-only lookup tools (`read_entry`, `search_archive`).
- **Branch-Scoped Memory**: Append-only ancestry memories with epistemic typing (`fact` / `belief` / `lie`), fail-closed `holders` isolation, RRF recall, background extraction, and an isolated lazy-loaded 3D memory view.
- **Local-First Security**: Defaults to `127.0.0.1` binding with Host allowlisting, same-origin mutation protection, outbound SSRF validation, optional server-only outbound proxy, API-key redaction, and strict embedded production CSP (`default-src 'self'`).

## Tech Stack
- **Runtime**: Node.js `>= 22.19.0` (see `.nvmrc`) & `pnpm@10.34.9`
- **Server**: Hono, SQLite (WAL mode via `better-sqlite3` + `sqlite-vec`), Valibot, `@earendil-works/pi-agent-core@1.8.0` & `@earendil-works/pi-ai@1.8.0`
- **Web**: React 19, TypeScript, Vite 8, TanStack Router, TanStack Query, Tailwind CSS v4, Three.js (isolated to lazy 3D views)

## Quick Start

```bash
# 1. Copy example server config (optional; defaults bind to 127.0.0.1:3001)
cp .env.example .env

# 2. Install dependencies
pnpm install

# 3. Start both server and web dev server
pnpm dev
```

For environment variables, see [.env.example](./.env.example). Runtime SQLite files are stored locally under `PARALLAX_DATA_DIR` (default `./data`, inside `apps/server/data` when started via the server workspace script) and excluded from Git.

## Verification

```bash
pnpm typecheck
pnpm lint
pnpm test
pnpm build
```

On Windows PowerShell, you can also run the combined check script (including the 3D bundle isolation check):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts/verify.ps1"
```

## Documentation
- [ARCHITECTURE.md](./ARCHITECTURE.md) — workspace layout, SQLite table ownership, turn pipeline, and API/SSE contracts
- [AGENTS.md](./AGENTS.md) — runtime requirements and engineering guardrails

## License
Licensed under the [MIT License](./LICENSE).
