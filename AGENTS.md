# Parallax Engineering Guidelines (`AGENTS.md`)

Local-first interactive RP workspace (`Node >= 22.19` + `Hono` + `SQLite WAL` + `@earendil-works/pi-agent-core@1.8.0` / `pi-ai@1.8.0` + `React 19`). See [ARCHITECTURE.md](./ARCHITECTURE.md).

## 1. Runtime & Verification
- **Runtime**: Node `>= 22.19.0` (`.nvmrc`: `22.23.5`) + `pnpm@10.34.9`.
- **Verification Gate**: Run checks and confirm exit code `0` before finishing changes:
  - Cross-platform: `pnpm typecheck`, `pnpm lint`, `pnpm test`, `pnpm build`
  - Windows (PowerShell 5.1; use `;` instead of `&&`/`||`): `powershell -NoProfile -ExecutionPolicy Bypass -File "scripts/verify.ps1"`
- **Tracked Files & Secrets**: Stage intended paths explicitly (`git add -- <files>`). Never commit `apps/server/data/*.db*`, `.env`, API keys/credentials, or third-party/user-supplied character cards.

## 2. Development Guardrails
1. **Reuse `Pi 1.8.0`, Zero Lint/Type Bypasses**: Build tool loops and cross-provider replay on `@earendil-works/pi-agent-core` / `pi-ai` (`runAgentLoop`, `transformMessages`, `transformContext`, `convertToLlm`, `prepareRequest` / `prepareNextTurn`, `Usage.reasoning`). Do not depend on `@earendil-works/pi-coding-agent`. Keep `jsonrepair@3.15.0` strictly behind `json-guard.ts`. Do not use `@ts-expect-error`, `@ts-ignore`, `eslint-disable`, `oxlint-disable`, or dead stubs.
2. **Local Security & SQLite WAL**: Default bind `127.0.0.1`, keep Host allowlist, same-origin mutation guard, outbound SSRF protection with explicit proxy support, and API-key redaction in all DTOs and logs. Initialize the 4 WAL PRAGMAs outside transactions, keep `BEGIN IMMEDIATE` writes `< 5ms` (no network/LLM/embedding HTTP inside transactions), respect single-writer table ownership, never modify shipped migrations `0001–0012`, return `ApiErrorEnvelope` on non-`2xx`, and drain async work via `TaskTracker`.
3. **Branch & Epistemic Integrity**: Scope all prompt compilation and recall strictly to `root -> active_leaf_id` (no cross-branch leakage across sibling Swipe/Fork paths). Enforce fail-closed `holders` filtering in actor mode (`["user"]` entries never leak). Never let auxiliary models inject free-form prose or dialogue directives into the main actor prompt.
4. **Real SQLite Tests**: Test domain, migration, and route logic against real `:memory:` SQLite with full migrations and `foreign_keys = ON`.
5. **Module & Test Cohesion**: Place new capabilities in focused standalone modules and keep wiring inside large files (`turn-runner.ts`, `ContextParamsView.tsx`, `contracts.ts`, `sessions/service.ts`) thin. Name new tests by capability domain and assert external contracts/security invariants.
6. **UI & 3D Isolation**: Treat `apps/web/src/features/landing-3d/**` (`/`) and `apps/web/src/features/memory-3d/**` (Memory 3D tab) as read-only unless explicitly asked to edit them. Keep `/app` entry bundle at `0 KB` `three`, do not wrap root `<Outlet />` in `<Suspense>`, make zero external CDN requests, avoid `dangerouslySetInnerHTML` and CSS `transition: all`, and keep user-facing Chinese UI text free of raw internal identifiers.
