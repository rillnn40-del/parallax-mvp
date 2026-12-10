export const WORKSPACE_VIEWS = [
  "chat",
  "new-chat",
  "memory",
  "memory-edit",
  "context",
  "characters",
  "character-edit",
  "lorebooks",
  "lorebook-detail",
  "lore-entry-edit",
  "personas",
  "persona-edit",
  "presets",
  "preset-edit",
  "providers",
  "provider-edit",
] as const;

export type WorkspaceView = (typeof WORKSPACE_VIEWS)[number];
export type MemorySubTab = "cosmos" | "ledger";
export type ContextSubTab = "params" | "budget" | "preview";
export type ProviderSubTab = "slots" | "endpoints";
export type PresetSubTab = "blocks" | "preview";
export type RailTab = "chats" | "studio";

export type StudioNavKey =
  | "memory"
  | "context"
  | "characters"
  | "lorebooks"
  | "personas"
  | "presets"
  | "providers";

import {
  type SearchScopeParam,
  parseSearchScope,
  toSearchScopeParam,
} from "./shared/ScopedSearchInput.tsx";

export interface WorkspaceSearch {
  readonly view: WorkspaceView;
  readonly session?: string;
  readonly id?: string;
  readonly subId?: string;
  readonly tab?: string;
  readonly q?: string;
  readonly scope?: SearchScopeParam;
  readonly pick?: "1";
}

/**
 * Optional-property search shape registered on TanStack Router `/app`
 * so plain `<Link to="/app">` links (e.g. from read-only `LandingShowcase`) remain valid.
 */
export interface WorkspaceRouteSearch {
  readonly view?: WorkspaceView;
  readonly session?: string;
  readonly id?: string;
  readonly subId?: string;
  readonly tab?: string;
  readonly q?: string;
  readonly scope?: SearchScopeParam;
  readonly pick?: "1";
}

const VIEW_SET = new Set<string>(WORKSPACE_VIEWS);
const MEMORY_TAB_SET = new Set<string>(["cosmos", "ledger"]);
const CONTEXT_TAB_SET = new Set<string>(["params", "budget", "preview"]);
const PROVIDER_TAB_SET = new Set<string>(["slots", "endpoints"]);
const PRESET_TAB_SET = new Set<string>(["blocks", "preview"]);

function readTrimmedParam(raw: unknown): string | undefined {
  if (typeof raw !== "string") {
    return undefined;
  }
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function readQueryTextParam(raw: unknown): string | undefined {
  if (typeof raw !== "string") {
    return undefined;
  }
  // Preserve trailing spaces for active typing and IME editing.
  return raw.length > 0 ? raw : undefined;
}

export function parseWorkspaceSearch(
  raw: Readonly<Record<string, unknown>> | null | undefined,
): WorkspaceSearch {
  const input = raw ?? {};
  const rawView = typeof input.view === "string" ? input.view.trim() : "";
  const view: WorkspaceView = VIEW_SET.has(rawView)
    ? (rawView as WorkspaceView)
    : "chat";

  const session = readTrimmedParam(input.session);
  const id = readTrimmedParam(input.id);
  const subId = readTrimmedParam(input.subId);
  const rawTab = readTrimmedParam(input.tab);
  let tab = rawTab;
  if (view === "memory") {
    tab = rawTab && MEMORY_TAB_SET.has(rawTab) ? rawTab : undefined;
  } else if (view === "context") {
    tab = rawTab && CONTEXT_TAB_SET.has(rawTab) ? rawTab : undefined;
  } else if (view === "providers") {
    tab = rawTab && PROVIDER_TAB_SET.has(rawTab) ? rawTab : undefined;
  } else if (view === "preset-edit") {
    tab = rawTab && PRESET_TAB_SET.has(rawTab) ? rawTab : undefined;
  }
  const q = readQueryTextParam(input.q);
  const scope = toSearchScopeParam(parseSearchScope(input.scope));
  const pick: "1" | undefined =
    input.pick === "1" || input.pick === 1 || input.pick === true
      ? "1"
      : undefined;

  return {
    view,
    ...(session !== undefined ? { session } : {}),
    ...(id !== undefined ? { id } : {}),
    ...(subId !== undefined ? { subId } : {}),
    ...(tab !== undefined ? { tab } : {}),
    ...(q !== undefined ? { q } : {}),
    ...(scope !== undefined ? { scope } : {}),
    ...(pick !== undefined ? { pick } : {}),
  };
}

export function parseWorkspaceRouteSearch(
  raw: Readonly<Record<string, unknown>> | null | undefined,
): WorkspaceRouteSearch {
  const normalized = parseWorkspaceSearch(raw);
  const { view, ...rest } = normalized;
  return view === "chat" && Object.keys(rest).length === 0
    ? {}
    : normalized;
}

export function buildWorkspaceSearch(
  next: Partial<WorkspaceSearch>,
  preserveSessionId?: string | null,
): WorkspaceSearch {
  const session =
    next.session !== undefined
      ? readTrimmedParam(next.session)
      : readTrimmedParam(preserveSessionId ?? undefined);
  return parseWorkspaceSearch({
    view: next.view ?? "chat",
    session,
    id: next.id,
    subId: next.subId,
    tab: next.tab,
    q: next.q,
    scope: next.scope,
    pick: next.pick,
  });
}

export function getRailTabForView(view: WorkspaceView): RailTab {
  return view === "chat" || view === "new-chat" ? "chats" : "studio";
}

export function getActiveStudioKey(view: WorkspaceView): StudioNavKey | null {
  switch (view) {
    case "chat":
    case "new-chat":
      return null;
    case "memory":
    case "memory-edit":
      return "memory";
    case "context":
      return "context";
    case "characters":
    case "character-edit":
      return "characters";
    case "lorebooks":
    case "lorebook-detail":
    case "lore-entry-edit":
      return "lorebooks";
    case "personas":
    case "persona-edit":
      return "personas";
    case "presets":
    case "preset-edit":
      return "presets";
    case "providers":
    case "provider-edit":
      return "providers";
  }
}

export function getParentViewSearch(current: WorkspaceSearch): WorkspaceSearch {
  const session = current.session;
  switch (current.view) {
    case "memory-edit":
      return buildWorkspaceSearch({ view: "memory", tab: "ledger" }, session);
    case "character-edit":
      return buildWorkspaceSearch({ view: "characters" }, session);
    case "lore-entry-edit":
      return current.id
        ? buildWorkspaceSearch(
            {
              view: "lorebook-detail",
              id: current.id,
              q: current.q,
              scope: current.scope,
            },
            session,
          )
        : buildWorkspaceSearch({ view: "lorebooks" }, session);
    case "lorebook-detail":
      return buildWorkspaceSearch({ view: "lorebooks" }, session);
    case "persona-edit":
      return buildWorkspaceSearch(
        { view: "personas", pick: current.pick },
        session,
      );
    case "preset-edit":
      return buildWorkspaceSearch({ view: "presets" }, session);
    case "provider-edit":
      return buildWorkspaceSearch({ view: "providers" }, session);
    case "context":
    case "memory":
    case "characters":
    case "lorebooks":
    case "personas":
    case "presets":
    case "providers":
    case "new-chat":
    case "chat":
      return buildWorkspaceSearch({ view: "chat" }, session);
  }
}

export function getViewDisplayTitle(view: WorkspaceView): string {
  switch (view) {
    case "chat":
      return "对话";
    case "new-chat":
      return "新建对话";
    case "memory":
      return "记忆与星图";
    case "memory-edit":
      return "编辑记忆";
    case "context":
      return "上下文与参数";
    case "characters":
      return "角色卡";
    case "character-edit":
      return "角色卡编辑";
    case "lorebooks":
      return "世界书";
    case "lorebook-detail":
      return "词条清单";
    case "lore-entry-edit":
      return "词条编辑";
    case "personas":
      return "扮演人设";
    case "persona-edit":
      return "人设编辑";
    case "presets":
      return "提示词预设";
    case "preset-edit":
      return "预设编排";
    case "providers":
      return "模型连接";
    case "provider-edit":
      return "端点配置";
  }
}

export function isSameWorkspaceSearch(
  a: WorkspaceSearch,
  b: WorkspaceSearch,
): boolean {
  return (
    a.view === b.view &&
    a.session === b.session &&
    a.id === b.id &&
    a.subId === b.subId &&
    a.tab === b.tab &&
    a.q === b.q &&
    a.scope === b.scope &&
    a.pick === b.pick
  );
}
