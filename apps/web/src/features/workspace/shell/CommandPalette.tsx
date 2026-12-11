import { Dialog } from "@base-ui/react/dialog";
import type {
  CharacterDto,
  LorebookDto,
  PromptPresetDto,
  SessionSummaryDto,
  UserPersonaDto,
} from "@parallax/shared";
import {
  BookOpen,
  Cpu,
  Layers,
  MessageSquare,
  Orbit,
  Plus,
  Search,
  SlidersHorizontal,
  UserRound,
  Users,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { type WorkspaceSearch, buildWorkspaceSearch } from "../navigation.ts";
import { OaKbd } from "../shared/Primitives.tsx";
import { buildSessionDisplayMetaMap } from "../shared/sessionLabel.ts";
import { useImeGuard } from "../shared/useImeGuard.ts";

export interface CommandPaletteProps {
  readonly open: boolean;
  readonly onOpenChange: (open: boolean) => void;
  readonly activeSessionId: string | null;
  readonly sessions: readonly SessionSummaryDto[];
  readonly characters: readonly CharacterDto[];
  readonly personas: readonly UserPersonaDto[];
  readonly lorebooks?: readonly LorebookDto[];
  readonly presets?: readonly PromptPresetDto[];
  readonly onSelectTarget: (target: WorkspaceSearch) => void;
}

interface CommandItem {
  readonly id: string;
  readonly group: string;
  readonly title: string;
  readonly subtitle?: string;
  readonly searchText: string;
  readonly icon: typeof Search;
  readonly target: WorkspaceSearch;
}

/**
 * Top-anchored (`top: 14vh`) global command palette (`Ctrl+K` / `⌘K`).
 * IME-safe: pressing `Escape` or `Enter` during CJK composition passes through
 * to the input method before closing or selecting.
 */
export function CommandPalette({
  open,
  onOpenChange,
  activeSessionId,
  sessions,
  characters,
  personas,
  lorebooks,
  presets,
  onSelectTarget,
}: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState(0);
  const itemRefs = useRef<Map<string, HTMLButtonElement>>(new Map());
  const ime = useImeGuard();

  useEffect(() => {
    if (open) {
      setQuery("");
      setActiveIndex(0);
    }
  }, [open]);

  const charNameMap = useMemo(() => {
    const m = new Map<string, string>();
    for (const c of characters) {
      m.set(c.id, c.name);
    }
    return m;
  }, [characters]);

  const sessionMetaMap = useMemo(
    () => buildSessionDisplayMetaMap(sessions, charNameMap),
    [charNameMap, sessions],
  );

  const allItems = useMemo<readonly CommandItem[]>(() => {
    const items: CommandItem[] = [
      {
        id: "mod-new-chat",
        group: "快捷导航",
        title: "新建对话",
        subtitle: "选择角色与开场白",
        searchText: "新建对话 new chat 开始",
        icon: Plus,
        target: buildWorkspaceSearch({ view: "new-chat" }, activeSessionId),
      },
    ];

    if (activeSessionId) {
      items.push(
        {
          id: "mod-memory-cosmos",
          group: "快捷导航",
          title: "记忆与星图",
          subtitle: "三维记忆星图",
          searchText: "记忆 星图 memory cosmos",
          icon: Orbit,
          target: buildWorkspaceSearch(
            { view: "memory", tab: "cosmos" },
            activeSessionId,
          ),
        },
        {
          id: "mod-memory-ledger",
          group: "快捷导航",
          title: "记忆账本",
          subtitle: "时间线检索与纠偏",
          searchText: "记忆 账本 时间线 纠偏 ledger",
          icon: Orbit,
          target: buildWorkspaceSearch(
            { view: "memory", tab: "ledger" },
            activeSessionId,
          ),
        },
        {
          id: "mod-context",
          group: "快捷导航",
          title: "上下文与参数",
          subtitle: "预算分配与采样覆盖",
          searchText: "上下文 参数 预算 采样 context",
          icon: SlidersHorizontal,
          target: buildWorkspaceSearch(
            { view: "context", tab: "params" },
            activeSessionId,
          ),
        },
      );
    }

    items.push(
      {
        id: "mod-characters",
        group: "工坊模块",
        title: "角色卡",
        subtitle: `${String(characters.length)} 位角色`,
        searchText: "角色卡 画廊 character",
        icon: Users,
        target: buildWorkspaceSearch({ view: "characters" }, activeSessionId),
      },
      {
        id: "mod-lorebooks",
        group: "工坊模块",
        title: "世界书",
        subtitle:
          lorebooks !== undefined ? `${String(lorebooks.length)} 本` : undefined,
        searchText: "世界书 词条 设定 lorebook",
        icon: BookOpen,
        target: buildWorkspaceSearch({ view: "lorebooks" }, activeSessionId),
      },
      {
        id: "mod-personas",
        group: "工坊模块",
        title: "扮演人设",
        subtitle: `${String(personas.length)} 个档案`,
        searchText: "扮演人设 身份 persona",
        icon: UserRound,
        target: buildWorkspaceSearch({ view: "personas" }, activeSessionId),
      },
      {
        id: "mod-presets",
        group: "工坊模块",
        title: "提示词预设",
        subtitle:
          presets !== undefined ? `${String(presets.length)} 套` : undefined,
        searchText: "提示词 预设 编排 preset",
        icon: Layers,
        target: buildWorkspaceSearch({ view: "presets" }, activeSessionId),
      },
      {
        id: "mod-providers",
        group: "工坊模块",
        title: "模型连接",
        subtitle: "槽位绑定与端点探测",
        searchText: "模型 连接 端点 密钥 provider",
        icon: Cpu,
        target: buildWorkspaceSearch({ view: "providers" }, activeSessionId),
      },
    );

    const sortedSessions = [...sessions].sort(
      (a, b) => b.updatedAtMs - a.updatedAtMs,
    );
    for (const s of sortedSessions) {
      const charName = charNameMap.get(s.characterId) ?? "";
      const meta = sessionMetaMap.get(s.id);
      const displayTitle = meta?.archiveLabel
        ? `${charName || meta.cleanTitle} · ${meta.archiveLabel}`
        : (meta?.cleanTitle ?? s.title);
      const msgLabel =
        s.messageCount > 0 ? `${String(s.messageCount)} 条消息` : undefined;
      const subtitle = meta?.archiveLabel
        ? msgLabel
        : charName && charName !== displayTitle
          ? msgLabel
            ? `${charName} · ${msgLabel}`
            : charName
          : msgLabel;
      items.push({
        id: `session-${s.id}`,
        group: "对话",
        title: displayTitle,
        subtitle,
        searchText:
          `${s.title} ${meta?.cleanTitle ?? ""} ${meta?.archiveLabel ?? ""} ${charName}`.toLowerCase(),
        icon: MessageSquare,
        target: buildWorkspaceSearch({ view: "chat", session: s.id }),
      });
    }

    for (const c of characters) {
      items.push({
        id: `char-${c.id}`,
        group: "角色卡",
        title: c.name,
        subtitle: c.description.slice(0, 48) || undefined,
        searchText: `${c.name} ${c.description}`.toLowerCase(),
        icon: Users,
        target: buildWorkspaceSearch(
          { view: "character-edit", id: c.id },
          activeSessionId,
        ),
      });
    }

    for (const p of personas) {
      items.push({
        id: `persona-${p.id}`,
        group: "扮演人设",
        title: p.name,
        subtitle: p.isDefault ? "默认人设" : undefined,
        searchText: `${p.name} ${p.description}`.toLowerCase(),
        icon: UserRound,
        target: buildWorkspaceSearch(
          { view: "persona-edit", id: p.id },
          activeSessionId,
        ),
      });
    }

    if (lorebooks) {
      for (const lb of lorebooks) {
        items.push({
          id: `lore-${lb.id}`,
          group: "世界书",
          title: lb.name,
          subtitle: `${String(lb.entries.length)} 条词条`,
          searchText: `${lb.name} ${lb.description}`.toLowerCase(),
          icon: BookOpen,
          target: buildWorkspaceSearch(
            { view: "lorebook-detail", id: lb.id },
            activeSessionId,
          ),
        });
      }
    }

    if (presets) {
      for (const preset of presets) {
        items.push({
          id: `preset-${preset.id}`,
          group: "提示词预设",
          title: preset.name,
          subtitle: preset.isDefault ? "当前启用" : undefined,
          searchText: preset.name.toLowerCase(),
          icon: Layers,
          target: buildWorkspaceSearch(
            { view: "preset-edit", id: preset.id },
            activeSessionId,
          ),
        });
      }
    }

    return items;
  }, [
    activeSessionId,
    charNameMap,
    characters,
    lorebooks,
    personas,
    presets,
    sessionMetaMap,
    sessions,
  ]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (q.length === 0) {
      return allItems.slice(0, 16);
    }
    return allItems
      .filter(
        (item) =>
          item.title.toLowerCase().includes(q) ||
          item.searchText.includes(q),
      )
      .slice(0, 30);
  }, [allItems, query]);

  const safeActiveIndex =
    filtered.length === 0 ? 0 : Math.min(activeIndex, filtered.length - 1);

  const activeItemId = filtered[safeActiveIndex]?.id ?? null;
  useEffect(() => {
    if (!open || !activeItemId) {
      return;
    }
    const el = itemRefs.current.get(activeItemId);
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ block: "nearest" });
    }
  }, [activeItemId, open]);

  const chooseItem = (item: CommandItem) => {
    onOpenChange(false);
    onSelectTarget(item.target);
  };

  return (
    <Dialog.Root
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen && ime.isComposing()) {
          return;
        }
        onOpenChange(nextOpen);
      }}
    >
      <Dialog.Portal>
        <Dialog.Backdrop className="oa-dialog-backdrop fixed inset-0 z-[var(--oa-z-dialog)] bg-[var(--oa-scrim)]" />
        <Dialog.Popup
          data-testid="command-palette"
          aria-label="全局检索面板"
          className="oa-dialog-popup fixed top-[14vh] left-1/2 z-[var(--oa-z-dialog)] flex max-h-[68vh] w-[calc(100vw-2rem)] max-w-[540px] -translate-x-1/2 flex-col overflow-hidden rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] text-[var(--oa-ink-1)] shadow-[var(--oa-shadow-float)] focus:outline-none focus-visible:outline-none"
        >
          <Dialog.Title className="sr-only">全局检索</Dialog.Title>
          <div className="flex shrink-0 items-center gap-2.5 border-b border-[var(--oa-rule)] px-4 py-3">
            <Search
              className="size-4 shrink-0 text-[var(--oa-ink-3)]"
              aria-hidden="true"
            />
            <input
              type="text"
              autoFocus
              data-testid="command-palette-input"
              value={query}
              aria-label="搜索角色、对话、世界书、人设、预设或模块"
              placeholder="检索角色、对话、世界书、人设或工坊模块…"
              onChange={(e) => {
                setQuery(e.target.value);
                setActiveIndex(0);
              }}
              {...ime.compositionProps}
              onKeyDown={(e) => {
                if (ime.isConfirmBlocked(e)) {
                  if (e.key === "Escape" || e.key === "Enter") {
                    e.stopPropagation();
                  }
                  return;
                }
                if (e.key === "ArrowDown") {
                  e.preventDefault();
                  setActiveIndex((prev) =>
                    filtered.length === 0 ? 0 : (prev + 1) % filtered.length,
                  );
                } else if (e.key === "ArrowUp") {
                  e.preventDefault();
                  setActiveIndex((prev) =>
                    filtered.length === 0
                      ? 0
                      : (prev - 1 + filtered.length) % filtered.length,
                  );
                } else if (e.key === "Enter") {
                  const picked = filtered[safeActiveIndex];
                  if (picked) {
                    e.preventDefault();
                    chooseItem(picked);
                  }
                } else if (e.key === "Escape") {
                  e.preventDefault();
                  e.stopPropagation();
                  onOpenChange(false);
                }
              }}
              className="min-w-0 flex-1 bg-transparent text-oa-body text-[var(--oa-ink-1)] placeholder:text-[var(--oa-ink-3)] focus:outline-none focus-visible:outline-none"
            />
            <OaKbd>Esc</OaKbd>
          </div>

          <div
            role="listbox"
            aria-label="检索结果"
            className="min-h-0 flex-1 overflow-y-auto px-1.5 pt-1.5 pb-2.5"
          >
            {filtered.length === 0 ? (
              <div className="px-4 py-8 text-center text-oa-ctl text-[var(--oa-ink-3)]">
                没有匹配的结果
              </div>
            ) : (
              filtered.map((item, idx) => {
                const Icon = item.icon;
                const isSelected = idx === safeActiveIndex;
                const prevGroup = idx > 0 ? filtered[idx - 1]?.group : null;
                const showGroupHeader = item.group !== prevGroup;
                return (
                  <div key={item.id}>
                    {showGroupHeader ? (
                      <div className="px-2.5 pt-2.5 pb-1 text-oa-meta text-[var(--oa-ink-3)] first:pt-1">
                        {item.group}
                      </div>
                    ) : null}
                    <button
                      ref={(el) => {
                        if (el) {
                          itemRefs.current.set(item.id, el);
                        } else {
                          itemRefs.current.delete(item.id);
                        }
                      }}
                      type="button"
                      role="option"
                      aria-selected={isSelected}
                      onMouseEnter={() => setActiveIndex(idx)}
                      onClick={() => chooseItem(item)}
                      className={`flex w-full items-center gap-2.5 rounded-[10px] px-2.5 py-2 text-left text-oa-ctl transition-colors duration-[120ms] ${
                        isSelected
                          ? "bg-[var(--oa-fill)] text-[var(--oa-ink-1)]"
                          : "text-[var(--oa-ink-2)] hover:bg-[var(--oa-fill-soft)]"
                      }`}
                    >
                      <Icon
                        aria-hidden="true"
                        className={`size-4 shrink-0 ${
                          isSelected
                            ? "text-[var(--oa-gold)]"
                            : "text-[var(--oa-ink-3)]"
                        }`}
                      />
                      <span className="min-w-0 flex-1 truncate font-medium">
                        {item.title}
                      </span>
                      {item.subtitle ? (
                        <span className="max-w-[42%] shrink-0 truncate text-oa-meta text-[var(--oa-ink-3)]">
                          {item.subtitle}
                        </span>
                      ) : null}
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </Dialog.Popup>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
