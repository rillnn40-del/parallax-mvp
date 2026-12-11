import { Menu } from "@base-ui/react/menu";
import type {
  CharacterDto,
  SessionExportFormat,
  SessionSummaryDto,
} from "@parallax/shared";
import { Link } from "@tanstack/react-router";
import {
  ArrowLeft,
  ArrowUpRight,
  BookOpen,
  ChevronRight,
  Cpu,
  Download,
  Layers,
  MoreHorizontal,
  Orbit,
  PanelLeftClose,
  Pencil,
  Pin,
  PinOff,
  Plus,
  Search,
  SlidersHorizontal,
  Trash2,
  UserRound,
  Users,
} from "lucide-react";
import { useMemo, useState } from "react";
import {
  type RailTab,
  type StudioNavKey,
  type WorkspaceView,
  getActiveStudioKey,
} from "../navigation.ts";
import { RelativeTimestamp } from "../chat/RelativeTimestamp.tsx";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { KeplerMark } from "../shared/Motifs.tsx";
import { SegmentedControl } from "../shared/Primitives.tsx";
import { buildSessionDisplayMetaMap } from "../shared/sessionLabel.ts";
import { useImeDebouncedSearch, useImeGuard } from "../shared/useImeGuard.ts";
import { useHasTabSwitched } from "../shared/useTabReveal.ts";

export interface WorkspaceSidebarProps {
  readonly railTab: RailTab;
  readonly onRailTabChange: (next: RailTab) => void;
  readonly activeView: WorkspaceView;
  readonly activeSessionId: string | null;
  readonly sessions: readonly SessionSummaryDto[];
  readonly characters: readonly CharacterDto[];
  readonly personaCount: number;
  readonly memoryCount: number | null;
  readonly lorebookCount: number | null;
  readonly lorebookIndexingSummary?: string | null;
  readonly presetCount: number | null;
  readonly hasConnectedProvider: boolean;
  readonly pinnedSessionIds: readonly string[];
  readonly collapsedCharIds: readonly string[];
  readonly streamingSessionIds: ReadonlySet<string>;
  readonly serverOffsetMs?: number;
  readonly onSelectSession: (sessionId: string) => void;
  readonly onOpenNewChat: (characterId?: string) => void;
  readonly onNavigateStudio: (key: StudioNavKey) => void;
  readonly onReturnToChat: () => void;
  readonly onTogglePin: (sessionId: string) => void;
  readonly onToggleCharCollapsed: (characterId: string) => void;
  readonly onRenameSession: (
    sessionId: string,
    title: string,
    expectedVersion: number,
  ) => Promise<boolean>;
  readonly onExportSession: (
    sessionId: string,
    format: SessionExportFormat,
    title: string,
  ) => void;
  readonly onRequestDeleteSession: (session: SessionSummaryDto) => void;
  readonly onOpenCommandPalette: () => void;
  readonly onCollapseRail: () => void;
}

const RAIL_TAB_OPTIONS = [
  { value: "chats" as const, label: "对话", testId: "rail-tab-chats" },
  { value: "studio" as const, label: "工坊", testId: "rail-tab-studio" },
] as const;

interface SessionRowProps {
  readonly session: SessionSummaryDto;
  readonly isCurrentPage: boolean;
  readonly isBackgroundActive: boolean;
  readonly isPinned: boolean;
  readonly isStreaming: boolean;
  readonly isEditing: boolean;
  readonly editDraft: string;
  readonly onEditDraftChange: (value: string) => void;
  readonly onStartEdit: () => void;
  readonly onCommitEdit: () => void;
  readonly onCancelEdit: () => void;
  readonly onSelect: () => void;
  readonly onTogglePin: () => void;
  readonly onExport: (format: SessionExportFormat) => void;
  readonly onDelete: () => void;
  readonly displayTitle?: string;
  readonly cleanTitle?: string;
  readonly serverOffsetMs?: number;
  readonly subtitle?: string;
}

function SessionRow({
  session,
  isCurrentPage,
  isBackgroundActive,
  isPinned,
  isStreaming,
  isEditing,
  editDraft,
  onEditDraftChange,
  onStartEdit,
  onCommitEdit,
  onCancelEdit,
  onSelect,
  onTogglePin,
  onExport,
  onDelete,
  displayTitle,
  cleanTitle,
  serverOffsetMs = 0,
  subtitle,
}: SessionRowProps) {
  const resolvedCleanTitle = cleanTitle ?? session.title;
  const shownTitle = displayTitle ?? resolvedCleanTitle;
  const ime = useImeGuard();

  if (isEditing) {
    return (
      <li className="px-1 py-0.5">
        <input
          type="text"
          autoFocus
          value={editDraft}
          aria-label="重命名对话"
          onChange={(e) => onEditDraftChange(e.target.value)}
          onBlur={onCommitEdit}
          {...ime.compositionProps}
          onKeyDown={(e) => {
            if (ime.isConfirmBlocked(e)) {
              if (e.key === "Escape" || e.key === "Enter") {
                e.stopPropagation();
              }
              return;
            }
            if (e.key === "Enter") {
              e.preventDefault();
              onCommitEdit();
            } else if (e.key === "Escape") {
              e.preventDefault();
              e.stopPropagation();
              onCancelEdit();
            }
          }}
          className="w-full rounded-[var(--oa-r-ctl)] border border-[var(--oa-line-hover)] bg-[var(--oa-field-focus)] px-2.5 py-1.5 text-oa-ctl text-[var(--oa-ink-1)] focus:outline-none focus-visible:outline-none"
        />
      </li>
    );
  }

  return (
    <li
      className={`group relative flex items-center rounded-[var(--oa-r-ctl)] transition-[background-color] duration-[140ms] ease-[var(--motion-ease-default)] ${
        isCurrentPage
          ? "bg-[var(--oa-fill)]"
          : "hover:bg-[var(--oa-fill)]"
      }`}
    >
      <button
        type="button"
        aria-current={isCurrentPage ? "page" : undefined}
        data-testid={`session-item-${session.id}`}
        onClick={onSelect}
        className={`flex min-w-0 flex-1 items-center gap-2 py-2 pr-1.5 pl-2.5 text-left text-oa-ctl transition-colors duration-[140ms] ${
          isCurrentPage
            ? "font-medium text-[var(--oa-ink-1)]"
            : isBackgroundActive
              ? "text-[var(--oa-ink-1)]/85"
              : "text-[var(--oa-ink-2)] group-hover:text-[var(--oa-ink-1)]"
        }`}
      >
        {isStreaming ? (
          <span
            data-testid={`stream-dot-${session.id}`}
            title="正在后台生成"
            aria-label="正在生成"
            className="oa-pulse-dot size-1.5 shrink-0 rounded-full bg-[var(--oa-cyan)]"
          />
        ) : isBackgroundActive ? (
          <span
            aria-hidden="true"
            className="size-[5px] shrink-0 rounded-full bg-[var(--oa-gold-dim)]"
          />
        ) : null}
        <span
          className="min-w-0 flex-1 truncate"
          title={
            session.loopCount > 0
              ? `${resolvedCleanTitle} · 轮回 ${String(session.loopCount)} · ${String(session.messageCount)} 条消息`
              : `${resolvedCleanTitle} · ${String(session.messageCount)} 条消息`
          }
        >
          {shownTitle}
          {subtitle ? (
            <span className="ml-1.5 text-oa-micro font-normal text-[var(--oa-ink-3)]">
              {subtitle}
            </span>
          ) : null}
        </span>
        <span className="oa-tnum shrink-0 text-oa-micro text-[var(--oa-ink-3)]">
          <RelativeTimestamp
            targetMs={session.updatedAtMs}
            serverOffsetMs={serverOffsetMs}
          />
        </span>
      </button>

      <Menu.Root>
        <Menu.Trigger
          aria-label={`更多操作：${session.title}`}
          data-testid={`session-menu-${session.id}`}
          className="oa-hover-reveal oa-touch-target mr-1 inline-flex size-6 shrink-0 items-center justify-center rounded-[var(--oa-r-in)] text-[var(--oa-ink-3)] transition-[background-color,color,opacity] duration-[140ms] hover:bg-[var(--oa-fill-strong)] hover:text-[var(--oa-ink-1)]"
        >
          <MoreHorizontal className="size-3.5" aria-hidden="true" />
        </Menu.Trigger>
        <Menu.Portal>
          <Menu.Positioner
            side="bottom"
            align="end"
            sideOffset={4}
            className="z-[var(--oa-z-popover)]"
          >
            <Menu.Popup className="oa-menu-popup min-w-[156px] rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-1.5 text-oa-ctl text-[var(--oa-ink-2)] shadow-[var(--oa-shadow-float)] focus:outline-none focus-visible:outline-none">
              <Menu.Item
                onClick={onTogglePin}
                className="flex cursor-pointer items-center gap-2 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
              >
                {isPinned ? (
                  <>
                    <PinOff className="size-3.5" aria-hidden="true" />
                    <span>取消置顶</span>
                  </>
                ) : (
                  <>
                    <Pin className="size-3.5" aria-hidden="true" />
                    <span>置顶对话</span>
                  </>
                )}
              </Menu.Item>
              <Menu.Item
                onClick={onStartEdit}
                className="flex cursor-pointer items-center gap-2 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
              >
                <Pencil className="size-3.5" aria-hidden="true" />
                <span>重命名</span>
              </Menu.Item>
              <Menu.Item
                onClick={() => onExport("json")}
                className="flex cursor-pointer items-center gap-2 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
              >
                <Download className="size-3.5" aria-hidden="true" />
                <span>导出 JSON</span>
              </Menu.Item>
              <Menu.Item
                onClick={() => onExport("jsonl")}
                className="flex cursor-pointer items-center gap-2 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
              >
                <Download className="size-3.5" aria-hidden="true" />
                <span>导出 JSONL</span>
              </Menu.Item>
              <Menu.Separator className="my-1 h-px bg-[var(--oa-rule)]" />
              <Menu.Item
                onClick={onDelete}
                className="flex cursor-pointer items-center gap-2 rounded-[10px] px-2.5 py-1.5 text-[var(--oa-danger)] outline-none data-[highlighted]:bg-[var(--oa-danger-soft)]"
              >
                <Trash2 className="size-3.5" aria-hidden="true" />
                <span>删除对话</span>
              </Menu.Item>
            </Menu.Popup>
          </Menu.Positioner>
        </Menu.Portal>
      </Menu.Root>
    </li>
  );
}

export function WorkspaceSidebar({
  railTab,
  onRailTabChange,
  activeView,
  activeSessionId,
  sessions,
  characters,
  personaCount,
  memoryCount,
  lorebookCount,
  lorebookIndexingSummary = null,
  presetCount,
  hasConnectedProvider,
  pinnedSessionIds,
  collapsedCharIds,
  streamingSessionIds,
  serverOffsetMs = 0,
  onSelectSession,
  onOpenNewChat,
  onNavigateStudio,
  onReturnToChat,
  onTogglePin,
  onToggleCharCollapsed,
  onRenameSession,
  onExportSession,
  onRequestDeleteSession,
  onOpenCommandPalette,
  onCollapseRail,
}: WorkspaceSidebarProps) {
  const search = useImeDebouncedSearch("", 120);
  const [editingSessionId, setEditingSessionId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const hasRailSwitched = useHasTabSwitched(railTab);

  const charById = useMemo(() => {
    const map = new Map<string, CharacterDto>();
    for (const ch of characters) {
      map.set(ch.id, ch);
    }
    return map;
  }, [characters]);

  const sessionMetaById = useMemo(() => {
    const nameById = new Map<string, string>();
    for (const ch of characters) {
      nameById.set(ch.id, ch.name);
    }
    return buildSessionDisplayMetaMap(sessions, nameById);
  }, [characters, sessions]);

  const pinnedSet = useMemo(
    () => new Set(pinnedSessionIds),
    [pinnedSessionIds],
  );
  const collapsedSet = useMemo(
    () => new Set(collapsedCharIds),
    [collapsedCharIds],
  );

  const normalizedQuery = search.debouncedValue.trim().toLowerCase();

  const { pinnedSessions, characterGroups } = useMemo(() => {
    const sorted = [...sessions].sort((a, b) => b.updatedAtMs - a.updatedAtMs);
    const matches = sorted.filter((s) => {
      if (normalizedQuery.length === 0) {
        return true;
      }
      const charName = charById.get(s.characterId)?.name ?? "";
      return (
        s.title.toLowerCase().includes(normalizedQuery) ||
        charName.toLowerCase().includes(normalizedQuery)
      );
    });

    const pinned: SessionSummaryDto[] = [];
    const groupedMap = new Map<string, SessionSummaryDto[]>();

    for (const s of matches) {
      if (pinnedSet.has(s.id)) {
        pinned.push(s);
        continue;
      }
      const list = groupedMap.get(s.characterId);
      if (list) {
        list.push(s);
      } else {
        groupedMap.set(s.characterId, [s]);
      }
    }

    const groups: Array<{
      readonly characterId: string;
      readonly name: string;
      readonly avatarUrl: string | null;
      readonly sessions: readonly SessionSummaryDto[];
    }> = [];

    for (const [characterId, list] of groupedMap.entries()) {
      const ch = charById.get(characterId);
      groups.push({
        characterId,
        name: ch?.name ?? "未命名角色",
        avatarUrl: ch?.avatarUrl ?? null,
        sessions: list,
      });
    }

    return { pinnedSessions: pinned, characterGroups: groups };
  }, [charById, normalizedQuery, pinnedSet, sessions]);

  const activeSession = useMemo(
    () => sessions.find((s) => s.id === activeSessionId) ?? null,
    [activeSessionId, sessions],
  );

  const activeStudioKey = getActiveStudioKey(activeView);
  const isViewingChat = activeView === "chat";

  const commitRename = async (session: SessionSummaryDto) => {
    const draft = editDraft.trim();
    setEditingSessionId(null);
    if (draft.length === 0 || draft === session.title) {
      return;
    }
    await onRenameSession(session.id, draft, session.version);
  };

  return (
    <aside
      aria-label="主导航栏"
      data-testid="workspace-sidebar"
      className="oa-rail"
    >
      {/* Brand header */}
      <div className="flex shrink-0 items-center justify-between pr-1 pb-3.5 pl-2">
        <div className="flex items-center gap-2.5">
          <KeplerMark className="size-5 shrink-0 text-[var(--oa-gold)]" />
          <span className="text-oa-brand font-medium tracking-[-0.01em] text-[var(--oa-ink-1)]">
            Parallax
          </span>
        </div>
        <div className="flex items-center gap-0.5">
          <ActionTooltip
            tooltip="全局检索 (Ctrl+K)"
            aria-label="全局检索"
            data-testid="rail-command-palette-btn"
            onClick={onOpenCommandPalette}
            className="inline-flex size-7 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
          >
            <Search className="size-4" aria-hidden="true" />
          </ActionTooltip>
          <ActionTooltip
            tooltip="收起侧栏 (Ctrl+B)"
            aria-label="收起侧栏"
            onClick={onCollapseRail}
            className="inline-flex size-7 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
          >
            <PanelLeftClose className="size-4" aria-hidden="true" />
          </ActionTooltip>
        </div>
      </div>

      {/* Explicit dual-tab segmented control (switches rail list ONLY) */}
      <div className="mx-0.5 mb-3.5 shrink-0">
        <SegmentedControl
          value={railTab}
          options={RAIL_TAB_OPTIONS.map((opt) =>
            opt.value === "studio" &&
            railTab === "chats" &&
            lorebookIndexingSummary
              ? { ...opt, pulseDot: true, title: lorebookIndexingSummary }
              : opt,
          )}
          onChange={onRailTabChange}
          ariaLabel="侧栏视图切换"
          fullWidth
        />
      </div>

      {/* Tab A: Conversations */}
      {railTab === "chats" ? (
        <div
          key="rail-pane-chats"
          data-testid="rail-pane-chats"
          className={`${hasRailSwitched ? "oa-stage-enter " : ""}flex min-h-0 flex-1 flex-col overflow-hidden`}
        >
          <div className="mx-0.5 mb-3.5 flex shrink-0 items-center gap-1.5">
            <label className="flex min-w-0 flex-1 items-center gap-2 rounded-[var(--oa-r-ctl)] bg-transparent px-2 py-1.5 transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill-soft)] focus-within:bg-[var(--oa-fill-soft)]">
              <Search
                className="size-3.5 shrink-0 text-[var(--oa-ink-3)]"
                aria-hidden="true"
              />
              <input
                type="text"
                value={search.inputValue}
                aria-label="筛选对话"
                placeholder="过滤对话…"
                onChange={(e) => search.setInputValue(e.target.value)}
                {...search.ime.compositionProps}
                onKeyDown={(e) => {
                  if (search.ime.isConfirmBlocked(e)) {
                    if (e.key === "Escape" || e.key === "Enter") {
                      e.stopPropagation();
                    }
                    return;
                  }
                  if (e.key === "Escape" && search.inputValue.length > 0) {
                    e.preventDefault();
                    e.stopPropagation();
                    search.setImmediate("");
                  }
                }}
                className="min-w-0 flex-1 bg-transparent text-oa-ctl text-[var(--oa-ink-1)] placeholder:text-[var(--oa-ink-3)] focus:outline-none focus-visible:outline-none"
              />
            </label>
            <ActionTooltip
              tooltip="新建对话"
              aria-label="新建对话"
              data-testid="rail-new-chat-btn"
              onClick={() => onOpenNewChat()}
              className="inline-flex size-8 shrink-0 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-3)] transition-[background-color,color,transform] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] active:scale-[0.97]"
            >
              <Plus className="size-4" aria-hidden="true" />
            </ActionTooltip>
          </div>

          <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden">
            <nav
              aria-label="对话列表"
              className="min-h-0 flex-1 overflow-y-auto pr-0.5 pb-3"
            >
            {pinnedSessions.length > 0 ? (
              <div className="mb-5">
                <div className="px-2 pb-1.5 text-oa-meta text-[var(--oa-ink-3)]">
                  置顶
                </div>
                <ul className="flex flex-col gap-0.5">
                  {pinnedSessions.map((session) => {
                    const meta = sessionMetaById.get(session.id);
                    return (
                      <SessionRow
                        key={session.id}
                        session={session}
                        displayTitle={meta?.sidebarTitle}
                        cleanTitle={meta?.cleanTitle}
                        serverOffsetMs={serverOffsetMs}
                        subtitle={charById.get(session.characterId)?.name}
                        isCurrentPage={
                          isViewingChat && session.id === activeSessionId
                        }
                        isBackgroundActive={
                          !isViewingChat && session.id === activeSessionId
                        }
                        isPinned
                        isStreaming={streamingSessionIds.has(session.id)}
                        isEditing={editingSessionId === session.id}
                        editDraft={editDraft}
                        onEditDraftChange={setEditDraft}
                        onStartEdit={() => {
                          setEditingSessionId(session.id);
                          setEditDraft(session.title);
                        }}
                        onCommitEdit={() => {
                          void commitRename(session);
                        }}
                        onCancelEdit={() => setEditingSessionId(null)}
                        onSelect={() => onSelectSession(session.id)}
                        onTogglePin={() => onTogglePin(session.id)}
                        onExport={(fmt) =>
                          onExportSession(session.id, fmt, session.title)
                        }
                        onDelete={() => onRequestDeleteSession(session)}
                      />
                    );
                  })}
                </ul>
              </div>
            ) : null}

            {characterGroups.length > 0 ? (
              <div className="flex flex-col gap-1">
                {characterGroups.map((group) => {
                  const isExpanded =
                    normalizedQuery.length > 0 ||
                    !collapsedSet.has(group.characterId);
                  return (
                    <div key={group.characterId} className="mb-1">
                      <div className="group flex items-center gap-0.5 rounded-[var(--oa-r-ctl)] transition-colors duration-[140ms] hover:bg-[var(--oa-fill-soft)]">
                        <button
                          type="button"
                          aria-expanded={isExpanded}
                          onClick={() =>
                            onToggleCharCollapsed(group.characterId)
                          }
                          className="flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-left text-oa-body font-medium text-[var(--oa-ink-1)]"
                        >
                          {group.avatarUrl ? (
                            <img
                              src={group.avatarUrl}
                              alt=""
                              aria-hidden="true"
                              className="size-[22px] shrink-0 rounded-full object-cover"
                            />
                          ) : (
                            <span
                              aria-hidden="true"
                              className="inline-flex size-[22px] shrink-0 items-center justify-center rounded-full bg-[var(--oa-gold-soft)] text-oa-micro font-medium text-[var(--oa-gold)]"
                            >
                              {group.name.slice(0, 1)}
                            </span>
                          )}
                          <span className="min-w-0 flex-1 truncate">
                            {group.name}
                          </span>
                          <ChevronRight
                            aria-hidden="true"
                            className={`size-3.5 shrink-0 text-[var(--oa-ink-4)] transition-transform duration-[140ms] ${
                              isExpanded ? "rotate-90" : "rotate-0"
                            }`}
                          />
                        </button>
                        <ActionTooltip
                          tooltip={`与${group.name}开启新对话`}
                          aria-label={`与${group.name}开启新对话`}
                          onClick={() => onOpenNewChat(group.characterId)}
                          className="oa-hover-reveal oa-touch-target mr-1 inline-flex size-6 shrink-0 items-center justify-center rounded-[var(--oa-r-in)] text-[var(--oa-ink-3)] transition-[background-color,color,opacity] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
                        >
                          <Plus className="size-3.5" aria-hidden="true" />
                        </ActionTooltip>
                      </div>
                      {isExpanded ? (
                        <ul className="flex flex-col gap-0.5 py-0.5 pl-6">
                          {group.sessions.map((session) => {
                            const meta = sessionMetaById.get(session.id);
                            return (
                              <SessionRow
                                key={session.id}
                                session={session}
                                displayTitle={meta?.sidebarTitle}
                                cleanTitle={meta?.cleanTitle}
                                serverOffsetMs={serverOffsetMs}
                                isCurrentPage={
                                  isViewingChat &&
                                  session.id === activeSessionId
                                }
                                isBackgroundActive={
                                  !isViewingChat &&
                                  session.id === activeSessionId
                                }
                                isPinned={false}
                                isStreaming={streamingSessionIds.has(
                                  session.id,
                                )}
                                isEditing={editingSessionId === session.id}
                                editDraft={editDraft}
                                onEditDraftChange={setEditDraft}
                                onStartEdit={() => {
                                  setEditingSessionId(session.id);
                                  setEditDraft(session.title);
                                }}
                                onCommitEdit={() => {
                                  void commitRename(session);
                                }}
                                onCancelEdit={() => setEditingSessionId(null)}
                                onSelect={() => onSelectSession(session.id)}
                                onTogglePin={() => onTogglePin(session.id)}
                                onExport={(fmt) =>
                                  onExportSession(
                                    session.id,
                                    fmt,
                                    session.title,
                                  )
                                }
                                onDelete={() =>
                                  onRequestDeleteSession(session)
                                }
                              />
                            );
                          })}
                        </ul>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            ) : pinnedSessions.length === 0 ? (
              <div className="px-3 py-8 text-center text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                {normalizedQuery.length > 0
                  ? "未找到匹配的对话"
                  : "尚无对话，点上方 + 开启新世界线"}
              </div>
            ) : null}
            </nav>
            <div
              aria-hidden="true"
              className="oa-rail-bottom-fade pointer-events-none absolute inset-x-0 bottom-0 h-4"
            />
          </div>
        </div>
      ) : (
        /* Tab B: Studio */
        <div
          key="rail-pane-studio"
          data-testid="rail-pane-studio"
          className={`${hasRailSwitched ? "oa-stage-enter " : ""}relative flex min-h-0 flex-1 flex-col overflow-hidden`}
        >
          <nav
            aria-label="工坊导航"
            className="flex min-h-0 flex-1 flex-col overflow-y-auto pr-0.5 pb-3"
          >
          {activeView !== "chat" && activeSession ? (
            <button
              type="button"
              data-testid="back-to-chat-banner"
              onClick={onReturnToChat}
              className="mb-4 flex w-full items-center gap-2 rounded-[var(--oa-r-ctl)] bg-[var(--oa-fill-soft)] px-3 py-2.5 text-left text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
            >
              <ArrowLeft className="size-3.5 shrink-0" aria-hidden="true" />
              <span className="min-w-0 flex-1 truncate">
                回到对话 ·{" "}
                {sessionMetaById.get(activeSession.id)?.cleanTitle ??
                  activeSession.title}
              </span>
              {streamingSessionIds.has(activeSession.id) ? (
                <span
                  aria-label="后台生成中"
                  className="oa-pulse-dot size-1.5 shrink-0 rounded-full bg-[var(--oa-cyan)]"
                />
              ) : null}
            </button>
          ) : null}

          <div className="mb-5">
            <div className="px-2 pb-1.5 text-oa-meta text-[var(--oa-ink-3)]">
              当前会话
            </div>
            <div className="flex flex-col gap-0.5">
              <StudioNavButton
                icon={Orbit}
                label="记忆与星图"
                meta={memoryCount !== null ? String(memoryCount) : undefined}
                active={activeStudioKey === "memory"}
                disabled={!activeSession}
                disabledReason="请先选择或新建一个对话"
                testId="studio-nav-memory"
                onClick={() => onNavigateStudio("memory")}
              />
              <StudioNavButton
                icon={SlidersHorizontal}
                label="上下文与参数"
                active={activeStudioKey === "context"}
                disabled={!activeSession}
                disabledReason="请先选择或新建一个对话"
                testId="studio-nav-context"
                onClick={() => onNavigateStudio("context")}
              />
            </div>
          </div>

          <div className="mb-4">
            <div className="px-2 pb-1.5 text-oa-meta text-[var(--oa-ink-3)]">
              资产与引擎
            </div>
            <div className="flex flex-col gap-0.5">
              <StudioNavButton
                icon={Users}
                label="角色卡"
                meta={String(characters.length)}
                active={activeStudioKey === "characters"}
                testId="studio-nav-characters"
                onClick={() => onNavigateStudio("characters")}
              />
              <StudioNavButton
                icon={BookOpen}
                label="世界书"
                meta={
                  lorebookCount !== null ? String(lorebookCount) : undefined
                }
                statusDot={lorebookIndexingSummary ? "indexing" : "none"}
                tooltip={lorebookIndexingSummary ?? undefined}
                active={activeStudioKey === "lorebooks"}
                testId="studio-nav-lorebooks"
                onClick={() => onNavigateStudio("lorebooks")}
              />
              <StudioNavButton
                icon={UserRound}
                label="扮演人设"
                meta={String(personaCount)}
                active={activeStudioKey === "personas"}
                testId="studio-nav-personas"
                onClick={() => onNavigateStudio("personas")}
              />
              <StudioNavButton
                icon={Layers}
                label="提示词预设"
                meta={presetCount !== null ? String(presetCount) : undefined}
                active={activeStudioKey === "presets"}
                testId="studio-nav-presets"
                onClick={() => onNavigateStudio("presets")}
              />
              <StudioNavButton
                icon={Cpu}
                label="模型连接"
                statusDot={hasConnectedProvider ? "ok" : "none"}
                meta={hasConnectedProvider ? "已连" : "未配"}
                active={activeStudioKey === "providers"}
                testId="studio-nav-providers"
                onClick={() => onNavigateStudio("providers")}
              />
            </div>
          </div>
          </nav>
          <div
            aria-hidden="true"
            className="oa-rail-bottom-fade pointer-events-none absolute inset-x-0 bottom-0 h-4"
          />
        </div>
      )}

      {/* Bottom anchor — edge-to-edge hairline + aligned 38px text rail */}
      <div className="-mx-3 shrink-0 border-t border-[var(--oa-rule)] px-3 pt-2.5">
        <Link
          to="/"
          aria-label="返回星域展示页"
          title="返回展示页"
          data-testid="rail-landing-link"
          className="group flex h-8 w-full items-center gap-2 rounded-[var(--oa-r-ctl)] px-2 text-oa-meta text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-gold)]"
        >
          <span
            aria-hidden="true"
            className="inline-flex size-[22px] shrink-0 items-center justify-center"
          >
            <KeplerMark className="size-4" />
          </span>
          <span className="min-w-0 flex-1 truncate">星域入口</span>
          <ArrowUpRight
            aria-hidden="true"
            className="size-3.5 shrink-0 text-[var(--oa-ink-4)] opacity-0 transition-[color,opacity] duration-[140ms] group-hover:text-[var(--oa-gold)] group-hover:opacity-100 group-focus-visible:opacity-100"
          />
        </Link>
      </div>
    </aside>
  );
}

interface StudioNavButtonProps {
  readonly icon: typeof Orbit;
  readonly label: string;
  readonly meta?: string;
  readonly statusDot?: "ok" | "indexing" | "none";
  readonly tooltip?: string;
  readonly active: boolean;
  readonly disabled?: boolean;
  readonly disabledReason?: string;
  readonly testId: string;
  readonly onClick: () => void;
}

function StudioNavButton({
  icon: Icon,
  label,
  meta,
  statusDot,
  tooltip,
  active,
  disabled = false,
  disabledReason,
  testId,
  onClick,
}: StudioNavButtonProps) {
  return (
    <ActionTooltip
      tooltip={tooltip}
      disabled={disabled}
      disabledReason={disabledReason}
      side="right"
      data-testid={testId}
      aria-current={active ? "page" : undefined}
      onClick={onClick}
      className={`group flex w-full items-center gap-2.5 rounded-[var(--oa-r-ctl)] px-2.5 py-2 text-left text-oa-body transition-[background-color,color] duration-[140ms] disabled:cursor-not-allowed disabled:opacity-40 aria-disabled:hover:bg-transparent aria-disabled:hover:text-[var(--oa-ink-2)] ${
        active
          ? "bg-[var(--oa-fill)] font-medium text-[var(--oa-ink-1)]"
          : "text-[var(--oa-ink-2)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
      }`}
    >
      <Icon
        aria-hidden="true"
        className={`size-4 shrink-0 transition-colors duration-[140ms] ${
          active
            ? "text-[var(--oa-gold)]"
            : "text-[var(--oa-ink-3)] group-hover:text-[var(--oa-ink-2)]"
        }`}
      />
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {statusDot === "ok" ? (
        <span
          aria-hidden="true"
          className="size-1.5 shrink-0 rounded-full bg-[var(--oa-ok)]"
        />
      ) : statusDot === "indexing" ? (
        <span
          data-testid={`${testId}-indexing`}
          aria-label={tooltip ?? "后台索引更新中"}
          className="oa-pulse-dot size-[5px] shrink-0 rounded-full bg-[var(--oa-cyan)]"
        />
      ) : null}
      {meta !== undefined ? (
        <span className="oa-tnum shrink-0 text-oa-micro text-[var(--oa-ink-3)]">
          {meta}
        </span>
      ) : null}
    </ActionTooltip>
  );
}
