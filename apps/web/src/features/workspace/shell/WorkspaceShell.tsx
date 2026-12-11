import type { CharacterDto, SessionSummaryDto } from "@parallax/shared";
import { useQueryClient } from "@tanstack/react-query";
import { useNavigate, useSearch } from "@tanstack/react-router";
import { PanelLeftOpen } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CharacterEditView } from "../characters/CharacterEditView.tsx";
import { CharacterGalleryView } from "../characters/CharacterGalleryView.tsx";
import { useCharacters } from "../characters/useCharacters.ts";
import { ChatStage } from "../chat/ChatStage.tsx";
import { EmptyChatStage } from "../chat/EmptyChatStage.tsx";
import { ContextParamsView } from "../context/ContextParamsView.tsx";
import { useBootstrapData } from "../hooks/useBootstrapData.ts";
import { useChatActions } from "../hooks/useChatActions.ts";
import { useSessionPolling } from "../hooks/useSessionPolling.ts";
import { useSessionStreamMap } from "../hooks/useSessionStreamMap.ts";
import { LoreEntryEditView } from "../lorebooks/LoreEntryEditView.tsx";
import { LorebookDetailView } from "../lorebooks/LorebookDetailView.tsx";
import { LorebookLibraryView } from "../lorebooks/LorebookLibraryView.tsx";
import { useLorebookIndexStatus } from "../lorebooks/useLorebookIndexStatus.ts";
import {
  type LoreEnabledFilter,
  type LoreEntryStatusFilter,
  type LorebookScopeFilter,
  useLorebooks,
} from "../lorebooks/useLorebooks.ts";
import { MemoryEditView } from "../memory/MemoryEditView.tsx";
import { MemoryStage } from "../memory/MemoryStage.tsx";
import { type MemoryPhaseFilter, useMemoryStage } from "../memory/useMemoryStage.ts";
import { PersonaEditView } from "../personas/PersonaEditView.tsx";
import { PersonaListView } from "../personas/PersonaListView.tsx";
import { usePersonas } from "../personas/usePersonas.ts";
import { PresetEditView } from "../presets/PresetEditView.tsx";
import { PresetListView } from "../presets/PresetListView.tsx";
import { usePresets } from "../presets/usePresets.ts";
import { ProviderEditView } from "../providers/ProviderEditView.tsx";
import { ProviderOverviewView } from "../providers/ProviderOverviewView.tsx";
import { useProviders } from "../providers/useProviders.ts";
import {
  type ContextSubTab,
  type MemorySubTab,
  type PresetSubTab,
  type ProviderSubTab,
  type RailTab,
  type StudioNavKey,
  type WorkspaceSearch,
  type WorkspaceView,
  buildWorkspaceSearch,
  getParentViewSearch,
  getRailTabForView,
  isSameWorkspaceSearch,
  parseWorkspaceSearch,
} from "../navigation.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { ActionTooltip, ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { ConfirmDialog } from "../shared/ConfirmDialog.tsx";
import {
  type SearchScope,
  toSearchScopeParam,
} from "../shared/ScopedSearchInput.tsx";
import { resolveSessionDisplayMeta } from "../shared/sessionLabel.ts";
import { workspaceStorage } from "../shared/storage.ts";
import { isEditableTarget, isImeConfirmBlocked } from "../shared/useImeGuard.ts";
import {
  type CharacterEditMemory,
  type CharacterStatusFilter,
  type ProviderProtocolFilter,
  type WorkspaceViewMemory,
  createWorkspaceViewMemory,
} from "../shared/viewMemory.ts";
import { CommandPalette } from "./CommandPalette.tsx";
import { WorkspaceSidebar } from "./WorkspaceSidebar.tsx";

export interface DirtyGuardHandler {
  readonly isDirty: () => boolean;
  readonly isSaving?: () => boolean;
  readonly save: (options?: { readonly leaveAfter?: boolean }) => Promise<boolean>;
  readonly discard: () => void;
  readonly label?: string;
}

export interface WorkspaceShellProps {
  /** Optional dirty guard injection for testability before R2–R4 edit forms mount. */
  readonly dirtyGuardOverride?: DirtyGuardHandler | null;
  /** Optional initial node flash target (e.g. jump-to-source tests). */
  readonly initialFlashNodeId?: string | null;
}

export function WorkspaceShell({
  dirtyGuardOverride = null,
  initialFlashNodeId = null,
}: WorkspaceShellProps = {}) {
  const rawSearch = useSearch({ from: "/app" });
  const search = useMemo(
    () => parseWorkspaceSearch(rawSearch as Readonly<Record<string, unknown>>),
    [rawSearch],
  );
  const navigate = useNavigate({ from: "/app" });

  const [railTab, setRailTab] = useState<RailTab>(() =>
    getRailTabForView(search.view),
  );
  const [railCollapsed, setRailCollapsed] = useState<boolean>(() =>
    workspaceStorage.readRailCollapsed(),
  );
  const [mobileRailOpen, setMobileRailOpen] = useState(false);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [pinnedSessionIds, setPinnedSessionIds] = useState<string[]>(() =>
    workspaceStorage.readPinnedSessions(),
  );
  const [collapsedCharIds, setCollapsedCharIds] = useState<string[]>(() =>
    workspaceStorage.readCollapsedChars(),
  );
  const [showMarginNotes, setShowMarginNotes] = useState<boolean>(() =>
    workspaceStorage.readShowMarginNotes(),
  );
  const [pendingDeleteSession, setPendingDeleteSession] =
    useState<SessionSummaryDto | null>(null);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [pendingLeaveTarget, setPendingLeaveTarget] =
    useState<WorkspaceSearch | null>(null);
  const [leaveBusy, setLeaveBusy] = useState(false);
  const [flashNodeId, setFlashNodeId] = useState<string | null>(
    initialFlashNodeId,
  );
  const [pendingLorebookCharId, setPendingLorebookCharId] = useState<
    string | null
  >(null);

  const registeredDirtyGuardRef = useRef<DirtyGuardHandler | null>(null);
  const dirtyGuardRef = useRef<DirtyGuardHandler | null>(dirtyGuardOverride);
  dirtyGuardRef.current = dirtyGuardOverride ?? registeredDirtyGuardRef.current;

  const registerDirtyGuard = useCallback(
    (handler: DirtyGuardHandler | null) => {
      registeredDirtyGuardRef.current = handler;
      dirtyGuardRef.current = dirtyGuardOverride ?? handler;
    },
    [dirtyGuardOverride],
  );

  // Kept in shell memory so drill-down returns restore scroll, filters, search scope, and pagination without reload.
  const viewMemoryRef = useRef<WorkspaceViewMemory | null>(null);
  if (viewMemoryRef.current === null) {
    viewMemoryRef.current = createWorkspaceViewMemory();
  }
  const viewMemory = viewMemoryRef.current;
  const latestSearchRef = useRef<WorkspaceSearch>(search);
  latestSearchRef.current = search;
  const pendingFlashNodeRef = useRef<string | null>(null);
  const pendingStartChatCharRef = useRef<CharacterDto | null>(null);
  const prevViewRef = useRef<WorkspaceView>(search.view);

  const commitNavigate = useCallback(
    (next: WorkspaceSearch, replace = false) => {
      setMobileRailOpen(false);
      if (next.view === "chat" && pendingFlashNodeRef.current) {
        setFlashNodeId(pendingFlashNodeRef.current);
        pendingFlashNodeRef.current = null;
      } else if (next.view !== "chat") {
        pendingFlashNodeRef.current = null;
      }
      if (isSameWorkspaceSearch(search, next)) {
        return;
      }
      void navigate({
        to: "/app",
        search: next,
        replace,
      });
    },
    [navigate, search],
  );

  // Reverse linkage: auto-sync rail tab ONLY when view crosses between chats and studio domains.
  useEffect(() => {
    if (prevViewRef.current !== search.view) {
      const prevDomain = getRailTabForView(prevViewRef.current);
      const nextDomain = getRailTabForView(search.view);
      prevViewRef.current = search.view;
      if (prevDomain !== nextDomain) {
        setRailTab(nextDomain);
      }
    }
  }, [search.view]);

  const requestNavigate = useCallback(
    (next: WorkspaceSearch, options?: { readonly replace?: boolean }) => {
      if (isSameWorkspaceSearch(search, next)) {
        setMobileRailOpen(false);
        return;
      }
      const guard = dirtyGuardRef.current;
      if (guard && guard.isDirty()) {
        setPendingLeaveTarget(next);
        return;
      }
      commitNavigate(next, options?.replace ?? false);
    },
    [commitNavigate, search],
  );

  const stream = useSessionStreamMap();

  const preliminarySessionId = search.session ?? null;

  const needsCatalogCounts =
    railTab === "studio" ||
    commandPaletteOpen ||
    search.view === "context" ||
    search.view === "characters" ||
    search.view === "character-edit" ||
    search.view === "lorebooks" ||
    search.view === "lorebook-detail" ||
    search.view === "lore-entry-edit" ||
    search.view === "presets" ||
    search.view === "preset-edit";

  const data = useBootstrapData({
    activeSessionId: preliminarySessionId,
    loadCatalogCounts: needsCatalogCounts,
  });

  const sessions = data.bootstrap?.sessions ?? [];
  const characters = data.bootstrap?.characters ?? [];
  const personas = data.bootstrap?.personas ?? [];
  const providers = data.bootstrap?.providers ?? [];
  const slots = data.bootstrap?.slots ?? [];

  const queryClient = useQueryClient();
  const hasCachedSessionDetail = Boolean(
    search.session &&
      queryClient.getQueryData(queryKeys.sessionDetail(search.session)),
  );

  // Resolve the effective active session ID (fallback to most recently updated session if none in URL).
  const resolvedSessionId = useMemo(() => {
    if (
      search.session &&
      (sessions.some((s) => s.id === search.session) ||
        hasCachedSessionDetail ||
        data.bootstrapQuery.isFetching)
    ) {
      return search.session;
    }
    if (sessions.length === 0) {
      return search.session ?? null;
    }
    const sorted = [...sessions].sort((a, b) => b.updatedAtMs - a.updatedAtMs);
    return sorted[0]?.id ?? null;
  }, [
    data.bootstrapQuery.isFetching,
    hasCachedSessionDetail,
    search.session,
    sessions,
  ]);

  // Sync resolved session into URL when bootstrap lands without a valid `?session=`.
  useEffect(() => {
    if (!data.bootstrap) {
      return;
    }
    if (
      search.session &&
      (hasCachedSessionDetail || data.bootstrapQuery.isFetching)
    ) {
      return;
    }
    if (
      resolvedSessionId &&
      search.session !== resolvedSessionId &&
      sessions.some((s) => s.id === resolvedSessionId)
    ) {
      commitNavigate(
        buildWorkspaceSearch({ ...search, session: resolvedSessionId }),
        true,
      );
    } else if (
      search.session &&
      sessions.length === 0 &&
      !sessions.some((s) => s.id === search.session)
    ) {
      commitNavigate(
        buildWorkspaceSearch({ ...search, session: undefined }),
        true,
      );
    }
  }, [
    commitNavigate,
    data.bootstrap,
    data.bootstrapQuery.isFetching,
    hasCachedSessionDetail,
    resolvedSessionId,
    search,
    sessions,
  ]);

  const actions = useChatActions({
    stream,
    onSessionSelected: (sessionId, characterId) => {
      if (characterId) {
        setCollapsedCharIds((prev) => {
          if (!prev.includes(characterId)) {
            return prev;
          }
          const next = prev.filter((id) => id !== characterId);
          workspaceStorage.writeCollapsedChars(next);
          return next;
        });
      }
      setRailTab("chats");
      commitNavigate(buildWorkspaceSearch({ view: "chat", session: sessionId }));
    },
    onSessionDeleted: (deletedId) => {
      viewMemory.chatScrollTopBySession.delete(deletedId);
      setPinnedSessionIds((prev) => {
        if (!prev.includes(deletedId)) {
          return prev;
        }
        const next = prev.filter((id) => id !== deletedId);
        workspaceStorage.writePinnedSessions(next);
        return next;
      });
      if (resolvedSessionId === deletedId) {
        const remaining = sessions
          .filter((s) => s.id !== deletedId)
          .sort((a, b) => b.updatedAtMs - a.updatedAtMs);
        const fallback = remaining[0]?.id;
        const isSessionScopedView =
          search.view === "chat" ||
          search.view === "memory" ||
          search.view === "memory-edit" ||
          search.view === "context";
        commitNavigate(
          isSessionScopedView
            ? buildWorkspaceSearch({ view: "chat", session: fallback })
            : buildWorkspaceSearch({ ...search, session: fallback }),
          true,
        );
      }
    },
  });

  useSessionPolling({
    sessionId: resolvedSessionId,
    pendingExtractionCount: data.pendingExtractionCount,
    sleepPending: data.sleepPending,
    paused: stream.isSessionStreaming(resolvedSessionId),
    onPollMemories: () => data.sessionMemoriesQuery.refetch(),
    onPollSession: () => data.sessionDetailQuery.refetch(),
  });

  const streamingSessionIds = useMemo(() => {
    const ids = new Set<string>();
    for (const [id, entry] of stream.streamMap.entries()) {
      if (entry.status === "streaming") {
        ids.add(id);
      }
    }
    return ids;
  }, [stream.streamMap]);

  const hasConnectedProvider = useMemo(() => {
    const chatSlot = slots.find((s) => s.slot === "chat");
    if (chatSlot?.providerId) {
      return providers.some((p) => p.id === chatSlot.providerId);
    }
    return providers.length > 0;
  }, [providers, slots]);

  useEffect(() => {
    if (!flashNodeId) {
      return;
    }
    const timer = window.setTimeout(() => {
      setFlashNodeId(null);
    }, 1350);
    return () => {
      window.clearTimeout(timer);
    };
  }, [flashNodeId]);

  const toggleRailCollapsed = useCallback(() => {
    setRailCollapsed((prev) => {
      const next = !prev;
      workspaceStorage.writeRailCollapsed(next);
      return next;
    });
  }, []);

  const handleTogglePin = useCallback((sessionId: string) => {
    setPinnedSessionIds((prev) => {
      const next = prev.includes(sessionId)
        ? prev.filter((id) => id !== sessionId)
        : [sessionId, ...prev];
      workspaceStorage.writePinnedSessions(next);
      return next;
    });
  }, []);

  const handleToggleCharCollapsed = useCallback((characterId: string) => {
    setCollapsedCharIds((prev) => {
      const next = prev.includes(characterId)
        ? prev.filter((id) => id !== characterId)
        : [...prev, characterId];
      workspaceStorage.writeCollapsedChars(next);
      return next;
    });
  }, []);

  const handleToggleMarginNotes = useCallback(() => {
    setShowMarginNotes((prev) => {
      const next = !prev;
      workspaceStorage.writeShowMarginNotes(next);
      return next;
    });
  }, []);

  // Global keyboard shortcuts (strictly respecting IME & editable focus).
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || isImeConfirmBlocked(event)) {
        return;
      }
      const mod = event.ctrlKey || event.metaKey;
      const keyLower = event.key.toLowerCase();

      if (mod && keyLower === "k") {
        event.preventDefault();
        setCommandPaletteOpen((prev) => !prev);
        return;
      }

      if (mod && keyLower === "b") {
        event.preventDefault();
        toggleRailCollapsed();
        return;
      }

      if (
        commandPaletteOpen ||
        pendingDeleteSession !== null ||
        pendingLeaveTarget !== null
      ) {
        return;
      }

      if (mod && keyLower === "s") {
        if (event.repeat || leaveBusy) {
          event.preventDefault();
          return;
        }
        const guard = dirtyGuardRef.current;
        if (guard && guard.isDirty() && !guard.isSaving?.()) {
          event.preventDefault();
          void guard.save({ leaveAfter: false });
        }
        return;
      }

      if (event.key === "Escape") {
        if (mobileRailOpen) {
          event.preventDefault();
          setMobileRailOpen(false);
          return;
        }
        const guard = dirtyGuardRef.current;
        if (guard && guard.isDirty()) {
          event.preventDefault();
          setPendingLeaveTarget(getParentViewSearch(search));
        }
        return;
      }

      if (
        search.view === "chat" &&
        !mod &&
        !event.altKey &&
        !event.shiftKey &&
        (event.key === "ArrowLeft" || event.key === "ArrowRight") &&
        !isEditableTarget(event.target)
      ) {
        const detail = data.activeSessionDetail;
        if (!detail || stream.isSessionStreaming(detail.session.id)) {
          return;
        }
        const lastAssistant = [...detail.ancestry]
          .reverse()
          .find((n) => n.role === "assistant" && n.siblingCount > 1);
        if (!lastAssistant) {
          return;
        }
        const delta = event.key === "ArrowLeft" ? -1 : 1;
        const nextIdx =
          (lastAssistant.siblingIndex + delta + lastAssistant.siblingCount) %
          lastAssistant.siblingCount;
        const targetId = lastAssistant.siblingIds[nextIdx];
        if (targetId && targetId !== lastAssistant.id) {
          event.preventDefault();
          void actions.selectBranch(detail.session.id, targetId);
        }
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [
    actions,
    commandPaletteOpen,
    data.activeSessionDetail,
    leaveBusy,
    mobileRailOpen,
    pendingDeleteSession,
    pendingLeaveTarget,
    search,
    stream,
    toggleRailCollapsed,
  ]);

  const handleNavigateStudio = useCallback(
    (key: StudioNavKey) => {
      const target =
        key === "memory"
          ? buildWorkspaceSearch(
              { view: "memory", tab: "cosmos" },
              resolvedSessionId,
            )
          : buildWorkspaceSearch({ view: key }, resolvedSessionId);
      requestNavigate(target);
    },
    [requestNavigate, resolvedSessionId],
  );

  const handleOpenNewChat = useCallback(
    (characterId?: string) => {
      requestNavigate(
        buildWorkspaceSearch(
          { view: "new-chat", id: characterId },
          resolvedSessionId,
        ),
      );
    },
    [requestNavigate, resolvedSessionId],
  );

  const isColdStart =
    data.bootstrap !== undefined &&
    (!hasConnectedProvider || characters.length === 0) &&
    sessions.length === 0;

  const activeSessionSummary = useMemo(
    () => sessions.find((s) => s.id === resolvedSessionId) ?? null,
    [resolvedSessionId, sessions],
  );

  const activeCharacter = useMemo(() => {
    const charId =
      data.displaySessionDetail?.session.characterId ??
      activeSessionSummary?.characterId;
    return charId ? (characters.find((c) => c.id === charId) ?? null) : null;
  }, [
    activeSessionSummary?.characterId,
    characters,
    data.displaySessionDetail?.session.characterId,
  ]);

  const activeSessionArchiveLabel = useMemo(() => {
    const session =
      data.displaySessionDetail?.session ?? activeSessionSummary;
    if (!session) {
      return null;
    }
    return resolveSessionDisplayMeta(session, sessions, activeCharacter?.name)
      .archiveLabel;
  }, [
    activeCharacter?.name,
    activeSessionSummary,
    data.displaySessionDetail?.session,
    sessions,
  ]);

  const activePersona = useMemo(() => {
    const pid =
      data.displaySessionDetail?.session.personaId ??
      activeSessionSummary?.personaId;
    if (pid) {
      return personas.find((p) => p.id === pid) ?? null;
    }
    return personas.find((p) => p.isDefault) ?? personas[0] ?? null;
  }, [
    activeSessionSummary?.personaId,
    data.displaySessionDetail?.session.personaId,
    personas,
  ]);

  const memoryMutations = useMemoryStage({
    sessionId: resolvedSessionId,
    loadGraph: false,
  });
  const characterMutations = useCharacters();
  const personaMutations = usePersonas();
  const notifyLoreIndexActivityRef = useRef<
    | ((
        lorebookId?: string,
        kind?: "import" | "manual-enrich" | "background",
      ) => void)
    | null
  >(null);
  const clearLoreIndexBookRef = useRef<((lorebookId: string) => void) | null>(
    null,
  );
  const lorebookMutations = useLorebooks({
    onIndexActivity: (lorebookId, kind) => {
      notifyLoreIndexActivityRef.current?.(lorebookId, kind);
    },
    onLorebookDeleted: (lorebookId) => {
      clearLoreIndexBookRef.current?.(lorebookId);
    },
  });
  const lorebookIndexStatus = useLorebookIndexStatus({
    serverOffsetMs: data.serverOffsetMs,
    suppressedManualBookIds: lorebookMutations.reindexingBookIds,
  });
  notifyLoreIndexActivityRef.current = lorebookIndexStatus.notifyActivity;
  clearLoreIndexBookRef.current = lorebookIndexStatus.clearBook;
  const { refresh: refreshLorebookIndexStatus } = lorebookIndexStatus;

  useEffect(() => {
    if (search.view === "lorebooks" || search.view === "lorebook-detail") {
      void refreshLorebookIndexStatus();
    }
  }, [refreshLorebookIndexStatus, search.view]);

  const handleImportCharacterFile = useCallback(
    async (file: File) => {
      const result = await characterMutations.importCharacterFile(file);
      if (result.ok && result.character.embeddedBookEntryCount > 0) {
        notifyLoreIndexActivityRef.current?.(undefined, "import");
      }
      return result;
    },
    [characterMutations],
  );
  const presetMutations = usePresets();
  const providerMutations = useProviders();

  const lorebooksList = data.lorebooks ?? [];
  const presetsList = data.presets ?? [];

  const editingCharacter = useMemo(() => {
    if (search.view !== "character-edit" || !search.id) {
      return null;
    }
    return characters.find((c) => c.id === search.id) ?? null;
  }, [characters, search.id, search.view]);

  const editingCharacterLorebooks = useMemo(() => {
    if (!editingCharacter) {
      return [];
    }
    return lorebooksList.filter((lb) => lb.characterId === editingCharacter.id);
  }, [editingCharacter, lorebooksList]);

  const editingCharacterSessionCount = useMemo(() => {
    if (!editingCharacter) {
      return 0;
    }
    return sessions.filter((s) => s.characterId === editingCharacter.id).length;
  }, [editingCharacter, sessions]);

  const editingPersona = useMemo(() => {
    if (search.view !== "persona-edit" || !search.id) {
      return null;
    }
    return personas.find((p) => p.id === search.id) ?? null;
  }, [personas, search.id, search.view]);

  const activeLorebook = useMemo(() => {
    if (
      (search.view !== "lorebook-detail" && search.view !== "lore-entry-edit") ||
      !search.id
    ) {
      return null;
    }
    return lorebooksList.find((lb) => lb.id === search.id) ?? null;
  }, [lorebooksList, search.id, search.view]);

  const activeLoreEntry = useMemo(() => {
    if (search.view !== "lore-entry-edit" || !activeLorebook || !search.subId) {
      return null;
    }
    return (
      activeLorebook.entries.find((item) => item.id === search.subId) ?? null
    );
  }, [activeLorebook, search.subId, search.view]);

  const editingPreset = useMemo(() => {
    if (search.view !== "preset-edit" || !search.id) {
      return null;
    }
    return presetsList.find((item) => item.id === search.id) ?? null;
  }, [presetsList, search.id, search.view]);

  const editingProvider = useMemo(() => {
    if (search.view !== "provider-edit" || !search.id) {
      return null;
    }
    return providers.find((item) => item.id === search.id) ?? null;
  }, [providers, search.id, search.view]);

  const presetSubTab: PresetSubTab =
    search.tab === "preview" ? "preview" : "blocks";

  const handleStartChatWithCharacter = useCallback(
    async (character: CharacterDto) => {
      const guard = dirtyGuardRef.current;
      if (guard && guard.isDirty()) {
        pendingStartChatCharRef.current = character;
        setPendingLeaveTarget(
          buildWorkspaceSearch({ view: "chat" }, resolvedSessionId),
        );
        return;
      }
      await actions.createSession({
        characterId: character.id,
        greetingIndex: 0,
      });
    },
    [actions, resolvedSessionId],
  );

  const handleJumpToSourceNode = useCallback(
    (nodeId: string) => {
      const target = buildWorkspaceSearch({ view: "chat" }, resolvedSessionId);
      if (isSameWorkspaceSearch(search, target)) {
        setMobileRailOpen(false);
        pendingFlashNodeRef.current = null;
        if (flashNodeId === nodeId) {
          setFlashNodeId(null);
          window.requestAnimationFrame(() => {
            setFlashNodeId(nodeId);
          });
        } else {
          setFlashNodeId(nodeId);
        }
        return;
      }
      pendingFlashNodeRef.current = nodeId;
      requestNavigate(target);
    },
    [flashNodeId, requestNavigate, resolvedSessionId, search],
  );

  const lastTurnRetrievedTrace = useMemo(() => {
    const ancestry = data.activeSessionDetail?.ancestry;
    if (!ancestry || ancestry.length === 0) {
      return undefined;
    }
    for (let i = ancestry.length - 1; i >= 0; i -= 1) {
      const node = ancestry[i];
      if (
        node &&
        node.role === "assistant" &&
        node.metadata.retrievedTrace &&
        node.metadata.retrievedTrace.length > 0
      ) {
        return node.metadata.retrievedTrace;
      }
    }
    return undefined;
  }, [data.activeSessionDetail?.ancestry]);

  const memorySubTab: MemorySubTab =
    search.tab === "ledger" ? "ledger" : "cosmos";

  const editingMemory = useMemo(() => {
    if (search.view !== "memory-edit" || !search.id) {
      return null;
    }
    return data.sessionMemories.find((m) => m.id === search.id) ?? null;
  }, [data.sessionMemories, search.id, search.view]);

  const memoryCount =
    resolvedSessionId &&
    data.sessionMemoriesQuery.data &&
    !data.sessionMemoriesQuery.isPlaceholderData
      ? data.sessionMemoriesQuery.data.memories.filter((m) => !m.isSuperseded)
          .length
      : null;

  const handleLedgerQueryChange = useCallback(
    (q: string) => {
      viewMemory.memory.query = q;
    },
    [viewMemory],
  );

  const handleLedgerPhaseFilterChange = useCallback(
    (phaseFilter: MemoryPhaseFilter) => {
      viewMemory.memory.phaseFilter = phaseFilter;
    },
    [viewMemory],
  );

  const handleLedgerShowSupersededChange = useCallback(
    (showSuperseded: boolean) => {
      viewMemory.memory.showSuperseded = showSuperseded;
    },
    [viewMemory],
  );

  const handleLedgerScrollTopChange = useCallback(
    (scrollTop: number) => {
      viewMemory.memory.ledgerScrollTop = scrollTop;
    },
    [viewMemory],
  );

  const handleCharactersQueryChange = useCallback(
    (q: string) => {
      viewMemory.characters.query = q;
    },
    [viewMemory],
  );

  const handleCharactersSearchScopeChange = useCallback(
    (scope: SearchScope) => {
      viewMemory.characters.searchScope = scope;
    },
    [viewMemory],
  );

  const handleCharactersStatusFilterChange = useCallback(
    (statusFilter: CharacterStatusFilter) => {
      viewMemory.characters.statusFilter = statusFilter;
    },
    [viewMemory],
  );

  const handleCharactersScrollTopChange = useCallback(
    (scrollTop: number) => {
      viewMemory.characters.scrollTop = scrollTop;
    },
    [viewMemory],
  );

  const handlePersonasQueryChange = useCallback(
    (q: string) => {
      viewMemory.personas.query = q;
    },
    [viewMemory],
  );

  const handlePersonasSearchScopeChange = useCallback(
    (scope: SearchScope) => {
      viewMemory.personas.searchScope = scope;
    },
    [viewMemory],
  );

  const handlePersonasScrollTopChange = useCallback(
    (scrollTop: number) => {
      viewMemory.personas.scrollTop = scrollTop;
    },
    [viewMemory],
  );

  const handleLorebooksQueryChange = useCallback(
    (q: string) => {
      viewMemory.lorebooks.query = q;
    },
    [viewMemory],
  );

  const handleLorebooksSearchScopeChange = useCallback(
    (scope: SearchScope) => {
      viewMemory.lorebooks.searchScope = scope;
    },
    [viewMemory],
  );

  const handleLorebooksScopeFilterChange = useCallback(
    (scopeFilter: LorebookScopeFilter) => {
      viewMemory.lorebooks.scopeFilter = scopeFilter;
    },
    [viewMemory],
  );

  const handleLorebooksEnabledFilterChange = useCallback(
    (enabledFilter: LoreEnabledFilter) => {
      viewMemory.lorebooks.enabledFilter = enabledFilter;
    },
    [viewMemory],
  );

  const handleLorebooksScrollTopChange = useCallback(
    (scrollTop: number) => {
      viewMemory.lorebooks.scrollTop = scrollTop;
    },
    [viewMemory],
  );

  const handlePresetsQueryChange = useCallback(
    (q: string) => {
      viewMemory.presets.query = q;
    },
    [viewMemory],
  );

  const handlePresetsSearchScopeChange = useCallback(
    (scope: SearchScope) => {
      viewMemory.presets.searchScope = scope;
    },
    [viewMemory],
  );

  const handlePresetsScrollTopChange = useCallback(
    (scrollTop: number) => {
      viewMemory.presets.scrollTop = scrollTop;
    },
    [viewMemory],
  );

  const handleProvidersEndpointQueryChange = useCallback(
    (query: string) => {
      viewMemory.providers.endpointQuery = query;
    },
    [viewMemory],
  );

  const handleProvidersProtocolFilterChange = useCallback(
    (protocolFilter: ProviderProtocolFilter) => {
      viewMemory.providers.protocolFilter = protocolFilter;
    },
    [viewMemory],
  );

  const handleProvidersScrollTopChange = useCallback(
    (scrollTop: number, tab: ProviderSubTab) => {
      viewMemory.providers.scrollTopByTab[tab] = scrollTop;
    },
    [viewMemory],
  );

  const syncLorebookDetailSearch = useCallback(
    (patch: { readonly q?: string; readonly scope?: SearchScope }) => {
      const current = latestSearchRef.current;
      if (current.view !== "lorebook-detail" || !current.id) {
        return;
      }
      const nextQ =
        patch.q !== undefined
          ? patch.q.trim().length > 0
            ? patch.q
            : undefined
          : current.q;
      const nextScope =
        patch.scope !== undefined
          ? toSearchScopeParam(patch.scope)
          : current.scope;
      if (patch.scope !== undefined) {
        viewMemory.patchLorebookDetail(current.id, {
          searchScope: patch.scope,
        });
      }
      if ((current.q ?? undefined) === nextQ && current.scope === nextScope) {
        return;
      }
      const nextSearch = buildWorkspaceSearch(
        {
          view: "lorebook-detail",
          id: current.id,
          q: nextQ,
          scope: nextScope,
        },
        resolvedSessionId,
      );
      latestSearchRef.current = nextSearch;
      commitNavigate(nextSearch, true);
    },
    [commitNavigate, resolvedSessionId, viewMemory],
  );

  const handleLorebookDetailQueryChange = useCallback(
    (q: string) => {
      syncLorebookDetailSearch({ q });
    },
    [syncLorebookDetailSearch],
  );

  const handleLorebookDetailSearchScopeChange = useCallback(
    (scope: SearchScope) => {
      syncLorebookDetailSearch({ scope });
    },
    [syncLorebookDetailSearch],
  );

  const detailLorebookId =
    search.view === "lorebook-detail" ? (search.id ?? null) : null;
  const lorebookDetailState = detailLorebookId
    ? viewMemory.getLorebookDetail(detailLorebookId)
    : null;

  const lorebookDetailHandlers = useMemo(() => {
    if (!detailLorebookId) {
      return null;
    }
    return {
      onStatusFilterChange: (statusFilter: LoreEntryStatusFilter) => {
        viewMemory.patchLorebookDetail(detailLorebookId, { statusFilter });
      },
      onEnabledFilterChange: (enabledFilter: LoreEnabledFilter) => {
        viewMemory.patchLorebookDetail(detailLorebookId, { enabledFilter });
      },
      onCompactOverrideChange: (compactOverride: boolean | null) => {
        viewMemory.patchLorebookDetail(detailLorebookId, { compactOverride });
      },
      onVisibleCountChange: (visibleCount: number) => {
        viewMemory.patchLorebookDetail(detailLorebookId, { visibleCount });
      },
      onScrollTopChange: (scrollTop: number) => {
        viewMemory.patchLorebookDetail(detailLorebookId, { scrollTop });
      },
    };
  }, [detailLorebookId, viewMemory]);

  const editCharacterId =
    search.view === "character-edit" ? (search.id ?? null) : null;
  const characterEditState = editCharacterId
    ? viewMemory.getCharacterEdit(editCharacterId)
    : null;

  const characterEditHandlers = useMemo(() => {
    if (!editCharacterId) {
      return null;
    }
    return {
      onTabChange: (activeTab: CharacterEditMemory["activeTab"]) => {
        viewMemory.patchCharacterEdit(editCharacterId, { activeTab });
      },
      onScrollTopChange: (scrollTop: number) => {
        viewMemory.patchCharacterEdit(editCharacterId, { scrollTop });
      },
    };
  }, [editCharacterId, viewMemory]);

  const handleChatScrollTopChange = useCallback(
    (scrollTop: number) => {
      if (resolvedSessionId) {
        viewMemory.chatScrollTopBySession.set(resolvedSessionId, scrollTop);
      }
    },
    [resolvedSessionId, viewMemory],
  );

  const activeProviderTab: ProviderSubTab =
    search.tab === "endpoints" ? "endpoints" : "slots";

  const expandRailButton = (
    <ActionTooltip
      tooltip="展开侧栏 (Ctrl+B)"
      side="right"
      aria-label="展开侧栏"
      data-testid="expand-rail-btn"
      onClick={() => {
        if (window.matchMedia("(max-width: 900px)").matches) {
          setMobileRailOpen(true);
        } else {
          toggleRailCollapsed();
        }
      }}
      className={`oa-expand-rail-anchor inline-flex size-8 shrink-0 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] ${
        railCollapsed ? "inline-flex" : "min-[901px]:hidden"
      }`}
    >
      <PanelLeftOpen className="size-4" aria-hidden="true" />
    </ActionTooltip>
  );

  return (
    <ActionTooltipProvider>
      <div
        data-testid="workspace-shell"
        data-rail-collapsed={railCollapsed ? "true" : "false"}
        data-rail-mobile-open={mobileRailOpen ? "true" : "false"}
        className="oa-shell"
      >
        {/* Mobile scrim */}
        {mobileRailOpen ? (
          <div
            aria-hidden="true"
            onClick={() => setMobileRailOpen(false)}
            className="fixed inset-0 z-[var(--oa-z-scrim)] bg-[var(--oa-scrim)] min-[901px]:hidden"
          />
        ) : null}

        <WorkspaceSidebar
          railTab={railTab}
          onRailTabChange={setRailTab}
          activeView={search.view}
          activeSessionId={resolvedSessionId}
          sessions={sessions}
          characters={characters}
          personaCount={personas.length}
          memoryCount={memoryCount}
          lorebookCount={data.lorebooks ? data.lorebooks.length : null}
          lorebookIndexingSummary={lorebookIndexStatus.sidebarSummary}
          presetCount={data.presets ? data.presets.length : null}
          hasConnectedProvider={hasConnectedProvider}
          pinnedSessionIds={pinnedSessionIds}
          collapsedCharIds={collapsedCharIds}
          streamingSessionIds={streamingSessionIds}
          serverOffsetMs={data.serverOffsetMs}
          onSelectSession={(sessionId) => {
            requestNavigate(
              buildWorkspaceSearch({ view: "chat", session: sessionId }),
            );
          }}
          onOpenNewChat={handleOpenNewChat}
          onNavigateStudio={handleNavigateStudio}
          onReturnToChat={() => {
            requestNavigate(
              buildWorkspaceSearch({ view: "chat" }, resolvedSessionId),
            );
          }}
          onTogglePin={handleTogglePin}
          onToggleCharCollapsed={handleToggleCharCollapsed}
          onRenameSession={actions.renameSession}
          onExportSession={(id, fmt, title) => {
            void actions.exportSession(id, fmt, title);
          }}
          onRequestDeleteSession={setPendingDeleteSession}
          onOpenCommandPalette={() => setCommandPaletteOpen(true)}
          onCollapseRail={() => {
            if (window.matchMedia("(max-width: 900px)").matches) {
              setMobileRailOpen(false);
            } else {
              toggleRailCollapsed();
            }
          }}
        />

        <main
          aria-label="主舞台"
          className="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden bg-[var(--oa-canvas)]"
        >
          {expandRailButton}
          {search.view === "new-chat" ? (
            <EmptyChatStage
              key={search.id ?? "default"}
              mode="new-chat"
              characters={characters}
              personas={personas}
              hasConnectedProvider={hasConnectedProvider}
              preselectedCharacterId={search.id}
              onCreateSession={async (args) => {
                await actions.createSession(args);
              }}
              onOpenProviders={() =>
                requestNavigate(
                  buildWorkspaceSearch({ view: "providers" }, resolvedSessionId),
                )
              }
              onOpenCharacters={() =>
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "characters" },
                    resolvedSessionId,
                  ),
                )
              }
              onCancelNewChat={
                resolvedSessionId
                  ? () =>
                      requestNavigate(
                        buildWorkspaceSearch(
                          { view: "chat" },
                          resolvedSessionId,
                        ),
                      )
                  : undefined
              }
            />
          ) : search.view === "chat" ? (
            data.bootstrapQuery.isError && !data.bootstrap ? (
              <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center">
                <p className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                  无法连接到本地服务
                </p>
                <p className="text-oa-meta text-[var(--oa-ink-3)]">
                  {data.bootstrapQuery.error instanceof Error
                    ? data.bootstrapQuery.error.message
                    : "请检查服务状态后重试"}
                </p>
                <button
                  type="button"
                  onClick={() => void data.bootstrapQuery.refetch()}
                  className="mt-2 rounded-full border border-[var(--oa-line)] px-4 py-1.5 text-oa-meta text-[var(--oa-ink-1)] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)]"
                >
                  重试
                </button>
              </div>
            ) : isColdStart ||
              (data.bootstrap !== undefined && !resolvedSessionId) ? (
              <EmptyChatStage
                mode={isColdStart ? "cold-start" : "new-chat"}
                characters={characters}
                personas={personas}
                hasConnectedProvider={hasConnectedProvider}
                onCreateSession={async (args) => {
                  await actions.createSession(args);
                }}
                onOpenProviders={() =>
                  requestNavigate(
                    buildWorkspaceSearch(
                      { view: "providers" },
                      resolvedSessionId,
                    ),
                  )
                }
                onOpenCharacters={() =>
                  requestNavigate(
                    buildWorkspaceSearch(
                      { view: "characters" },
                      resolvedSessionId,
                    ),
                  )
                }
              />
            ) : (
              <ChatStage
                sessionId={resolvedSessionId}
                sessionDetail={data.displaySessionDetail}
                sessionArchiveLabel={activeSessionArchiveLabel}
                isInitialLoading={
                  (data.bootstrapQuery.isPending && !data.bootstrap) ||
                  (Boolean(resolvedSessionId) &&
                    !data.displaySessionDetail &&
                    data.sessionDetailQuery.isPending)
                }
                isError={
                  Boolean(resolvedSessionId) &&
                  !data.displaySessionDetail &&
                  data.sessionDetailQuery.isError
                }
                errorMessage={
                  data.sessionDetailQuery.error instanceof Error
                    ? data.sessionDetailQuery.error.message
                    : undefined
                }
                onRetryLoad={() => void data.sessionDetailQuery.refetch()}
                character={activeCharacter}
                persona={activePersona}
                hasConnectedProvider={hasConnectedProvider}
                memories={data.sessionMemories}
                pendingExtractionCount={data.pendingExtractionCount}
                serverOffsetMs={data.serverOffsetMs}
                streamEntry={
                  resolvedSessionId
                    ? (stream.streamMap.get(resolvedSessionId) ?? null)
                    : null
                }
                isAssistStreaming={
                  resolvedSessionId
                    ? stream.assistActiveIds.has(resolvedSessionId)
                    : false
                }
                showMarginNotes={showMarginNotes}
                onToggleMarginNotes={handleToggleMarginNotes}
                flashNodeId={flashNodeId}
                onOpenContext={() => {
                  requestNavigate(
                    buildWorkspaceSearch(
                      { view: "context", tab: "params" },
                      resolvedSessionId,
                    ),
                  );
                }}
                onOpenPersonaPicker={() => {
                  requestNavigate(
                    buildWorkspaceSearch(
                      { view: "personas", pick: "1" },
                      resolvedSessionId,
                    ),
                  );
                }}
                onChangeReasoningEffort={(effort) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.setReasoningEffort(
                    resolvedSessionId,
                    effort,
                    data.activeSessionDetail?.session.version,
                  );
                }}
                isUpdatingReasoningEffort={
                  resolvedSessionId
                    ? actions.updatingReasoningSessionIds.has(resolvedSessionId)
                    : false
                }
                onChangeToolRetrievalArm={(arm) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.setToolRetrievalArm(
                    resolvedSessionId,
                    arm,
                    data.activeSessionDetail?.session.version,
                  );
                }}
                isUpdatingToolRetrievalArm={
                  resolvedSessionId
                    ? actions.updatingRetrievalArmSessionIds.has(
                        resolvedSessionId,
                      )
                    : false
                }
                onSendTurn={(content, directorsNote) => {
                  if (!resolvedSessionId) {
                    return Promise.resolve({ ok: false as const });
                  }
                  return actions.sendTurn({
                    sessionId: resolvedSessionId,
                    content,
                    directorsNote,
                  });
                }}
                onStopTurn={() => {
                  if (resolvedSessionId) {
                    actions.stopTurn(resolvedSessionId);
                  }
                }}
                onStartAssist={(draftHint, onText) => {
                  if (!resolvedSessionId) {
                    return Promise.resolve({ ok: false, text: "" });
                  }
                  return stream.startAssistStream(
                    resolvedSessionId,
                    draftHint,
                    onText,
                  );
                }}
                onStopAssist={() => {
                  if (resolvedSessionId) {
                    stream.stopAssistStream(resolvedSessionId);
                  }
                }}
                onSwipeNode={(targetNodeId, directorsNote) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.swipeNode({
                    sessionId: resolvedSessionId,
                    targetNodeId,
                    directorsNote,
                  });
                }}
                onContinueNode={(targetNodeId, directorsNote) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.continueTurn({
                    sessionId: resolvedSessionId,
                    targetNodeId,
                    directorsNote,
                  });
                }}
                onEditNode={(nodeId, content, version) => {
                  if (!resolvedSessionId) {
                    return Promise.resolve(false);
                  }
                  return actions.editMessage(
                    resolvedSessionId,
                    nodeId,
                    content,
                    version,
                  );
                }}
                onToggleStar={(nodeId, starred) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.toggleStar(resolvedSessionId, nodeId, starred);
                }}
                onSelectBranch={(nodeId) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.selectBranch(resolvedSessionId, nodeId);
                }}
                onSwitchGreeting={(greetingIndex) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.switchGreeting(resolvedSessionId, greetingIndex);
                }}
                onForkFromNode={(nodeId) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.forkFromNode(resolvedSessionId, nodeId);
                }}
                onLoopForkFromNode={(nodeId) => {
                  if (!resolvedSessionId) {
                    return Promise.resolve(false);
                  }
                  return actions.loopForkFromNode(resolvedSessionId, nodeId);
                }}
                onDeleteSubtree={(nodeId) => {
                  if (!resolvedSessionId) {
                    return Promise.resolve(false);
                  }
                  return actions.deleteSubtree(resolvedSessionId, nodeId);
                }}
                onDismissAborted={() => {
                  if (resolvedSessionId) {
                    stream.clearAbortedEntry(resolvedSessionId);
                  }
                }}
                pinnedLoreEntryIds={
                  data.activeSessionDetail?.session.samplingParams
                    .pinnedLoreEntryIds ??
                  activeSessionSummary?.samplingParams.pinnedLoreEntryIds
                }
                mutedLoreEntryIds={
                  data.activeSessionDetail?.session.samplingParams
                    .mutedLoreEntryIds ??
                  activeSessionSummary?.samplingParams.mutedLoreEntryIds
                }
                busyLoreEntryIds={actions.busyLoreEntryIds}
                onToggleLorePin={(entryId, title) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.toggleSessionLorePreference(
                    resolvedSessionId,
                    entryId,
                    "pin",
                    title,
                  );
                }}
                onToggleLoreMute={(entryId, title) => {
                  if (!resolvedSessionId) {
                    return;
                  }
                  void actions.toggleSessionLorePreference(
                    resolvedSessionId,
                    entryId,
                    "mute",
                    title,
                  );
                }}
                onJumpToSourceNode={handleJumpToSourceNode}
                onEditMemory={(memoryId) => {
                  requestNavigate(
                    buildWorkspaceSearch(
                      { view: "memory-edit", id: memoryId },
                      resolvedSessionId,
                    ),
                  );
                }}
                initialScrollTop={
                  resolvedSessionId
                    ? viewMemory.chatScrollTopBySession.get(resolvedSessionId)
                    : undefined
                }
                onScrollTopChange={handleChatScrollTopChange}
              />
            )
          ) : search.view === "memory" ? (
            <MemoryStage
              sessionId={resolvedSessionId}
              activeTab={memorySubTab}
              onTabChange={(nextTab) => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "memory", tab: nextTab },
                    resolvedSessionId,
                  ),
                );
              }}
              memories={data.sessionMemories}
              isMemoriesInitialLoading={
                Boolean(resolvedSessionId) &&
                !data.sessionMemoriesQuery.data &&
                data.sessionMemoriesQuery.isPending
              }
              isMemoriesError={
                Boolean(resolvedSessionId) &&
                !data.sessionMemoriesQuery.data &&
                data.sessionMemoriesQuery.isError
              }
              memoriesErrorMessage={
                data.sessionMemoriesQuery.error instanceof Error
                  ? data.sessionMemoriesQuery.error.message
                  : undefined
              }
              pendingExtractionCount={data.pendingExtractionCount}
              serverOffsetMs={data.serverOffsetMs}
              initialPhaseFilter={viewMemory.memory.phaseFilter}
              onPhaseFilterChange={handleLedgerPhaseFilterChange}
              initialShowSuperseded={viewMemory.memory.showSuperseded}
              onShowSupersededChange={handleLedgerShowSupersededChange}
              initialLedgerQuery={viewMemory.memory.query}
              onLedgerQueryChange={handleLedgerQueryChange}
              initialLedgerScrollTop={viewMemory.memory.ledgerScrollTop}
              onLedgerScrollTopChange={handleLedgerScrollTopChange}
              onRetryMemories={() => void data.sessionMemoriesQuery.refetch()}
              onCreateMemory={() => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "memory-edit" },
                    resolvedSessionId,
                  ),
                );
              }}
              onEditMemory={(memoryId) => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "memory-edit", id: memoryId },
                    resolvedSessionId,
                  ),
                );
              }}
              onJumpToSourceNode={handleJumpToSourceNode}
              onBackToChat={() => {
                requestNavigate(
                  buildWorkspaceSearch({ view: "chat" }, resolvedSessionId),
                );
              }}
            />
          ) : search.view === "memory-edit" ? (
            <MemoryEditView
              memory={editingMemory}
              isCreate={!search.id}
              isMissing={
                Boolean(search.id) &&
                !editingMemory &&
                Boolean(data.sessionMemoriesQuery.data) &&
                !data.sessionMemoriesQuery.isPlaceholderData
              }
              onBack={() => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "memory", tab: "ledger" },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreate={memoryMutations.createMemory}
              onUpdate={memoryMutations.updateMemory}
              onDelete={memoryMutations.deleteMemory}
              onReloadLatest={() => data.sessionMemoriesQuery.refetch()}
              onJumpToSourceNode={handleJumpToSourceNode}
              onRegisterDirtyGuard={registerDirtyGuard}
            />
          ) : search.view === "characters" ? (
            <CharacterGalleryView
              characters={characters}
              sessions={sessions}
              isInitialLoading={
                !data.bootstrap && data.bootstrapQuery.isPending
              }
              isError={!data.bootstrap && data.bootstrapQuery.isError}
              errorMessage={
                data.bootstrapQuery.error instanceof Error
                  ? data.bootstrapQuery.error.message
                  : undefined
              }
              isImporting={characterMutations.isImporting}
              initialQuery={viewMemory.characters.query}
              onQueryChange={handleCharactersQueryChange}
              initialSearchScope={viewMemory.characters.searchScope}
              onSearchScopeChange={handleCharactersSearchScopeChange}
              initialStatusFilter={viewMemory.characters.statusFilter}
              onStatusFilterChange={handleCharactersStatusFilterChange}
              initialScrollTop={viewMemory.characters.scrollTop}
              onScrollTopChange={handleCharactersScrollTopChange}
              onRetry={() => void data.bootstrapQuery.refetch()}
              onOpenCharacter={(characterId) => {
                viewMemory.clearCharacterEdit(characterId);
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "character-edit", id: characterId },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreateCharacter={() => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "character-edit" },
                    resolvedSessionId,
                  ),
                );
              }}
              onImportFile={handleImportCharacterFile}
            />
          ) : search.view === "character-edit" ? (
            <CharacterEditView
              key={search.id ?? "new"}
              character={editingCharacter}
              isCreate={!search.id}
              isMissing={
                Boolean(search.id) &&
                !editingCharacter &&
                Boolean(data.bootstrap)
              }
              boundLorebooks={editingCharacterLorebooks}
              sessionCount={editingCharacterSessionCount}
              initialTab={characterEditState?.activeTab}
              onTabChange={characterEditHandlers?.onTabChange}
              initialScrollTop={characterEditState?.scrollTop}
              onScrollTopChange={characterEditHandlers?.onScrollTopChange}
              onBack={() => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "characters" },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreate={characterMutations.createCharacter}
              onUpdate={characterMutations.updateCharacter}
              onDelete={characterMutations.deleteCharacter}
              onExport={characterMutations.exportCharacter}
              onStartChat={handleStartChatWithCharacter}
              onOpenLorebook={(lorebookId) => {
                viewMemory.clearLorebookDetail(lorebookId);
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "lorebook-detail", id: lorebookId },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreateLorebookForChar={(charId) => {
                setPendingLorebookCharId(charId);
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "lorebook-detail" },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreatedNavigate={(createdId) => {
                registerDirtyGuard(null);
                commitNavigate(
                  buildWorkspaceSearch(
                    { view: "character-edit", id: createdId },
                    resolvedSessionId,
                  ),
                  true,
                );
              }}
              onReloadLatest={() => data.bootstrapQuery.refetch()}
              onRegisterDirtyGuard={registerDirtyGuard}
            />
          ) : search.view === "personas" ? (
            <PersonaListView
              personas={personas}
              isPickMode={search.pick === "1"}
              activeSessionId={resolvedSessionId}
              activeSessionTitle={
                data.displaySessionDetail?.session.title ??
                activeSessionSummary?.title ??
                null
              }
              activeSessionPersonaId={
                data.displaySessionDetail?.session.personaId ??
                activeSessionSummary?.personaId ??
                null
              }
              isInitialLoading={
                !data.bootstrap && data.bootstrapQuery.isPending
              }
              isError={!data.bootstrap && data.bootstrapQuery.isError}
              errorMessage={
                data.bootstrapQuery.error instanceof Error
                  ? data.bootstrapQuery.error.message
                  : undefined
              }
              initialQuery={viewMemory.personas.query}
              onQueryChange={handlePersonasQueryChange}
              initialSearchScope={viewMemory.personas.searchScope}
              onSearchScopeChange={handlePersonasSearchScopeChange}
              initialScrollTop={viewMemory.personas.scrollTop}
              onScrollTopChange={handlePersonasScrollTopChange}
              onRetry={() => void data.bootstrapQuery.refetch()}
              onBackToChat={() => {
                requestNavigate(
                  buildWorkspaceSearch({ view: "chat" }, resolvedSessionId),
                );
              }}
              onCreatePersona={() => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "persona-edit", pick: search.pick },
                    resolvedSessionId,
                  ),
                );
              }}
              onEditPersona={(personaId) => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "persona-edit", id: personaId, pick: search.pick },
                    resolvedSessionId,
                  ),
                );
              }}
              onPickPersona={async (personaId, personaName) => {
                if (!resolvedSessionId) {
                  return;
                }
                const ok = await personaMutations.bindPersonaToSession(
                  resolvedSessionId,
                  personaId,
                  personaName,
                  data.activeSessionDetail?.session.version ??
                    activeSessionSummary?.version,
                );
                if (ok) {
                  commitNavigate(
                    buildWorkspaceSearch({ view: "chat" }, resolvedSessionId),
                  );
                }
              }}
            />
          ) : search.view === "persona-edit" ? (
            <PersonaEditView
              persona={editingPersona}
              isCreate={!search.id}
              pickMode={search.pick === "1"}
              isMissing={
                Boolean(search.id) &&
                !editingPersona &&
                Boolean(data.bootstrap)
              }
              activeSessionId={resolvedSessionId}
              activeSessionTitle={
                data.displaySessionDetail?.session.title ??
                activeSessionSummary?.title ??
                null
              }
              isBoundToActiveSession={Boolean(
                resolvedSessionId &&
                  editingPersona &&
                  (data.displaySessionDetail?.session.personaId ??
                    activeSessionSummary?.personaId) === editingPersona.id,
              )}
              onBack={() => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "personas", pick: search.pick },
                    resolvedSessionId,
                  ),
                );
              }}
              onReturnToChat={() => {
                commitNavigate(
                  buildWorkspaceSearch({ view: "chat" }, resolvedSessionId),
                );
              }}
              onCreate={personaMutations.createPersona}
              onUpdate={personaMutations.updatePersona}
              onDelete={personaMutations.deletePersona}
              onBindToActiveSession={async (personaId, personaName) => {
                if (!resolvedSessionId) {
                  return false;
                }
                return personaMutations.bindPersonaToSession(
                  resolvedSessionId,
                  personaId,
                  personaName,
                  data.activeSessionDetail?.session.version ??
                    activeSessionSummary?.version,
                );
              }}
              onReloadLatest={() => data.bootstrapQuery.refetch()}
              onRegisterDirtyGuard={registerDirtyGuard}
            />
          ) : search.view === "lorebooks" ? (
            <LorebookLibraryView
              lorebooks={lorebooksList}
              characters={characters}
              isInitialLoading={
                !data.lorebooksQuery.data && data.lorebooksQuery.isPending
              }
              isError={!data.lorebooksQuery.data && data.lorebooksQuery.isError}
              errorMessage={
                data.lorebooksQuery.error instanceof Error
                  ? data.lorebooksQuery.error.message
                  : undefined
              }
              isImporting={lorebookMutations.isImporting}
              initialQuery={viewMemory.lorebooks.query}
              onQueryChange={handleLorebooksQueryChange}
              initialSearchScope={viewMemory.lorebooks.searchScope}
              onSearchScopeChange={handleLorebooksSearchScopeChange}
              initialScopeFilter={viewMemory.lorebooks.scopeFilter}
              onScopeFilterChange={handleLorebooksScopeFilterChange}
              initialEnabledFilter={viewMemory.lorebooks.enabledFilter}
              onEnabledFilterChange={handleLorebooksEnabledFilterChange}
              indexingJobsByBookId={lorebookIndexStatus.visibleJobsByBookId}
              initialScrollTop={viewMemory.lorebooks.scrollTop}
              onScrollTopChange={handleLorebooksScrollTopChange}
              onRetry={() => void data.lorebooksQuery.refetch()}
              onOpenLorebook={(lorebookId, searchQuery, searchScope) => {
                const effectiveScope: SearchScope = searchQuery
                  ? (searchScope ?? "all")
                  : "all";
                viewMemory.clearLorebookDetail(lorebookId);
                viewMemory.patchLorebookDetail(lorebookId, {
                  searchScope: effectiveScope,
                });
                requestNavigate(
                  buildWorkspaceSearch(
                    {
                      view: "lorebook-detail",
                      id: lorebookId,
                      q: searchQuery,
                      scope: toSearchScopeParam(effectiveScope),
                    },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreateLorebook={() => {
                setPendingLorebookCharId(null);
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "lorebook-detail" },
                    resolvedSessionId,
                  ),
                );
              }}
              onToggleEnabled={lorebookMutations.toggleLorebookEnabledOptimistic}
              onImportFile={(file) => lorebookMutations.importLorebookFile(file)}
              onExportLorebook={lorebookMutations.exportLorebook}
            />
          ) : search.view === "lorebook-detail" ? (
            <LorebookDetailView
              key={search.id ?? "new"}
              lorebook={activeLorebook}
              isCreate={!search.id}
              isMissing={
                Boolean(search.id) &&
                !activeLorebook &&
                Boolean(data.lorebooksQuery.data)
              }
              defaultCharacterId={pendingLorebookCharId}
              characters={characters}
              initialQuery={search.q ?? ""}
              onQueryChange={handleLorebookDetailQueryChange}
              initialSearchScope={
                search.scope ?? lorebookDetailState?.searchScope ?? "all"
              }
              onSearchScopeChange={handleLorebookDetailSearchScopeChange}
              initialStatusFilter={lorebookDetailState?.statusFilter}
              onStatusFilterChange={lorebookDetailHandlers?.onStatusFilterChange}
              initialEnabledFilter={lorebookDetailState?.enabledFilter}
              onEnabledFilterChange={
                lorebookDetailHandlers?.onEnabledFilterChange
              }
              indexingJob={
                activeLorebook
                  ? (lorebookIndexStatus.visibleJobsByBookId.get(
                      activeLorebook.id,
                    ) ?? null)
                  : null
              }
              initialCompactOverride={lorebookDetailState?.compactOverride}
              onCompactOverrideChange={
                lorebookDetailHandlers?.onCompactOverrideChange
              }
              initialVisibleCount={lorebookDetailState?.visibleCount}
              onVisibleCountChange={lorebookDetailHandlers?.onVisibleCountChange}
              initialScrollTop={lorebookDetailState?.scrollTop}
              onScrollTopChange={lorebookDetailHandlers?.onScrollTopChange}
              onBack={() => {
                setPendingLorebookCharId(null);
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "lorebooks" },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreateLorebook={lorebookMutations.createLorebook}
              onUpdateLorebook={lorebookMutations.updateLorebook}
              onDeleteLorebook={lorebookMutations.deleteLorebook}
              onExportLorebook={lorebookMutations.exportLorebook}
              onReindexLorebook={lorebookMutations.reindexLorebook}
              isReindexing={
                activeLorebook !== null &&
                (lorebookMutations.reindexingBookIds.has(activeLorebook.id) ||
                  lorebookIndexStatus.enrichingBookIds.has(activeLorebook.id))
              }
              onToggleEntryEnabled={
                lorebookMutations.toggleEntryEnabledOptimistic
              }
              onCreateEntry={(lorebookId, activeQuery, activeScope) => {
                requestNavigate(
                  buildWorkspaceSearch(
                    {
                      view: "lore-entry-edit",
                      id: lorebookId,
                      q: activeQuery || undefined,
                      scope: activeScope
                        ? toSearchScopeParam(activeScope)
                        : undefined,
                    },
                    resolvedSessionId,
                  ),
                );
              }}
              onOpenEntry={(lorebookId, entryId, activeQuery, activeScope) => {
                requestNavigate(
                  buildWorkspaceSearch(
                    {
                      view: "lore-entry-edit",
                      id: lorebookId,
                      subId: entryId,
                      q: activeQuery || undefined,
                      scope: activeScope
                        ? toSearchScopeParam(activeScope)
                        : undefined,
                    },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreatedNavigate={(createdId) => {
                setPendingLorebookCharId(null);
                registerDirtyGuard(null);
                commitNavigate(
                  buildWorkspaceSearch(
                    { view: "lorebook-detail", id: createdId },
                    resolvedSessionId,
                  ),
                  true,
                );
              }}
              onReloadLatest={() => data.lorebooksQuery.refetch()}
              onRegisterDirtyGuard={registerDirtyGuard}
            />
          ) : search.view === "lore-entry-edit" ? (
            <LoreEntryEditView
              lorebook={activeLorebook}
              entry={activeLoreEntry}
              isCreate={!search.subId}
              isMissing={
                Boolean(data.lorebooksQuery.data) &&
                (!activeLorebook || (Boolean(search.subId) && !activeLoreEntry))
              }
              activeQuery={search.q ?? ""}
              activeSearchScope={search.scope ?? "all"}
              onBack={() => {
                requestNavigate(
                  search.id
                    ? buildWorkspaceSearch(
                        {
                          view: "lorebook-detail",
                          id: search.id,
                          q: search.q,
                          scope: search.scope,
                        },
                        resolvedSessionId,
                      )
                    : buildWorkspaceSearch(
                        { view: "lorebooks" },
                        resolvedSessionId,
                      ),
                );
              }}
              onNavigateEntry={(entryId) => {
                if (!search.id) {
                  return;
                }
                requestNavigate(
                  buildWorkspaceSearch(
                    {
                      view: "lore-entry-edit",
                      id: search.id,
                      subId: entryId,
                      q: search.q,
                      scope: search.scope,
                    },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreateEntry={lorebookMutations.createEntry}
              onUpdateEntry={lorebookMutations.updateEntry}
              onDeleteEntry={lorebookMutations.deleteEntry}
              onRegisterDirtyGuard={registerDirtyGuard}
            />
          ) : search.view === "presets" ? (
            <PresetListView
              presets={presetsList}
              isInitialLoading={
                !data.presetsQuery.data && data.presetsQuery.isPending
              }
              isError={!data.presetsQuery.data && data.presetsQuery.isError}
              errorMessage={
                data.presetsQuery.error instanceof Error
                  ? data.presetsQuery.error.message
                  : undefined
              }
              initialQuery={viewMemory.presets.query}
              onQueryChange={handlePresetsQueryChange}
              initialSearchScope={viewMemory.presets.searchScope}
              onSearchScopeChange={handlePresetsSearchScopeChange}
              initialScrollTop={viewMemory.presets.scrollTop}
              onScrollTopChange={handlePresetsScrollTopChange}
              onRetry={() => void data.presetsQuery.refetch()}
              onCreatePreset={() => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "preset-edit" },
                    resolvedSessionId,
                  ),
                );
              }}
              onOpenPreset={(presetId) => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "preset-edit", id: presetId },
                    resolvedSessionId,
                  ),
                );
              }}
              onActivatePreset={presetMutations.activatePresetOptimistic}
              onDuplicatePreset={presetMutations.duplicatePreset}
              onDeletePreset={presetMutations.removePreset}
            />
          ) : search.view === "preset-edit" ? (
            <PresetEditView
              preset={editingPreset}
              isCreate={!search.id}
              isMissing={
                Boolean(search.id) &&
                !editingPreset &&
                Boolean(data.presetsQuery.data)
              }
              totalPresetCount={presetsList.length}
              activeTab={presetSubTab}
              onTabChange={(nextTab) => {
                commitNavigate(
                  buildWorkspaceSearch(
                    { view: "preset-edit", id: search.id, tab: nextTab },
                    resolvedSessionId,
                  ),
                  true,
                );
              }}
              onBack={() => {
                requestNavigate(
                  buildWorkspaceSearch({ view: "presets" }, resolvedSessionId),
                );
              }}
              onCreatePreset={presetMutations.createPreset}
              onUpdateMeta={presetMutations.updateMeta}
              onSaveBlocks={presetMutations.saveBlocks}
              onDeletePreset={presetMutations.removePreset}
              onCreatedNavigate={(createdId) => {
                registerDirtyGuard(null);
                commitNavigate(
                  buildWorkspaceSearch(
                    { view: "preset-edit", id: createdId },
                    resolvedSessionId,
                  ),
                  true,
                );
              }}
              onReloadLatest={() => data.presetsQuery.refetch()}
              onRegisterDirtyGuard={registerDirtyGuard}
            />
          ) : search.view === "providers" ? (
            <ProviderOverviewView
              activeTab={activeProviderTab}
              onTabChange={(nextTab: ProviderSubTab) => {
                viewMemory.providers.lastTab = nextTab;
                commitNavigate(
                  buildWorkspaceSearch(
                    { view: "providers", tab: nextTab },
                    resolvedSessionId,
                  ),
                  true,
                );
              }}
              providers={providers}
              slots={slots}
              effectiveArchivistSlot={data.bootstrap?.effectiveArchivistSlot}
              outboundProxyConfigured={
                data.bootstrap?.outboundProxyConfigured ?? false
              }
              probeResults={providerMutations.probeResults}
              probedModels={providerMutations.probedModels}
              probingKey={providerMutations.probingKey}
              isInitialLoading={
                !data.bootstrap && data.bootstrapQuery.isPending
              }
              isError={!data.bootstrap && data.bootstrapQuery.isError}
              errorMessage={
                data.bootstrapQuery.error instanceof Error
                  ? data.bootstrapQuery.error.message
                  : undefined
              }
              initialEndpointQuery={viewMemory.providers.endpointQuery}
              onEndpointQueryChange={handleProvidersEndpointQueryChange}
              initialProtocolFilter={viewMemory.providers.protocolFilter}
              onProtocolFilterChange={handleProvidersProtocolFilterChange}
              initialScrollTop={
                viewMemory.providers.scrollTopByTab[activeProviderTab]
              }
              onScrollTopChange={handleProvidersScrollTopChange}
              onRetry={() => void data.bootstrapQuery.refetch()}
              onCreateProvider={() => {
                viewMemory.providers.lastTab = activeProviderTab;
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "provider-edit" },
                    resolvedSessionId,
                  ),
                );
              }}
              onOpenProvider={(providerId) => {
                viewMemory.providers.lastTab = activeProviderTab;
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "provider-edit", id: providerId },
                    resolvedSessionId,
                  ),
                );
              }}
              onBindSlot={providerMutations.bindSlot}
              onProbeProvider={providerMutations.probeEndpoint}
            />
          ) : search.view === "provider-edit" ? (
            <ProviderEditView
              provider={editingProvider}
              isCreate={!search.id}
              isMissing={
                Boolean(search.id) &&
                !editingProvider &&
                Boolean(data.bootstrap)
              }
              outboundProxyConfigured={
                data.bootstrap?.outboundProxyConfigured ?? false
              }
              cachedModels={
                editingProvider
                  ? (providerMutations.probedModels[editingProvider.id] ?? [])
                  : []
              }
              lastProbeResult={
                editingProvider
                  ? (providerMutations.probeResults[editingProvider.id] ?? null)
                  : null
              }
              isProbing={
                providerMutations.probingKey ===
                (editingProvider?.id ?? "draft")
              }
              onBack={() => {
                requestNavigate(
                  buildWorkspaceSearch(
                    { view: "providers", tab: viewMemory.providers.lastTab },
                    resolvedSessionId,
                  ),
                );
              }}
              onCreate={providerMutations.createProvider}
              onUpdate={providerMutations.updateProvider}
              onDelete={providerMutations.deleteProvider}
              onProbe={providerMutations.probeEndpoint}
              onReloadLatest={() => data.bootstrapQuery.refetch()}
              onRegisterDirtyGuard={registerDirtyGuard}
            />
          ) : (
            <ContextParamsView
              activeTab={
                search.tab === "budget" || search.tab === "preview"
                  ? search.tab
                  : "params"
              }
              onTabChange={(nextTab: ContextSubTab) => {
                commitNavigate(
                  buildWorkspaceSearch(
                    { view: "context", tab: nextTab },
                    resolvedSessionId,
                  ),
                  true,
                );
              }}
              sessionId={resolvedSessionId}
              session={
                data.activeSessionDetail?.session ?? activeSessionSummary
              }
              ancestry={data.activeSessionDetail?.ancestry}
              lorebooks={lorebooksList}
              busyLoreEntryIds={actions.busyLoreEntryIds}
              lastTurnRetrievedTrace={lastTurnRetrievedTrace}
              isStreaming={
                resolvedSessionId
                  ? streamingSessionIds.has(resolvedSessionId)
                  : false
              }
              onBackToChat={() => {
                requestNavigate(
                  buildWorkspaceSearch({ view: "chat" }, resolvedSessionId),
                );
              }}
              onReloadLatest={() =>
                Promise.all([
                  data.bootstrapQuery.refetch(),
                  data.sessionDetailQuery.refetch(),
                ])
              }
              onRegisterDirtyGuard={registerDirtyGuard}
              onRemovePinnedLore={(entryId) => {
                if (!resolvedSessionId) {
                  return Promise.resolve(null);
                }
                return actions.toggleSessionLorePreference(
                  resolvedSessionId,
                  entryId,
                  "pin",
                );
              }}
              onRemoveMutedLore={(entryId) => {
                if (!resolvedSessionId) {
                  return Promise.resolve(null);
                }
                return actions.toggleSessionLorePreference(
                  resolvedSessionId,
                  entryId,
                  "mute",
                );
              }}
            />
          )}
        </main>

        <CommandPalette
          open={commandPaletteOpen}
          onOpenChange={setCommandPaletteOpen}
          activeSessionId={resolvedSessionId}
          sessions={sessions}
          characters={characters}
          personas={personas}
          lorebooks={data.lorebooks}
          presets={data.presets}
          onSelectTarget={(target) => requestNavigate(target)}
        />

        {/* Delete session confirmation */}
        <ConfirmDialog
          open={pendingDeleteSession !== null}
          onOpenChange={(open) => {
            if (!open && !deleteBusy) {
              setPendingDeleteSession(null);
            }
          }}
          title="删除此对话？"
          description={
            pendingDeleteSession
              ? `将永久删除「${pendingDeleteSession.title}」及其全部 ${String(pendingDeleteSession.messageCount)} 条消息与分支记忆（全局角色设定不受影响）。`
              : ""
          }
          confirmLabel="确认删除"
          cancelLabel="取消"
          tone="danger"
          busy={deleteBusy}
          testId="delete-session-dialog"
          onConfirm={async () => {
            if (!pendingDeleteSession) {
              return;
            }
            setDeleteBusy(true);
            const ok = await actions.deleteSession(pendingDeleteSession.id);
            setDeleteBusy(false);
            if (ok) {
              setPendingDeleteSession(null);
            }
          }}
        />

        {/* Dirty form three-way leave guard */}
        <ConfirmDialog
          open={pendingLeaveTarget !== null}
          onOpenChange={(open) => {
            if (!open && !leaveBusy) {
              pendingFlashNodeRef.current = null;
              pendingStartChatCharRef.current = null;
              setPendingLeaveTarget(null);
            }
          }}
          title="有未保存的改动"
          description={
            dirtyGuardRef.current?.label
              ? `「${dirtyGuardRef.current.label}」尚有未保存的修改，离开前要如何处理？`
              : "当前页面尚有未保存的修改，离开前要如何处理？"
          }
          cancelLabel="继续编辑"
          secondaryLabel="放弃改动"
          confirmLabel="保存并离开"
          busy={leaveBusy}
          testId="dirty-leave-dialog"
          onSecondary={() => {
            const target = pendingLeaveTarget;
            const startChar = pendingStartChatCharRef.current;
            pendingStartChatCharRef.current = null;
            dirtyGuardRef.current?.discard();
            setPendingLeaveTarget(null);
            if (startChar) {
              void actions.createSession({
                characterId: startChar.id,
                greetingIndex: 0,
              });
              return;
            }
            if (target) {
              commitNavigate(target);
            }
          }}
          onConfirm={async () => {
            const target = pendingLeaveTarget;
            const startChar = pendingStartChatCharRef.current;
            const guard = dirtyGuardRef.current;
            if (!guard || !target) {
              pendingStartChatCharRef.current = null;
              setPendingLeaveTarget(null);
              return;
            }
            setLeaveBusy(true);
            let saved = false;
            try {
              saved = await guard.save({ leaveAfter: true });
            } finally {
              setLeaveBusy(false);
            }
            pendingStartChatCharRef.current = null;
            setPendingLeaveTarget(null);
            if (saved) {
              if (startChar) {
                await actions.createSession({
                  characterId: startChar.id,
                  greetingIndex: 0,
                });
                return;
              }
              commitNavigate(target);
            }
          }}
        />
      </div>
    </ActionTooltipProvider>
  );
}
