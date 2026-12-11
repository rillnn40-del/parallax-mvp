import { Collapsible } from "@base-ui/react/collapsible";
import { Menu } from "@base-ui/react/menu";
import {
  type CharacterDto,
  type MemoryItemDto,
  type MessageNodeDto,
  type ReasoningEffort,
  type SessionDetailDto,
  type ToolRetrievalArm,
  type UserPersonaDto,
  expandNameMacros,
} from "@parallax/shared";
import {
  ArrowDown,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronRight,
  Gauge,
  MoreHorizontal,
  RotateCcw,
  ScanSearch,
  SlidersHorizontal,
  X,
} from "lucide-react";
import {
  type UIEvent,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { SessionStreamEntry } from "../hooks/useSessionStreamMap.ts";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { useAppToast } from "../shared/AppToastProvider.tsx";
import { ConfirmDialog } from "../shared/ConfirmDialog.tsx";
import {
  EclipseGlyph,
  MeridianReticle,
} from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaButton,
  StageHeader,
} from "../shared/Primitives.tsx";
import {
  REASONING_EFFORT_PILL_OPTIONS,
  REASONING_EFFORT_TITLE,
  TOOL_RETRIEVAL_ARM_PILL_OPTIONS,
  TOOL_RETRIEVAL_ARM_TITLE,
  getReasoningEffortPillLabel,
  getToolRetrievalArmPillLabel,
} from "../shared/copy.ts";
import { dedupeSessionTitle } from "../shared/sessionLabel.ts";
import { useRestoreScroll } from "../shared/useRestoreScroll.ts";
import { ComposerDock } from "./ComposerDock.tsx";
import { SafeRpMarkdown } from "./SafeRpMarkdown.tsx";
import { TurnRow } from "./TurnRow.tsx";
import {
  LIVE_STREAM_ANCHOR_ID,
  type ScrubberTurnItem,
  TurnScrubber,
  buildScrubberTurns,
} from "./TurnScrubber.tsx";
import { buildTimelineRenderPlan } from "./timelinePlan.ts";

const REATTACH_BOTTOM_THRESHOLD_PX = 8;
const SHOW_SCROLL_PILL_THRESHOLD_PX = 24;

function extractFirstSentence(text: string): string {
  const singleLine = text.replace(/\s+/g, " ").trim();
  if (singleLine.length <= 42) {
    return singleLine;
  }
  return `${singleLine.slice(0, 42)}…`;
}

export interface ChatStageProps {
  readonly sessionId: string | null;
  readonly sessionDetail: SessionDetailDto | undefined;
  readonly sessionArchiveLabel?: string | null;
  readonly isInitialLoading: boolean;
  readonly isError: boolean;
  readonly errorMessage?: string;
  readonly onRetryLoad: () => void;
  readonly character: CharacterDto | null;
  readonly persona: UserPersonaDto | null;
  readonly hasConnectedProvider: boolean;
  readonly memories: readonly MemoryItemDto[];
  readonly pendingExtractionCount: number;
  readonly serverOffsetMs: number;
  readonly streamEntry: SessionStreamEntry | null;
  readonly isAssistStreaming: boolean;
  readonly showMarginNotes: boolean;
  readonly onToggleMarginNotes: () => void;
  readonly flashNodeId: string | null;
  readonly onOpenContext: () => void;
  readonly onOpenPersonaPicker: () => void;
  readonly onChangeReasoningEffort?: (effort: ReasoningEffort | null) => void;
  readonly isUpdatingReasoningEffort?: boolean;
  readonly onChangeToolRetrievalArm?: (arm: ToolRetrievalArm | null) => void;
  readonly isUpdatingToolRetrievalArm?: boolean;
  readonly onSendTurn: (
    content: string,
    directorsNote: string,
  ) => Promise<{
    readonly ok: boolean;
    readonly aborted?: boolean;
    readonly rolledBack?: boolean;
  }>;
  readonly onStopTurn: () => void;
  readonly onStartAssist: (
    draftHint: string,
    onText: (accumulated: string) => void,
  ) => Promise<{ readonly ok: boolean; readonly message?: string }>;
  readonly onStopAssist: () => void;
  readonly onSwipeNode: (targetNodeId: string, directorsNote?: string) => void;
  readonly onContinueNode: (
    targetNodeId: string,
    directorsNote?: string,
  ) => void;
  readonly onEditNode: (
    nodeId: string,
    content: string,
    version: number,
  ) => Promise<boolean>;
  readonly onToggleStar: (nodeId: string, starred: boolean) => void;
  readonly onSelectBranch: (nodeId: string) => void;
  readonly onSwitchGreeting: (greetingIndex: number) => void;
  readonly onForkFromNode: (nodeId: string) => void;
  readonly onLoopForkFromNode: (nodeId: string) => Promise<boolean>;
  readonly onDeleteSubtree: (nodeId: string) => Promise<boolean>;
  readonly onDismissAborted: () => void;
  readonly pinnedLoreEntryIds?: readonly string[];
  readonly mutedLoreEntryIds?: readonly string[];
  readonly busyLoreEntryIds?: ReadonlySet<string>;
  readonly onToggleLorePin?: (entryId: string, title?: string) => void;
  readonly onToggleLoreMute?: (entryId: string, title?: string) => void;
  readonly onJumpToSourceNode?: (nodeId: string) => void;
  readonly onEditMemory?: (memoryId: string) => void;
  readonly initialScrollTop?: number;
  readonly onScrollTopChange?: (scrollTop: number) => void;
}

const EMPTY_ANCESTRY: readonly MessageNodeDto[] = [];

export function ChatStage({
  sessionId,
  sessionDetail,
  sessionArchiveLabel = null,
  isInitialLoading,
  isError,
  errorMessage,
  onRetryLoad,
  character,
  persona,
  hasConnectedProvider,
  memories,
  pendingExtractionCount,
  serverOffsetMs,
  streamEntry,
  isAssistStreaming,
  showMarginNotes,
  onToggleMarginNotes,
  flashNodeId,
  onOpenContext,
  onOpenPersonaPicker,
  onChangeReasoningEffort,
  isUpdatingReasoningEffort = false,
  onChangeToolRetrievalArm,
  isUpdatingToolRetrievalArm = false,
  onSendTurn,
  onStopTurn,
  onStartAssist,
  onStopAssist,
  onSwipeNode,
  onContinueNode,
  onEditNode,
  onToggleStar,
  onSelectBranch,
  onSwitchGreeting,
  onForkFromNode,
  onLoopForkFromNode,
  onDeleteSubtree,
  onDismissAborted,
  pinnedLoreEntryIds,
  mutedLoreEntryIds,
  busyLoreEntryIds,
  onToggleLorePin,
  onToggleLoreMute,
  onJumpToSourceNode,
  onEditMemory,
  initialScrollTop,
  onScrollTopChange,
}: ChatStageProps) {
  const toast = useAppToast();
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const scrubberHostRef = useRef<HTMLDivElement | null>(null);
  const timelineColRef = useRef<HTMLDivElement | null>(null);
  const touchStartYRef = useRef<number | null>(null);
  const autoFollowRef = useRef(false);
  const programmaticScrollRef = useRef(false);
  const prevScrollTopRef = useRef(0);
  const directorNoteRef = useRef("");
  const siblingPreviewMapRef = useRef<Map<string, string>>(new Map());
  const siblingPreviewSnapshotRef = useRef<ReadonlyMap<string, string>>(
    siblingPreviewMapRef.current,
  );

  const [showScrollBottom, setShowScrollBottom] = useState(false);
  const [localFlashNodeId, setLocalFlashNodeId] = useState<string | null>(null);
  const localFlashTimerRef = useRef<number | null>(null);
  const [liveTraceOpen, setLiveTraceOpen] = useState(false);
  const [liveLookupOpen, setLiveLookupOpen] = useState(false);
  useEffect(() => {
    return () => {
      if (localFlashTimerRef.current !== null) {
        window.clearTimeout(localFlashTimerRef.current);
      }
    };
  }, []);
  const liveTurnKey = streamEntry
    ? `${streamEntry.turnId ?? "pending"}:${String(streamEntry.startedAtMs)}`
    : null;
  useEffect(() => {
    setLiveTraceOpen(false);
    setLiveLookupOpen(false);
  }, [liveTurnKey]);
  const [pendingLoop, setPendingLoop] = useState<{
    readonly node: MessageNodeDto;
    readonly turnNumber: number;
  } | null>(null);
  const [pendingDelete, setPendingDelete] = useState<{
    readonly node: MessageNodeDto;
    readonly turnNumber: number;
  } | null>(null);
  const [confirmBusy, setConfirmBusy] = useState(false);

  const ancestry = sessionDetail?.ancestry ?? EMPTY_ANCESTRY;
  const currentReasoningEffort =
    sessionDetail?.session.samplingParams.reasoningEffort;
  const reasoningLabel = getReasoningEffortPillLabel(currentReasoningEffort);
  const hasReasoningOverride = currentReasoningEffort !== undefined;
  const currentRetrievalArm =
    sessionDetail?.session.samplingParams.toolRetrievalArm;
  const retrievalLabel = getToolRetrievalArmPillLabel(currentRetrievalArm);
  const hasRetrievalOverride = currentRetrievalArm !== undefined;
  const isStreaming = streamEntry?.status === "streaming";
  const reasoningDisabled =
    !onChangeReasoningEffort ||
    !sessionId ||
    isStreaming ||
    isUpdatingReasoningEffort;
  const reasoningDisabledReason = isStreaming
    ? "正在生成回复，请等待完成后再切换推理深度"
    : isUpdatingReasoningEffort
      ? "正在保存推理深度…"
      : "当前暂不可调整推理深度";
  const retrievalDisabled =
    !onChangeToolRetrievalArm ||
    !sessionId ||
    isStreaming ||
    isUpdatingToolRetrievalArm;
  const retrievalDisabledReason = isStreaming
    ? "正在生成回复，请等待完成后再切换检索方式"
    : isUpdatingToolRetrievalArm
      ? "正在保存检索方式…"
      : "当前暂不可调整检索方式";
  const makeHeaderPillClass = (disabled: boolean, active: boolean) =>
    `hidden h-8 shrink-0 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2.5 text-oa-ctl transition-[background-color,color,opacity] duration-[140ms] md:inline-flex ${
      disabled
        ? "cursor-not-allowed text-[var(--oa-ink-3)] opacity-45"
        : active
          ? "bg-[var(--oa-fill-soft)] text-[var(--oa-ink-1)] hover:bg-[var(--oa-fill)]"
          : "text-[var(--oa-ink-2)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
    }`;
  const reasoningPillClass = makeHeaderPillClass(
    reasoningDisabled,
    hasReasoningOverride,
  );
  const retrievalPillClass = makeHeaderPillClass(
    retrievalDisabled,
    hasRetrievalOverride,
  );

  const characterName = character?.name ?? "角色";
  const personaName = persona?.name ?? "旅人";
  const greetingCount = character
    ? 1 + character.alternateGreetings.length
    : 1;

  // Remember first-sentence previews of visited siblings across branch switches
  // without redoing macro expansion or breaking `memo(TurnRow)` on streaming deltas.
  const siblingPreviews = useMemo<ReadonlyMap<string, string>>(() => {
    const cache = siblingPreviewMapRef.current;
    let changed = false;
    for (const node of ancestry) {
      if (node.content.trim().length > 0) {
        const preview = extractFirstSentence(
          expandNameMacros(node.content, characterName, personaName),
        );
        if (cache.get(node.id) !== preview) {
          cache.set(node.id, preview);
          changed = true;
        }
      }
    }
    if (changed) {
      siblingPreviewSnapshotRef.current = new Map(cache);
    }
    return siblingPreviewSnapshotRef.current;
  }, [ancestry, characterName, personaName]);

  const pinnedLoreIdSet = useMemo(
    () =>
      new Set(
        pinnedLoreEntryIds ??
          sessionDetail?.session.samplingParams.pinnedLoreEntryIds ??
          [],
      ),
    [pinnedLoreEntryIds, sessionDetail?.session.samplingParams.pinnedLoreEntryIds],
  );
  const mutedLoreIdSet = useMemo(
    () =>
      new Set(
        mutedLoreEntryIds ??
          sessionDetail?.session.samplingParams.mutedLoreEntryIds ??
          [],
      ),
    [mutedLoreEntryIds, sessionDetail?.session.samplingParams.mutedLoreEntryIds],
  );

  // Group non-superseded session memories by sourceNodeId for inline parallax margin notes.
  const memoriesByNodeId = useMemo(() => {
    const map = new Map<string, MemoryItemDto[]>();
    for (const mem of memories) {
      if (mem.isSuperseded || !mem.sourceNodeId) {
        continue;
      }
      const list = map.get(mem.sourceNodeId);
      if (list) {
        list.push(mem);
      } else {
        map.set(mem.sourceNodeId, [mem]);
      }
    }
    return map;
  }, [memories]);

  const onScrollTopChangeRef = useRef(onScrollTopChange);
  onScrollTopChangeRef.current = onScrollTopChange;
  const sessionIdRef = useRef(sessionId);
  sessionIdRef.current = sessionId;

  const setScrollTopProgrammatic = useCallback(
    (el: HTMLDivElement, top: number, smooth: boolean) => {
      const targetSessionId = sessionIdRef.current;
      programmaticScrollRef.current = true;
      prevScrollTopRef.current = top;
      const reduced =
        typeof window !== "undefined" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      if (smooth && !reduced && typeof el.scrollTo === "function") {
        el.scrollTo({ top, behavior: "smooth" });
      } else {
        el.scrollTop = top;
      }
      window.requestAnimationFrame(() => {
        programmaticScrollRef.current = false;
        if (scrollRef.current && sessionIdRef.current === targetSessionId) {
          prevScrollTopRef.current = scrollRef.current.scrollTop;
          onScrollTopChangeRef.current?.(scrollRef.current.scrollTop);
        }
      });
    },
    [],
  );

  const handleRestoredScroll = useCallback((appliedTop: number) => {
    autoFollowRef.current = false;
    prevScrollTopRef.current = appliedTop;
    const el = scrollRef.current;
    if (!el) {
      return;
    }
    const distance = el.scrollHeight - appliedTop - el.clientHeight;
    setShowScrollBottom(distance > SHOW_SCROLL_PILL_THRESHOLD_PX);
  }, []);

  const hasSavedScroll = initialScrollTop !== undefined;
  const { handleScroll: reportRestorableScroll } = useRestoreScroll({
    scrollKey: sessionId ? `chat:${sessionId}` : "chat:none",
    initialScrollTop: initialScrollTop ?? 0,
    isReady: Boolean(sessionId && sessionDetail && !isInitialLoading),
    enabled: Boolean(sessionId) && hasSavedScroll && !flashNodeId,
    containerRef: scrollRef,
    onScrollTopChange,
    onRestored: handleRestoredScroll,
  });

  const scrollToBottom = useCallback(
    (smooth: boolean, enableFollow = true) => {
      const el = scrollRef.current;
      if (!el) {
        return;
      }
      autoFollowRef.current = enableFollow;
      setShowScrollBottom(false);
      setScrollTopProgrammatic(el, el.scrollHeight, smooth);
    },
    [setScrollTopProgrammatic],
  );

  const scrollNodeIntoViewIfHidden = useCallback((nodeId: string) => {
    const container = scrollRef.current;
    if (!container || container.clientHeight <= 0) {
      return;
    }
    let target: HTMLElement | null = null;
    for (const candidate of container.querySelectorAll<HTMLElement>(
      "[data-node-id]",
    )) {
      if (candidate.dataset.nodeId === nodeId) {
        target = candidate;
        break;
      }
    }
    if (!target) {
      return;
    }
    const cRect = container.getBoundingClientRect();
    const tRect = target.getBoundingClientRect();
    const completelyOutside =
      tRect.bottom <= cRect.top || tRect.top >= cRect.bottom;
    if (completelyOutside && typeof target.scrollIntoView === "function") {
      const reduced = window.matchMedia(
        "(prefers-reduced-motion: reduce)",
      ).matches;
      programmaticScrollRef.current = true;
      target.scrollIntoView({
        block: "nearest",
        behavior: reduced ? "auto" : "smooth",
      });
      window.requestAnimationFrame(() => {
        programmaticScrollRef.current = false;
        if (scrollRef.current) {
          prevScrollTopRef.current = scrollRef.current.scrollTop;
        }
      });
    }
  }, []);

  // Re-anchor bottom once when switching to an unvisited session (preserve saved offset otherwise).
  const lastSessionRef = useRef<string | null>(sessionId);
  useEffect(() => {
    if (lastSessionRef.current !== sessionId) {
      lastSessionRef.current = sessionId;
      autoFollowRef.current = false;
      setShowScrollBottom(false);
      setLocalFlashNodeId(null);
      if (localFlashTimerRef.current !== null) {
        window.clearTimeout(localFlashTimerRef.current);
        localFlashTimerRef.current = null;
      }
      if (initialScrollTop === undefined && !flashNodeId) {
        window.requestAnimationFrame(() => {
          scrollToBottom(false, false);
        });
      }
    }
  }, [flashNodeId, initialScrollTop, scrollToBottom, sessionId]);

  // Option A reading ownership: never force-scroll during generation unless the user
  // explicitly opted back into tail-follow via the pill or scrolling down to <= 8px.
  const streamTickKey = streamEntry
    ? `${streamEntry.status}:${String(streamEntry.content.length)}:${String(streamEntry.thinking.length)}`
    : "";
  useEffect(() => {
    if (flashNodeId) {
      return;
    }
    const el = scrollRef.current;
    if (!el) {
      return;
    }
    if (autoFollowRef.current) {
      setScrollTopProgrammatic(el, el.scrollHeight, false);
      return;
    }
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distance > SHOW_SCROLL_PILL_THRESHOLD_PX) {
      setShowScrollBottom(true);
    }
  }, [ancestry.length, flashNodeId, setScrollTopProgrammatic, streamTickKey]);

  const scrolledFlashRef = useRef<string | null>(null);

  // Jump-to-source scroll & single flash highlight from Memory view.
  useEffect(() => {
    if (!flashNodeId) {
      scrolledFlashRef.current = null;
      return;
    }
    if (scrolledFlashRef.current === flashNodeId) {
      return;
    }
    const container = scrollRef.current;
    if (!container) {
      return;
    }
    let target: HTMLElement | null = null;
    for (const candidate of container.querySelectorAll<HTMLElement>(
      "[data-node-id]",
    )) {
      if (candidate.dataset.nodeId === flashNodeId) {
        target = candidate;
        break;
      }
    }
    if (!target) {
      return;
    }
    scrolledFlashRef.current = flashNodeId;
    autoFollowRef.current = false;
    const reduced = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    if (typeof target.scrollIntoView === "function") {
      target.scrollIntoView({
        block: "center",
        behavior: reduced ? "auto" : "smooth",
      });
    }
  }, [ancestry.length, flashNodeId]);

  const handleWheel = useCallback((event: React.WheelEvent<HTMLDivElement>) => {
    if (event.deltaY < 0) {
      autoFollowRef.current = false;
      setShowScrollBottom(true);
    }
  }, []);

  const handleTouchStart = useCallback(
    (event: React.TouchEvent<HTMLDivElement>) => {
      touchStartYRef.current = event.touches[0]?.clientY ?? null;
    },
    [],
  );

  const handleTouchMove = useCallback(
    (event: React.TouchEvent<HTMLDivElement>) => {
      const startY = touchStartYRef.current;
      const curY = event.touches[0]?.clientY;
      if (startY !== null && curY !== undefined && curY - startY > 6) {
        autoFollowRef.current = false;
        setShowScrollBottom(true);
      }
    },
    [],
  );

  const handleScroll = useCallback(
    (event: UIEvent<HTMLDivElement>) => {
      const el = scrollRef.current;
      if (!el) {
        return;
      }
      const currentTop = el.scrollTop;
      const prevTop = prevScrollTopRef.current;
      prevScrollTopRef.current = currentTop;
      if (programmaticScrollRef.current) {
        return;
      }
      reportRestorableScroll(event);
      const distance = el.scrollHeight - currentTop - el.clientHeight;
      if (currentTop < prevTop) {
        const wasFollowing = autoFollowRef.current;
        autoFollowRef.current = false;
        if (wasFollowing || distance > SHOW_SCROLL_PILL_THRESHOLD_PX) {
          setShowScrollBottom(true);
        }
        return;
      }
      if (currentTop > prevTop && distance <= REATTACH_BOTTOM_THRESHOLD_PX) {
        autoFollowRef.current = true;
        setShowScrollBottom(false);
      } else if (
        distance > SHOW_SCROLL_PILL_THRESHOLD_PX &&
        !autoFollowRef.current
      ) {
        setShowScrollBottom(true);
      }
    },
    [reportRestorableScroll],
  );

  const handleDirectorNoteChange = useCallback((note: string) => {
    directorNoteRef.current = note;
  }, []);

  const handleSwipe = useCallback(
    (nodeId: string) => {
      autoFollowRef.current = false;
      scrollNodeIntoViewIfHidden(nodeId);
      onSwipeNode(nodeId, directorNoteRef.current);
    },
    [onSwipeNode, scrollNodeIntoViewIfHidden],
  );

  const handleContinue = useCallback(
    (nodeId: string) => {
      autoFollowRef.current = false;
      scrollNodeIntoViewIfHidden(nodeId);
      onContinueNode(nodeId, directorNoteRef.current);
    },
    [onContinueNode, scrollNodeIntoViewIfHidden],
  );

  const handleRequestLoopFork = useCallback(
    (node: MessageNodeDto, turnNumber: number) => {
      setPendingLoop({ node, turnNumber });
    },
    [],
  );

  const handleRequestDelete = useCallback(
    (node: MessageNodeDto, turnNumber: number) => {
      setPendingDelete({ node, turnNumber });
    },
    [],
  );

  const deleteImpact = useMemo(() => {
    if (!pendingDelete) {
      return { messageCount: 0, memoryCount: 0 };
    }
    const startIdx = ancestry.findIndex((n) => n.id === pendingDelete.node.id);
    if (startIdx < 0) {
      return { messageCount: 1, memoryCount: 0 };
    }
    const affectedIds = new Set(ancestry.slice(startIdx).map((n) => n.id));
    const affectedMemories = memories.filter(
      (m) => !m.isGlobal && m.sourceNodeId && affectedIds.has(m.sourceNodeId),
    ).length;
    return {
      messageCount: affectedIds.size,
      memoryCount: affectedMemories,
    };
  }, [ancestry, memories, pendingDelete]);

  const timelinePlan = useMemo(
    () => buildTimelineRenderPlan(ancestry, streamEntry),
    [ancestry, streamEntry],
  );
  const showOverlayRow = timelinePlan.overlayInsertIndex !== null;
  const showOptimisticUser = timelinePlan.showOptimisticUser;
  const effectiveFlashNodeId = flashNodeId ?? localFlashNodeId;

  const scrubberTurns = useMemo(
    () =>
      buildScrubberTurns({
        visibleNodes: timelinePlan.visibleNodes,
        memoriesByNodeId,
        characterName,
        personaName,
        isStreaming: Boolean(isStreaming),
        streamingTargetNodeId:
          timelinePlan.continueTargetNodeId ?? streamEntry?.targetNodeId ?? null,
        hasLiveOverlayRow: showOverlayRow,
        optimisticUserText: showOptimisticUser
          ? streamEntry?.optimisticUserText
          : null,
      }),
    [
      characterName,
      isStreaming,
      memoriesByNodeId,
      personaName,
      showOptimisticUser,
      showOverlayRow,
      streamEntry?.optimisticUserText,
      streamEntry?.targetNodeId,
      timelinePlan.continueTargetNodeId,
      timelinePlan.visibleNodes,
    ],
  );

  const handleJumpToScrubberTurn = useCallback(
    (turn: ScrubberTurnItem) => {
      autoFollowRef.current = false;
      if (turn.anchorNodeId === LIVE_STREAM_ANCHOR_ID) {
        scrollToBottom(true, false);
        return;
      }
      const container = scrollRef.current;
      if (!container) {
        return;
      }
      let target: HTMLElement | null = null;
      for (const candidate of container.querySelectorAll<HTMLElement>(
        "[data-node-id]",
      )) {
        if (candidate.dataset.nodeId === turn.anchorNodeId) {
          target = candidate;
          break;
        }
      }
      if (!target) {
        return;
      }
      const isLastTurn = turn.turnIndex >= scrubberTurns.length;
      if (!isLastTurn) {
        setShowScrollBottom(true);
      }
      const reduced = window.matchMedia(
        "(prefers-reduced-motion: reduce)",
      ).matches;
      programmaticScrollRef.current = true;
      if (typeof target.scrollIntoView === "function") {
        target.scrollIntoView({
          block: "center",
          behavior: reduced ? "auto" : "smooth",
        });
      }
      window.requestAnimationFrame(() => {
        programmaticScrollRef.current = false;
        if (scrollRef.current) {
          prevScrollTopRef.current = scrollRef.current.scrollTop;
        }
      });

      if (localFlashTimerRef.current !== null) {
        window.clearTimeout(localFlashTimerRef.current);
      }
      setLocalFlashNodeId(null);
      window.requestAnimationFrame(() => {
        setLocalFlashNodeId(turn.anchorNodeId);
        localFlashTimerRef.current = window.setTimeout(() => {
          setLocalFlashNodeId(null);
          localFlashTimerRef.current = null;
        }, 1250);
      });
    },
    [scrollToBottom, scrubberTurns.length],
  );

  const handleMeridianActiveChange = useCallback((active: boolean) => {
    const host = scrubberHostRef.current;
    if (host) {
      host.dataset.meridianActive = active ? "true" : "false";
    }
  }, []);

  // Keep the 28px TurnScrubber strip pixel-aligned over the timeline column's single meridian spine.
  useLayoutEffect(() => {
    const host = scrubberHostRef.current;
    const col = timelineColRef.current;
    if (!host || !col) {
      return;
    }
    const syncMeridianLeft = () => {
      const hRect = host.getBoundingClientRect();
      const cRect = col.getBoundingClientRect();
      if (hRect.width > 0 && cRect.width > 0) {
        const offset = Math.max(0, Math.round(cRect.left - hRect.left));
        host.style.setProperty("--oa-meridian-left", `${String(offset)}px`);
      }
    };
    syncMeridianLeft();
    const ro =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(syncMeridianLeft)
        : null;
    ro?.observe(host);
    ro?.observe(col);
    window.addEventListener("resize", syncMeridianLeft);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", syncMeridianLeft);
    };
  }, [sessionId]);

  const canSend = hasConnectedProvider && Boolean(character) && Boolean(sessionId);
  const sendDisabledReason = !hasConnectedProvider
    ? "请先在「模型连接」配置可用端点"
    : !character
      ? "请先导入或选择角色卡"
      : undefined;

  return (
    <div
      data-testid="chat-stage"
      className="flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      {/* Unified quiet chat header: zero-jump classic/live alignment */}
      <StageHeader
        left={
          <div className="flex min-w-0 items-center gap-3">
            {character?.hasAvatar && character.avatarUrl ? (
              <img
                src={character.avatarUrl}
                alt=""
                aria-hidden="true"
                data-testid="chat-header-avatar"
                className="size-8 shrink-0 rounded-[var(--oa-r-ctl)] border border-[var(--oa-line-soft)] object-cover object-top"
              />
            ) : (
              <span
                aria-hidden="true"
                data-testid="chat-header-avatar-fallback"
                className="inline-flex size-8 shrink-0 items-center justify-center rounded-[var(--oa-r-ctl)] border border-[var(--oa-gold-line)]/60 bg-[var(--oa-gold-soft)] text-oa-ctl font-medium text-[var(--oa-gold)]"
              >
                {characterName.trim().slice(0, 1) || "角"}
              </span>
            )}
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h1 className="truncate text-oa-title leading-[1.3] font-semibold tracking-[-0.01em] text-[var(--oa-ink-1)]">
                  {sessionDetail
                    ? dedupeSessionTitle(sessionDetail.session.title) ||
                      characterName
                    : characterName}
                </h1>
                {sessionDetail && sessionDetail.session.loopCount > 0 ? (
                  <span className="oa-tnum shrink-0 rounded-full border border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] px-2.5 py-0.5 text-oa-meta text-[var(--oa-gold)]">
                    轮回 {String(sessionDetail.session.loopCount)}
                  </span>
                ) : null}
                {pendingExtractionCount > 0 ? (
                  <span
                    data-testid="extraction-indicator"
                    className="hidden items-center gap-1 text-oa-meta text-[var(--oa-cyan)] md:inline-flex"
                  >
                    <span
                      aria-hidden="true"
                      className="oa-pulse-dot size-1.5 rounded-full bg-[var(--oa-cyan)]"
                    />
                    <span>沉淀记忆</span>
                  </span>
                ) : null}
              </div>
              <button
                type="button"
                data-testid="chat-persona-trigger"
                onClick={onOpenPersonaPicker}
                className="mt-0.5 inline-flex max-w-full items-center gap-0.5 text-oa-ctl leading-[1.35] text-[var(--oa-ink-3)] transition-colors duration-[140ms] hover:text-[var(--oa-gold)]"
              >
                <span className="truncate">
                  {sessionArchiveLabel ? `${sessionArchiveLabel} · ` : ""}扮演{" "}
                  {personaName}
                </span>
                <ArrowUpRight className="size-3.5 shrink-0" aria-hidden="true" />
              </button>
            </div>
          </div>
        }
        right={
          <div
            data-testid="chat-header-controls"
            className="flex shrink-0 items-center gap-1.5"
          >
            {/* Fixed-width reasoning depth quick button (0px shift across labels; collapses into overflow menu <768px) */}
            {reasoningDisabled ? (
              <ActionTooltip
                disabled
                disabledReason={reasoningDisabledReason}
                aria-label={`${REASONING_EFFORT_TITLE}：${reasoningLabel}`}
                data-testid="chat-reasoning-pill"
                className={reasoningPillClass}
              >
                <Gauge
                  className="size-3.5 shrink-0 text-[var(--oa-ink-3)]"
                  aria-hidden="true"
                />
                <span className="inline-block w-[4em] truncate text-left">
                  {reasoningLabel}
                </span>
              </ActionTooltip>
            ) : (
              <Menu.Root>
                <Menu.Trigger
                  data-testid="chat-reasoning-pill"
                  title={REASONING_EFFORT_TITLE}
                  aria-label={`${REASONING_EFFORT_TITLE}：${reasoningLabel}`}
                  className={reasoningPillClass}
                >
                  <Gauge
                    className={`size-3.5 shrink-0 ${
                      hasReasoningOverride
                        ? "text-[var(--oa-gold)]"
                        : "text-[var(--oa-ink-3)]"
                    }`}
                    aria-hidden="true"
                  />
                  <span className="inline-block w-[4em] truncate text-left">
                    {reasoningLabel}
                  </span>
                </Menu.Trigger>
                <Menu.Portal>
                  <Menu.Positioner
                    side="bottom"
                    align="end"
                    sideOffset={6}
                    className="z-[var(--oa-z-popover)]"
                  >
                    <Menu.Popup className="oa-menu-popup min-w-[148px] rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-1.5 text-oa-ctl text-[var(--oa-ink-2)] shadow-[var(--oa-shadow-float)] focus:outline-none focus-visible:outline-none">
                      <div className="px-2.5 py-1 text-oa-micro text-[var(--oa-ink-3)]">
                        {REASONING_EFFORT_TITLE}
                      </div>
                      {REASONING_EFFORT_PILL_OPTIONS.map((opt) => {
                        const isSelected =
                          (currentReasoningEffort ?? null) === opt.value;
                        return (
                          <Menu.Item
                            key={opt.key}
                            data-testid={`reasoning-option-${opt.key}`}
                            aria-checked={isSelected}
                            onClick={() => {
                              onChangeReasoningEffort?.(opt.value);
                            }}
                            className="flex cursor-pointer items-center justify-between gap-3 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
                          >
                            <span
                              className={
                                isSelected
                                  ? "font-medium text-[var(--oa-gold)]"
                                  : undefined
                              }
                            >
                              {opt.label}
                            </span>
                            {isSelected ? (
                              <Check
                                className="size-3.5 shrink-0 text-[var(--oa-gold)]"
                                aria-hidden="true"
                              />
                            ) : (
                              <span className="size-3.5 shrink-0" aria-hidden="true" />
                            )}
                          </Menu.Item>
                        );
                      })}
                    </Menu.Popup>
                  </Menu.Positioner>
                </Menu.Portal>
              </Menu.Root>
            )}

            {/* Fixed-width retrieval arm quick button (0px shift across labels; collapses into overflow menu <768px) */}
            {retrievalDisabled ? (
              <ActionTooltip
                disabled
                disabledReason={retrievalDisabledReason}
                aria-label={`${TOOL_RETRIEVAL_ARM_TITLE}：${retrievalLabel}`}
                data-testid="chat-retrieval-pill"
                className={retrievalPillClass}
              >
                <ScanSearch
                  className="size-3.5 shrink-0 text-[var(--oa-ink-3)]"
                  aria-hidden="true"
                />
                <span className="inline-block w-[4em] truncate text-left">
                  {retrievalLabel}
                </span>
              </ActionTooltip>
            ) : (
              <Menu.Root>
                <Menu.Trigger
                  data-testid="chat-retrieval-pill"
                  title={TOOL_RETRIEVAL_ARM_TITLE}
                  aria-label={`${TOOL_RETRIEVAL_ARM_TITLE}：${retrievalLabel}`}
                  className={retrievalPillClass}
                >
                  <ScanSearch
                    className={`size-3.5 shrink-0 ${
                      hasRetrievalOverride
                        ? "text-[var(--oa-gold)]"
                        : "text-[var(--oa-ink-3)]"
                    }`}
                    aria-hidden="true"
                  />
                  <span className="inline-block w-[4em] truncate text-left">
                    {retrievalLabel}
                  </span>
                </Menu.Trigger>
                <Menu.Portal>
                  <Menu.Positioner
                    side="bottom"
                    align="end"
                    sideOffset={6}
                    className="z-[var(--oa-z-popover)]"
                  >
                    <Menu.Popup className="oa-menu-popup min-w-[168px] rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-1.5 text-oa-ctl text-[var(--oa-ink-2)] shadow-[var(--oa-shadow-float)] focus:outline-none focus-visible:outline-none">
                      <div className="px-2.5 py-1 text-oa-micro text-[var(--oa-ink-3)]">
                        {TOOL_RETRIEVAL_ARM_TITLE}
                      </div>
                      {TOOL_RETRIEVAL_ARM_PILL_OPTIONS.map((opt) => {
                        const isSelected =
                          (currentRetrievalArm ?? null) === opt.value;
                        return (
                          <Menu.Item
                            key={opt.key}
                            data-testid={`retrieval-option-${opt.key}`}
                            aria-checked={isSelected}
                            onClick={() => {
                              onChangeToolRetrievalArm?.(opt.value);
                            }}
                            className="flex cursor-pointer items-center justify-between gap-3 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
                          >
                            <span
                              className={
                                isSelected
                                  ? "font-medium text-[var(--oa-gold)]"
                                  : undefined
                              }
                            >
                              {opt.label}
                            </span>
                            {isSelected ? (
                              <Check
                                className="size-3.5 shrink-0 text-[var(--oa-gold)]"
                                aria-hidden="true"
                              />
                            ) : (
                              <span
                                className="size-3.5 shrink-0"
                                aria-hidden="true"
                              />
                            )}
                          </Menu.Item>
                        );
                      })}
                    </Menu.Popup>
                  </Menu.Positioner>
                </Menu.Portal>
              </Menu.Root>
            )}

            <span
              aria-hidden="true"
              className="mx-0.5 hidden h-3.5 w-px shrink-0 bg-[var(--oa-axis)] sm:inline-block"
            />

            {/* Margin notes toggle — always unlocked */}
            <ActionTooltip
              tooltip={showMarginNotes ? "隐藏内联视差边注" : "显示内联视差边注"}
              aria-pressed={showMarginNotes}
              data-testid="chat-margin-notes-toggle"
              onClick={onToggleMarginNotes}
              className={`hidden h-8 shrink-0 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2.5 text-oa-ctl transition-[background-color,color] duration-[140ms] sm:inline-flex ${
                showMarginNotes
                  ? "bg-[var(--oa-fill-soft)] text-[var(--oa-ink-1)] hover:bg-[var(--oa-fill)]"
                  : "text-[var(--oa-ink-2)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
              }`}
            >
              <EclipseGlyph
                phase="belief"
                className={`size-3.5 shrink-0 ${
                  showMarginNotes
                    ? "text-[var(--oa-gold)]"
                    : "text-[var(--oa-ink-3)]"
                }`}
              />
              <span>边注</span>
            </ActionTooltip>

            <button
              type="button"
              data-testid="chat-context-btn"
              onClick={onOpenContext}
              className="hidden h-8 shrink-0 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2.5 text-oa-ctl text-[var(--oa-ink-2)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] md:inline-flex"
            >
              <SlidersHorizontal
                className="size-3.5 shrink-0 text-[var(--oa-ink-3)]"
                aria-hidden="true"
              />
              <span>上下文</span>
            </button>

            {/* Priority+ overflow menu for controls collapsed below 768px */}
            <Menu.Root>
              <Menu.Trigger
                data-testid="chat-header-overflow-btn"
                aria-label="更多对话操作"
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-[var(--oa-r-ctl)] text-[var(--oa-ink-2)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] md:hidden [@media(hover:none)]:size-10"
              >
                <MoreHorizontal className="size-4" aria-hidden="true" />
              </Menu.Trigger>
              <Menu.Portal>
                <Menu.Positioner
                  side="bottom"
                  align="end"
                  sideOffset={6}
                  className="z-[var(--oa-z-popover)]"
                >
                  <Menu.Popup className="oa-menu-popup min-w-[184px] rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-1.5 text-oa-ctl text-[var(--oa-ink-2)] shadow-[var(--oa-shadow-float)] focus:outline-none focus-visible:outline-none">
                    <div className="flex items-center justify-between gap-2 px-2.5 py-1 text-oa-micro text-[var(--oa-ink-3)]">
                      <span>{REASONING_EFFORT_TITLE}</span>
                      <span>{reasoningLabel}</span>
                    </div>
                    {reasoningDisabled ? (
                      <p className="px-2.5 pb-1 text-oa-micro text-[var(--oa-ink-3)]">
                        {isStreaming
                          ? "生成中暂不可调整"
                          : isUpdatingReasoningEffort
                            ? "正在保存…"
                            : "暂不可调整"}
                      </p>
                    ) : null}
                    {REASONING_EFFORT_PILL_OPTIONS.map((opt) => {
                      const isSelected =
                        (currentReasoningEffort ?? null) === opt.value;
                      return (
                        <Menu.Item
                          key={opt.key}
                          disabled={reasoningDisabled}
                          data-testid={`overflow-reasoning-${opt.key}`}
                          onClick={() => {
                            onChangeReasoningEffort?.(opt.value);
                          }}
                          className="flex cursor-pointer items-center justify-between gap-3 rounded-[10px] px-2.5 py-1.5 outline-none data-[disabled]:cursor-not-allowed data-[disabled]:opacity-45 data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
                        >
                          <span
                            className={
                              isSelected
                                ? "font-medium text-[var(--oa-gold)]"
                                : undefined
                            }
                          >
                            {opt.label}
                          </span>
                          {isSelected ? (
                            <Check
                              className="size-3.5 shrink-0 text-[var(--oa-gold)]"
                              aria-hidden="true"
                            />
                          ) : null}
                        </Menu.Item>
                      );
                    })}
                    <Menu.Separator className="my-1.5 h-px bg-[var(--oa-rule)]" />
                    <div className="flex items-center justify-between gap-2 px-2.5 py-1 text-oa-micro text-[var(--oa-ink-3)]">
                      <span>{TOOL_RETRIEVAL_ARM_TITLE}</span>
                      <span>{retrievalLabel}</span>
                    </div>
                    {TOOL_RETRIEVAL_ARM_PILL_OPTIONS.map((opt) => {
                      const isSelected =
                        (currentRetrievalArm ?? null) === opt.value;
                      return (
                        <Menu.Item
                          key={opt.key}
                          disabled={retrievalDisabled}
                          data-testid={`overflow-retrieval-${opt.key}`}
                          onClick={() => {
                            onChangeToolRetrievalArm?.(opt.value);
                          }}
                          className="flex cursor-pointer items-center justify-between gap-3 rounded-[10px] px-2.5 py-1.5 outline-none data-[disabled]:cursor-not-allowed data-[disabled]:opacity-45 data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
                        >
                          <span
                            className={
                              isSelected
                                ? "font-medium text-[var(--oa-gold)]"
                                : undefined
                            }
                          >
                            {opt.label}
                          </span>
                          {isSelected ? (
                            <Check
                              className="size-3.5 shrink-0 text-[var(--oa-gold)]"
                              aria-hidden="true"
                            />
                          ) : null}
                        </Menu.Item>
                      );
                    })}
                    <Menu.Separator className="my-1.5 h-px bg-[var(--oa-rule)]" />
                    <Menu.Item
                      data-testid="overflow-margin-notes-toggle"
                      onClick={onToggleMarginNotes}
                      className="flex cursor-pointer items-center justify-between gap-3 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)] sm:hidden"
                    >
                      <span>{showMarginNotes ? "隐藏记忆边注" : "显示记忆边注"}</span>
                    </Menu.Item>
                    <Menu.Item
                      data-testid="overflow-context-btn"
                      onClick={onOpenContext}
                      className="flex cursor-pointer items-center justify-between gap-3 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
                    >
                      <span>上下文与参数</span>
                    </Menu.Item>
                  </Menu.Popup>
                </Menu.Positioner>
              </Menu.Portal>
            </Menu.Root>
          </div>
        }
      />

      {/* Reading timeline scroll surface */}
      {/* Scrollable reading river with symmetric 24px top fade beneath header */}
      <div
        ref={scrubberHostRef}
        className="oa-chat-scrubber-host relative flex min-h-0 flex-1 flex-col overflow-hidden"
      >
        {!isInitialLoading && !isError ? (
          <TurnScrubber
            key={sessionId ?? "none"}
            turns={scrubberTurns}
            scrollContainerRef={scrollRef}
            serverOffsetMs={serverOffsetMs}
            onJumpToTurn={handleJumpToScrubberTurn}
            onMeridianActiveChange={handleMeridianActiveChange}
          />
        ) : null}
        <div
          aria-hidden="true"
          data-testid="chat-top-fade"
          className="oa-top-fade pointer-events-none absolute inset-x-0 top-0 z-[var(--oa-z-fade)] h-6"
        />
        <div
          ref={scrollRef}
          data-testid="chat-scroll-container"
          onWheel={handleWheel}
          onTouchStart={handleTouchStart}
          onTouchMove={handleTouchMove}
          onScroll={handleScroll}
          className="relative min-h-0 flex-1 overflow-y-auto px-5 pt-5 pb-10 sm:px-8"
        >
        <div
          ref={timelineColRef}
          key={sessionId ?? "none"}
          data-testid="chat-timeline-column"
          className="oa-optical-col oa-col oa-stage-enter relative min-h-full"
        >
          {!isInitialLoading &&
          !isError &&
          (ancestry.length > 0 || showOverlayRow) ? (
            <div
              aria-hidden="true"
              data-testid="meridian-spine"
              className="oa-meridian-spine pointer-events-none absolute top-[12px] bottom-[-40px] left-[13.5px] w-px bg-[var(--oa-axis)]"
            />
          ) : null}
          {isInitialLoading ? (
            <div className="space-y-6 py-4" aria-label="正在加载对话">
              <div className="space-y-2.5">
                <DelayedSkeleton className="h-3.5 w-24" />
                <DelayedSkeleton className="h-4 w-11/12" />
                <DelayedSkeleton className="h-4 w-4/5" />
              </div>
              <div className="space-y-2.5">
                <DelayedSkeleton className="h-3.5 w-20" />
                <DelayedSkeleton className="h-4 w-5/6" />
                <DelayedSkeleton className="h-4 w-2/3" />
              </div>
            </div>
          ) : isError ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-1)]">
                加载对话内容失败
              </p>
              {errorMessage ? (
                <p className="mt-1 text-oa-meta text-[var(--oa-ink-3)]">
                  {errorMessage}
                </p>
              ) : null}
              <div className="mt-4">
                <OaButton variant="secondary" size="sm" onClick={onRetryLoad}>
                  重试
                </OaButton>
              </div>
            </div>
          ) : ancestry.length === 0 && !showOverlayRow ? (
            <div className="py-16 text-center text-oa-ctl text-[var(--oa-ink-3)]">
              在下方输入第一句台词或行动，故事将由此展开。
            </div>
          ) : (
            <div>
              {timelinePlan.visibleNodes.map((node, idx) => {
                const isContinueTarget =
                  timelinePlan.continueTargetNodeId === node.id;
                const isLastNode =
                  idx === timelinePlan.visibleNodes.length - 1 &&
                  !showOverlayRow;
                return (
                  <TurnRow
                    key={node.id}
                    node={node}
                    turnNumber={idx + 1}
                    isFirst={idx === 0}
                    isLast={isLastNode}
                    isActiveLeaf={isLastNode}
                    isFlashing={effectiveFlashNodeId === node.id}
                    showMarginNotes={showMarginNotes}
                    isStreamingSession={Boolean(isStreaming)}
                    continuingDelta={
                      isContinueTarget ? streamEntry?.content : undefined
                    }
                    continuingThinking={
                      isContinueTarget ? streamEntry?.thinking : undefined
                    }
                    continuingAborted={
                      isContinueTarget ? timelinePlan.continueAborted : false
                    }
                    onDismissAborted={
                      isContinueTarget ? onDismissAborted : undefined
                    }
                    characterName={characterName}
                    personaName={personaName}
                    greetingCount={greetingCount}
                    linkedMemories={memoriesByNodeId.get(node.id) ?? EMPTY_MEMORIES}
                    siblingPreviews={siblingPreviews}
                    serverOffsetMs={serverOffsetMs}
                    onSwipe={handleSwipe}
                    onContinue={handleContinue}
                    onEdit={onEditNode}
                    onToggleStar={onToggleStar}
                    onSelectBranch={onSelectBranch}
                    onSwitchGreeting={onSwitchGreeting}
                    onFork={onForkFromNode}
                    onRequestLoopFork={handleRequestLoopFork}
                    onRequestDelete={handleRequestDelete}
                    onOpenContextParams={onOpenContext}
                    pinnedLoreIdSet={pinnedLoreIdSet}
                    mutedLoreIdSet={mutedLoreIdSet}
                    busyLoreIdSet={busyLoreEntryIds}
                    onToggleLorePin={onToggleLorePin}
                    onToggleLoreMute={onToggleLoreMute}
                    onJumpToSourceNode={onJumpToSourceNode}
                    onEditMemory={onEditMemory}
                  />
                );
              })}

              {/* Optimistic user message while turn SSE has not yet refetched */}
              {showOptimisticUser && streamEntry?.optimisticUserText ? (
                <article
                  data-testid="optimistic-user-row"
                  className="relative grid grid-cols-[28px_minmax(0,1fr)] gap-x-4 pb-8"
                >
                  <div
                    className="oa-turn-meridian-node relative flex justify-center pt-[3px]"
                    aria-hidden="true"
                  >
                    <span className="relative z-[var(--oa-z-base)] mt-[6px] size-[6px] rounded-full bg-[var(--oa-ink-3)] ring-[3px] ring-[var(--oa-canvas)]" />
                  </div>
                  <div className="min-w-0 -mx-3 -my-2 rounded-[var(--oa-r-card)] bg-[var(--oa-user-turn)] px-4 py-3">
                    <div className="mb-1.5 flex items-center gap-2">
                      <span className="text-oa-body font-medium text-[var(--oa-ink-2)]">
                        {personaName}
                      </span>
                      <span className="text-oa-meta text-[var(--oa-ink-3)]">
                        刚刚
                      </span>
                    </div>
                    <SafeRpMarkdown
                      content={expandNameMacros(
                        streamEntry.optimisticUserText,
                        characterName,
                        personaName,
                      )}
                    />
                  </div>
                </article>
              ) : null}

              {/* Active streaming or retained aborted partial assistant row */}
              {showOverlayRow && streamEntry ? (
                <article
                  data-testid={
                    streamEntry.status === "aborted"
                      ? "aborted-stream-row"
                      : "active-stream-row"
                  }
                  className="relative grid grid-cols-[28px_minmax(0,1fr)] gap-x-4 pb-4"
                >
                  <div
                    className="oa-turn-meridian-node relative flex justify-center pt-[3px]"
                    aria-hidden="true"
                  >
                    <span
                      className={`relative z-[var(--oa-z-base)] flex size-[18px] items-center justify-center rounded-full bg-[var(--oa-canvas)] ${
                        streamEntry.status === "streaming"
                          ? "text-[var(--oa-cyan)]"
                          : "text-[var(--oa-gold)]"
                      }`}
                    >
                      <MeridianReticle className="size-[18px]" />
                    </span>
                  </div>

                  <div className="min-w-0">
                    <div className="mb-1.5 flex items-center gap-2">
                      <span className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                        {characterName}
                      </span>
                      {streamEntry.status === "streaming" ? (
                        <span className="inline-flex items-center gap-1.5 text-oa-meta text-[var(--oa-ink-3)]">
                          <span
                            aria-hidden="true"
                            className="oa-pulse-dot size-[5px] rounded-full bg-[var(--oa-cyan)]"
                          />
                          <span>
                            {streamEntry.activeToolLabel ??
                              (streamEntry.content.length > 0
                                ? streamEntry.kind === "swipe"
                                  ? "重掷中"
                                  : "演绎中"
                                : streamEntry.thinking.length > 0
                                  ? "思考中…"
                                  : streamEntry.kind === "swipe"
                                    ? "重掷中…"
                                    : "连接中…")}
                          </span>
                        </span>
                      ) : (
                        <span
                          data-testid="stream-aborted-label"
                          className="text-oa-meta text-[var(--oa-warn)]"
                        >
                          · 已中止
                        </span>
                      )}
                    </div>

                    {streamEntry.liveLookupSteps &&
                    streamEntry.liveLookupSteps.length > 0 ? (
                      <Collapsible.Root
                        open={liveLookupOpen}
                        onOpenChange={setLiveLookupOpen}
                        className="mb-2"
                      >
                        <Collapsible.Trigger
                          data-testid="live-lookup-capsule"
                          className="inline-flex items-center gap-1.5 py-0.5 text-oa-meta text-[var(--oa-ink-3)] transition-colors duration-[140ms] hover:text-[var(--oa-ink-1)]"
                        >
                          <ChevronRight
                            aria-hidden="true"
                            className={`size-3 transition-transform duration-[140ms] ${
                              liveLookupOpen ? "rotate-90" : "rotate-0"
                            }`}
                          />
                          <BookOpen className="size-3" aria-hidden="true" />
                          <span className="oa-tnum">
                            查阅记录 · {String(streamEntry.liveLookupSteps.length)}{" "}
                            项
                          </span>
                        </Collapsible.Trigger>
                        <Collapsible.Panel className="oa-collapsible-panel mt-1.5 space-y-1.5 border-l border-[var(--oa-axis)] py-1 pl-3.5 text-oa-meta text-[var(--oa-ink-3)]">
                          {streamEntry.liveLookupSteps.map((step) => (
                            <div
                              key={step.callId}
                              className="flex flex-wrap items-baseline gap-x-2 gap-y-0.5"
                            >
                              <span className="font-medium text-[var(--oa-ink-2)]">
                                {step.categoryLabel}
                              </span>
                              {step.query ? (
                                <span className="truncate">「{step.query}」</span>
                              ) : null}
                              <span className="text-oa-micro text-[var(--oa-ink-3)]">
                                {step.done
                                  ? (step.summary ?? "查阅完成")
                                  : step.streamingLabel}
                              </span>
                            </div>
                          ))}
                        </Collapsible.Panel>
                      </Collapsible.Root>
                    ) : null}

                    {streamEntry.sceneBrief || streamEntry.thinking ? (
                      <Collapsible.Root
                        open={liveTraceOpen}
                        onOpenChange={setLiveTraceOpen}
                        className="mb-2"
                      >
                        <Collapsible.Trigger className="inline-flex items-center gap-1.5 py-0.5 text-oa-meta text-[var(--oa-ink-3)] transition-colors duration-[140ms] hover:text-[var(--oa-ink-1)]">
                          <ChevronRight
                            aria-hidden="true"
                            className={`size-3 transition-transform duration-[140ms] ${
                              liveTraceOpen ? "rotate-90" : "rotate-0"
                            }`}
                          />
                          <span>
                            {streamEntry.sceneBrief && streamEntry.thinking
                              ? "幕后推演 · 思考过程"
                              : streamEntry.sceneBrief
                                ? "幕后推演"
                                : "思考过程"}
                          </span>
                          {streamEntry.usedPrewarmedBrief ? (
                            <span className="opacity-75">· 已预热</span>
                          ) : null}
                        </Collapsible.Trigger>
                        <Collapsible.Panel className="oa-collapsible-panel mt-1.5 space-y-2 border-l border-[var(--oa-axis)] py-1 pl-3.5 text-oa-ctl leading-[1.8] whitespace-pre-wrap text-[var(--oa-ink-3)]">
                          {streamEntry.sceneBrief ? (
                            <div>{streamEntry.sceneBrief}</div>
                          ) : null}
                          {streamEntry.thinking ? (
                            <div>{streamEntry.thinking}</div>
                          ) : null}
                        </Collapsible.Panel>
                      </Collapsible.Root>
                    ) : null}

                    {streamEntry.content.length > 0 ? (
                      <SafeRpMarkdown
                        content={expandNameMacros(
                          streamEntry.content,
                          characterName,
                          personaName,
                        )}
                      />
                    ) : streamEntry.status === "streaming" ? (
                      <p className="text-oa-ctl text-[var(--oa-ink-3)]">…</p>
                    ) : null}

                    {streamEntry.status === "aborted" ? (
                      <div className="mt-2.5 flex items-center gap-1.5">
                        {ancestry[ancestry.length - 1] ? (
                          <OaButton
                            variant="ghost"
                            size="sm"
                            onClick={() => {
                              const target =
                                streamEntry.targetNodeId ??
                                ancestry[ancestry.length - 1]?.id;
                              if (target) {
                                handleSwipe(target);
                              }
                            }}
                          >
                            <RotateCcw className="size-3.5" aria-hidden="true" />
                            <span>重掷</span>
                          </OaButton>
                        ) : null}
                        <OaButton
                          variant="ghost"
                          size="sm"
                          onClick={onDismissAborted}
                        >
                          <X className="size-3.5" aria-hidden="true" />
                          <span>收起草稿</span>
                        </OaButton>
                      </div>
                    ) : null}
                  </div>
                </article>
              ) : null}

              {timelinePlan.hiddenFollowingCount > 0 ? (
                <div
                  data-testid="swipe-collapsed-downstream"
                  className="grid grid-cols-[28px_minmax(0,1fr)] gap-x-4 pb-6"
                >
                  <div
                    className="oa-turn-meridian-node relative flex justify-center"
                    aria-hidden="true"
                  >
                    <span className="mt-2 size-1.5 rounded-full bg-[var(--oa-axis)] ring-[3px] ring-[var(--oa-canvas)]" />
                  </div>
                  <p className="text-oa-meta text-[var(--oa-ink-3)]">
                    原后续 {String(timelinePlan.hiddenFollowingCount)}{" "}
                    条消息保留在旧分支中，完成后可通过分支星点切回
                  </p>
                </div>
              ) : null}
            </div>
          )}
        </div>
      </div>
      </div>

      {/* Floating scroll-to-bottom pill centered just above the composer dock */}
      {showScrollBottom ? (
        <div className="pointer-events-none relative z-[var(--oa-z-float)] h-0 px-4 sm:px-8">
          <div className="oa-optical-col oa-col flex justify-center">
            <button
              type="button"
              data-testid="scroll-to-bottom-pill"
              onClick={() => scrollToBottom(true)}
              className="pointer-events-auto -translate-y-9 inline-flex items-center gap-1.5 rounded-full border border-[var(--oa-line)] bg-[var(--oa-lift)] px-3.5 py-1 text-oa-meta text-[var(--oa-ink-1)] shadow-[var(--oa-shadow-float)] transition-[border-color,color,transform] duration-[140ms] hover:border-[var(--oa-gold-line)] hover:text-[var(--oa-gold)] active:scale-[0.97]"
            >
              <ArrowDown className="size-3.5" aria-hidden="true" />
              <span>{isStreaming ? "正在生成 · 回到底部" : "回到底部"}</span>
            </button>
          </div>
        </div>
      ) : null}

      {/* Bottom elevated composer dock */}
      <ComposerDock
        sessionId={sessionId}
        characterName={characterName}
        isStreaming={Boolean(isStreaming)}
        isAssistStreaming={isAssistStreaming}
        canSend={canSend}
        disabledReason={sendDisabledReason}
        onSend={async (content, note) => {
          autoFollowRef.current = false;
          setShowScrollBottom(false);
          window.requestAnimationFrame(() => {
            const el = scrollRef.current;
            if (!el) {
              return;
            }
            const userRow = el.querySelector<HTMLElement>(
              '[data-testid="optimistic-user-row"]',
            );
            if (userRow && userRow.offsetTop > 0) {
              setScrollTopProgrammatic(el, Math.max(0, userRow.offsetTop - 16), true);
            } else {
              setScrollTopProgrammatic(el, el.scrollHeight, false);
            }
          });
          return onSendTurn(content, note);
        }}
        onStop={onStopTurn}
        onStartAssist={onStartAssist}
        onStopAssist={onStopAssist}
        onDirectorNoteChange={handleDirectorNoteChange}
        onAssistError={(msg) => toast.error("帮写失败", msg)}
      />

      {/* Loop-fork confirmation */}
      <ConfirmDialog
        open={pendingLoop !== null}
        onOpenChange={(open) => {
          if (!open && !confirmBusy) {
            setPendingLoop(null);
          }
        }}
        title="从此轮开启轮回？"
        description={
          pendingLoop
            ? `将创建一个新会话并回退至第 ${String(pendingLoop.turnNumber)} 轮，仅你保留后续记忆，${characterName} 对后续经历不知情。`
            : ""
        }
        confirmLabel="开启轮回"
        cancelLabel="取消"
        busy={confirmBusy}
        testId="loop-fork-dialog"
        onConfirm={async () => {
          if (!pendingLoop || confirmBusy) {
            return;
          }
          setConfirmBusy(true);
          try {
            const ok = await onLoopForkFromNode(pendingLoop.node.id);
            if (ok) {
              setPendingLoop(null);
            }
          } finally {
            setConfirmBusy(false);
          }
        }}
      />

      {/* Delete subtree confirmation */}
      <ConfirmDialog
        open={pendingDelete !== null}
        onOpenChange={(open) => {
          if (!open && !confirmBusy) {
            setPendingDelete(null);
          }
        }}
        title="删除此轮及后续消息？"
        description={
          pendingDelete
            ? `将删除此轮及后续共 ${String(deleteImpact.messageCount)} 条消息${
                deleteImpact.memoryCount > 0
                  ? `与 ${String(deleteImpact.memoryCount)} 条分支记忆`
                  : ""
              }，此操作无法撤销（全局设定不受影响）。`
            : ""
        }
        confirmLabel="确认删除"
        cancelLabel="取消"
        tone="danger"
        busy={confirmBusy}
        testId="delete-subtree-dialog"
        onConfirm={async () => {
          if (!pendingDelete) {
            return;
          }
          setConfirmBusy(true);
          const ok = await onDeleteSubtree(pendingDelete.node.id);
          setConfirmBusy(false);
          if (ok) {
            setPendingDelete(null);
          }
        }}
      />
    </div>
  );
}

const EMPTY_MEMORIES: readonly MemoryItemDto[] = [];
