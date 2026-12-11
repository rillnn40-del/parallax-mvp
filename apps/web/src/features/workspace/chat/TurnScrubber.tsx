import {
  type MemoryItemDto,
  type MessageNodeDto,
  expandNameMacros,
} from "@parallax/shared";
import { Star } from "lucide-react";
import {
  Fragment,
  type KeyboardEvent,
  type PointerEvent,
  type RefObject,
  type WheelEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { formatCalibratedRelativeTime } from "../../../lib/api.ts";
import {
  MeridianWaypoint,
  type MeridianWaypointKind,
} from "../shared/Motifs.tsx";

export const MIN_SCRUBBER_TURNS = 4;
export const MAX_VISIBLE_SCRUBBER_SLOTS = 9;
export const LIVE_STREAM_ANCHOR_ID = "__live_stream__";
const HOVER_INTENT_DELAY_MS = 60;

export interface ScrubberTurnItem {
  /** 1-based turn index for display. */
  readonly turnIndex: number;
  /** Primary node ID scrolled into view on jump (or `LIVE_STREAM_ANCHOR_ID`). */
  readonly anchorNodeId: string;
  /** All message node IDs belonging to this turn pair (for IntersectionObserver mapping). */
  readonly memberNodeIds: readonly string[];
  readonly isGreeting: boolean;
  readonly starred: boolean;
  readonly branchCount: number;
  readonly memoryCount: number;
  readonly timestampMs: number | null;
  readonly previewText: string;
  readonly isStreaming: boolean;
}

export interface BuildScrubberTurnsInput {
  readonly visibleNodes: readonly MessageNodeDto[];
  readonly memoriesByNodeId: ReadonlyMap<string, readonly MemoryItemDto[]>;
  readonly characterName: string;
  readonly personaName: string;
  readonly isStreaming: boolean;
  readonly streamingTargetNodeId: string | null;
  readonly hasLiveOverlayRow: boolean;
  readonly optimisticUserText?: string | null;
}

function cleanTurnPreview(raw: string): string {
  const collapsed = raw
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/[*_`~>]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (collapsed.length <= 40) {
    return collapsed;
  }
  return `${collapsed.slice(0, 40)}…`;
}

/**
 * Groups visible ancestry nodes into logical turn pairs (user + assistant, plus
 * optional opening greeting) for the unified meridian scrubber.
 */
export function buildScrubberTurns({
  visibleNodes,
  memoriesByNodeId,
  characterName,
  personaName,
  isStreaming,
  streamingTargetNodeId,
  hasLiveOverlayRow,
  optimisticUserText,
}: BuildScrubberTurnsInput): readonly ScrubberTurnItem[] {
  interface DraftTurn {
    userNode: MessageNodeDto | null;
    assistantNode: MessageNodeDto | null;
  }

  const drafts: DraftTurn[] = [];
  for (const node of visibleNodes) {
    if (node.role === "user") {
      drafts.push({ userNode: node, assistantNode: null });
    } else {
      const prev = drafts[drafts.length - 1];
      if (prev && prev.userNode !== null && prev.assistantNode === null) {
        prev.assistantNode = node;
      } else {
        drafts.push({ userNode: null, assistantNode: node });
      }
    }
  }

  const items: ScrubberTurnItem[] = drafts.map((draft, index) => {
    const nodes = [draft.userNode, draft.assistantNode].filter(
      (n): n is MessageNodeDto => n !== null,
    );
    const memberNodeIds = nodes.map((n) => n.id);
    const anchorNode = draft.userNode ?? draft.assistantNode;
    const anchorNodeId = anchorNode?.id ?? `turn_${String(index + 1)}`;
    const isGreeting =
      index === 0 && draft.userNode === null && draft.assistantNode !== null;
    const starred = nodes.some((n) => n.starred);
    let branchCount = 1;
    let memoryCount = 0;
    for (const n of nodes) {
      if (n.siblingCount > branchCount) {
        branchCount = n.siblingCount;
      }
      memoryCount += memoriesByNodeId.get(n.id)?.length ?? 0;
    }
    const timestampMs =
      draft.assistantNode?.createdAtMs ?? draft.userNode?.createdAtMs ?? null;
    const previewSource =
      draft.userNode?.content.trim() ||
      draft.assistantNode?.content.trim() ||
      "";
    const previewText =
      previewSource.length > 0
        ? cleanTurnPreview(
            expandNameMacros(previewSource, characterName, personaName),
          )
        : "（空内容）";
    const isTurnStreaming =
      isStreaming &&
      streamingTargetNodeId !== null &&
      memberNodeIds.includes(streamingTargetNodeId);

    return {
      turnIndex: index + 1,
      anchorNodeId,
      memberNodeIds,
      isGreeting,
      starred,
      branchCount,
      memoryCount,
      timestampMs,
      previewText,
      isStreaming: isTurnStreaming,
    };
  });

  if (isStreaming && hasLiveOverlayRow) {
    const alreadyMarked = items.some((item) => item.isStreaming);
    if (!alreadyMarked) {
      const last = items[items.length - 1];
      const lastDraft = drafts[drafts.length - 1];
      if (last && lastDraft && lastDraft.userNode && !lastDraft.assistantNode) {
        items[items.length - 1] = {
          ...last,
          isStreaming: true,
        };
      } else {
        const preview = optimisticUserText?.trim()
          ? cleanTurnPreview(
              expandNameMacros(optimisticUserText, characterName, personaName),
            )
          : `${characterName} 正在生成回复…`;
        items.push({
          turnIndex: items.length + 1,
          anchorNodeId: LIVE_STREAM_ANCHOR_ID,
          memberNodeIds: [],
          isGreeting: false,
          starred: false,
          branchCount: 1,
          memoryCount: 0,
          timestampMs: null,
          previewText: preview,
          isStreaming: true,
        });
      }
    }
  }

  return items;
}

/**
 * Selects at most `maxSlots` (default 9) generously spaced turn indices across the
 * full height of the meridian spine so waypoints never crowd together.
 * Always pins first (opening) and last (latest) turns, centering the middle slots
 * around the active/focused turn.
 */
export function selectSpacedScrubberIndices(
  total: number,
  focusIndex: number,
  maxSlots = MAX_VISIBLE_SCRUBBER_SLOTS,
): readonly number[] {
  if (total <= 0) {
    return [];
  }
  if (total <= maxSlots) {
    return Array.from({ length: total }, (_, idx) => idx);
  }
  const safeMax = Math.max(3, maxSlots);
  const middleSlots = safeMax - 2;
  const clampedFocus = Math.max(0, Math.min(total - 1, focusIndex));
  const half = Math.floor(middleSlots / 2);

  let midStart = Math.max(1, clampedFocus - half);
  let midEnd = midStart + middleSlots - 1;
  if (midEnd >= total - 1) {
    midEnd = total - 2;
    midStart = Math.max(1, midEnd - middleSlots + 1);
  }

  const indices: number[] = [0];
  for (let i = midStart; i <= midEnd; i += 1) {
    indices.push(i);
  }
  indices.push(total - 1);
  return indices;
}

function resolveWaypointKind(
  turn: ScrubberTurnItem,
  isCurrent: boolean,
): MeridianWaypointKind {
  if (turn.isStreaming) {
    return "streaming";
  }
  if (isCurrent) {
    return "active";
  }
  if (turn.starred) {
    return "starred";
  }
  if (turn.branchCount > 1 || turn.memoryCount > 0) {
    return "marked";
  }
  return "plain";
}

export interface TurnScrubberProps {
  readonly turns: readonly ScrubberTurnItem[];
  readonly scrollContainerRef: RefObject<HTMLDivElement | null>;
  readonly serverOffsetMs: number;
  readonly onJumpToTurn: (turn: ScrubberTurnItem) => void;
  readonly onMeridianActiveChange?: (active: boolean) => void;
}

/**
 * Unified hover-morphing astronomical meridian scrubber (`Step U6`).
 * Shares the exact single 28px meridian column with TurnRow:
 * - At rest: keeps prose clear (shows only the visible turns' own waypoints plus
 *   delicate top/bottom horizon rings when offscreen turns exist).
 * - On hover, focus, or pointer scrub: fades out prose waypoints and spreads at most
 *   9 detailed astronomical SVG waypoints cleanly across the full meridian height;
 *   pointer scrubbing across the full axis sweeps linearly through all 1..N turns.
 */
export function TurnScrubber({
  turns,
  scrollContainerRef,
  serverOffsetMs,
  onJumpToTurn,
  onMeridianActiveChange,
}: TurnScrubberProps) {
  const [activeIndex, setActiveIndex] = useState(() =>
    Math.max(0, turns.length - 1),
  );
  const [isHovered, setIsHovered] = useState(false);
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const [focusedIndex, setFocusedIndex] = useState<number | null>(null);
  const [scrubIndex, setScrubIndex] = useState<number | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const trackRef = useRef<HTMLDivElement | null>(null);
  const dotRefs = useRef<Map<number, HTMLButtonElement>>(new Map());
  const hoverIntentTimerRef = useRef<number | null>(null);
  const isPointerScrubbingRef = useRef(false);
  const suppressNextClickRef = useRef(false);
  const visibleNodeRatiosRef = useRef<Map<string, number>>(new Map());

  const clampedActiveIndex =
    turns.length === 0 ? 0 : Math.min(activeIndex, turns.length - 1);

  const previewIndex = scrubIndex ?? hoveredIndex ?? focusedIndex;
  const isMeridianExpanded =
    isHovered || scrubIndex !== null || focusedIndex !== null;

  useEffect(() => {
    onMeridianActiveChange?.(isMeridianExpanded);
    return () => {
      onMeridianActiveChange?.(false);
    };
  }, [isMeridianExpanded, onMeridianActiveChange]);

  useEffect(() => {
    return () => {
      if (hoverIntentTimerRef.current !== null) {
        window.clearTimeout(hoverIntentTimerRef.current);
      }
    };
  }, []);

  // Refresh relative timestamp only when preview card opens.
  useEffect(() => {
    if (previewIndex !== null) {
      setNowMs(Date.now());
    }
  }, [previewIndex]);

  // Map nodeId -> turn index for IntersectionObserver updates.
  const nodeIdToTurnIndex = useMemo(() => {
    const map = new Map<string, number>();
    turns.forEach((turn, idx) => {
      for (const id of turn.memberNodeIds) {
        map.set(id, idx);
      }
    });
    return map;
  }, [turns]);

  // Observe visible turns with a single IntersectionObserver (zero scroll-event setState).
  useEffect(() => {
    if (turns.length < MIN_SCRUBBER_TURNS) {
      return;
    }
    const container = scrollContainerRef.current;
    if (!container || typeof IntersectionObserver === "undefined") {
      return;
    }

    const ratios = visibleNodeRatiosRef.current;
    ratios.clear();

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const el = entry.target as HTMLElement;
          const nodeId = el.dataset.nodeId;
          if (!nodeId) {
            continue;
          }
          if (entry.isIntersecting) {
            ratios.set(nodeId, entry.intersectionRatio || 0.01);
          } else {
            ratios.delete(nodeId);
          }
        }
        if (ratios.size === 0) {
          return;
        }
        let bestIdx = -1;
        let bestScore = -1;
        for (const [nodeId, ratio] of ratios.entries()) {
          const idx = nodeIdToTurnIndex.get(nodeId);
          if (idx === undefined) {
            continue;
          }
          if (ratio > bestScore || (ratio === bestScore && idx > bestIdx)) {
            bestScore = ratio;
            bestIdx = idx;
          }
        }
        if (bestIdx >= 0) {
          setActiveIndex((prev) => (prev === bestIdx ? prev : bestIdx));
        }
      },
      {
        root: container,
        rootMargin: "-22% 0px -42% 0px",
        threshold: [0, 0.25, 0.6],
      },
    );

    for (const el of container.querySelectorAll<HTMLElement>("[data-node-id]")) {
      const id = el.dataset.nodeId;
      if (id && nodeIdToTurnIndex.has(id)) {
        observer.observe(el);
      }
    }

    return () => {
      observer.disconnect();
      ratios.clear();
    };
  }, [nodeIdToTurnIndex, scrollContainerRef, turns.length]);

  const spacedIndices = useMemo(
    () =>
      selectSpacedScrubberIndices(
        turns.length,
        scrubIndex ?? focusedIndex ?? clampedActiveIndex,
      ),
    [clampedActiveIndex, focusedIndex, scrubIndex, turns.length],
  );

  // Linearly map pointer Y across the full meridian height to ALL 1..N turns while scrubbing.
  const resolveTurnIndexFromClientY = useCallback(
    (clientY: number): number | null => {
      const track = trackRef.current;
      if (!track || turns.length === 0) {
        return null;
      }
      const rect = track.getBoundingClientRect();
      if (rect.height <= 0) {
        return 0;
      }
      const ratio = Math.max(
        0,
        Math.min(0.9999, (clientY - rect.top) / rect.height),
      );
      return Math.min(turns.length - 1, Math.floor(ratio * turns.length));
    },
    [turns.length],
  );

  const commitJump = useCallback(
    (index: number) => {
      const target = turns[index];
      if (!target) {
        return;
      }
      setActiveIndex(index);
      onJumpToTurn(target);
    },
    [onJumpToTurn, turns],
  );

  const cancelHoverIntent = () => {
    if (hoverIntentTimerRef.current !== null) {
      window.clearTimeout(hoverIntentTimerRef.current);
      hoverIntentTimerRef.current = null;
    }
  };

  const handleNavMouseEnter = () => {
    cancelHoverIntent();
    hoverIntentTimerRef.current = window.setTimeout(() => {
      hoverIntentTimerRef.current = null;
      setIsHovered(true);
    }, HOVER_INTENT_DELAY_MS);
  };

  const handleNavMouseLeave = () => {
    cancelHoverIntent();
    setIsHovered(false);
    setHoveredIndex(null);
  };

  // Forward wheel events over the 28px meridian strip directly to the timeline scroll surface.
  const handleWheel = (event: WheelEvent<HTMLElement>) => {
    const container = scrollContainerRef.current;
    if (!container) {
      return;
    }
    container.scrollTop += event.deltaY;
  };

  const handleTrackPointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) {
      return;
    }
    cancelHoverIntent();
    setIsHovered(true);
    const idx = resolveTurnIndexFromClientY(event.clientY);
    if (idx === null) {
      return;
    }
    isPointerScrubbingRef.current = true;
    setScrubIndex(idx);
    if (typeof event.currentTarget.setPointerCapture === "function") {
      try {
        event.currentTarget.setPointerCapture(event.pointerId);
      } catch {
        // Ignore capture failures in synthetic pointer environments
      }
    }
  };

  const handleTrackPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (!isPointerScrubbingRef.current) {
      return;
    }
    const idx = resolveTurnIndexFromClientY(event.clientY);
    if (idx !== null) {
      setScrubIndex(idx);
    }
  };

  const handleTrackPointerUp = (event: PointerEvent<HTMLDivElement>) => {
    if (!isPointerScrubbingRef.current) {
      return;
    }
    isPointerScrubbingRef.current = false;
    suppressNextClickRef.current = true;
    const idx = resolveTurnIndexFromClientY(event.clientY) ?? scrubIndex;
    setScrubIndex(null);
    if (idx !== null) {
      commitJump(idx);
    }
    window.requestAnimationFrame(() => {
      suppressNextClickRef.current = false;
    });
  };

  const handleTrackPointerCancel = () => {
    isPointerScrubbingRef.current = false;
    setScrubIndex(null);
  };

  const handleDotKeyDown = (
    event: KeyboardEvent<HTMLButtonElement>,
    globalIndex: number,
  ) => {
    let nextIndex: number | null = null;
    if (event.key === "ArrowDown") {
      nextIndex = Math.min(turns.length - 1, globalIndex + 1);
    } else if (event.key === "ArrowUp") {
      nextIndex = Math.max(0, globalIndex - 1);
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = turns.length - 1;
    }
    if (nextIndex !== null && nextIndex !== globalIndex) {
      event.preventDefault();
      setFocusedIndex(nextIndex);
      window.requestAnimationFrame(() => {
        dotRefs.current.get(nextIndex)?.focus();
      });
    }
  };

  if (turns.length < MIN_SCRUBBER_TURNS) {
    return null;
  }

  const hasTurnsAbove = clampedActiveIndex > 0;
  const hasTurnsBelow = clampedActiveIndex < turns.length - 1;

  const previewTurn =
    previewIndex !== null ? (turns[previewIndex] ?? null) : null;
  const previewTopPercent = (() => {
    if (previewIndex === null) {
      return 50;
    }
    if (scrubIndex !== null && turns.length > 1) {
      return Math.max(
        7,
        Math.min(93, (scrubIndex / (turns.length - 1)) * 100),
      );
    }
    const slotPos = spacedIndices.indexOf(previewIndex);
    if (slotPos >= 0 && spacedIndices.length > 1) {
      return Math.max(
        7,
        Math.min(93, (slotPos / (spacedIndices.length - 1)) * 100),
      );
    }
    return 50;
  })();

  return (
    <nav
      aria-label="对话轮次导航"
      data-testid="turn-scrubber"
      data-expanded={isMeridianExpanded ? "true" : "false"}
      onMouseEnter={handleNavMouseEnter}
      onMouseLeave={handleNavMouseLeave}
      onWheel={handleWheel}
      className="oa-turn-scrubber pointer-events-auto absolute inset-y-0 z-[var(--oa-z-float)] flex w-[28px] flex-col items-center py-5 select-none"
    >
      {/* Delicate resting horizon rings on the single meridian spine when offscreen turns exist */}
      {!isMeridianExpanded && hasTurnsAbove ? (
        <span
          aria-hidden="true"
          data-testid="meridian-horizon-top"
          className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 text-[var(--oa-ink-3)]/70"
        >
          <MeridianWaypoint kind="plain" className="size-[11px]" />
        </span>
      ) : null}
      {!isMeridianExpanded && hasTurnsBelow ? (
        <span
          aria-hidden="true"
          data-testid="meridian-horizon-bottom"
          className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 text-[var(--oa-ink-3)]/70"
        >
          <MeridianWaypoint kind="plain" className="size-[11px]" />
        </span>
      ) : null}

      <div
        ref={trackRef}
        data-testid="turn-scrubber-track"
        onPointerDown={handleTrackPointerDown}
        onPointerMove={handleTrackPointerMove}
        onPointerUp={handleTrackPointerUp}
        onPointerCancel={handleTrackPointerCancel}
        className={`relative flex h-full w-full flex-col items-center justify-between py-2 transition-opacity duration-[150ms] ease-[var(--motion-ease-default)] ${
          isMeridianExpanded ? "opacity-100" : "opacity-0"
        } ${scrubIndex !== null ? "cursor-grabbing" : ""}`}
      >
        {spacedIndices.map((globalIndex, slotIdx) => {
          const turn = turns[globalIndex];
          if (!turn) {
            return null;
          }
          const prevGlobalIndex =
            slotIdx > 0 ? spacedIndices[slotIdx - 1] : undefined;
          const hasGapAbove =
            prevGlobalIndex !== undefined && globalIndex - prevGlobalIndex > 1;

          const isCurrent =
            scrubIndex !== null
              ? globalIndex === scrubIndex
              : globalIndex === clampedActiveIndex;
          const isPreviewed = globalIndex === previewIndex;
          const kind = resolveWaypointKind(turn, isCurrent);
          const label = turn.isGreeting
            ? "开场"
            : `第 ${String(turn.turnIndex)} 轮`;

          const sizeClass =
            kind === "active"
              ? "size-[20px]"
              : kind === "starred" || kind === "streaming"
                ? "size-[16px]"
                : kind === "marked"
                  ? "size-[14px]"
                  : "size-[12px]";

          const toneClass =
            kind === "streaming"
              ? "text-[var(--oa-cyan)]"
              : kind === "active"
                ? turn.starred
                  ? "text-[var(--oa-gold)]"
                  : "text-[var(--oa-ink-1)]"
                : kind === "starred"
                  ? "text-[var(--oa-gold)]"
                  : isPreviewed
                    ? "text-[var(--oa-ink-1)]"
                    : kind === "marked"
                      ? "text-[var(--oa-ink-2)]"
                      : "text-[var(--oa-ink-3)]";

          return (
            <Fragment key={`${turn.anchorNodeId}:${String(turn.turnIndex)}`}>
              {hasGapAbove ? (
                <span
                  aria-hidden="true"
                  data-testid="turn-scrubber-gap"
                  className="pointer-events-none flex flex-col items-center gap-1 py-0.5"
                >
                  <span className="size-[2px] rounded-full bg-[var(--oa-ink-4)]" />
                  <span className="size-[2px] rounded-full bg-[var(--oa-ink-4)]" />
                </span>
              ) : null}

              <button
                ref={(el) => {
                  if (el) {
                    dotRefs.current.set(globalIndex, el);
                  } else {
                    dotRefs.current.delete(globalIndex);
                  }
                }}
                type="button"
                data-testid={`turn-scrubber-dot-${String(turn.turnIndex)}`}
                data-active={isCurrent ? "true" : undefined}
                data-starred={turn.starred ? "true" : undefined}
                data-streaming={turn.isStreaming ? "true" : undefined}
                aria-current={isCurrent ? "location" : undefined}
                aria-label={`跳转至${label}${turn.starred ? "（已星标）" : ""}`}
                onMouseEnter={() => {
                  cancelHoverIntent();
                  setIsHovered(true);
                  setHoveredIndex(globalIndex);
                }}
                onFocus={() => setFocusedIndex(globalIndex)}
                onBlur={() =>
                  setFocusedIndex((prev) =>
                    prev === globalIndex ? null : prev,
                  )
                }
                onClick={() => {
                  if (suppressNextClickRef.current) {
                    suppressNextClickRef.current = false;
                    return;
                  }
                  commitJump(globalIndex);
                }}
                onKeyDown={(e) => handleDotKeyDown(e, globalIndex)}
                className="relative flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full focus-visible:outline-offset-0"
              >
                <span
                  className={`inline-flex items-center justify-center rounded-full bg-[var(--oa-canvas)] transition-[transform,color] duration-[120ms] ease-[var(--motion-ease-default)] ${toneClass} ${
                    isPreviewed ? "scale-115" : ""
                  }`}
                >
                  <MeridianWaypoint
                    kind={kind}
                    emphasized={isPreviewed}
                    className={sizeClass}
                  />
                </span>
              </button>
            </Fragment>
          );
        })}

        {isMeridianExpanded && previewTurn ? (
          <div
            role="status"
            aria-live="polite"
            data-testid="turn-scrubber-preview"
            style={{ top: `${String(previewTopPercent)}%` }}
            className="pointer-events-none absolute left-9 z-[var(--oa-z-popover)] w-[252px] -translate-y-1/2 rounded-[var(--oa-r-card)] border border-[var(--oa-line)] bg-[var(--oa-lift)] px-3 py-2 text-left shadow-[var(--oa-shadow-float)]"
          >
            <div className="flex items-center justify-between gap-2 text-oa-micro">
              <div className="flex min-w-0 items-center gap-1.5 text-[var(--oa-ink-2)]">
                <span className="oa-tnum font-medium text-[var(--oa-ink-1)]">
                  {previewTurn.isGreeting
                    ? "开场"
                    : `第 ${String(previewTurn.turnIndex)} 轮`}
                </span>
                {previewTurn.starred ? (
                  <Star
                    aria-label="已星标"
                    className="size-3 shrink-0 fill-[var(--oa-gold)] text-[var(--oa-gold)]"
                  />
                ) : null}
                {previewTurn.branchCount > 1 ? (
                  <span className="oa-tnum text-[var(--oa-ink-3)]">
                    · {String(previewTurn.branchCount)} 分支
                  </span>
                ) : null}
                {previewTurn.memoryCount > 0 ? (
                  <span className="oa-tnum text-[var(--oa-ink-3)]">
                    · {String(previewTurn.memoryCount)} 记忆
                  </span>
                ) : null}
              </div>
              {previewTurn.isStreaming ? (
                <span className="shrink-0 text-[var(--oa-cyan)]">生成中</span>
              ) : previewTurn.timestampMs !== null ? (
                <span className="oa-tnum shrink-0 text-[var(--oa-ink-3)]">
                  {formatCalibratedRelativeTime(
                    previewTurn.timestampMs,
                    nowMs,
                    serverOffsetMs,
                  )}
                </span>
              ) : null}
            </div>
            <p className="mt-1 line-clamp-2 text-oa-meta leading-snug text-[var(--oa-ink-2)]">
              {previewTurn.previewText}
            </p>
          </div>
        ) : null}
      </div>
    </nav>
  );
}
