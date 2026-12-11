import {
  type MemoryItemDto,
  type MessageNodeDto,
  expandNameMacros,
} from "@parallax/shared";
import { ChevronDown, ChevronUp, Star } from "lucide-react";
import {
  type RefObject,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { formatCalibratedRelativeTime } from "../../../lib/api.ts";

export const LIVE_STREAM_ANCHOR_ID = "__live_stream__";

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
  if (collapsed.length <= 42) {
    return collapsed;
  }
  return `${collapsed.slice(0, 42)}…`;
}

/**
 * Groups visible ancestry nodes into logical turn pairs (user + assistant, plus
 * optional opening greeting) for the meridian navigation endpoints.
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

export interface TurnScrubberProps {
  readonly turns: readonly ScrubberTurnItem[];
  readonly scrollContainerRef: RefObject<HTMLDivElement | null>;
  readonly serverOffsetMs: number;
  readonly preferLeftPopover?: boolean;
  readonly onJumpToTurn: (turn: ScrubberTurnItem) => void;
}

type EndpointSide = "above" | "below";

/**
 * Top & bottom meridian jump endpoints (`Step U6`).
 * Keeps the reading column beside visible prose 100% clean (prose shows only its
 * own meridian nodes, with zero hover-morphing or multi-dot clutter).
 * Docks at most one crisp astronomical jump node at the top end and one at the
 * bottom end of the extended meridian spine, updating automatically as you scroll:
 * - Click top/bottom endpoint: immediately steps to the previous/next turn.
 * - Hover top/bottom endpoint: reveals a clean jump popover for all turns above/below.
 */
const HOVER_OPEN_DELAY_MS = 140;
const HOVER_CLOSE_DELAY_MS = 120;

export function TurnScrubber({
  turns,
  scrollContainerRef,
  serverOffsetMs,
  preferLeftPopover = false,
  onJumpToTurn,
}: TurnScrubberProps) {
  const [activeIndex, setActiveIndex] = useState(() =>
    Math.max(0, turns.length - 1),
  );
  const [openSide, setOpenSide] = useState<EndpointSide | null>(null);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const openTimerRef = useRef<number | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const visibleNodeRatiosRef = useRef<Map<string, number>>(new Map());

  const clampedActiveIndex =
    turns.length === 0 ? 0 : Math.min(activeIndex, turns.length - 1);

  useEffect(() => {
    return () => {
      if (openTimerRef.current !== null) {
        window.clearTimeout(openTimerRef.current);
      }
      if (closeTimerRef.current !== null) {
        window.clearTimeout(closeTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (openSide !== null) {
      setNowMs(Date.now());
    }
  }, [openSide]);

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

  // Track the currently read turn automatically while scrolling (single observer, zero scroll setState).
  useEffect(() => {
    if (turns.length < 2) {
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

  const cancelPendingOpen = useCallback(() => {
    if (openTimerRef.current !== null) {
      window.clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
  }, []);

  const cancelPendingClose = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const scheduleOpen = useCallback(
    (side: EndpointSide) => {
      cancelPendingClose();
      cancelPendingOpen();
      openTimerRef.current = window.setTimeout(() => {
        openTimerRef.current = null;
        setOpenSide(side);
      }, HOVER_OPEN_DELAY_MS);
    },
    [cancelPendingClose, cancelPendingOpen],
  );

  const scheduleClose = useCallback(() => {
    cancelPendingOpen();
    cancelPendingClose();
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      setOpenSide(null);
    }, HOVER_CLOSE_DELAY_MS);
  }, [cancelPendingClose, cancelPendingOpen]);

  const jumpToIndex = useCallback(
    (index: number) => {
      const target = turns[index];
      if (!target) {
        return;
      }
      cancelPendingOpen();
      cancelPendingClose();
      setOpenSide(null);
      setActiveIndex(index);
      onJumpToTurn(target);
    },
    [cancelPendingClose, cancelPendingOpen, onJumpToTurn, turns],
  );

  const turnsAbove = useMemo(
    () => turns.slice(0, clampedActiveIndex),
    [clampedActiveIndex, turns],
  );
  const turnsAboveNearestFirst = useMemo(
    () => [...turnsAbove].reverse(),
    [turnsAbove],
  );
  const turnsBelow = useMemo(
    () => turns.slice(clampedActiveIndex + 1),
    [clampedActiveIndex, turns],
  );

  // Close popover if its direction runs out of turns after scrolling.
  useEffect(() => {
    if (openSide === "above" && turnsAbove.length === 0) {
      setOpenSide(null);
    } else if (openSide === "below" && turnsBelow.length === 0) {
      setOpenSide(null);
    }
  }, [openSide, turnsAbove.length, turnsBelow.length]);

  if (turns.length < 2) {
    return null;
  }

  const renderTurnMenu = (
    side: EndpointSide,
    list: readonly ScrubberTurnItem[],
  ) => {
    const heading =
      side === "above"
        ? `上文 · ${String(list.length)} 轮`
        : `下文 · ${String(list.length)} 轮`;
    const isTop = side === "above";
    const showQuickExtremeJump = list.length > 4;

    return (
      <div
        role="region"
        aria-label={side === "above" ? "跳转至上文轮次" : "跳转至下文轮次"}
        data-testid={`meridian-popover-${side}`}
        data-popover-side={preferLeftPopover ? "left" : "right"}
        onMouseEnter={() => {
          cancelPendingOpen();
          cancelPendingClose();
          setOpenSide(side);
        }}
        onMouseLeave={scheduleClose}
        className={`pointer-events-auto absolute z-[var(--oa-z-popover)] ${
          preferLeftPopover ? "right-7 pr-1.5" : "left-7 pl-1.5"
        } ${isTop ? "top-0" : "bottom-0"}`}
      >
        <div className="w-[252px] overflow-hidden rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] shadow-[var(--oa-shadow-float)]">
          <div className="flex items-center justify-between gap-2 border-b border-[var(--oa-rule)] px-3 py-2 text-oa-micro text-[var(--oa-ink-3)]">
            <span className="oa-tnum">{heading}</span>
            {showQuickExtremeJump ? (
              <button
                type="button"
                data-testid={
                  isTop ? "meridian-jump-start" : "meridian-jump-latest"
                }
                onClick={() => jumpToIndex(isTop ? 0 : turns.length - 1)}
                className="cursor-pointer text-[var(--oa-ink-3)] transition-colors duration-[120ms] hover:text-[var(--oa-gold)]"
              >
                {isTop ? "直达开场" : "直达最新"}
              </button>
            ) : (
              <span className="oa-tnum">
                第 {String(clampedActiveIndex + 1)} / {String(turns.length)} 轮
              </span>
            )}
          </div>
          <ul className="max-h-[234px] overflow-y-auto p-1.5">
            {list.map((turn) => {
              const globalIdx = turn.turnIndex - 1;
              return (
                <li key={`${turn.anchorNodeId}:${String(turn.turnIndex)}`}>
                  <button
                    type="button"
                    data-testid={`meridian-jump-turn-${String(turn.turnIndex)}`}
                    onClick={() => jumpToIndex(globalIdx)}
                    className="group flex w-full flex-col gap-0.5 rounded-[10px] px-2.5 py-1.5 text-left transition-[background-color,color] duration-[120ms] hover:bg-[var(--oa-fill)]"
                  >
                    <div className="flex items-center justify-between gap-2 text-oa-micro">
                      <span className="inline-flex min-w-0 items-center gap-1.5">
                        <span className="oa-tnum font-medium text-[var(--oa-ink-1)] group-hover:text-[var(--oa-gold)]">
                          {turn.isGreeting
                            ? "开场"
                            : `第 ${String(turn.turnIndex)} 轮`}
                        </span>
                        {turn.starred ? (
                          <Star
                            aria-label="已星标"
                            className="size-3 shrink-0 fill-[var(--oa-gold)] text-[var(--oa-gold)]"
                          />
                        ) : null}
                        {turn.branchCount > 1 ? (
                          <span className="oa-tnum text-[var(--oa-ink-3)]">
                            · {String(turn.branchCount)} 分支
                          </span>
                        ) : null}
                        {turn.memoryCount > 0 ? (
                          <span className="oa-tnum text-[var(--oa-ink-3)]">
                            · {String(turn.memoryCount)} 记忆
                          </span>
                        ) : null}
                      </span>
                      {turn.isStreaming ? (
                        <span className="shrink-0 text-[var(--oa-cyan)]">
                          生成中
                        </span>
                      ) : turn.timestampMs !== null ? (
                        <span className="oa-tnum shrink-0 text-[var(--oa-ink-3)]">
                          {formatCalibratedRelativeTime(
                            turn.timestampMs,
                            nowMs,
                            serverOffsetMs,
                          )}
                        </span>
                      ) : null}
                    </div>
                    <p className="line-clamp-1 text-oa-meta text-[var(--oa-ink-3)] group-hover:text-[var(--oa-ink-2)]">
                      {turn.previewText}
                    </p>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      </div>
    );
  };

  return (
    <nav
      aria-label="子午轴轮次导航"
      data-testid="turn-scrubber"
      className="oa-turn-scrubber pointer-events-none absolute inset-y-0 z-[var(--oa-z-float)] w-[28px] select-none"
    >
      {/* Top extended meridian endpoint (steps to previous turn; hover lists all turns above, nearest-first) */}
      {turnsAbove.length > 0 ? (
        <div
          className="pointer-events-auto absolute top-3 left-0 flex w-[28px] justify-center"
          onMouseEnter={() => {
            if (openSide === "above") {
              cancelPendingClose();
            } else {
              scheduleOpen("above");
            }
          }}
          onMouseLeave={scheduleClose}
          onBlur={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
              cancelPendingOpen();
              setOpenSide((cur) => (cur === "above" ? null : cur));
            }
          }}
        >
          <button
            type="button"
            data-testid="meridian-endpoint-above"
            aria-label={`跳至上一轮（上方共 ${String(turnsAbove.length)} 轮）`}
            onClick={() => jumpToIndex(clampedActiveIndex - 1)}
            onFocus={() => {
              cancelPendingOpen();
              cancelPendingClose();
              setOpenSide("above");
            }}
            className={`inline-flex size-6 cursor-pointer items-center justify-center rounded-full border bg-[var(--oa-canvas)] transition-[border-color,color,transform] duration-[140ms] active:scale-[0.95] ${
              openSide === "above"
                ? "border-[var(--oa-gold-line)] text-[var(--oa-gold)]"
                : "border-[var(--oa-line)] text-[var(--oa-ink-3)] hover:border-[var(--oa-gold-line)] hover:text-[var(--oa-gold)]"
            }`}
          >
            <ChevronUp className="size-3.5" aria-hidden="true" />
          </button>
          {openSide === "above"
            ? renderTurnMenu("above", turnsAboveNearestFirst)
            : null}
        </div>
      ) : null}

      {/* Bottom extended meridian endpoint (steps to next turn; hover lists all turns below, nearest-first) */}
      {turnsBelow.length > 0 ? (
        <div
          className="pointer-events-auto absolute bottom-3 left-0 flex w-[28px] justify-center"
          onMouseEnter={() => {
            if (openSide === "below") {
              cancelPendingClose();
            } else {
              scheduleOpen("below");
            }
          }}
          onMouseLeave={scheduleClose}
          onBlur={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
              cancelPendingOpen();
              setOpenSide((cur) => (cur === "below" ? null : cur));
            }
          }}
        >
          <button
            type="button"
            data-testid="meridian-endpoint-below"
            aria-label={`跳至下一轮（下方共 ${String(turnsBelow.length)} 轮）`}
            onClick={() => jumpToIndex(clampedActiveIndex + 1)}
            onFocus={() => {
              cancelPendingOpen();
              cancelPendingClose();
              setOpenSide("below");
            }}
            className={`inline-flex size-6 cursor-pointer items-center justify-center rounded-full border bg-[var(--oa-canvas)] transition-[border-color,color,transform] duration-[140ms] active:scale-[0.95] ${
              openSide === "below"
                ? "border-[var(--oa-gold-line)] text-[var(--oa-gold)]"
                : "border-[var(--oa-line)] text-[var(--oa-ink-3)] hover:border-[var(--oa-gold-line)] hover:text-[var(--oa-gold)]"
            }`}
          >
            <ChevronDown className="size-3.5" aria-hidden="true" />
          </button>
          {openSide === "below" ? renderTurnMenu("below", turnsBelow) : null}
        </div>
      ) : null}
    </nav>
  );
}
