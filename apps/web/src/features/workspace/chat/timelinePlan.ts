import type { MessageNodeDto } from "@parallax/shared";
import type { SessionStreamEntry } from "../hooks/useSessionStreamMap.ts";

export interface TimelineRenderPlan {
  readonly visibleNodes: readonly MessageNodeDto[];
  /**
   * Position within `visibleNodes` where the active/aborted assistant overlay
   * renders (`visibleNodes.length` appends at the end). `null` when suppressed.
   */
  readonly overlayInsertIndex: number | null;
  readonly showOptimisticUser: boolean;
  /** Number of downstream nodes collapsed behind an in-place swipe overlay. */
  readonly hiddenFollowingCount: number;
  /** Assistant node receiving inline `continue` deltas, or `null` when inactive/persisted. */
  readonly continueTargetNodeId: string | null;
  readonly continueAborted: boolean;
}

const hasNonEmptyOutput = (entry: SessionStreamEntry): boolean =>
  entry.content.length > 0 || entry.thinking.length > 0;

/**
 * Pure single-source planner arbitrating all chat timeline stream overlays
 * (`turn`, `swipe`, `continue`) so streaming and aborted rows never render
 * duplicate entries once persisted into `ancestry`.
 */
export function buildTimelineRenderPlan(
  ancestry: readonly MessageNodeDto[],
  streamEntry: SessionStreamEntry | null | undefined,
): TimelineRenderPlan {
  const idle: TimelineRenderPlan = {
    visibleNodes: ancestry,
    overlayInsertIndex: null,
    showOptimisticUser: false,
    hiddenFollowingCount: 0,
    continueTargetNodeId: null,
    continueAborted: false,
  };
  if (!streamEntry) {
    return idle;
  }

  if (streamEntry.kind === "continue") {
    if (!streamEntry.targetNodeId) {
      return idle;
    }
    const target = ancestry.find((n) => n.id === streamEntry.targetNodeId);
    if (!target) {
      return idle;
    }
    if (
      streamEntry.baseTargetVersion !== null &&
      streamEntry.baseTargetVersion !== undefined &&
      target.version > streamEntry.baseTargetVersion
    ) {
      return idle;
    }
    if (streamEntry.status === "aborted" && !hasNonEmptyOutput(streamEntry)) {
      return idle;
    }
    return {
      ...idle,
      continueTargetNodeId: target.id,
      continueAborted: streamEntry.status === "aborted",
    };
  }

  // Dedup invariant for both streaming and aborted `turn` / `swipe` overlays.
  if (
    streamEntry.assistantNodeId &&
    ancestry.some((n) => n.id === streamEntry.assistantNodeId)
  ) {
    return idle;
  }

  // Empty aborted overlays yield immediately so the original ancestry/node remains intact.
  if (streamEntry.status === "aborted" && !hasNonEmptyOutput(streamEntry)) {
    return idle;
  }

  if (streamEntry.kind === "swipe") {
    const targetIdx = streamEntry.targetNodeId
      ? ancestry.findIndex((n) => n.id === streamEntry.targetNodeId)
      : -1;
    if (targetIdx >= 0) {
      const target = ancestry[targetIdx];
      const splitIdx = target?.role === "assistant" ? targetIdx : targetIdx + 1;
      return {
        visibleNodes: ancestry.slice(0, splitIdx),
        overlayInsertIndex: splitIdx,
        showOptimisticUser: false,
        hiddenFollowingCount: Math.max(0, ancestry.length - targetIdx - 1),
        continueTargetNodeId: null,
        continueAborted: false,
      };
    }
    return {
      visibleNodes: ancestry,
      overlayInsertIndex: ancestry.length,
      showOptimisticUser: false,
      hiddenFollowingCount: 0,
      continueTargetNodeId: null,
      continueAborted: false,
    };
  }

  const showOptimisticUser = Boolean(
    streamEntry.optimisticUserText &&
      !(
        streamEntry.userNodeId &&
        ancestry.some((n) => n.id === streamEntry.userNodeId)
      ),
  );

  return {
    visibleNodes: ancestry,
    overlayInsertIndex: ancestry.length,
    showOptimisticUser,
    hiddenFollowingCount: 0,
    continueTargetNodeId: null,
    continueAborted: false,
  };
}
