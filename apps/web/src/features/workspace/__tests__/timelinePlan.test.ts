import type { MessageNodeDto } from "@parallax/shared";
import { describe, expect, it } from "vitest";
import type { SessionStreamEntry } from "../hooks/useSessionStreamMap.ts";
import { buildTimelineRenderPlan } from "../chat/timelinePlan.ts";

function makeNode(
  id: string,
  role: "user" | "assistant",
  version = 1,
): MessageNodeDto {
  return {
    id,
    sessionId: "sess_1",
    parentId: null,
    role,
    content: `${role}-${id}`,
    siblingIndex: 0,
    siblingCount: 1,
    siblingIds: [id],
    greetingIndex: null,
    starred: false,
    metadata: {},
    episodeSummary: null,
    memoryExtractedAt: null,
    version,
    createdAtMs: 1_760_000_000_000,
    updatedAtMs: 1_760_000_000_000,
  };
}

function makeStream(
  overrides: Partial<SessionStreamEntry>,
): SessionStreamEntry {
  return {
    sessionId: "sess_1",
    kind: "turn",
    status: "streaming",
    turnId: "turn_1",
    userNodeId: null,
    assistantNodeId: null,
    targetNodeId: null,
    baseTargetVersion: null,
    optimisticUserText: null,
    thinking: "",
    content: "",
    sceneBrief: null,
    usedPrewarmedBrief: false,
    activeToolLabel: null,
    startedAtMs: 1_760_000_000_000,
    ...overrides,
  };
}

describe("buildTimelineRenderPlan", () => {
  const ancestry = [
    makeNode("a1", "assistant"),
    makeNode("u2", "user"),
    makeNode("a2", "assistant"),
    makeNode("u3", "user"),
    makeNode("a3", "assistant"),
  ];

  it("appends optimistic user and streaming overlay for turn, deduplicating userNodeId once persisted", () => {
    const beforeUser = buildTimelineRenderPlan(
      ancestry,
      makeStream({
        kind: "turn",
        userNodeId: "u4",
        optimisticUserText: "hello",
      }),
    );
    expect(beforeUser.visibleNodes).toHaveLength(5);
    expect(beforeUser.overlayInsertIndex).toBe(5);
    expect(beforeUser.showOptimisticUser).toBe(true);

    const afterUser = buildTimelineRenderPlan(
      [...ancestry, makeNode("u4", "user")],
      makeStream({
        kind: "turn",
        userNodeId: "u4",
        optimisticUserText: "hello",
      }),
    );
    expect(afterUser.showOptimisticUser).toBe(false);
    expect(afterUser.overlayInsertIndex).toBe(6);
  });

  it("replaces the last assistant node in place when swiping", () => {
    const plan = buildTimelineRenderPlan(
      ancestry,
      makeStream({ kind: "swipe", targetNodeId: "a3", content: "重掷正文" }),
    );
    expect(plan.visibleNodes.map((n) => n.id)).toEqual(["a1", "u2", "a2", "u3"]);
    expect(plan.overlayInsertIndex).toBe(4);
    expect(plan.hiddenFollowingCount).toBe(0);
  });

  it("replaces a middle assistant node in place and collapses downstream nodes", () => {
    const plan = buildTimelineRenderPlan(
      ancestry,
      makeStream({ kind: "swipe", targetNodeId: "a2", content: "分支重掷" }),
    );
    expect(plan.visibleNodes.map((n) => n.id)).toEqual(["a1", "u2"]);
    expect(plan.overlayInsertIndex).toBe(2);
    expect(plan.hiddenFollowingCount).toBe(2);
  });

  it("places swipe overlay right after a user node and collapses downstream nodes", () => {
    const plan = buildTimelineRenderPlan(
      ancestry,
      makeStream({ kind: "swipe", targetNodeId: "u2" }),
    );
    expect(plan.visibleNodes.map((n) => n.id)).toEqual(["a1", "u2"]);
    expect(plan.overlayInsertIndex).toBe(2);
    expect(plan.hiddenFollowingCount).toBe(3);
  });

  it("suppresses turn and swipe overlays as soon as assistantNodeId appears in ancestry (streaming and aborted)", () => {
    for (const status of ["streaming", "aborted"] as const) {
      const plan = buildTimelineRenderPlan(
        ancestry,
        makeStream({
          kind: "swipe",
          status,
          targetNodeId: "a2",
          assistantNodeId: "a3",
          content: "已落库",
        }),
      );
      expect(plan.overlayInsertIndex).toBeNull();
      expect(plan.visibleNodes).toEqual(ancestry);
    }
  });

  it("restores original node when an aborted swipe has zero tokens", () => {
    const plan = buildTimelineRenderPlan(
      ancestry,
      makeStream({
        kind: "swipe",
        status: "aborted",
        targetNodeId: "a3",
        content: "",
        thinking: "",
      }),
    );
    expect(plan.overlayInsertIndex).toBeNull();
    expect(plan.visibleNodes.map((n) => n.id)).toEqual(
      ancestry.map((n) => n.id),
    );
  });

  it("attaches inline continue until target node version advances past baseTargetVersion", () => {
    const active = buildTimelineRenderPlan(
      ancestry,
      makeStream({
        kind: "continue",
        status: "streaming",
        targetNodeId: "a3",
        baseTargetVersion: 1,
        content: "续写",
      }),
    );
    expect(active.continueTargetNodeId).toBe("a3");
    expect(active.continueAborted).toBe(false);

    const abortedUnpersisted = buildTimelineRenderPlan(
      ancestry,
      makeStream({
        kind: "continue",
        status: "aborted",
        targetNodeId: "a3",
        baseTargetVersion: 1,
        content: "半截续写",
      }),
    );
    expect(abortedUnpersisted.continueTargetNodeId).toBe("a3");
    expect(abortedUnpersisted.continueAborted).toBe(true);

    const persisted = buildTimelineRenderPlan(
      [...ancestry.slice(0, 4), makeNode("a3", "assistant", 2)],
      makeStream({
        kind: "continue",
        status: "streaming",
        targetNodeId: "a3",
        baseTargetVersion: 1,
        content: "续写",
      }),
    );
    expect(persisted.continueTargetNodeId).toBeNull();
  });
});
