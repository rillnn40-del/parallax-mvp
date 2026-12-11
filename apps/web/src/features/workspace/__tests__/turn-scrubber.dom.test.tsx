import type {
  CharacterDto,
  MemoryItemDto,
  MessageNodeDto,
  SessionDetailDto,
  SessionSummaryDto,
  UserPersonaDto,
} from "@parallax/shared";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatStage } from "../chat/ChatStage.tsx";
import {
  LIVE_STREAM_ANCHOR_ID,
  MAX_VISIBLE_SCRUBBER_DOTS,
  buildScrubberTurns,
  computeScrubberWindow,
} from "../chat/TurnScrubber.tsx";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";

const NOW = 1_760_000_000_000;
const MINUTE_MS = 60_000;

const CHAR: CharacterDto = {
  id: "char_scrubber",
  name: "若叶睦",
  description: "黄瓜与吉他",
  personality: "",
  scenario: "",
  firstMes: "午后的阳光照进花房。",
  alternateGreetings: [],
  mesExample: "",
  systemPrompt: "",
  postHistoryInstructions: "",
  creatorNotes: "",
  creator: "",
  characterVersion: "1.0",
  specVersion: "v3",
  tags: [],
  hasAvatar: false,
  avatarUrl: null,
  embeddedBookEntryCount: 0,
  embeddedBook: null,
  version: 1,
  createdAtMs: NOW - 10 * MINUTE_MS,
  updatedAtMs: NOW - 10 * MINUTE_MS,
};

const PERSONA: UserPersonaDto = {
  id: "persona_rin",
  name: "Rin",
  description: "吉他手",
  isDefault: true,
  version: 1,
  createdAtMs: NOW - 10 * MINUTE_MS,
  updatedAtMs: NOW - 10 * MINUTE_MS,
};

function makeNode(
  id: string,
  role: "user" | "assistant",
  content: string,
  overrides: Partial<MessageNodeDto> = {},
): MessageNodeDto {
  return {
    id,
    sessionId: "sess_scrub",
    parentId: null,
    role,
    content,
    metadata: {},
    starred: false,
    version: 1,
    createdAtMs: NOW - 5 * MINUTE_MS,
    updatedAtMs: NOW - 5 * MINUTE_MS,
    siblingIndex: 0,
    siblingCount: 1,
    siblingIds: [id],
    greetingIndex: null,
    episodeSummary: null,
    memoryExtractedAt: null,
    ...overrides,
  };
}

function makeMemory(id: string, sourceNodeId: string): MemoryItemDto {
  return {
    id,
    sessionId: "sess_scrub",
    characterId: CHAR.id,
    sourceNodeId,
    category: "episodic",
    epistemicType: "fact",
    holders: ["*"],
    content: "约定明天去排练室。",
    salience: 0.8,
    isGlobal: false,
    isSuperseded: false,
    isLoopCarryover: false,
    embeddingModel: null,
    embeddingDim: null,
    version: 1,
    createdAtMs: NOW - 2 * MINUTE_MS,
    updatedAtMs: NOW - 2 * MINUTE_MS,
  };
}

function makeSessionDetail(ancestry: readonly MessageNodeDto[]): SessionDetailDto {
  const session: SessionSummaryDto = {
    id: "sess_scrub",
    characterId: CHAR.id,
    personaId: PERSONA.id,
    title: CHAR.name,
    activeLeafId: ancestry[ancestry.length - 1]?.id ?? null,
    samplingParams: {},
    loopCount: 0,
    messageCount: ancestry.length,
    version: 1,
    createdAtMs: NOW - 10 * MINUTE_MS,
    updatedAtMs: NOW,
  };
  return {
    session,
    ancestry: [...ancestry],
    activeWorldSnapshot: null,
    sleepPending: false,
    serverNowMs: NOW,
  };
}

function renderChatStageWithAncestry(
  ancestry: readonly MessageNodeDto[],
  memories: readonly MemoryItemDto[] = [],
) {
  return render(
    <AppToastProvider>
      <ActionTooltipProvider>
        <ChatStage
          sessionId="sess_scrub"
          sessionDetail={makeSessionDetail(ancestry)}
          isInitialLoading={false}
          isError={false}
          onRetryLoad={vi.fn()}
          character={CHAR}
          persona={PERSONA}
          hasConnectedProvider
          memories={memories}
          pendingExtractionCount={0}
          serverOffsetMs={0}
          streamEntry={null}
          isAssistStreaming={false}
          showMarginNotes={false}
          onToggleMarginNotes={vi.fn()}
          flashNodeId={null}
          onOpenContext={vi.fn()}
          onOpenPersonaPicker={vi.fn()}
          onSendTurn={vi.fn(async () => ({ ok: true }))}
          onStopTurn={vi.fn()}
          onStartAssist={vi.fn(async () => ({ ok: true }))}
          onStopAssist={vi.fn()}
          onSwipeNode={vi.fn()}
          onContinueNode={vi.fn()}
          onEditNode={vi.fn(async () => true)}
          onToggleStar={vi.fn()}
          onSelectBranch={vi.fn()}
          onSwitchGreeting={vi.fn()}
          onForkFromNode={vi.fn()}
          onLoopForkFromNode={vi.fn(async () => true)}
          onDeleteSubtree={vi.fn(async () => true)}
          onDismissAborted={vi.fn()}
        />
      </ActionTooltipProvider>
    </AppToastProvider>,
  );
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("TurnScrubber pure grouping & sliding window", () => {
  it("pairs user+assistant turns while preserving an opening assistant greeting and aggregates metadata", () => {
    const n0 = makeNode("n0", "assistant", "*花房里很安静。* {{user}}推开了门。");
    const n1 = makeNode("n1", "user", "「早安，{{char}}。」", { starred: true });
    const n2 = makeNode("n2", "assistant", "「……早安。」", {
      siblingCount: 3,
      siblingIds: ["n2", "n2b", "n2c"],
    });
    const n3 = makeNode("n3", "user", "把牛皮纸袋递过去。");
    const n4 = makeNode("n4", "assistant", "她接过袋子点了点头。");

    const memoriesByNodeId = new Map<string, readonly MemoryItemDto[]>([
      ["n2", [makeMemory("m1", "n2"), makeMemory("m2", "n2")]],
    ]);

    const turns = buildScrubberTurns({
      visibleNodes: [n0, n1, n2, n3, n4],
      memoriesByNodeId,
      characterName: CHAR.name,
      personaName: PERSONA.name,
      isStreaming: false,
      streamingTargetNodeId: null,
      hasLiveOverlayRow: false,
    });

    expect(turns.length).toBe(3);
    expect(turns[0]).toMatchObject({
      turnIndex: 1,
      anchorNodeId: "n0",
      isGreeting: true,
      starred: false,
      branchCount: 1,
      memoryCount: 0,
      previewText: "花房里很安静。 Rin推开了门。",
    });
    expect(turns[1]).toMatchObject({
      turnIndex: 2,
      anchorNodeId: "n1",
      memberNodeIds: ["n1", "n2"],
      isGreeting: false,
      starred: true,
      branchCount: 3,
      memoryCount: 2,
      previewText: "「早安，若叶睦。」",
    });
    expect(turns[2]).toMatchObject({
      turnIndex: 3,
      anchorNodeId: "n3",
      memberNodeIds: ["n3", "n4"],
    });
  });

  it("appends a live streaming turn entry for in-flight turns and marks in-place swipe targets", () => {
    const nodes = [
      makeNode("u1", "user", "第一句"),
      makeNode("a1", "assistant", "第一回"),
    ];

    const liveNewTurn = buildScrubberTurns({
      visibleNodes: nodes,
      memoriesByNodeId: new Map(),
      characterName: CHAR.name,
      personaName: PERSONA.name,
      isStreaming: true,
      streamingTargetNodeId: null,
      hasLiveOverlayRow: true,
      optimisticUserText: "刚发出的消息",
    });
    expect(liveNewTurn.length).toBe(2);
    expect(liveNewTurn[1]).toMatchObject({
      anchorNodeId: LIVE_STREAM_ANCHOR_ID,
      isStreaming: true,
      previewText: "刚发出的消息",
    });

    const liveSwipe = buildScrubberTurns({
      visibleNodes: nodes,
      memoriesByNodeId: new Map(),
      characterName: CHAR.name,
      personaName: PERSONA.name,
      isStreaming: true,
      streamingTargetNodeId: "a1",
      hasLiveOverlayRow: true,
    });
    expect(liveSwipe.length).toBe(1);
    expect(liveSwipe[0]?.isStreaming).toBe(true);
  });

  it("keeps sliding window centered at MAX_VISIBLE_SCRUBBER_DOTS for 100+ turn sessions", () => {
    expect(computeScrubberWindow(12, 5)).toEqual({
      start: 0,
      end: 12,
      hasMoreAbove: false,
      hasMoreBelow: false,
    });

    const mid = computeScrubberWindow(80, 40);
    expect(mid.end - mid.start).toBe(MAX_VISIBLE_SCRUBBER_DOTS);
    expect(mid.hasMoreAbove).toBe(true);
    expect(mid.hasMoreBelow).toBe(true);
    expect(mid.start).toBeLessThan(40);
    expect(mid.end).toBeGreaterThan(40);

    const tail = computeScrubberWindow(80, 79);
    expect(tail.end).toBe(80);
    expect(tail.start).toBe(80 - MAX_VISIBLE_SCRUBBER_DOTS);
    expect(tail.hasMoreAbove).toBe(true);
    expect(tail.hasMoreBelow).toBe(false);
  });
});

describe("TurnScrubber DOM integration inside ChatStage", () => {
  it("stays hidden when a conversation has fewer than 4 turns", () => {
    const ancestry = [
      makeNode("g0", "assistant", "开场白"),
      makeNode("u1", "user", "一"),
      makeNode("a1", "assistant", "二"),
      makeNode("u2", "user", "三"),
      makeNode("a2", "assistant", "四"),
    ];
    renderChatStageWithAncestry(ancestry);
    expect(screen.queryByTestId("turn-scrubber")).toBeNull();
  });

  it("renders dots for >= 4 turns, previews metadata on hover, jumps & flashes on click, and supports keyboard navigation", async () => {
    const ancestry = [
      makeNode("g0", "assistant", "午后的花房带着泥土的微湿气息。"),
      makeNode("u1", "user", "「排练室的钥匙带了吗？」", {
        starred: true,
        createdAtMs: NOW - 4 * MINUTE_MS,
      }),
      makeNode("a1", "assistant", "「带了。」", {
        siblingCount: 2,
        siblingIds: ["a1", "a1_b"],
        createdAtMs: NOW - 4 * MINUTE_MS,
      }),
      makeNode("u2", "user", "「那我们走吧。」", {
        createdAtMs: NOW - 3 * MINUTE_MS,
      }),
      makeNode("a2", "assistant", "她背起琴盒跟在身后。", {
        createdAtMs: NOW - 3 * MINUTE_MS,
      }),
      makeNode("u3", "user", "推开排练室门。", {
        createdAtMs: NOW - MINUTE_MS,
      }),
      makeNode("a3", "assistant", "灯还亮着。", {
        createdAtMs: NOW - MINUTE_MS,
      }),
    ];

    const scrollSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollSpy;

    renderChatStageWithAncestry(ancestry, [makeMemory("m_1", "a1")]);

    const scrubber = screen.getByTestId("turn-scrubber");
    expect(scrubber).toBeTruthy();
    expect(screen.getByTestId("turn-scrubber-dot-1")).toBeTruthy();
    const dot2 = screen.getByTestId("turn-scrubber-dot-2");
    expect(dot2.getAttribute("data-starred")).toBe("true");
    expect(screen.getByTestId("turn-scrubber-dot-4")).toBeTruthy();

    // Hovering turn 2 opens preview with turn index, star, branches, memories & summary
    fireEvent.mouseEnter(dot2);
    const preview = screen.getByTestId("turn-scrubber-preview");
    expect(preview.textContent).toContain("第 2 轮");
    expect(preview.textContent).toContain("2 分支");
    expect(preview.textContent).toContain("1 记忆");
    expect(preview.textContent).toContain("排练室的钥匙带了吗");

    // Leaving scrubber hides preview
    fireEvent.mouseLeave(scrubber);
    expect(screen.queryByTestId("turn-scrubber-preview")).toBeNull();

    // Clicking turn 2 jumps to its anchor row, flashes it, and surfaces scroll-to-bottom pill
    fireEvent.click(dot2);
    expect(scrollSpy).toHaveBeenCalledWith(
      expect.objectContaining({ block: "center" }),
    );
    expect(screen.getByTestId("scroll-to-bottom-pill")).toBeTruthy();
    await waitFor(() => {
      expect(screen.getByTestId("turn-row-u1").className).toContain(
        "oa-turn-flash",
      );
    });

    // Keyboard ArrowDown moves focus & preview to turn 3
    dot2.focus();
    fireEvent.keyDown(dot2, { key: "ArrowDown" });
    await waitFor(() => {
      expect(screen.getByTestId("turn-scrubber-preview").textContent).toContain(
        "第 3 轮",
      );
    });
  });

  it("renders a full-height meridian spine, morphs in-place on hover/focus, and forwards wheel scrolling", () => {
    const ancestry = [
      makeNode("g0", "assistant", "开场一"),
      makeNode("u1", "user", "玩家一"),
      makeNode("a1", "assistant", "角色一"),
      makeNode("u2", "user", "玩家二"),
      makeNode("a2", "assistant", "角色二"),
      makeNode("u3", "user", "玩家三"),
      makeNode("a3", "assistant", "角色三"),
    ];
    renderChatStageWithAncestry(ancestry);

    expect(screen.getByTestId("meridian-spine")).toBeTruthy();

    const scrubber = screen.getByTestId("turn-scrubber");
    const host = scrubber.parentElement;
    expect(scrubber.getAttribute("data-expanded")).toBe("false");
    expect(screen.getByTestId("meridian-horizon-top")).toBeTruthy();

    // Hovering a turn dot activates meridian jump mode in-place and hides prose nodes via host dataset
    fireEvent.mouseEnter(screen.getByTestId("turn-scrubber-dot-2"));
    expect(scrubber.getAttribute("data-expanded")).toBe("true");
    expect(host?.dataset.meridianActive).toBe("true");

    // Wheel scrolling over the 28px meridian strip forwards directly to the chat scroll container
    const scrollEl = screen.getByTestId("chat-scroll-container");
    scrollEl.scrollTop = 100;
    fireEvent.wheel(scrubber, { deltaY: 60 });
    expect(scrollEl.scrollTop).toBe(160);

    // Leaving the meridian strip returns cleanly to resting prose mode
    fireEvent.mouseLeave(scrubber);
    expect(scrubber.getAttribute("data-expanded")).toBe("false");
    expect(host?.dataset.meridianActive).toBe("false");
  });

  it("supports pointer scrubbing across the track and commits a single jump on release", () => {
    const ancestry = [
      makeNode("g0", "assistant", "开场一"),
      makeNode("u1", "user", "玩家一"),
      makeNode("a1", "assistant", "角色一"),
      makeNode("u2", "user", "玩家二"),
      makeNode("a2", "assistant", "角色二"),
      makeNode("u3", "user", "玩家三"),
      makeNode("a3", "assistant", "角色三"),
    ];

    const scrollSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollSpy;

    renderChatStageWithAncestry(ancestry);

    const track = screen.getByTestId("turn-scrubber-track");
    vi.spyOn(track, "getBoundingClientRect").mockReturnValue({
      top: 100,
      bottom: 148,
      left: 14,
      right: 38,
      width: 24,
      height: 48,
      x: 14,
      y: 100,
      toJSON: () => ({}),
    });

    fireEvent.pointerDown(track, { button: 0, clientY: 104, pointerId: 1 });
    expect(screen.getByTestId("turn-scrubber-preview").textContent).toContain(
      "开场",
    );

    fireEvent.pointerMove(track, { clientY: 126, pointerId: 1 });
    expect(screen.getByTestId("turn-scrubber-preview").textContent).toContain(
      "第 3 轮",
    );

    fireEvent.pointerUp(track, { clientY: 126, pointerId: 1 });
    expect(screen.queryByTestId("turn-scrubber-preview")).toBeNull();
    expect(scrollSpy).toHaveBeenCalledTimes(1);
  });
});
