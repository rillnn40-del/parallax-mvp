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
  buildScrubberTurns,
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

describe("Meridian endpoint turn pairing", () => {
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
});

describe("Extended meridian spine & top/bottom jump endpoints inside ChatStage", () => {
  it("stays hidden when a conversation has only a single turn", () => {
    renderChatStageWithAncestry([makeNode("g0", "assistant", "开场白")]);
    expect(screen.getByTestId("meridian-spine")).toBeTruthy();
    expect(screen.queryByTestId("turn-scrubber")).toBeNull();
  });

  it("renders only the top endpoint at the latest turn, reveals above-turn jump menu on hover, and updates top/bottom endpoints on jump", async () => {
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

    expect(screen.getByTestId("meridian-spine")).toBeTruthy();
    // Starts at turn 4 (latest): only top endpoint visible, no bottom endpoint
    const topEndpoint = screen.getByTestId("meridian-endpoint-above");
    expect(topEndpoint).toBeTruthy();
    expect(screen.queryByTestId("meridian-endpoint-below")).toBeNull();

    // Hover top endpoint -> respects 140ms hover-intent delay (no flash on quick click), then reveals nearest-first jump menu
    fireEvent.mouseEnter(topEndpoint);
    expect(screen.queryByTestId("meridian-popover-above")).toBeNull();
    const abovePopover = await screen.findByTestId("meridian-popover-above");
    expect(abovePopover.textContent).toContain("上文 · 3 轮");
    expect(abovePopover.textContent).toContain("第 2 轮");
    expect(abovePopover.textContent).toContain("2 分支");
    expect(abovePopover.textContent).toContain("1 记忆");
    expect(abovePopover.textContent).toContain("排练室的钥匙带了吗");
    const renderedTurnButtons = Array.from(
      abovePopover.querySelectorAll<HTMLButtonElement>("[data-testid^='meridian-jump-turn-']"),
    ).map((el) => el.dataset.testid);
    expect(renderedTurnButtons).toEqual([
      "meridian-jump-turn-3",
      "meridian-jump-turn-2",
      "meridian-jump-turn-1",
    ]);

    // Jump directly to turn 2 from popover -> scrolls, flashes, shows scroll-to-bottom pill, and enables bottom endpoint
    fireEvent.click(screen.getByTestId("meridian-jump-turn-2"));
    expect(scrollSpy).toHaveBeenCalledWith(
      expect.objectContaining({ block: "center" }),
    );
    expect(screen.getByTestId("scroll-to-bottom-pill")).toBeTruthy();
    expect(screen.getByTestId("meridian-endpoint-above")).toBeTruthy();
    expect(screen.getByTestId("meridian-endpoint-below")).toBeTruthy();
    await waitFor(() => {
      expect(screen.getByTestId("turn-row-u1").className).toContain(
        "oa-turn-flash",
      );
    });

    // Clicking bottom endpoint directly steps forward from turn 2 to turn 3
    fireEvent.click(screen.getByTestId("meridian-endpoint-below"));
    await waitFor(() => {
      expect(screen.getByTestId("turn-row-u2").className).toContain(
        "oa-turn-flash",
      );
    });

    // Focusing top endpoint opens immediately for keyboard navigation; jumping to turn 1 hides top endpoint
    fireEvent.focus(screen.getByTestId("meridian-endpoint-above"));
    fireEvent.click(screen.getByTestId("meridian-jump-turn-1"));
    expect(screen.queryByTestId("meridian-endpoint-above")).toBeNull();
    expect(screen.getByTestId("meridian-endpoint-below")).toBeTruthy();
  });

  it("exposes quick opening/latest shortcuts when > 4 turns exist in a direction", () => {
    const ancestry: MessageNodeDto[] = [makeNode("g0", "assistant", "开场白")];
    for (let i = 1; i <= 5; i += 1) {
      ancestry.push(
        makeNode(`u${String(i)}`, "user", `第 ${String(i)} 次发言`),
        makeNode(`a${String(i)}`, "assistant", `第 ${String(i)} 次回应`),
      );
    }
    const scrollSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollSpy;

    renderChatStageWithAncestry(ancestry);

    // At turn 6 (5 turns above) -> shows 直达开场 quick jump
    fireEvent.focus(screen.getByTestId("meridian-endpoint-above"));
    const jumpStartBtn = screen.getByTestId("meridian-jump-start");
    expect(jumpStartBtn.textContent).toBe("直达开场");
    fireEvent.click(jumpStartBtn);

    // Now at turn 1 (5 turns below) -> shows 直达最新 quick jump
    expect(screen.queryByTestId("meridian-endpoint-above")).toBeNull();
    fireEvent.focus(screen.getByTestId("meridian-endpoint-below"));
    expect(screen.getByTestId("meridian-jump-latest").textContent).toBe("直达最新");
  });
});
