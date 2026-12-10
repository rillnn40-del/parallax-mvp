import type {
  CharacterDto,
  MemoryItemDto,
  MessageNodeDto,
  SessionDetailDto,
  UserPersonaDto,
} from "@parallax/shared";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatStage, type ChatStageProps } from "../chat/ChatStage.tsx";
import { ComposerDock } from "../chat/ComposerDock.tsx";
import { EmptyChatStage } from "../chat/EmptyChatStage.tsx";
import type { SessionStreamEntry } from "../hooks/useSessionStreamMap.ts";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";

const NOW = 1_760_000_000_000;

const CHAR: CharacterDto = {
  id: "char_1",
  name: "林暮零",
  description: "守望雾港天文台的观测员",
  personality: "",
  scenario: "",
  firstMes: "「欢迎回来。」",
  alternateGreetings: ["「今晚的星图偏了一度。」"],
  mesExample: "",
  creatorNotes: "",
  systemPrompt: "",
  postHistoryInstructions: "",
  tags: [],
  creator: "",
  characterVersion: "1.0",
  specVersion: "v3",
  hasAvatar: false,
  avatarUrl: null,
  embeddedBookEntryCount: 0,
  embeddedBook: null,
  version: 1,
  createdAtMs: NOW,
  updatedAtMs: NOW,
};

const PERSONA: UserPersonaDto = {
  id: "per_1",
  name: "旅人",
  description: "",
  isDefault: true,
  version: 1,
  createdAtMs: NOW,
  updatedAtMs: NOW,
};

function makeNode(overrides: Partial<MessageNodeDto>): MessageNodeDto {
  return {
    id: "n_1",
    sessionId: "s_1",
    parentId: null,
    role: "assistant",
    content: "她推开窗，「海风真冷。」",
    siblingIndex: 0,
    siblingCount: 1,
    siblingIds: ["n_1"],
    greetingIndex: null,
    starred: false,
    metadata: {},
    episodeSummary: null,
    memoryExtractedAt: null,
    version: 1,
    createdAtMs: NOW - 10_000,
    updatedAtMs: NOW - 10_000,
    ...overrides,
  };
}

function makeMemory(overrides: Partial<MemoryItemDto>): MemoryItemDto {
  return {
    id: "m_1",
    sessionId: "s_1",
    characterId: "char_1",
    sourceNodeId: "n_1",
    isGlobal: false,
    category: "fact",
    content: "钥匙藏在钟楼砖缝里",
    salience: 0.8,
    epistemicType: "fact",
    holders: ["*"],
    isLoopCarryover: false,
    embeddingModel: null,
    embeddingDim: null,
    version: 1,
    createdAtMs: NOW,
    updatedAtMs: NOW,
    ...overrides,
  };
}

function renderChatStage(overrides: Partial<ChatStageProps> = {}) {
  const defaultDetail: SessionDetailDto = {
    session: {
      id: "s_1",
      characterId: "char_1",
      personaId: "per_1",
      title: "观星台雨夜",
      activeLeafId: "n_1",
      samplingParams: { executionMode: "singularity" },
      loopCount: 0,
      messageCount: 1,
      version: 1,
      createdAtMs: NOW,
      updatedAtMs: NOW,
    },
    ancestry: [makeNode({})],
    activeWorldSnapshot: {
      worldTick: "午夜",
      tension: 0.68,
      chekhovGuns: [],
      prewarmedBrief: null,
      updatedAtMs: NOW,
    },
    sleepPending: false,
    serverNowMs: NOW,
  };

  const props: ChatStageProps = {
    sessionId: "s_1",
    sessionDetail: defaultDetail,
    isInitialLoading: false,
    isError: false,
    onRetryLoad: vi.fn(),
    character: CHAR,
    persona: PERSONA,
    hasConnectedProvider: true,
    memories: [],
    pendingExtractionCount: 0,
    serverOffsetMs: 0,
    streamEntry: null,
    isAssistStreaming: false,
    showMarginNotes: true,
    onToggleMarginNotes: vi.fn(),
    flashNodeId: null,
    onOpenContext: vi.fn(),
    onOpenPersonaPicker: vi.fn(),
    onSendTurn: vi.fn(async () => ({ ok: true })),
    onStopTurn: vi.fn(),
    onStartAssist: vi.fn(async () => ({ ok: true, text: "" })),
    onStopAssist: vi.fn(),
    onSwipeNode: vi.fn(),
    onContinueNode: vi.fn(),
    onEditNode: vi.fn(async () => true),
    onToggleStar: vi.fn(),
    onSelectBranch: vi.fn(),
    onSwitchGreeting: vi.fn(),
    onForkFromNode: vi.fn(),
    onLoopForkFromNode: vi.fn(async () => true),
    onDeleteSubtree: vi.fn(async () => true),
    onDismissAborted: vi.fn(),
    ...overrides,
  };

  return {
    props,
    ...render(
      <AppToastProvider>
        <ActionTooltipProvider>
          <ChatStage {...props} />
        </ActionTooltipProvider>
      </AppToastProvider>,
    ),
  };
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("ChatStage hero view contracts", () => {
  it("retires dead tension and executionMode toggle, adds fixed-width retrieval arm pill, and keeps margin notes unlocked on classic sessions", async () => {
    const onChangeToolRetrievalArm = vi.fn();
    renderChatStage({
      onChangeToolRetrievalArm,
      sessionDetail: {
        session: {
          id: "s_classic",
          characterId: CHAR.id,
          personaId: PERSONA.id,
          title: "经典存档",
          activeLeafId: null,
          samplingParams: { executionMode: "classic" },
          loopCount: 0,
          messageCount: 0,
          version: 1,
          createdAtMs: NOW,
          updatedAtMs: NOW,
        },
        ancestry: [],
        activeWorldSnapshot: null,
        sleepPending: false,
        serverNowMs: NOW,
      },
    });
    expect(screen.queryByTestId("chat-tension-btn")).toBeNull();
    expect(screen.queryByTestId("mode-classic-tab")).toBeNull();
    expect(screen.queryByTestId("mode-live-tab")).toBeNull();

    const marginBtn = screen.getByTestId("chat-margin-notes-toggle");
    expect(marginBtn.getAttribute("aria-disabled")).not.toBe("true");

    const retrievalPill = screen.getByTestId("chat-retrieval-pill");
    expect(retrievalPill.textContent).toContain("默认检索");
    fireEvent.click(retrievalPill);
    fireEvent.click(await screen.findByTestId("retrieval-option-catalog_plus_search"));
    expect(onChangeToolRetrievalArm).toHaveBeenCalledWith("catalog_plus_search");
  });

  it("expands 1 margin note directly and collapses >=2 notes to top salience + expandable toggle", () => {
    const mLow = makeMemory({ id: "m_low", content: "低权重记忆", salience: 0.3 });
    const mHigh = makeMemory({
      id: "m_high",
      content: "最高权重记忆",
      salience: 0.95,
      epistemicType: "belief",
      holders: ["char"],
    });
    const mMid = makeMemory({ id: "m_mid", content: "中权重记忆", salience: 0.6 });

    const { rerender, props } = renderChatStage({ memories: [mLow] });
    expect(screen.getByTestId("margin-note-m_low")).toBeTruthy();
    expect(screen.queryByTestId("expand-margin-notes-n_1")).toBeNull();

    rerender(
      <AppToastProvider>
        <ActionTooltipProvider>
          <ChatStage {...props} memories={[mLow, mHigh, mMid]} />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );

    expect(screen.getByTestId("margin-note-m_high")).toBeTruthy();
    expect(screen.queryByTestId("margin-note-m_mid")).toBeNull();
    const toggle = screen.getByTestId("expand-margin-notes-n_1");
    expect(toggle.textContent).toContain("+ 另有 2 条视差记忆 ▸");

    fireEvent.click(toggle);
    expect(screen.getByTestId("margin-note-m_mid")).toBeTruthy();
    expect(screen.getByTestId("margin-note-m_low")).toBeTruthy();
  });

  it("collapses >=2 abandoned sibling branches into a single menu trigger", () => {
    renderChatStage({
      sessionDetail: {
        session: {
          id: "s_1",
          characterId: "char_1",
          personaId: "per_1",
          title: "分叉测试",
          activeLeafId: "n_2",
          samplingParams: { executionMode: "classic" },
          loopCount: 0,
          messageCount: 2,
          version: 1,
          createdAtMs: NOW,
          updatedAtMs: NOW,
        },
        ancestry: [
          makeNode({
            id: "n_1",
            siblingIndex: 0,
            siblingCount: 2,
            siblingIds: ["n_1", "n_1b"],
          }),
          makeNode({
            id: "n_2",
            parentId: "n_1",
            siblingIndex: 0,
            siblingCount: 4,
            siblingIds: ["n_2", "n_2b", "n_2c", "n_2d"],
          }),
        ],
        activeWorldSnapshot: null,
        sleepPending: false,
        serverNowMs: NOW,
      },
    });

    expect(screen.getByTestId("single-sibling-fork-n_1")).toBeTruthy();
    const collapsed = screen.getByTestId("collapsed-siblings-n_2");
    expect(collapsed.textContent).toContain("另有 3 条已放弃分支");
  });

  it("wraps/inserts three-voice symbols in ComposerDock and keeps active gold dot on collapsed director note", () => {
    renderChatStage();
    const textarea = screen.getByTestId(
      "composer-textarea",
    ) as HTMLTextAreaElement;

    // Empty insert places pair 「」.
    fireEvent.click(screen.getByTestId("voice-chip-dialogue"));
    expect(textarea.value).toBe("「」");

    // Selection wrap encloses highlighted span.
    fireEvent.change(textarea, { target: { value: "她抬头望向钟楼" } });
    textarea.setSelectionRange(1, 3);
    fireEvent.click(screen.getByTestId("voice-chip-action"));
    expect(textarea.value).toBe("她*抬头*望向钟楼");

    // Director note retains gold dot when collapsed with text.
    fireEvent.click(screen.getByTestId("director-toggle-btn"));
    fireEvent.change(screen.getByTestId("director-note-input"), {
      target: { value: "放慢节奏" },
    });
    fireEvent.click(screen.getByTestId("director-toggle-btn"));
    expect(screen.queryByTestId("director-note-input")).toBeNull();
    expect(screen.getByTestId("director-active-dot")).toBeTruthy();
  });

  it("pauses auto-follow on wheel up and surfaces ↓ 回到底部 pill", () => {
    renderChatStage();
    const scrollEl = screen.getByTestId("chat-scroll-container");
    expect(screen.queryByTestId("scroll-to-bottom-pill")).toBeNull();

    fireEvent.wheel(scrollEl, { deltaY: -120 });
    const pill = screen.getByTestId("scroll-to-bottom-pill");
    expect(pill.textContent).toContain("回到底部");

    fireEvent.click(pill);
    expect(screen.queryByTestId("scroll-to-bottom-pill")).toBeNull();
  });

  it("retains partial prose marked '· 已中止' for aborted streams and persisted aborted nodes", () => {
    const abortedOverlay: SessionStreamEntry = {
      sessionId: "s_1",
      kind: "turn",
      status: "aborted",
      turnId: "t_1",
      userNodeId: null,
      assistantNodeId: "n_pending",
      targetNodeId: null,
      optimisticUserText: "你在等谁？",
      thinking: "",
      content: "她刚想开口，窗外忽然",
      sceneBrief: null,
      usedPrewarmedBrief: false,
      activeToolLabel: null,
      startedAtMs: NOW,
    };

    renderChatStage({ streamEntry: abortedOverlay });
    expect(screen.getByTestId("aborted-stream-row")).toBeTruthy();
    expect(screen.getByTestId("stream-aborted-label").textContent).toContain(
      "· 已中止",
    );
    expect(screen.getByText("她刚想开口，窗外忽然")).toBeTruthy();
  });

  it("renders DiagnosticEmptyCard for finishReason='length' empty prose with context & swipe actions", () => {
    const onOpenContext = vi.fn();
    const onSwipeNode = vi.fn();
    renderChatStage({
      onOpenContext,
      onSwipeNode,
      sessionDetail: {
        session: {
          id: "s_1",
          characterId: "char_1",
          personaId: "per_1",
          title: "诊断测试",
          activeLeafId: "n_empty",
          samplingParams: { executionMode: "singularity" },
          loopCount: 0,
          messageCount: 1,
          version: 1,
          createdAtMs: NOW,
          updatedAtMs: NOW,
        },
        ancestry: [
          makeNode({
            id: "n_empty",
            content: "",
            metadata: {
              finishReason: "length",
              emptyReason: "reasoning_exhausted",
              thinking: "内部推演耗尽了输出配额",
            },
          }),
        ],
        activeWorldSnapshot: null,
        sleepPending: false,
        serverNowMs: NOW,
      },
    });

    const card = screen.getByTestId("diagnostic-empty-card");
    expect(card.textContent).toContain("输出上限");
    fireEvent.click(screen.getByRole("button", { name: "展开思考过程" }));
    expect(screen.getByText("内部推演耗尽了输出配额")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "打开参数调高上限" }));
    expect(onOpenContext).toHaveBeenCalledTimes(1);

    const retryButtons = screen.getAllByRole("button", { name: "重掷" });
    fireEvent.click(retryButtons[0]!);
    expect(onSwipeNode).toHaveBeenCalledWith("n_empty", "");
  });

  it("renders two-step cold-start onboarding when provider or character is missing", () => {
    const onOpenProviders = vi.fn();
    const onOpenCharacters = vi.fn();
    render(
      <ActionTooltipProvider>
        <EmptyChatStage
          mode="cold-start"
          characters={[]}
          personas={[]}
          hasConnectedProvider={false}
          onCreateSession={vi.fn(async () => undefined)}
          onOpenProviders={onOpenProviders}
          onOpenCharacters={onOpenCharacters}
        />
      </ActionTooltipProvider>,
    );

    expect(screen.getByTestId("cold-start-stage")).toBeTruthy();
    fireEvent.click(screen.getByTestId("cold-start-providers-btn"));
    expect(onOpenProviders).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByTestId("cold-start-characters-btn"));
    expect(onOpenCharacters).toHaveBeenCalledTimes(1);

    const disabledStart = screen.getByTestId("cold-start-disabled-send");
    expect(disabledStart.getAttribute("aria-disabled")).toBe("true");
    expect(disabledStart.getAttribute("aria-description")).toContain(
      "模型端点",
    );
  });

  it("renders legacy metadata.sceneBrief read-only and uses [自动|深查] mode labels on new-chat stage", () => {
    renderChatStage({
      sessionDetail: {
        session: {
          id: "s_legacy",
          characterId: "char_1",
          personaId: "per_1",
          title: "历史会话",
          activeLeafId: "n_legacy",
          samplingParams: { executionMode: "singularity" },
          loopCount: 0,
          messageCount: 1,
          version: 1,
          createdAtMs: NOW,
          updatedAtMs: NOW,
        },
        ancestry: [
          makeNode({
            id: "n_legacy",
            content: "旧灯塔的钟声沉沉响起。",
            metadata: {
              sceneBrief: "历史只读简报：海雾刚漫上防波堤。",
              usedPrewarmedBrief: true,
            },
          }),
        ],
        activeWorldSnapshot: null,
        sleepPending: false,
        serverNowMs: NOW,
      },
    });

    const trigger = screen.getByRole("button", { name: /幕后推演/ });
    fireEvent.click(trigger);
    expect(screen.getByText("历史只读简报：海雾刚漫上防波堤。")).toBeTruthy();

    cleanup();
    render(
      <ActionTooltipProvider>
        <EmptyChatStage
          mode="new-chat"
          characters={[CHAR]}
          personas={[PERSONA]}
          hasConnectedProvider
          onCreateSession={vi.fn(async () => undefined)}
          onOpenProviders={vi.fn()}
          onOpenCharacters={vi.fn()}
        />
      </ActionTooltipProvider>,
    );
    expect(screen.queryByRole("tab", { name: "自动" })).toBeNull();
    expect(screen.queryByRole("tab", { name: "深查" })).toBeNull();
  });

  it("renders swipe overlay in place for a middle assistant turn and collapses downstream messages", () => {
    const n1 = makeNode({ id: "n1", role: "assistant", content: "开场白" });
    const n2 = makeNode({ id: "n2", role: "user", content: "第一句" });
    const n3 = makeNode({ id: "n3", role: "assistant", content: "旧回复二" });
    const n4 = makeNode({ id: "n4", role: "user", content: "后续追问" });
    const { props: baseProps } = renderChatStage();
    cleanup();
    renderChatStage({
      sessionDetail: {
        session: baseProps.sessionDetail!.session,
        ancestry: [n1, n2, n3, n4],
        activeWorldSnapshot: null,
        sleepPending: false,
        serverNowMs: NOW,
      },
      streamEntry: {
        sessionId: "s_1",
        kind: "swipe",
        status: "streaming",
        turnId: "t_swipe",
        userNodeId: null,
        assistantNodeId: "pending_swipe",
        targetNodeId: "n3",
        optimisticUserText: null,
        thinking: "",
        content: "新分支正文",
        sceneBrief: null,
        usedPrewarmedBrief: false,
        activeToolLabel: null,
        startedAtMs: NOW,
      },
    });

    expect(screen.getByTestId("turn-row-n1")).toBeTruthy();
    expect(screen.getByTestId("turn-row-n2")).toBeTruthy();
    expect(screen.queryByTestId("turn-row-n3")).toBeNull();
    expect(screen.queryByTestId("turn-row-n4")).toBeNull();
    expect(screen.getByTestId("active-stream-row").textContent).toContain(
      "新分支正文",
    );
    expect(
      screen.getByTestId("swipe-collapsed-downstream").textContent,
    ).toContain("1");
  });

  it("keeps reading scrollTop untouched while streaming grows and disengages tail-follow on upward scroll without recapture", () => {
    const baseStream: SessionStreamEntry = {
      sessionId: "s_1",
      kind: "turn",
      status: "streaming",
      turnId: "t_scroll",
      userNodeId: null,
      assistantNodeId: "pending_scroll",
      targetNodeId: null,
      optimisticUserText: "你好",
      thinking: "",
      content: "第一句",
      sceneBrief: null,
      usedPrewarmedBrief: false,
      activeToolLabel: null,
      startedAtMs: NOW,
    };
    vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
      cb(performance.now());
      return 1;
    });
    const { rerender, props } = renderChatStage({ streamEntry: baseStream });
    const scrollEl = screen.getByTestId("chat-scroll-container");
    let scrollHeightVal = 900;
    Object.defineProperty(scrollEl, "clientHeight", {
      configurable: true,
      value: 400,
    });
    Object.defineProperty(scrollEl, "scrollHeight", {
      configurable: true,
      get: () => scrollHeightVal,
    });
    scrollEl.scrollTo = ((opts: ScrollToOptions | number, y?: number) => {
      scrollEl.scrollTop = typeof opts === "number" ? (y ?? opts) : (opts.top ?? 0);
    }) as typeof scrollEl.scrollTo;
    scrollEl.scrollTop = 100;

    // Appending chunks does NOT yank scrollTop down by default (Option A).
    scrollHeightVal = 1100;
    rerender(
      <AppToastProvider>
        <ActionTooltipProvider>
          <ChatStage
            {...props}
            streamEntry={{ ...baseStream, content: "第一句，继续生长的长文" }}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );
    expect(scrollEl.scrollTop).toBe(100);
    const pill = screen.getByTestId("scroll-to-bottom-pill");
    expect(pill.textContent).toContain("正在生成 · 回到底部");

    // Clicking pill opts into tail-follow; scrolling up even 20px disengages without recapture.
    fireEvent.click(pill);
    expect(scrollEl.scrollTop).toBe(1100);
    scrollEl.scrollTop = 680;
    fireEvent.scroll(scrollEl);
    scrollHeightVal = 1300;
    rerender(
      <AppToastProvider>
        <ActionTooltipProvider>
          <ChatStage
            {...props}
            streamEntry={{ ...baseStream, content: "第一句，继续生长的长文，第三句" }}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );
    expect(scrollEl.scrollTop).toBe(680);
  });

  it("restores draft into ComposerDock when an aborted turn rolls back and preserves directorNote across all aborts", async () => {
    const onSend = vi
      .fn()
      .mockResolvedValueOnce({ ok: true, aborted: true, rolledBack: true })
      .mockResolvedValueOnce({ ok: true, aborted: true, rolledBack: false });

    render(
      <ActionTooltipProvider>
        <ComposerDock
          sessionId="s_abort_dock"
          characterName="林暮零"
          isStreaming={false}
          isAssistStreaming={false}
          canSend
          onSend={onSend}
          onStop={vi.fn()}
          onStartAssist={vi.fn(async () => ({ ok: true }))}
          onStopAssist={vi.fn()}
        />
      </ActionTooltipProvider>,
    );

    const textarea = screen.getByTestId(
      "composer-textarea",
    ) as HTMLTextAreaElement;
    fireEvent.click(screen.getByRole("button", { name: /导演提示/ }));
    const directorInput = screen.getByTestId(
      "director-note-input",
    ) as HTMLInputElement;
    fireEvent.change(directorInput, { target: { value: "保持雨夜氛围" } });
    fireEvent.change(textarea, { target: { value: "轻声推开门" } });
    fireEvent.click(screen.getByRole("button", { name: "发送消息" }));

    await waitFor(() => {
      expect(textarea.value).toBe("轻声推开门");
    });
    expect(directorInput.value).toBe("保持雨夜氛围");

    // When NOT rolled back on abort, do not re-fill message draft, and still keep directorNote.
    fireEvent.click(screen.getByRole("button", { name: "发送消息" }));
    await waitFor(() => {
      expect(onSend).toHaveBeenCalledTimes(2);
    });
    expect(textarea.value).toBe("");
    expect(directorInput.value).toBe("保持雨夜氛围");
  });

  it("renders symmetric top fade, conditional 32px header emblem, and compact branch stepper when siblingCount > 7", () => {
    const siblingIds = Array.from({ length: 8 }, (_, i) => `sib_${String(i + 1)}`);
    renderChatStage({
      character: { ...CHAR, hasAvatar: false, avatarUrl: null },
      sessionDetail: {
        session: {
          id: "s_branches",
          characterId: CHAR.id,
          personaId: PERSONA.id,
          title: "多分支测试",
          activeLeafId: "sib_3",
          samplingParams: {},
          loopCount: 0,
          messageCount: 1,
          version: 1,
          createdAtMs: NOW,
          updatedAtMs: NOW,
        },
        ancestry: [
          makeNode({
            id: "sib_3",
            role: "assistant",
            siblingIndex: 2,
            siblingCount: 8,
            siblingIds,
          }),
        ],
        activeWorldSnapshot: null,
        sleepPending: false,
        serverNowMs: NOW,
      },
    });
    expect(screen.getByTestId("chat-top-fade")).toBeTruthy();
    expect(screen.queryByTestId("chat-header-avatar")).toBeNull();
    expect(screen.getByTestId("branch-stepper-sib_3").textContent).toContain(
      "3 / 8",
    );

    cleanup();
    renderChatStage({
      character: {
        ...CHAR,
        hasAvatar: true,
        avatarUrl: "/api/characters/char_1/avatar",
      },
    });
    expect(screen.getByTestId("chat-header-avatar")).toBeTruthy();
  });

  it("supports >6 character search, optional title, and defaults EmptyChatStage persona to undefined (last-persona lock)", async () => {
    const manyChars = Array.from({ length: 7 }, (_, i) => ({
      ...CHAR,
      id: `char_${String(i + 1)}`,
      name: `角色${String(i + 1)}`,
    }));
    const onCreateSession = vi.fn(async () => undefined);
    render(
      <ActionTooltipProvider>
        <EmptyChatStage
          mode="new-chat"
          characters={manyChars}
          personas={[PERSONA]}
          hasConnectedProvider
          onCreateSession={onCreateSession}
          onOpenProviders={vi.fn()}
          onOpenCharacters={vi.fn()}
        />
      </ActionTooltipProvider>,
    );
    expect(screen.getByTestId("new-chat-char-search")).toBeTruthy();
    fireEvent.change(screen.getByTestId("new-chat-title-input"), {
      target: { value: "雨夜序章" },
    });
    fireEvent.click(screen.getByTestId("start-new-chat-btn"));
    await waitFor(() => {
      expect(onCreateSession).toHaveBeenCalledWith({
        characterId: "char_1",
        title: "雨夜序章",
        greetingIndex: 0,
      });
    });
  });
});
