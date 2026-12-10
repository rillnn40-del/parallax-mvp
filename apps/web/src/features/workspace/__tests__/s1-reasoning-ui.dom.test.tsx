import type {
  CharacterDto,
  MessageNodeDto,
  PromptInspectorPayload,
  SessionDetailDto,
  UserPersonaDto,
} from "@parallax/shared";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatStage, type ChatStageProps } from "../chat/ChatStage.tsx";
import { TurnRow } from "../chat/TurnRow.tsx";
import { ContextParamsView } from "../context/ContextParamsView.tsx";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";

const NOW = 1_770_000_000_000;

const CHAR: CharacterDto = {
  id: "char_1",
  name: "月见里灯",
  description: "观测员",
  personality: "",
  scenario: "",
  firstMes: "雨停了。",
  alternateGreetings: [],
  mesExample: "",
  creatorNotes: "",
  systemPrompt: "",
  postHistoryInstructions: "",
  tags: [],
  creator: "",
  characterVersion: "",
  specVersion: "v2",
  hasAvatar: false,
  avatarUrl: null,
  embeddedBookEntryCount: 0,
  embeddedBook: null,
  version: 1,
  createdAtMs: NOW,
  updatedAtMs: NOW,
};

const PERSONA: UserPersonaDto = {
  id: "persona_1",
  name: "何安宁",
  description: "",
  isDefault: true,
  version: 1,
  createdAtMs: NOW,
  updatedAtMs: NOW,
};

function makeAssistantNode(
  id: string,
  content: string,
  metadata: MessageNodeDto["metadata"],
): MessageNodeDto {
  return {
    id,
    sessionId: "sess_1",
    parentId: null,
    role: "assistant",
    content,
    siblingIndex: 0,
    siblingCount: 1,
    siblingIds: [id],
    greetingIndex: null,
    starred: false,
    metadata,
    episodeSummary: null,
    memoryExtractedAt: null,
    version: 1,
    createdAtMs: NOW,
    updatedAtMs: NOW,
  };
}

function renderTurnRow(node: MessageNodeDto) {
  return render(
    <AppToastProvider>
      <ActionTooltipProvider>
        <TurnRow
          node={node}
          turnNumber={1}
          isFirst
          isLast
          isActiveLeaf
          isFlashing={false}
          isLiveMode
          showMarginNotes={false}
          isStreamingSession={false}
          characterName={CHAR.name}
          personaName={PERSONA.name}
          greetingCount={1}
          linkedMemories={[]}
          siblingPreviews={new Map()}
          nowMs={NOW}
          serverOffsetMs={0}
          onSwipe={vi.fn()}
          onContinue={vi.fn()}
          onEdit={vi.fn(async () => true)}
          onToggleStar={vi.fn()}
          onSelectBranch={vi.fn()}
          onSwitchGreeting={vi.fn()}
          onFork={vi.fn()}
          onRequestLoopFork={vi.fn()}
          onRequestDelete={vi.fn()}
          onOpenContextParams={vi.fn()}
        />
      </ActionTooltipProvider>
    </AppToastProvider>,
  );
}

function renderChatStage(overrides: Partial<ChatStageProps> = {}) {
  const detail: SessionDetailDto = {
    session: {
      id: "sess_1",
      characterId: CHAR.id,
      personaId: PERSONA.id,
      title: "夜班记录",
      activeLeafId: null,
      samplingParams: {},
      loopCount: 0,
      messageCount: 0,
      version: 2,
      createdAtMs: NOW,
      updatedAtMs: NOW,
    },
    ancestry: [],
    activeWorldSnapshot: null,
    sleepPending: false,
    serverNowMs: NOW,
  };

  const props: ChatStageProps = {
    sessionId: "sess_1",
    sessionDetail: detail,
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
    showMarginNotes: false,
    onToggleMarginNotes: vi.fn(),
    flashNodeId: null,
    onOpenContext: vi.fn(),
    onOpenPersonaPicker: vi.fn(),
    onChangeReasoningEffort: vi.fn(),
    onSendTurn: vi.fn(async () => ({ ok: true })),
    onStopTurn: vi.fn(),
    onStartAssist: vi.fn(async () => ({ ok: true })),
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
  vi.restoreAllMocks();
});

describe("S1 DOM: TurnRow three-tier thinking overhead rendering", () => {
  const sampleProse = "她将铜钥匙放回木匣，抬头望向被薄雾笼罩的屋顶圆穹。".repeat(4);

  it("renders Tier 1 exact ratio even when thinking text is hidden", () => {
    renderTurnRow(
      makeAssistantNode("m_exact", sampleProse, {
        reasoningTokens: 2400,
        completionTokens: 3000,
        finishReason: "stop",
      }),
    );
    const badge = screen.getByTestId("thinking-ratio-m_exact");
    expect(badge.textContent).toContain("思考 4.0×");
    expect(badge.textContent).not.toContain("约");
  });

  it("renders Tier 2 char-based ratio when visible thinking exceeds 3x prose", () => {
    const prose100 = "星".repeat(100);
    renderTurnRow(
      makeAssistantNode("m_vis", prose100, {
        thinking: "思".repeat(400),
        finishReason: "stop",
      }),
    );
    const badge = screen.getByTestId("thinking-ratio-m_vis");
    expect(badge.textContent).toContain("思考约 4.0×");
  });

  it("renders Tier 3 ~ratio when reasoningTokens is 0/absent and completionTokens greatly exceeds visible estimate", () => {
    renderTurnRow(
      makeAssistantNode("m_est", sampleProse, {
        reasoningTokens: 0,
        completionTokens: 2000,
        finishReason: "stop",
      }),
    );
    const badge = screen.getByTestId("thinking-ratio-m_est");
    expect(badge.textContent).toMatch(/思考约 ~\d+\.\d×/);
  });

  it("omits thinking overhead label and never displays 0.00x when readings are absent or insignificant", () => {
    renderTurnRow(
      makeAssistantNode("m_none", sampleProse, {
        reasoningTokens: 0,
        completionTokens: 100,
        finishReason: "stop",
      }),
    );
    expect(screen.queryByTestId("thinking-ratio-m_none")).toBeNull();
    expect(document.body.textContent).not.toContain("0.00×");
  });
});

describe("S1 DOM: ChatStage topbar reasoning depth pill & Priority+ overflow", () => {
  it("selects a reasoning depth option and clears back to follow-model default (null)", async () => {
    const onChangeReasoningEffort = vi.fn();
    renderChatStage({ onChangeReasoningEffort });

    const pill = screen.getByTestId("chat-reasoning-pill");
    expect(pill.textContent).toContain("跟随模型");

    fireEvent.click(pill);
    const lowItem = await screen.findByTestId("reasoning-option-low");
    fireEvent.click(lowItem);
    expect(onChangeReasoningEffort).toHaveBeenCalledWith("low");

    fireEvent.click(pill);
    const defaultItem = await screen.findByTestId("reasoning-option-default");
    fireEvent.click(defaultItem);
    expect(onChangeReasoningEffort).toHaveBeenCalledWith(null);
  });

  it("keeps reasoning pill focusable with Chinese disabled reason while streaming", () => {
    renderChatStage({
      sessionDetail: {
        session: {
          id: "sess_1",
          characterId: CHAR.id,
          personaId: PERSONA.id,
          title: "夜班记录",
          activeLeafId: null,
          samplingParams: { reasoningEffort: "high" },
          loopCount: 0,
          messageCount: 0,
          version: 2,
          createdAtMs: NOW,
          updatedAtMs: NOW,
        },
        ancestry: [],
        activeWorldSnapshot: null,
        sleepPending: false,
        serverNowMs: NOW,
      },
      streamEntry: {
        sessionId: "sess_1",
        kind: "turn",
        status: "streaming",
        turnId: "turn_1",
        userNodeId: null,
        assistantNodeId: null,
        targetNodeId: null,
        optimisticUserText: null,
        content: "正在回复",
        thinking: "",
        sceneBrief: null,
        usedPrewarmedBrief: false,
        activeToolLabel: null,
        startedAtMs: NOW,
      },
    });

    const pill = screen.getByTestId("chat-reasoning-pill");
    expect(pill.textContent).toContain("高");
    expect(pill.hasAttribute("disabled")).toBe(false);
    expect(pill.getAttribute("aria-disabled")).toBe("true");
    expect(pill.getAttribute("aria-description")).toContain("生成");
  });

  it("exposes reasoning depth choices inside the narrow-viewport overflow menu", async () => {
    const onChangeReasoningEffort = vi.fn();
    const onOpenContext = vi.fn();
    renderChatStage({ onChangeReasoningEffort, onOpenContext });

    fireEvent.click(screen.getByTestId("chat-header-overflow-btn"));
    const mediumItem = await screen.findByTestId("overflow-reasoning-medium");
    fireEvent.click(mediumItem);
    expect(onChangeReasoningEffort).toHaveBeenCalledWith("medium");

    fireEvent.click(screen.getByTestId("chat-header-overflow-btn"));
    const contextItem = await screen.findByTestId("overflow-context-btn");
    fireEvent.click(contextItem);
    expect(onOpenContext).toHaveBeenCalledTimes(1);
  });
});

describe("S1 DOM: ContextParamsView wire prefix diagnostics display", () => {
  it("renders natural Chinese divergence diagnostics without technical jargon", async () => {
    const payload: PromptInspectorPayload = {
      sessionId: "sess_1",
      activeLeafId: null,
      budgetTokens: 65_536,
      usedTokens: 1_200,
      remainingTokens: 64_336,
      calibrationFactor: 1,
      antiGodmoddingEnabled: true,
      directorsNote: "",
      triggeredLorebookIds: [],
      injectedMemoryIds: [],
      includedEpisodeSummaries: 0,
      includedVerbatimTurns: 2,
      droppedVerbatimTurns: 0,
      mesExampleIncluded: false,
      sections: [],
      compiledSystemPrompt: "静态设定正文",
      staticSystemPrefix: "静态设定正文",
      dynamicContext: "",
      postHistoryTail: "",
      compiledMessages: [],
      prefixDiagnostics: {
        latest: {
          hash: "a".repeat(64),
          charLength: 120,
          truncated: false,
          recordedAtMs: NOW,
          mode: "turn",
          modelId: "model-x",
          providerId: "prov-x",
        },
        previous: {
          hash: "b".repeat(64),
          charLength: 118,
          truncated: false,
          recordedAtMs: NOW - 5_000,
          mode: "turn",
          modelId: "model-x",
          providerId: "prov-x",
        },
        matched: false,
        firstDiffOffset: 41,
        previousExcerpt: "旧前缀片段 A",
        latestExcerpt: "新前缀片段 B",
        comparisonTruncated: false,
      },
      serverNowMs: NOW,
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "content-type": "application/json" },
      }),
    );

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <AppToastProvider>
          <ActionTooltipProvider>
            <ContextParamsView
              sessionId="sess_1"
              session={{
                id: "sess_1",
                characterId: CHAR.id,
                personaId: PERSONA.id,
                title: "夜班记录",
                activeLeafId: null,
                samplingParams: {},
                loopCount: 0,
                messageCount: 0,
                version: 1,
                createdAtMs: NOW,
                updatedAtMs: NOW,
              }}
              isStreaming={false}
              onBackToChat={vi.fn()}
              onReloadLatest={vi.fn(async () => undefined)}
              onRegisterDirtyGuard={vi.fn()}
            />
          </ActionTooltipProvider>
        </AppToastProvider>
      </QueryClientProvider>,
    );

    const card = await screen.findByTestId("context-prefix-diagnostics");
    expect(card.textContent).toContain("静态前缀一致性");
    expect(card.textContent).toContain("较上轮有变化");
    expect(card.textContent).toContain("42");
    expect(card.textContent).toContain("旧前缀片段 A");
    expect(card.textContent).toContain("新前缀片段 B");
    expect(card.textContent).not.toMatch(/SHA-256|ring buffer|wirePrefixHash/i);
  });
});
