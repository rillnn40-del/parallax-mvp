import type {
  BootstrapResponse,
  LorebookDto,
  MemoryItemDto,
  MessageNodeDto,
  PromptInspectorPayload,
  SessionDetailDto,
  SessionSummaryDto,
} from "@parallax/shared";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { ChatStage } from "../chat/ChatStage.tsx";
import { ContextParamsView } from "../context/ContextParamsView.tsx";
import { useChatActions } from "../hooks/useChatActions.ts";
import {
  type SessionStreamEntry,
  getLookupToolCategoryLabel,
  getLookupToolStreamingLabel,
  useSessionStreamMap,
} from "../hooks/useSessionStreamMap.ts";
import { ProviderOverviewView } from "../providers/ProviderOverviewView.tsx";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";

const BANNED_UI_JARGON = [
  "search_lorebook",
  "get_lorebook_entry",
  "search_memory",
  "read_past_turns",
  "investigate_entity",
  "Archivist",
  "Sidecar",
  "SleepEngine",
  "HippoRAG",
  "Fail-Open",
  "Singularity",
  "aroundNodeId",
  "runToolCall",
  "sqlite-vec",
  "Slice A5",
];

function wrapUi(node: React.ReactNode, queryClient?: QueryClient) {
  const qc =
    queryClient ??
    new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
  return render(
    <QueryClientProvider client={qc}>
      <AppToastProvider>
        <ActionTooltipProvider>{node}</ActionTooltipProvider>
      </AppToastProvider>
    </QueryClientProvider>,
  );
}

function makeSession(
  overrides: Partial<SessionSummaryDto> = {},
): SessionSummaryDto {
  return {
    id: "sess_a5",
    characterId: "char_1",
    personaId: "pers_1",
    title: "雾钟港茶楼",
    activeLeafId: "node_a1",
    samplingParams: {
      executionMode: "singularity",
      pinnedLoreEntryIds: ["entry_pin_1"],
      mutedLoreEntryIds: ["entry_mute_1"],
    },
    loopCount: 0,
    messageCount: 3,
    version: 3,
    createdAtMs: 1_765_000_000_000,
    updatedAtMs: 1_765_000_000_000,
    ...overrides,
  };
}

function makeLorebooks(): LorebookDto[] {
  return [
    {
      id: "lb_1",
      name: "老广美食世界书",
      description: "",
      characterId: "char_1",
      sourceKind: "manual",
      scanDepth: 8,
      tokenBudget: 2048,
      recursiveScanning: true,
      enabled: true,
      version: 1,
      createdAtMs: 1_765_000_000_000,
      updatedAtMs: 1_765_000_000_000,
      entries: [
        {
          id: "entry_pin_1",
          lorebookId: "lb_1",
          uid: "1",
          name: "沙姜白切猪手",
          keys: ["沙姜猪手"],
          secondaryKeys: [],
          content: "冰镇脆爽，蘸沙姜蓉。",
          enabled: true,
          constant: false,
          selective: false,
          selectiveLogic: 0,
          useRegex: false,
          caseSensitive: false,
          matchWholeWords: false,
          preventRecursion: false,
          excludeRecursion: false,
          insertionOrder: 100,
          position: "after_char",
          depth: null,
          sticky: 0,
          createdAtMs: 1_765_000_000_000,
          updatedAtMs: 1_765_000_000_000,
        },
        {
          id: "entry_mute_1",
          lorebookId: "lb_1",
          uid: "2",
          name: "旧港宵禁告示",
          keys: ["宵禁"],
          secondaryKeys: [],
          content: "子夜后禁止出海。",
          enabled: true,
          constant: false,
          selective: false,
          selectiveLogic: 0,
          useRegex: false,
          caseSensitive: false,
          matchWholeWords: false,
          preventRecursion: false,
          excludeRecursion: false,
          insertionOrder: 90,
          position: "after_char",
          depth: null,
          sticky: 0,
          createdAtMs: 1_765_000_000_000,
          updatedAtMs: 1_765_000_000_000,
        },
      ],
    },
  ];
}

function makeNodes(): MessageNodeDto[] {
  return [
    {
      id: "node_root",
      sessionId: "sess_a5",
      parentId: null,
      role: "assistant",
      content: "雨夜的茶楼亮着一盏煤油灯。",
      siblingIndex: 0,
      siblingCount: 1,
      siblingIds: ["node_root"],
      greetingIndex: 0,
      starred: false,
      metadata: {
        executionMode: "singularity",
        sceneBrief: "历史老会话只读简报：雨声拍打木窗。",
        usedPrewarmedBrief: true,
      },
      episodeSummary: null,
      memoryExtractedAt: null,
      version: 1,
      createdAtMs: 1_765_000_000_000,
      updatedAtMs: 1_765_000_000_000,
    },
    {
      id: "node_u1",
      sessionId: "sess_a5",
      parentId: "node_root",
      role: "user",
      content: "来一碟脆爽的白切蘸料，顺便问起油纸方盒。",
      siblingIndex: 0,
      siblingCount: 1,
      siblingIds: ["node_u1"],
      greetingIndex: null,
      starred: false,
      metadata: {},
      episodeSummary: null,
      memoryExtractedAt: null,
      version: 1,
      createdAtMs: 1_765_000_001_000,
      updatedAtMs: 1_765_000_001_000,
    },
    {
      id: "node_a1",
      sessionId: "sess_a5",
      parentId: "node_u1",
      role: "assistant",
      content: "白井雾推过一碟沙姜蘸料，眸色沉静。",
      siblingIndex: 0,
      siblingCount: 1,
      siblingIds: ["node_a1"],
      greetingIndex: null,
      starred: false,
      metadata: {
        executionMode: "singularity",
        retrievedTrace: [
          {
            toolName: "investigate_entity",
            query: "沙姜猪手",
            hitCount: 3,
            round: 1,
            nestedTools: [
              { toolName: "search_lorebook", query: "沙姜猪手", hitCount: 1 },
              { toolName: "search_memory", query: "沙姜猪手", hitCount: 1 },
              { toolName: "read_past_turns", query: "沙姜猪手", hitCount: 1 },
            ],
            refs: [
              {
                kind: "lorebook",
                id: "entry_pin_1",
                title: "沙姜白切猪手",
                snippet: "冰镇脆爽，蘸沙姜蓉。",
                lorebookId: "lb_1",
              },
              {
                kind: "memory",
                id: "mem_box_1",
                title: "阿苔在第一晚递出油纸方盒。",
                snippet: "阿苔在第一晚递出油纸方盒。",
                sourceNodeId: "node_root",
                epistemicType: "fact",
              },
              {
                kind: "past_turn",
                id: "node_root",
                title: "第 1 条 · 角色",
                snippet: "雨夜的茶楼亮着一盏煤油灯。",
                sourceNodeId: "node_root",
              },
            ],
          },
          {
            toolName: "get_lorebook_entry",
            query: "entry_mute_1",
            hitCount: 1,
            round: 2,
            refs: [
              {
                kind: "lorebook",
                id: "entry_mute_1",
                title: "旧港宵禁告示",
                snippet: "子夜后禁止出海。",
                lorebookId: "lb_1",
              },
            ],
          },
        ],
      },
      episodeSummary: null,
      memoryExtractedAt: null,
      version: 1,
      createdAtMs: 1_765_000_002_000,
      updatedAtMs: 1_765_000_002_000,
    },
  ];
}

function assertNoBannedJargon(container: HTMLElement) {
  const text = container.textContent ?? "";
  for (const token of BANNED_UI_JARGON) {
    expect(text).not.toContain(token);
  }
}

describe("Step A5 — Lookup Trace Capsule, Lore Pin/Mute & Archivist Slot Status", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("maps internal tool names strictly to natural Chinese streaming and category labels", () => {
    expect(getLookupToolStreamingLabel("search_lorebook")).toBe(
      "正在翻阅世界书…",
    );
    expect(getLookupToolStreamingLabel("get_lorebook_entry")).toBe(
      "正在翻阅世界书…",
    );
    expect(getLookupToolStreamingLabel("search_memory")).toBe(
      "正在检索相关记忆…",
    );
    expect(getLookupToolStreamingLabel("read_past_turns")).toBe(
      "正在回查早期对话…",
    );
    expect(getLookupToolStreamingLabel("investigate_entity")).toBe(
      "正在核对人物与档案…",
    );

    expect(getLookupToolCategoryLabel("search_lorebook")).toBe("世界书");
    expect(getLookupToolCategoryLabel("get_lorebook_entry")).toBe("世界书");
    expect(getLookupToolCategoryLabel("search_memory")).toBe("相关记忆");
    expect(getLookupToolCategoryLabel("read_past_turns")).toBe("早期对话");
    expect(getLookupToolCategoryLabel("investigate_entity")).toBe("综合查档");
  });

  it("renders collapsible 查阅记录 capsule with pin/mute & memory jumps without disturbing composer draft, plus legacy sceneBrief and live streaming labels", () => {
    const onToggleLorePin = vi.fn();
    const onToggleLoreMute = vi.fn();
    const onJumpToSourceNode = vi.fn();
    const onEditMemory = vi.fn();

    const detail: SessionDetailDto = {
      session: makeSession(),
      ancestry: makeNodes(),
      activeWorldSnapshot: null,
      sleepPending: false,
      serverNowMs: 1_765_000_005_000,
    };

    const liveStream: SessionStreamEntry = {
      sessionId: "sess_a5",
      kind: "turn",
      status: "streaming",
      turnId: "turn_1",
      userNodeId: null,
      assistantNodeId: "pending_turn_1",
      targetNodeId: null,
      optimisticUserText: "问起码头旧事",
      thinking: "",
      content: "",
      sceneBrief: null,
      usedPrewarmedBrief: false,
      activeToolLabel: "正在翻阅世界书…",
      liveLookupSteps: [
        {
          callId: "c1",
          categoryLabel: "世界书",
          streamingLabel: "正在翻阅世界书…",
          query: "雾钟港码头",
          summary: null,
          done: false,
        },
      ],
      startedAtMs: 1_765_000_005_000,
    };

    const { container, rerender } = wrapUi(
      <ChatStage
        sessionId="sess_a5"
        sessionDetail={detail}
        isInitialLoading={false}
        isError={false}
        onRetryLoad={() => undefined}
        character={{
          id: "char_1",
          name: "白井雾",
          description: "",
          personality: "",
          scenario: "",
          firstMes: "",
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
          createdAtMs: 1,
          updatedAtMs: 1,
        }}
        persona={{
          id: "pers_1",
          name: "阿明",
          description: "",
          isDefault: true,
          version: 1,
          createdAtMs: 1,
          updatedAtMs: 1,
        }}
        hasConnectedProvider
        memories={[] as MemoryItemDto[]}
        pendingExtractionCount={0}
        serverOffsetMs={0}
        streamEntry={liveStream}
        isAssistStreaming={false}
        showMarginNotes
        onToggleMarginNotes={() => undefined}
        flashNodeId={null}
        onOpenContext={() => undefined}
        onOpenPersonaPicker={() => undefined}
        onSendTurn={async () => ({ ok: true })}
        onStopTurn={() => undefined}
        onStartAssist={async () => ({ ok: true })}
        onStopAssist={() => undefined}
        onSwipeNode={() => undefined}
        onContinueNode={() => undefined}
        onEditNode={async () => true}
        onToggleStar={() => undefined}
        onSelectBranch={() => undefined}
        onSwitchGreeting={() => undefined}
        onForkFromNode={() => undefined}
        onLoopForkFromNode={async () => true}
        onDeleteSubtree={async () => true}
        onDismissAborted={() => undefined}
        pinnedLoreEntryIds={["entry_pin_1"]}
        mutedLoreEntryIds={["entry_mute_1"]}
        onToggleLorePin={onToggleLorePin}
        onToggleLoreMute={onToggleLoreMute}
        onJumpToSourceNode={onJumpToSourceNode}
        onEditMemory={onEditMemory}
      />,
    );

    // Live streaming shows natural Chinese lookup status & live lookup capsule
    expect(screen.getByTestId("active-stream-row").textContent).toContain(
      "正在翻阅世界书…",
    );
    expect(screen.getByTestId("live-lookup-capsule")).toBeTruthy();
    assertNoBannedJargon(container);

    // Switch to idle state to interact with pin/mute & preserve unsaved composer draft
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    rerender(
      <QueryClientProvider client={qc}>
        <AppToastProvider>
          <ActionTooltipProvider>
            <ChatStage
              sessionId="sess_a5"
              sessionDetail={detail}
              isInitialLoading={false}
              isError={false}
              onRetryLoad={() => undefined}
              character={{
                id: "char_1",
                name: "白井雾",
                description: "",
                personality: "",
                scenario: "",
                firstMes: "",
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
                createdAtMs: 1,
                updatedAtMs: 1,
              }}
              persona={{
                id: "pers_1",
                name: "阿明",
                description: "",
                isDefault: true,
                version: 1,
                createdAtMs: 1,
                updatedAtMs: 1,
              }}
              hasConnectedProvider
              memories={[] as MemoryItemDto[]}
              pendingExtractionCount={0}
              serverOffsetMs={0}
              streamEntry={null}
              isAssistStreaming={false}
              showMarginNotes
              onToggleMarginNotes={() => undefined}
              flashNodeId={null}
              onOpenContext={() => undefined}
              onOpenPersonaPicker={() => undefined}
              onSendTurn={async () => ({ ok: true })}
              onStopTurn={() => undefined}
              onStartAssist={async () => ({ ok: true })}
              onStopAssist={() => undefined}
              onSwipeNode={() => undefined}
              onContinueNode={() => undefined}
              onEditNode={async () => true}
              onToggleStar={() => undefined}
              onSelectBranch={() => undefined}
              onSwitchGreeting={() => undefined}
              onForkFromNode={() => undefined}
              onLoopForkFromNode={async () => true}
              onDeleteSubtree={async () => true}
              onDismissAborted={() => undefined}
              pinnedLoreEntryIds={["entry_pin_1"]}
              mutedLoreEntryIds={["entry_mute_1"]}
              onToggleLorePin={onToggleLorePin}
              onToggleLoreMute={onToggleLoreMute}
              onJumpToSourceNode={onJumpToSourceNode}
              onEditMemory={onEditMemory}
            />
          </ActionTooltipProvider>
        </AppToastProvider>
      </QueryClientProvider>,
    );

    // Type dirty draft in ComposerDock
    const composer = screen.getByRole("textbox");
    fireEvent.change(composer, { target: { value: "尚未发送的珍贵草稿" } });

    // Legacy sceneBrief remains read-only collapsible compatible on root node
    const rootRow = screen.getByTestId("turn-row-node_root");
    const briefTrigger = within(rootRow).getByRole("button", {
      name: /幕后推演/,
    });
    fireEvent.click(briefTrigger);
    expect(rootRow.textContent).toContain("历史老会话只读简报：雨声拍打木窗。");

    // Collapsed by default: 「查阅记录 · 4 项」
    const capsuleTrigger = screen.getByTestId("lookup-capsule-node_a1");
    expect(capsuleTrigger.textContent).toContain("查阅记录 · 4 项");
    expect(capsuleTrigger.getAttribute("aria-expanded")).toBe("false");

    fireEvent.click(capsuleTrigger);
    const panel = screen.getByTestId("lookup-capsule-panel-node_a1");
    expect(panel.textContent).toContain("沙姜白切猪手");
    expect(panel.textContent).toContain("综合查档");
    expect(panel.textContent).toContain("第 2 轮补查");

    // Inline pin & mute toggles
    const pinBtn = within(panel).getByTestId("lore-pin-entry_pin_1");
    expect(pinBtn.getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(pinBtn);
    expect(onToggleLorePin).toHaveBeenCalledWith("entry_pin_1", "沙姜白切猪手");

    const muteBtn = within(panel).getByTestId("lore-mute-entry_mute_1");
    expect(muteBtn.getAttribute("aria-pressed")).toBe("true");
    fireEvent.click(muteBtn);
    expect(onToggleLoreMute).toHaveBeenCalledWith("entry_mute_1", "旧港宵禁告示");

    // Memory jump & edit buttons
    fireEvent.click(within(panel).getByTestId("lookup-memory-jump-mem_box_1"));
    expect(onJumpToSourceNode).toHaveBeenCalledWith("node_root");
    fireEvent.click(within(panel).getByTestId("lookup-memory-edit-mem_box_1"));
    expect(onEditMemory).toHaveBeenCalledWith("mem_box_1");

    // Past-turn jump button
    fireEvent.click(within(panel).getByTestId("lookup-turn-jump-node_root"));
    expect(onJumpToSourceNode).toHaveBeenCalledTimes(2);

    // Dirty composer draft is completely preserved!
    expect((composer as HTMLTextAreaElement).value).toBe("尚未发送的珍贵草稿");
    assertNoBannedJargon(container);
  });

  it("renders ContextParamsView pin/mute manager and on-demand lookup token breakdown without clobbering dirty sampling draft", async () => {
    const inspectorPayload: PromptInspectorPayload = {
      sessionId: "sess_a5",
      activeLeafId: "node_a1",
      budgetTokens: 16_384,
      usedTokens: 1_820,
      remainingTokens: 14_564,
      calibrationFactor: 1.0,
      antiGodmoddingEnabled: true,
      directorsNote: "",
      triggeredLorebookIds: ["entry_pin_1"],
      injectedMemoryIds: [],
      pinnedLorebookIds: ["entry_pin_1"],
      mutedLorebookIds: ["entry_mute_1"],
      dossierTokens: 312,
      dossierRefs: [
        {
          kind: "lorebook",
          id: "entry_pin_1",
          title: "沙姜白切猪手",
          snippet: "冰镇脆爽",
          lorebookId: "lb_1",
        },
      ],
      includedEpisodeSummaries: 0,
      includedVerbatimTurns: 2,
      droppedVerbatimTurns: 0,
      mesExampleIncluded: false,
      sections: [
        {
          id: "lore-entry_pin_1",
          label: "世界书：沙姜白切猪手",
          tier: "knowledge",
          role: "system",
          tokens: 120,
          included: true,
          truncated: false,
          reason: "pinned",
          preview: "冰镇脆爽，蘸沙姜蓉。",
        },
        {
          id: "reference-dossier",
          label: "按需查档资料",
          tier: "knowledge",
          role: "system",
          tokens: 312,
          included: true,
          truncated: false,
          reason: null,
          preview: "沙姜白切猪手摘录",
        },
      ],
      compiledSystemPrompt: "static\n\ndynamic",
      staticSystemPrefix: "static",
      dynamicContext: "dynamic",
      postHistoryTail: "",
      compiledMessages: [],
      serverNowMs: 1_765_000_005_000,
    };

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (input) => {
        const url = String(input);
        if (url.includes("/prompt-inspector")) {
          return new Response(JSON.stringify(inspectorPayload), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(JSON.stringify(makeSession({ version: 5 })), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      });

    const onRemovePinnedLore = vi.fn(async () => 4);
    const onRemoveMutedLore = vi.fn(async () => 5);

    const { container } = wrapUi(
      <ContextParamsView
        sessionId="sess_a5"
        session={makeSession()}
        lorebooks={makeLorebooks()}
        isStreaming={false}
        onBackToChat={() => undefined}
        onReloadLatest={async () => undefined}
        onRegisterDirtyGuard={() => undefined}
        onRemovePinnedLore={onRemovePinnedLore}
        onRemoveMutedLore={onRemoveMutedLore}
      />,
    );

    await screen.findByTestId("context-dossier-breakdown");
    expect(screen.getByTestId("context-dossier-breakdown").textContent).toContain(
      "312",
    );
    expect(screen.getByTestId("context-lore-prefs-section").textContent).toContain(
      "沙姜白切猪手",
    );
    expect(screen.getByTestId("context-lore-prefs-section").textContent).toContain(
      "旧港宵禁告示",
    );

    // Dirty the director note draft BEFORE clicking remove on pinned/muted lore
    const noteBox = screen.getByTestId(
      "param-textarea-directorsNote",
    ) as HTMLTextAreaElement;
    fireEvent.change(noteBox, { target: { value: "保持雨夜低沉节奏" } });

    fireEvent.click(screen.getByTestId("remove-pinned-entry_pin_1"));
    await waitFor(() => {
      expect(onRemovePinnedLore).toHaveBeenCalledWith("entry_pin_1");
    });
    expect(noteBox.value).toBe("保持雨夜低沉节奏");

    fireEvent.click(screen.getByTestId("remove-muted-entry_mute_1"));
    await waitFor(() => {
      expect(onRemoveMutedLore).toHaveBeenCalledWith("entry_mute_1");
    });
    // Allow the resolved version promise (5) to commit to React state before pressing Save
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(noteBox.value).toBe("保持雨夜低沉节奏");

    // Saving the dirty note after independent pin/mute removals uses bumped expectedVersion=5 (no self-412)
    fireEvent.click(
      within(screen.getByTestId("dirty-save-bar")).getByRole("button", {
        name: /保存/,
      }),
    );
    await waitFor(async () => {
      const patchCall = fetchSpy.mock.calls.find(([input, init]) => {
        const method =
          (init as RequestInit | undefined)?.method ??
          (input instanceof Request ? input.method : "GET");
        return method.toUpperCase() === "PATCH";
      });
      expect(patchCall).toBeTruthy();
      const [input, init] = patchCall ?? [];
      const bodyRaw =
        (init as RequestInit | undefined)?.body !== undefined
          ? String((init as RequestInit).body)
          : input instanceof Request
            ? await input.clone().text()
            : "{}";
      const parsedBody = JSON.parse(bodyRaw) as {
        expectedVersion?: number;
        samplingParams?: { directorsNote?: string };
      };
      expect(parsedBody.expectedVersion).toBe(5);
      expect(parsedBody.samplingParams?.directorsNote).toBe("保持雨夜低沉节奏");
    });

    assertNoBannedJargon(container);
  });

  it("renames director slot to 检索助手 and displays all 3 fallback labels clearly", () => {
    const providers: BootstrapResponse["providers"] = [
      {
        id: "prov_chat",
        name: "旗舰对话端点",
        kind: "openai-compatible",
        baseUrl: "https://chat.example.test/v1",
        apiKeyMask: "****1111",
        hasApiKey: true,
        defaultModel: "flagship-v1",
        useOutboundProxy: false,
        isBuiltin: false,
        version: 1,
        createdAtMs: 1,
        updatedAtMs: 2,
      },
      {
        id: "prov_fast",
        name: "轻量快模型端点",
        kind: "openai-compatible",
        baseUrl: "https://fast.example.test/v1",
        apiKeyMask: "****2222",
        hasApiKey: true,
        defaultModel: "flash-v1",
        useOutboundProxy: false,
        isBuiltin: false,
        version: 1,
        createdAtMs: 1,
        updatedAtMs: 1,
      },
    ];

    const baseProps = {
      providers,
      outboundProxyConfigured: false,
      probeResults: {},
      probedModels: {},
      probingKey: null,
      isInitialLoading: false,
      isError: false,
      initialScrollTop: 0,
      onScrollTopChange: () => undefined,
      onRetry: () => undefined,
      onCreateProvider: () => undefined,
      onOpenProvider: () => undefined,
      onBindSlot: async () => true,
      onProbeProvider: async () => null,
    };

    // 1) Unbound director + memory bound -> follows 记忆抽取
    const { container, unmount } = wrapUi(
      <ProviderOverviewView
        {...baseProps}
        effectiveArchivistSlot={{
          sourceSlot: "memory",
          providerId: "prov_fast",
          modelId: "flash-v1",
          isFallback: true,
        }}
        slots={[
          { slot: "chat", providerId: "prov_chat", modelId: "flagship-v1", updatedAtMs: 1 },
          { slot: "director", providerId: null, modelId: "", updatedAtMs: 1 },
          { slot: "memory", providerId: "prov_fast", modelId: "flash-v1", updatedAtMs: 1 },
          { slot: "embedding", providerId: null, modelId: "", updatedAtMs: 1 },
          { slot: "image", providerId: null, modelId: "", updatedAtMs: 1 },
        ]}
      />,
    );
    const rowMem = screen.getByTestId("model-slot-row-director");
    expect(rowMem.textContent).toContain("离线索引");
    expect(rowMem.textContent).not.toContain("后台导演");
    expect(screen.getByTestId("slot-director-fallback").textContent).toBe(
      "未绑定 · 当前跟随「记忆整理」",
    );
    assertNoBannedJargon(container);
    unmount();

    // 2) Unbound director + unbound memory + chat bound -> follows 主对话 (recommend fast model)
    const viewChat = wrapUi(
      <ProviderOverviewView
        {...baseProps}
        effectiveArchivistSlot={{
          sourceSlot: "chat",
          providerId: "prov_chat",
          modelId: "flagship-v1",
          isFallback: true,
        }}
        slots={[
          { slot: "chat", providerId: "prov_chat", modelId: "flagship-v1", updatedAtMs: 1 },
          { slot: "director", providerId: null, modelId: "", updatedAtMs: 1 },
          { slot: "memory", providerId: null, modelId: "", updatedAtMs: 1 },
          { slot: "embedding", providerId: null, modelId: "", updatedAtMs: 1 },
          { slot: "image", providerId: null, modelId: "", updatedAtMs: 1 },
        ]}
      />,
    );
    expect(screen.getByTestId("slot-director-fallback").textContent).toBe(
      "未绑定 · 当前跟随「主对话」（建议绑定轻量快模型）",
    );
    assertNoBannedJargon(viewChat.container);
    viewChat.unmount();

    // 3) Explicitly bound director -> no fallback badge
    const viewBound = wrapUi(
      <ProviderOverviewView
        {...baseProps}
        effectiveArchivistSlot={{
          sourceSlot: "director",
          providerId: "prov_fast",
          modelId: "flash-v1",
          isFallback: false,
        }}
        slots={[
          { slot: "chat", providerId: "prov_chat", modelId: "flagship-v1", updatedAtMs: 1 },
          { slot: "director", providerId: "prov_fast", modelId: "flash-v1", updatedAtMs: 1 },
          { slot: "memory", providerId: null, modelId: "", updatedAtMs: 1 },
          { slot: "embedding", providerId: null, modelId: "", updatedAtMs: 1 },
          { slot: "image", providerId: null, modelId: "", updatedAtMs: 1 },
        ]}
      />,
    );
    expect(screen.queryByTestId("slot-director-fallback")).toBeNull();
    assertNoBannedJargon(viewBound.container);
    viewBound.unmount();
  });

  it("M4: serializes concurrent lore toggles with expectedVersion, isolates failed rollback per id, replays 412 once, and awaits pending removal on immediate save", async () => {
    const qc = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const initialSession = makeSession({
      id: "sess_m4",
      version: 1,
      samplingParams: { executionMode: "singularity" },
    });
    const makeDetail = (session: SessionSummaryDto): SessionDetailDto => ({
      session,
      ancestry: [],
      activeWorldSnapshot: null,
      sleepPending: false,
      serverNowMs: 1_765_000_000_000,
    });
    const initialBootstrap: BootstrapResponse = {
      version: "0.1.0",
      devMode: false,
      outboundProxyConfigured: false,
      providers: [],
      slots: [],
      effectiveArchivistSlot: null,
      characters: [],
      personas: [],
      sessions: [initialSession],
      serverNowMs: 1_765_000_000_000,
    };
    qc.setQueryData(queryKeys.sessionDetail("sess_m4"), makeDetail(initialSession));
    qc.setQueryData(queryKeys.bootstrap(), initialBootstrap);

    const patchLog: Array<{
      readonly expectedVersion?: number;
      readonly pinned?: readonly string[] | null;
      readonly muted?: readonly string[] | null;
    }> = [];
    const resolvers: Array<(res: Response) => void> = [];
    let serverVersion = 1;
    let serverPinned: string[] = [];
    let mode: "deferred" | "fail_second" | "conflict_once" = "deferred";
    let conflictInjected = false;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      const method = (
        init?.method ?? (input instanceof Request ? input.method : "GET")
      ).toUpperCase();

      if (method === "GET" && url.includes("/api/sessions/sess_m4")) {
        return new Response(
          JSON.stringify(
            makeDetail(
              makeSession({
                id: "sess_m4",
                version: serverVersion,
                samplingParams: {
                  executionMode: "singularity",
                  ...(serverPinned.length > 0 ? { pinnedLoreEntryIds: serverPinned } : {}),
                },
              }),
            ),
          ),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      if (method === "PATCH" && url.includes("/api/sessions/sess_m4")) {
        const raw =
          typeof init?.body === "string"
            ? init.body
            : input instanceof Request
              ? await input.clone().text()
              : "{}";
        const body = JSON.parse(raw) as {
          expectedVersion?: number;
          samplingParams?: {
            pinnedLoreEntryIds?: string[] | null;
            mutedLoreEntryIds?: string[] | null;
          };
        };
        patchLog.push({
          expectedVersion: body.expectedVersion,
          pinned: body.samplingParams?.pinnedLoreEntryIds,
          muted: body.samplingParams?.mutedLoreEntryIds,
        });

        if (mode === "deferred") {
          return new Promise<Response>((resolve) => {
            resolvers.push(resolve);
          });
        }
        if (mode === "fail_second") {
          return new Response(
            JSON.stringify({
              error: { code: "INTERNAL_ERROR", message: "boom", requestId: "r1" },
              serverNowMs: Date.now(),
            }),
            { status: 500, headers: { "Content-Type": "application/json" } },
          );
        }
        if (mode === "conflict_once" && !conflictInjected) {
          conflictInjected = true;
          serverVersion = 9;
          serverPinned = ["e_1", "e_2", "e_external"];
          return new Response(
            JSON.stringify({
              error: {
                code: "CONFLICT_STALE_VERSION",
                message: "stale version",
                requestId: "r412",
              },
              serverNowMs: Date.now(),
            }),
            { status: 412, headers: { "Content-Type": "application/json" } },
          );
        }
        serverVersion = (body.expectedVersion ?? serverVersion) + 1;
        serverPinned = [...(body.samplingParams?.pinnedLoreEntryIds ?? [])];
        return new Response(
          JSON.stringify(
            makeSession({
              id: "sess_m4",
              version: serverVersion,
              samplingParams: {
                executionMode: "singularity",
                ...(serverPinned.length > 0 ? { pinnedLoreEntryIds: serverPinned } : {}),
              },
            }),
          ),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }

      return new Response("{}", { status: 200 });
    });

    const wrapper = ({ children }: { readonly children: React.ReactNode }) => (
      <QueryClientProvider client={qc}>
        <AppToastProvider>
          <ActionTooltipProvider>{children}</ActionTooltipProvider>
        </AppToastProvider>
      </QueryClientProvider>
    );

    const { result } = renderHook(
      () => {
        const stream = useSessionStreamMap();
        return useChatActions({ stream });
      },
      { wrapper },
    );

    // 1) Fire two concurrent toggles for e_1 and e_2
    let p1!: Promise<number | null>;
    let p2!: Promise<number | null>;
    act(() => {
      p1 = result.current.toggleSessionLorePreference("sess_m4", "e_1", "pin", "词条一");
      p2 = result.current.toggleSessionLorePreference("sess_m4", "e_2", "pin", "词条二");
    });

    await waitFor(() => {
      expect(patchLog).toHaveLength(1);
    });
    // Must be serialized: only e_1 sent first with expectedVersion=1 (not e_2!)
    expect(patchLog[0]).toEqual({
      expectedVersion: 1,
      pinned: ["e_1"],
      muted: null,
    });

    // Resolve e_1 -> version=2, then e_2 automatically fires with expectedVersion=2 and BOTH ids
    serverVersion = 2;
    serverPinned = ["e_1"];
    resolvers.shift()?.(
      new Response(
        JSON.stringify(
          makeSession({
            id: "sess_m4",
            version: 2,
            samplingParams: {
              executionMode: "singularity",
              pinnedLoreEntryIds: ["e_1"],
            },
          }),
        ),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    await waitFor(() => {
      expect(patchLog).toHaveLength(2);
    });
    expect(patchLog[1]).toEqual({
      expectedVersion: 2,
      pinned: ["e_1", "e_2"],
      muted: null,
    });

    serverVersion = 3;
    serverPinned = ["e_1", "e_2"];
    resolvers.shift()?.(
      new Response(
        JSON.stringify(
          makeSession({
            id: "sess_m4",
            version: 3,
            samplingParams: {
              executionMode: "singularity",
              pinnedLoreEntryIds: ["e_1", "e_2"],
            },
          }),
        ),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    expect(await p1).toBe(2);
    expect(await p2).toBe(3);

    // 2) Failed e_3 rollback MUST keep e_1 and e_2 intact
    mode = "fail_second";
    const r3 = await act(async () =>
      result.current.toggleSessionLorePreference("sess_m4", "e_3", "pin", "词条三"),
    );
    expect(r3).toBeNull();
    const afterFail = qc.getQueryData<SessionDetailDto>(
      queryKeys.sessionDetail("sess_m4"),
    );
    expect(afterFail?.session.samplingParams.pinnedLoreEntryIds).toEqual(["e_1", "e_2"]);

    // 3) 412 conflict fetches latest (with e_external, v9) and replays e_4 once -> v10
    mode = "conflict_once";
    const r4 = await act(async () =>
      result.current.toggleSessionLorePreference("sess_m4", "e_4", "pin", "词条四"),
    );
    expect(r4).toBe(10);
    const lastPatch = patchLog[patchLog.length - 1];
    expect(lastPatch).toEqual({
      expectedVersion: 9,
      pinned: ["e_1", "e_2", "e_external", "e_4"],
      muted: null,
    });

    // 4) Immediate Save right after clicking remove (no setTimeout(0)) awaits removal & uses bumped version
    let resolveRemove!: (v: number) => void;
    const pendingRemove = new Promise<number>((resolve) => {
      resolveRemove = resolve;
    });
    const savePatches: Array<number | undefined> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      const method = (
        init?.method ?? (input instanceof Request ? input.method : "GET")
      ).toUpperCase();
      if (url.includes("/prompt-inspector")) {
        return new Response(
          JSON.stringify({
            sessionId: "sess_a5",
            activeLeafId: "node_a1",
            budgetTokens: 16_384,
            usedTokens: 500,
            remainingTokens: 15_884,
            calibrationFactor: 1.0,
            antiGodmoddingEnabled: true,
            directorsNote: "",
            triggeredLorebookIds: [],
            injectedMemoryIds: [],
            pinnedLorebookIds: ["entry_pin_1"],
            mutedLorebookIds: [],
            dossierTokens: 0,
            dossierRefs: [],
            includedEpisodeSummaries: 0,
            includedVerbatimTurns: 1,
            droppedVerbatimTurns: 0,
            mesExampleIncluded: false,
            sections: [],
            compiledSystemPrompt: "s",
            staticSystemPrefix: "s",
            dynamicContext: "",
            postHistoryTail: "",
            compiledMessages: [],
            serverNowMs: Date.now(),
          } satisfies PromptInspectorPayload),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (method === "PATCH") {
        const raw =
          typeof init?.body === "string"
            ? init.body
            : input instanceof Request
              ? await input.clone().text()
              : "{}";
        const body = JSON.parse(raw) as { expectedVersion?: number };
        savePatches.push(body.expectedVersion);
        return new Response(JSON.stringify(makeSession({ version: 5 })), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 200 });
    });

    wrapUi(
      <ContextParamsView
        sessionId="sess_a5"
        session={makeSession({ version: 3 })}
        lorebooks={makeLorebooks()}
        isStreaming={false}
        onBackToChat={() => undefined}
        onReloadLatest={async () => undefined}
        onRegisterDirtyGuard={() => undefined}
        onRemovePinnedLore={() => pendingRemove}
        onRemoveMutedLore={async () => 4}
      />,
    );
    await screen.findByTestId("context-lore-prefs-section");
    fireEvent.change(screen.getByTestId("param-textarea-directorsNote"), {
      target: { value: "即时保存防伪412" },
    });
    // Click remove, then click Save synchronously BEFORE pendingRemove resolves!
    fireEvent.click(screen.getByTestId("remove-pinned-entry_pin_1"));
    fireEvent.click(
      within(screen.getByTestId("dirty-save-bar")).getByRole("button", {
        name: /保存/,
      }),
    );
    // PATCH must NOT fire with stale version=3 while remove is still in-flight
    await Promise.resolve();
    expect(savePatches).toHaveLength(0);
    resolveRemove(4);
    await waitFor(() => {
      expect(savePatches).toEqual([4]);
    });
  });

  it("M8 & L1/L2: localizes all PromptInspector section reasons with neutral fallback and uses accurate recent-lookup / priority-pin copy", async () => {
    const inspectorWithReasons: PromptInspectorPayload = {
      sessionId: "sess_a5",
      activeLeafId: "node_a1",
      budgetTokens: 16_384,
      usedTokens: 4_000,
      remainingTokens: 12_384,
      calibrationFactor: 1.0,
      antiGodmoddingEnabled: true,
      directorsNote: "",
      triggeredLorebookIds: ["e_rx", "e_st"],
      injectedMemoryIds: [],
      pinnedLorebookIds: [],
      mutedLorebookIds: [],
      dossierTokens: 0,
      dossierRefs: [],
      includedEpisodeSummaries: 0,
      includedVerbatimTurns: 2,
      droppedVerbatimTurns: 3,
      mesExampleIncluded: false,
      sections: [
        {
          id: "lore-e_rx",
          label: "世界书：暗码规则",
          tier: "knowledge",
          role: "system",
          tokens: 40,
          included: true,
          truncated: false,
          reason: "regex",
          preview: "暗码",
        },
        {
          id: "lore-e_st",
          label: "世界书：雾钟余音",
          tier: "knowledge",
          role: "system",
          tokens: 40,
          included: true,
          truncated: false,
          reason: "sticky",
          preview: "余音",
        },
        {
          id: "mes-example",
          label: "对话范例",
          tier: "history",
          role: "system",
          tokens: 100,
          included: false,
          truncated: false,
          reason: "yielded_to_history",
          preview: "范例",
        },
        {
          id: "mes-example-part",
          label: "对话范例二",
          tier: "history",
          role: "system",
          tokens: 50,
          included: true,
          truncated: true,
          reason: "partially_yielded_to_history",
          preview: "部分范例",
        },
        {
          id: "verbatim-history",
          label: "对话历史（2 条）",
          tier: "history",
          role: "user",
          tokens: 300,
          included: true,
          truncated: true,
          reason: "windowed_to_budget",
          preview: "历史",
        },
        {
          id: "dropped-history",
          label: "已滑出窗口的历史消息（3 条）",
          tier: "history",
          role: "user",
          tokens: 0,
          included: false,
          truncated: false,
          reason: "slid_out_of_window",
          preview: "滑出",
        },
        {
          id: "disabled-block",
          label: "世界知识块",
          tier: "core",
          role: "system",
          tokens: 0,
          included: false,
          truncated: false,
          reason: "preset_block_disabled",
          preview: "停用",
        },
        {
          id: "unknown-block",
          label: "扩展分段",
          tier: "core",
          role: "system",
          tokens: 10,
          included: true,
          truncated: false,
          reason: "some_future_internal_code",
          preview: "扩展",
        },
      ],
      compiledSystemPrompt: "s",
      staticSystemPrefix: "s",
      dynamicContext: "",
      postHistoryTail: "",
      compiledMessages: [],
      serverNowMs: Date.now(),
    };

    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(inspectorWithReasons), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    const { container } = wrapUi(
      <ContextParamsView
        sessionId="sess_a5"
        session={makeSession({ samplingParams: { executionMode: "singularity" } })}
        lorebooks={makeLorebooks()}
        lastTurnRetrievedTrace={[
          {
            toolName: "search_lorebook",
            query: "猪手",
            hitCount: 1,
            round: 1,
            refs: [{ kind: "lorebook", id: "entry_pin_1", title: "沙姜白切猪手" }],
          },
        ]}
        isStreaming={false}
        onBackToChat={() => undefined}
        onReloadLatest={async () => undefined}
        onRegisterDirtyGuard={() => undefined}
      />,
    );

    await screen.findByTestId("context-hit-breakdown");
    // L2: copy should refer to 最近一次查阅 instead of 上一轮回复
    expect(screen.getByTestId("context-dossier-breakdown").textContent).toContain(
      "最近一次查阅实际引用了 1 项查阅资料",
    );
    expect(screen.getByTestId("context-dossier-breakdown").textContent).not.toContain(
      "上一轮回复实际引用了",
    );

    // Expand other compiled sections
    fireEvent.click(screen.getByRole("button", { name: /查看其他编译分段/ }));
    const text = screen.getByTestId("context-hit-breakdown").textContent ?? "";
    expect(text).toContain("规则命中");
    expect(text).toContain("持续生效");
    expect(text).toContain("已让位于历史");
    expect(text).toContain("部分让位于历史");
    expect(text).toContain("已按窗口裁减");
    expect(text).toContain("已滑出近期窗口");
    expect(text).toContain("预设分段已停用");
    expect(text).toContain("已调整");
    expect(text).not.toMatch(/[a-z]+_[a-z]+/);
    assertNoBannedJargon(container);
  });
});
