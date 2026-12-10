import type {
  CharacterDto,
  MessageNodeDto,
  PromptInspectorPayload,
  SessionSummaryDto,
} from "@parallax/shared";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EmptyChatStage } from "../chat/EmptyChatStage.tsx";
import { TurnRow } from "../chat/TurnRow.tsx";
import { ContextParamsView } from "../context/ContextParamsView.tsx";
import {
  getLookupToolCategoryLabel,
  getLookupToolStreamingLabel,
} from "../hooks/useSessionStreamMap.ts";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";

const NOW = 1_770_000_000_000;

const CHAR: CharacterDto = {
  id: "char_1",
  name: "许知微",
  description: "吉他手",
  personality: "",
  scenario: "",
  firstMes: "嗯。",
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

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("S3 workspace [自动 | 深查] copy, default classic mode, and legacy 5-tool trace compatibility", () => {
  it("maps new 2-tool + auto-hybrid names and retains read-only legacy 5-tool labels", () => {
    expect(getLookupToolCategoryLabel("search_archive")).toBe("检索档案");
    expect(getLookupToolCategoryLabel("read_entry")).toBe("精读条目");
    expect(getLookupToolCategoryLabel("auto_hybrid_lore")).toBe("自动联想");
    expect(getLookupToolStreamingLabel("search_archive")).toBe("正在检索档案…");
    expect(getLookupToolStreamingLabel("read_entry")).toBe("正在精读条目…");

    // Read-only compatibility for legacy 5-tool traces
    expect(getLookupToolCategoryLabel("search_lorebook")).toBe("世界书");
    expect(getLookupToolCategoryLabel("get_lorebook_entry")).toBe("世界书");
    expect(getLookupToolCategoryLabel("search_memory")).toBe("相关记忆");
    expect(getLookupToolCategoryLabel("read_past_turns")).toBe("早期对话");
    expect(getLookupToolCategoryLabel("investigate_entity")).toBe("综合查档");
  });

  it("renders legacy 5-tool and new 2-tool retrievedTrace capsules without leaking raw English tool names", () => {
    const node: MessageNodeDto = {
      id: "msg_1",
      sessionId: "sess_1",
      parentId: "msg_0",
      role: "assistant",
      content: "排练室钥匙在琴盒夹层里。",
      siblingIndex: 0,
      siblingCount: 1,
      siblingIds: ["msg_1"],
      greetingIndex: null,
      starred: false,
      metadata: {
        retrievedTrace: [
          {
            toolName: "investigate_entity",
            query: "星尘舞台",
            hitCount: 1,
            round: 1,
            refs: [
              { kind: "lorebook", id: "lbe_1", title: "星尘舞台", lorebookId: "lbk_1" },
            ],
          },
          {
            toolName: "search_archive",
            query: "琴盒",
            hitCount: 1,
            round: 1,
            refs: [
              { kind: "lorebook", id: "lbe_2", title: "吉他盒夹层", lorebookId: "lbk_1" },
            ],
          },
          {
            toolName: "auto_hybrid_lore",
            query: "「嗯，没有啦，谢谢」",
            hitCount: 1,
            round: 1,
            refs: [
              { kind: "lorebook", id: "lbe_3", title: "测试条目", lorebookId: "lbk_1" },
            ],
          },
        ],
      },
      episodeSummary: null,
      memoryExtractedAt: null,
      version: 1,
      createdAtMs: NOW,
      updatedAtMs: NOW,
    };

    const { container } = render(
      <ActionTooltipProvider>
        <TurnRow
          node={node}
          turnNumber={1}
          isFirst={false}
          isLast={true}
          isActiveLeaf={true}
          isFlashing={false}
          isLiveMode={false}
          showMarginNotes={false}
          isStreamingSession={false}
          characterName="许知微"
          personaName="玩家"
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
      </ActionTooltipProvider>,
    );

    const toggle = screen.getByRole("button", { name: /查阅记录/ });
    fireEvent.click(toggle);
    const text = container.textContent ?? "";
    expect(text).toContain("综合查档");
    expect(text).toContain("检索档案");
    expect(text).toContain("「嗯，没有啦，谢谢」");
    expect(text).not.toContain("「「");
    expect(text).not.toContain("」」");
    expect(text).not.toContain("search_archive");
    expect(text).not.toContain("investigate_entity");
  });

  it("omits retired executionMode [自动 | 深查] switcher on EmptyChatStage new-chat view", () => {
    const onCreateSession = vi.fn(async () => undefined);
    render(
      <ActionTooltipProvider>
        <EmptyChatStage
          mode="new-chat"
          characters={[CHAR]}
          personas={[]}
          hasConnectedProvider={true}
          preselectedCharacterId="char_1"
          onCreateSession={onCreateSession}
          onOpenProviders={vi.fn()}
          onOpenCharacters={vi.fn()}
        />
      </ActionTooltipProvider>,
    );

    expect(screen.queryByRole("tab", { name: "自动" })).toBeNull();
    expect(screen.queryByRole("tab", { name: "深查" })).toBeNull();
  });

  const makeInspectorPayload = (sessionId: string): PromptInspectorPayload => ({
    sessionId,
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
    includedVerbatimTurns: 0,
    droppedVerbatimTurns: 0,
    mesExampleIncluded: false,
    sections: [],
    compiledSystemPrompt: "",
    staticSystemPrefix: "",
    dynamicContext: "",
    postHistoryTail: "",
    compiledMessages: [],
    serverNowMs: NOW,
  });

  it("defaults automatic memory extraction switch to on and submits memoryExtractionEnabled=false on save", async () => {
    const inspectorPayload = makeInspectorPayload("sess_1");

    const initialSession: SessionSummaryDto = {
      id: "sess_1",
      characterId: CHAR.id,
      personaId: null,
      title: "排练室闲聊",
      activeLeafId: null,
      samplingParams: { disableSemanticLore: false },
      loopCount: 0,
      messageCount: 0,
      version: 3,
      createdAtMs: NOW,
      updatedAtMs: NOW,
    };

    const patchBodies: Array<Record<string, unknown>> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_input, init) => {
      if (init?.method === "PATCH") {
        const parsed = JSON.parse(String(init.body ?? "{}")) as Record<
          string,
          unknown
        >;
        patchBodies.push(parsed);
        const updated: SessionSummaryDto = {
          ...initialSession,
          samplingParams: { memoryExtractionEnabled: false },
          version: initialSession.version + 1,
          updatedAtMs: NOW + 1,
        };
        return new Response(JSON.stringify(updated), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(JSON.stringify(inspectorPayload), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const onReloadLatest = vi.fn(async () => undefined);

    render(
      <QueryClientProvider client={queryClient}>
        <AppToastProvider>
          <ActionTooltipProvider>
            <ContextParamsView
              sessionId="sess_1"
              session={initialSession}
              isStreaming={false}
              onBackToChat={vi.fn()}
              onReloadLatest={onReloadLatest}
              onRegisterDirtyGuard={vi.fn()}
            />
          </ActionTooltipProvider>
        </AppToastProvider>
      </QueryClientProvider>,
    );

    const samplingSection = await screen.findByTestId("context-sampling-section");
    expect(samplingSection.textContent).toContain("自动提取长期记忆");
    expect(samplingSection.textContent).not.toMatch(
      /RRF|FTS5|bge-m3|rerank_only|memoryExtractionEnabled|semanticLoreEnabled|disableSemanticLore/i,
    );

    const memorySwitch = screen.getByTestId("param-switch-memoryExtraction");
    expect(memorySwitch.getAttribute("aria-checked")).toBe("true");

    fireEvent.click(memorySwitch);
    expect(memorySwitch.getAttribute("aria-checked")).toBe("false");

    const saveBtn = within(
      await screen.findByTestId("dirty-save-bar"),
    ).getByRole("button", { name: /保存改动/ });
    fireEvent.click(saveBtn);

    await waitFor(() => {
      expect(patchBodies).toHaveLength(1);
    });
    expect(patchBodies[0]).toEqual({
      samplingParams: { memoryExtractionEnabled: false },
      expectedVersion: 3,
    });
    expect(memorySwitch.getAttribute("aria-checked")).toBe("false");
  });

  it("reveals keyword-retention switch only for tool retrieval arms and PATCHes clean sampling params", async () => {
    const initialSession: SessionSummaryDto = {
      id: "sess_2",
      characterId: CHAR.id,
      personaId: null,
      title: "图书馆夜谈",
      activeLeafId: null,
      samplingParams: {},
      loopCount: 0,
      messageCount: 0,
      version: 1,
      createdAtMs: NOW,
      updatedAtMs: NOW,
    };

    const patchBodies: Array<Record<string, unknown>> = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_input, init) => {
      if (init?.method === "PATCH") {
        const parsed = JSON.parse(String(init.body ?? "{}")) as Record<
          string,
          unknown
        >;
        patchBodies.push(parsed);
        const updated: SessionSummaryDto = {
          ...initialSession,
          samplingParams: {
            toolRetrievalArm: "catalog_read",
            toolIncludeStKeywords: false,
          },
          version: 2,
          updatedAtMs: NOW + 1,
        };
        return new Response(JSON.stringify(updated), {
          status: 200,
          headers: { "content-type": "application/json" },
        });
      }
      return new Response(JSON.stringify(makeInspectorPayload("sess_2")), {
        status: 200,
        headers: { "content-type": "application/json" },
      });
    });

    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <AppToastProvider>
          <ActionTooltipProvider>
            <ContextParamsView
              sessionId="sess_2"
              session={initialSession}
              isStreaming={false}
              onBackToChat={vi.fn()}
              onReloadLatest={vi.fn(async () => undefined)}
              onRegisterDirtyGuard={vi.fn()}
            />
          </ActionTooltipProvider>
        </AppToastProvider>
      </QueryClientProvider>,
    );

    const samplingSection = await screen.findByTestId("context-sampling-section");
    expect(samplingSection.textContent).toContain("设定检索方式");
    expect(samplingSection.textContent).not.toMatch(
      /st_keyword|catalog_read|rewritten_hybrid|catalog_plus_search|toolRetrievalArm|toolIncludeStKeywords|Fail-Open/i,
    );
    expect(screen.queryByTestId("param-switch-toolIncludeStKeywords")).toBeNull();

    const armSelect = screen.getByTestId("param-select-toolRetrievalArm");
    fireEvent.click(armSelect);
    const catalogOpt = await screen.findByRole("option", {
      name: "精简目录直读",
    });
    fireEvent.pointerMove(catalogOpt);
    fireEvent.pointerDown(catalogOpt);
    fireEvent.mouseUp(catalogOpt);
    fireEvent.click(catalogOpt);

    const keepKeywordsSwitch = await screen.findByTestId(
      "param-switch-toolIncludeStKeywords",
    );
    expect(keepKeywordsSwitch.getAttribute("aria-checked")).toBe("true");
    fireEvent.click(keepKeywordsSwitch);

    const saveBtn = within(
      await screen.findByTestId("dirty-save-bar"),
    ).getByRole("button", { name: /保存改动/ });
    fireEvent.click(saveBtn);

    await waitFor(() => {
      expect(patchBodies).toHaveLength(1);
    });
    expect(patchBodies[0]).toEqual({
      samplingParams: {
        toolRetrievalArm: "catalog_read",
        toolIncludeStKeywords: false,
      },
      expectedVersion: 1,
    });
  });
});
