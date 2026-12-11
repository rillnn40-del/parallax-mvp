import type {
  CharacterDto,
  SessionDetailDto,
  SessionSummaryDto,
  UserPersonaDto,
} from "@parallax/shared";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ChatStage } from "../chat/ChatStage.tsx";
import { ComposerDock } from "../chat/ComposerDock.tsx";
import {
  SafeRpMarkdown,
  formatPairedStraightQuotes,
} from "../chat/SafeRpMarkdown.tsx";
import { ContextParamsView } from "../context/ContextParamsView.tsx";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";
import { formatInteger, formatTokenCount } from "../shared/format.ts";
import {
  buildSessionDisplayMetaMap,
  dedupeSessionTitle,
  resolveSessionDisplayMeta,
} from "../shared/sessionLabel.ts";
import { CommandPalette } from "../shell/CommandPalette.tsx";
import { WorkspaceSidebar } from "../shell/WorkspaceSidebar.tsx";

vi.mock("@tanstack/react-router", () => ({
  Link: ({
    children,
    to,
    ...rest
  }: {
    readonly children?: React.ReactNode;
    readonly to?: string;
    readonly [key: string]: unknown;
  }) => (
    <a href={to ?? "/"} {...rest}>
      {children}
    </a>
  ),
}));

const NOW = 1_750_000_000_000;
const HOUR_MS = 3_600_000;

const CHAR: CharacterDto = {
  id: "char_fog",
  name: "雾钟港·灰潮天文台",
  description: "海雾笼罩的港口天文台",
  personality: "沉稳克制",
  scenario: "深夜候雾室",
  firstMes: "雾钟又响了一遍。",
  alternateGreetings: [],
  systemPrompt: "",
  postHistoryInstructions: "",
  mesExample: "",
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
  createdAtMs: NOW - 200 * HOUR_MS,
  updatedAtMs: NOW - 200 * HOUR_MS,
};

const PERSONA: UserPersonaDto = {
  id: "persona_1",
  name: "周明远",
  description: "访客",
  isDefault: true,
  version: 1,
  createdAtMs: NOW - 200 * HOUR_MS,
  updatedAtMs: NOW - 200 * HOUR_MS,
};

function makeSession(
  overrides: Partial<SessionSummaryDto> & { readonly id: string },
): SessionSummaryDto {
  return {
    characterId: CHAR.id,
    personaId: PERSONA.id,
    title: CHAR.name,
    activeLeafId: null,
    samplingParams: {},
    loopCount: 0,
    messageCount: 12,
    version: 1,
    createdAtMs: NOW - 100 * HOUR_MS,
    updatedAtMs: NOW - 59 * HOUR_MS,
    ...overrides,
  };
}

function makeDetail(session: SessionSummaryDto): SessionDetailDto {
  return {
    session,
    ancestry: [],
    activeWorldSnapshot: null,
    sleepPending: false,
    serverNowMs: NOW,
  };
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("sessionLabel shared archive index & loop title dedupe", () => {
  it("deduplicates chained loop suffixes and derives stable chronological archive indices", () => {
    expect(dedupeSessionTitle("林霖零 (轮回 #1) (轮回 #2)")).toBe(
      "林霖零 (轮回 #2)",
    );
    expect(dedupeSessionTitle("林霖零 (轮回 #1) (轮回 #2) (轮回 #3)")).toBe(
      "林霖零 (轮回 #3)",
    );
    expect(dedupeSessionTitle("初冬粥铺 · 轮回 3")).toBe("初冬粥铺 · 轮回 3");

    const s1 = makeSession({
      id: "s1",
      title: CHAR.name,
      createdAtMs: NOW - 90 * HOUR_MS,
    });
    const s2 = makeSession({
      id: "s2",
      title: CHAR.name,
      createdAtMs: NOW - 60 * HOUR_MS,
    });
    const s3 = makeSession({
      id: "s3",
      title: `${CHAR.name} (轮回 #1) (轮回 #2)`,
      loopCount: 2,
      createdAtMs: NOW - 30 * HOUR_MS,
    });
    const s4 = makeSession({
      id: "s4",
      title: "雾钟港实测 · singularity",
      createdAtMs: NOW - 10 * HOUR_MS,
    });

    const all = [s4, s2, s3, s1];
    const map = buildSessionDisplayMetaMap(all, new Map([[CHAR.id, CHAR.name]]));

    expect(map.get("s1")).toEqual({
      cleanTitle: CHAR.name,
      sidebarTitle: "存档 1",
      archiveLabel: "存档 1",
    });
    expect(map.get("s2")).toEqual({
      cleanTitle: CHAR.name,
      sidebarTitle: "存档 2",
      archiveLabel: "存档 2",
    });
    expect(map.get("s3")).toEqual({
      cleanTitle: `${CHAR.name} (轮回 #2)`,
      sidebarTitle: "轮回 #2",
      archiveLabel: null,
    });
    expect(map.get("s4")).toEqual({
      cleanTitle: "雾钟港实测 · singularity",
      sidebarTitle: "雾钟港实测 · singularity",
      archiveLabel: null,
    });

    expect(resolveSessionDisplayMeta(s2, all, CHAR.name).archiveLabel).toBe(
      "存档 2",
    );
  });
});

describe("SafeRpMarkdown display-layer curly quotes", () => {
  it("converts paired ASCII straight quotes to Chinese curly quotes while keeping code blocks and lone quotes raw", () => {
    expect(formatPairedStraightQuotes('"喀吱——"')).toBe("“喀吱——”");
    expect(formatPairedStraightQuotes('5" 铁管')).toBe('5" 铁管');

    const md = [
      '"外头风湿，炭炉还旺着。"他顿了顿，"周先生，请进屋说话？"',
      "",
      '屋内电台忽然"滋啦"响了一声，旁边立着一根 5" 铁管。',
      "",
      '"你*微微一顿*确定吗？"',
      "",
      '行内代码 `const label = "raw";` 保持原样。',
    ].join("\n");

    const { container } = render(<SafeRpMarkdown content={md} />);
    expect(screen.getByText("“外头风湿，炭炉还旺着。”").className).toContain(
      "oa-voice-dialogue",
    );
    expect(screen.getByText("“周先生，请进屋说话？”").className).toContain(
      "oa-voice-dialogue",
    );
    expect(screen.getByText("“滋啦”").className).toContain("oa-voice-dialogue");
    expect(container.textContent).toContain('5" 铁管');
    expect(container.textContent).toContain("“你微微一顿确定吗？”");
    expect(container.querySelector("code")?.textContent).toBe(
      'const label = "raw";',
    );
  });
});

describe("ChatStage header unification, archive subtitle, and timeline stage-enter", () => {
  it("renders unified borderless header controls with 4em labels, archive subtitle, and session-keyed timeline animation", () => {
    const session = makeSession({ id: "s_2", title: CHAR.name });
    const baseProps = {
      sessionId: session.id,
      sessionDetail: makeDetail(session),
      sessionArchiveLabel: "存档 2",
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
      onChangeReasoningEffort: vi.fn(),
      onChangeToolRetrievalArm: vi.fn(),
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
    };

    const { rerender } = render(
      <AppToastProvider>
        <ActionTooltipProvider>
          <ChatStage {...baseProps} />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );

    expect(screen.getByTestId("chat-persona-trigger").textContent).toContain(
      "存档 2 · 扮演 周明远",
    );

    const reasoningBtn = screen.getByTestId("chat-reasoning-pill");
    const retrievalBtn = screen.getByTestId("chat-retrieval-pill");
    const marginBtn = screen.getByTestId("chat-margin-notes-toggle");
    const contextBtn = screen.getByTestId("chat-context-btn");

    expect(reasoningBtn.className).not.toContain("border ");
    expect(retrievalBtn.className).not.toContain("border ");
    expect(reasoningBtn.querySelectorAll("svg").length).toBe(1);
    expect(retrievalBtn.querySelectorAll("svg").length).toBe(1);
    expect(contextBtn.querySelectorAll("svg").length).toBe(1);
    expect(reasoningBtn.innerHTML).toContain("w-[4em]");
    expect(retrievalBtn.innerHTML).toContain("w-[4em]");
    expect(marginBtn.className).toContain("bg-[var(--oa-fill-soft)]");
    expect(marginBtn.className).toContain("text-[var(--oa-ink-1)]");

    const initialTimeline = screen.getByTestId("chat-timeline-column");
    expect(initialTimeline.className).toContain("oa-stage-enter");

    // Re-rendering with same sessionId (e.g. polling/streaming) keeps the exact same DOM node (no replay)
    rerender(
      <AppToastProvider>
        <ActionTooltipProvider>
          <ChatStage
            {...baseProps}
            pendingExtractionCount={1}
            sessionDetail={makeDetail({ ...session, version: 2 })}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );
    expect(screen.getByTestId("chat-timeline-column")).toBe(initialTimeline);

    // Switching sessionId mounts a fresh animated timeline column
    const otherSession = makeSession({ id: "s_3", title: "另一条世界线" });
    rerender(
      <AppToastProvider>
        <ActionTooltipProvider>
          <ChatStage
            {...baseProps}
            sessionId={otherSession.id}
            sessionDetail={makeDetail(otherSession)}
            sessionArchiveLabel={null}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );
    const nextTimeline = screen.getByTestId("chat-timeline-column");
    expect(nextTimeline).not.toBe(initialTimeline);
    expect(nextTimeline.className).toContain("oa-stage-enter");
  });
});

describe("ComposerDock edge shadow, concise placeholder, and shortcut hint", () => {
  it("shortens placeholder, renders shortcut hint beside send, and hides hint while streaming", () => {
    const commonProps = {
      sessionId: "s_1",
      characterName: "雾钟港·灰潮天文台",
      isAssistStreaming: false,
      canSend: true,
      onSend: vi.fn(async () => ({ ok: true })),
      onStop: vi.fn(),
      onStartAssist: vi.fn(async () => ({ ok: true })),
      onStopAssist: vi.fn(),
    };

    const { rerender } = render(
      <ActionTooltipProvider>
        <ComposerDock {...commonProps} isStreaming={false} />
      </ActionTooltipProvider>,
    );

    expect(screen.getByTestId("composer-dock").className).toContain(
      "shadow-[var(--oa-shadow-dock)]",
    );
    expect(
      (screen.getByTestId("composer-textarea") as HTMLTextAreaElement)
        .placeholder,
    ).toBe("回应 雾钟港·灰潮天文台…");
    const hintEl = screen.getByTestId("composer-shortcut-hint");
    expect(hintEl.textContent).toContain("Enter");
    expect(hintEl.textContent).toContain("发送");
    expect(hintEl.textContent).toContain("Shift+Enter");
    expect(hintEl.textContent).toContain("换行");
    expect(hintEl.querySelectorAll("kbd").length).toBe(2);

    rerender(
      <ActionTooltipProvider>
        <ComposerDock {...commonProps} isStreaming />
      </ActionTooltipProvider>,
    );
    expect(screen.queryByTestId("composer-shortcut-hint")).toBeNull();
  });
});

describe("WorkspaceSidebar unified time slot and rail tab transition", () => {
  it("shows relative time instead of message counts or loop badges and animates rail switches", () => {
    vi.spyOn(Date, "now").mockReturnValue(NOW);

    const sessions = [
      makeSession({
        id: "s_loop",
        title: `${CHAR.name} (轮回 #1) (轮回 #2)`,
        loopCount: 2,
        messageCount: 19,
        createdAtMs: NOW - 80 * HOUR_MS,
        updatedAtMs: NOW - 59 * HOUR_MS,
      }),
      makeSession({
        id: "s_named",
        title: "雾钟港实测",
        loopCount: 0,
        messageCount: 13,
        createdAtMs: NOW - 50 * HOUR_MS,
        updatedAtMs: NOW - 26 * HOUR_MS,
      }),
    ];

    const baseProps = {
      onRailTabChange: vi.fn(),
      activeView: "chat" as const,
      activeSessionId: "s_named",
      sessions,
      characters: [CHAR],
      personaCount: 1,
      memoryCount: 4,
      lorebookCount: 2,
      presetCount: 1,
      hasConnectedProvider: true,
      pinnedSessionIds: [],
      collapsedCharIds: [],
      streamingSessionIds: new Set<string>(),
      serverOffsetMs: 0,
      onSelectSession: vi.fn(),
      onOpenNewChat: vi.fn(),
      onNavigateStudio: vi.fn(),
      onReturnToChat: vi.fn(),
      onTogglePin: vi.fn(),
      onToggleCharCollapsed: vi.fn(),
      onRenameSession: vi.fn(async () => true),
      onExportSession: vi.fn(),
      onRequestDeleteSession: vi.fn(),
      onOpenCommandPalette: vi.fn(),
      onCollapseRail: vi.fn(),
    };

    const { rerender } = render(
      <ActionTooltipProvider>
        <WorkspaceSidebar {...baseProps} railTab="chats" />
      </ActionTooltipProvider>,
    );

    const loopRow = screen.getByTestId("session-item-s_loop");
    expect(loopRow.textContent).toContain("轮回 #2");
    expect(loopRow.textContent).toContain("2 天前");
    expect(loopRow.textContent).not.toContain("轮回2");

    const namedRow = screen.getByTestId("session-item-s_named");
    expect(namedRow.textContent).toContain("昨天");
    expect(namedRow.textContent).not.toContain("13");

    // Initial mount does not double-animate the chats pane
    expect(screen.getByTestId("rail-pane-chats").className).not.toContain(
      "oa-stage-enter",
    );

    // Switching to studio animates the studio pane
    rerender(
      <ActionTooltipProvider>
        <WorkspaceSidebar {...baseProps} railTab="studio" />
      </ActionTooltipProvider>,
    );
    expect(screen.getByTestId("rail-pane-studio").className).toContain(
      "oa-stage-enter",
    );
  });
});

describe("ContextParamsView stage-enter & GR-06 kept-alive subtab reveal", () => {
  it("applies oa-stage-enter on tab switches without unmounting dirty sampling drafts", () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(
        JSON.stringify({
          sessionId: "s_ctx",
          activeLeafId: null,
          budgetTokens: 8192,
          usedTokens: 512,
          calibrationFactor: 1,
          sections: [],
          compiledMessages: [],
          pinnedLorebookIds: [],
          mutedLorebookIds: [],
          dossierTokens: 0,
          dossierRefs: [],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const session = makeSession({ id: "s_ctx", title: "测试对话" });

    render(
      <QueryClientProvider client={queryClient}>
        <AppToastProvider>
          <ActionTooltipProvider>
            <ContextParamsView
              sessionId={session.id}
              session={session}
              ancestry={[]}
              isStreaming={false}
              onBackToChat={vi.fn()}
              onReloadLatest={vi.fn(async () => undefined)}
              onRegisterDirtyGuard={vi.fn()}
            />
          </ActionTooltipProvider>
        </AppToastProvider>
      </QueryClientProvider>,
    );

    expect(screen.getByTestId("context-params-view").className).toContain(
      "oa-stage-enter",
    );
    // Initial active pane avoids double-stacking oa-stage-enter with root
    expect(screen.getByTestId("context-tab-pane-params").className).not.toContain(
      "oa-stage-enter",
    );

    const tempInput = screen.getByTestId(
      "param-input-temperature",
    ) as HTMLInputElement;
    fireEvent.change(tempInput, { target: { value: "0.73" } });
    expect(tempInput.value).toBe("0.73");

    fireEvent.click(screen.getByTestId("context-tab-budget"));
    expect(screen.getByTestId("context-tab-pane-budget").className).toContain(
      "oa-stage-enter",
    );
    expect(screen.getByTestId("context-tab-pane-params").className).toContain(
      "hidden",
    );

    fireEvent.click(screen.getByTestId("context-tab-params"));
    expect(screen.getByTestId("context-tab-pane-params").className).toContain(
      "oa-stage-enter",
    );
    // Dirty draft survived keep-alive hide/reveal intact
    expect(
      (screen.getByTestId("param-input-temperature") as HTMLInputElement).value,
    ).toBe("0.73");
  });
});

describe("P0/P1/P2 UI craft regression guards", () => {
  it("marks disabled focusable ActionTooltip buttons with data-oa-action-tooltip and aria-disabled", () => {
    render(
      <ActionTooltipProvider>
        <ComposerDock
          sessionId="s_1"
          characterName="林霖零"
          isStreaming={false}
          isAssistStreaming={false}
          canSend
          onSend={vi.fn(async () => ({ ok: true }))}
          onStop={vi.fn()}
          onStartAssist={vi.fn(async () => ({ ok: true }))}
          onStopAssist={vi.fn()}
        />
      </ActionTooltipProvider>,
    );

    const sendBtn = screen.getByTestId("composer-send-btn");
    expect(sendBtn.hasAttribute("data-oa-action-tooltip")).toBe(true);
    expect(sendBtn.getAttribute("aria-disabled")).toBe("true");
    expect(sendBtn.hasAttribute("disabled")).toBe(false);
    expect(sendBtn.getAttribute("aria-description")).toContain("请输入");
  });

  it("disambiguates same-title sessions in CommandPalette using archive labels without duplicating character name", () => {
    const s1 = makeSession({
      id: "s_1",
      title: CHAR.name,
      messageCount: 12,
      createdAtMs: NOW - 2 * HOUR_MS,
      updatedAtMs: NOW - 2 * HOUR_MS,
    });
    const s2 = makeSession({
      id: "s_2",
      title: CHAR.name,
      messageCount: 34,
      createdAtMs: NOW - HOUR_MS,
      updatedAtMs: NOW - HOUR_MS,
    });

    render(
      <CommandPalette
        open
        onOpenChange={vi.fn()}
        activeSessionId={s2.id}
        sessions={[s1, s2]}
        characters={[CHAR]}
        personas={[PERSONA]}
        onSelectTarget={vi.fn()}
      />,
    );

    const input = screen.getByTestId("command-palette-input");
    fireEvent.change(input, { target: { value: "存档" } });
    const options = screen.getAllByRole("option");
    expect(options.length).toBe(2);
    expect(options[0]?.textContent).toContain(`${CHAR.name} · 存档 2`);
    expect(options[0]?.textContent).toContain("34 条消息");
    expect(options[1]?.textContent).toContain(`${CHAR.name} · 存档 1`);
    expect(options[1]?.textContent).toContain("12 条消息");
  });

  it("renders a 32x32 initial monogram badge in ChatStage header when character has no avatar", () => {
    const session = makeSession({ id: "s_mono", title: CHAR.name });
    render(
      <AppToastProvider>
        <ActionTooltipProvider>
          <ChatStage
            sessionId={session.id}
            sessionDetail={makeDetail(session)}
            isInitialLoading={false}
            isError={false}
            onRetryLoad={vi.fn()}
            character={CHAR}
            persona={PERSONA}
            hasConnectedProvider
            memories={[]}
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

    expect(screen.queryByTestId("chat-header-avatar")).toBeNull();
    const fallback = screen.getByTestId("chat-header-avatar-fallback");
    expect(fallback.textContent).toBe(CHAR.name.slice(0, 1));
    expect(fallback.className).toContain("size-8");
  });

  it("formats thousands-separated integers and Token counts consistently", () => {
    expect(formatInteger(12288)).toBe("12,288");
    expect(formatInteger(3802)).toBe("3,802");
    expect(formatTokenCount(32768)).toBe("32,768 Token");
    expect(formatTokenCount(0)).toBe("0 Token");
  });
});
