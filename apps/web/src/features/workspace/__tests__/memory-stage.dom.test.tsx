import type {
  BootstrapResponse,
  MemoryGraphPayload,
  MemoryItemDto,
  SessionDetailDto,
  SessionMemoriesResponse,
} from "@parallax/shared";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  Outlet,
  RouterProvider,
  createMemoryHistory,
  createRootRoute,
  createRoute,
  createRouter,
} from "@tanstack/react-router";
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MemoryEditView } from "../memory/MemoryEditView.tsx";
import { MemoryLedgerTab } from "../memory/MemoryLedgerTab.tsx";
import { filterMemoryGraphPayload } from "../memory/useMemoryStage.ts";
import { parseWorkspaceRouteSearch } from "../navigation.ts";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";
import { WorkspaceShell } from "../shell/WorkspaceShell.tsx";

// Simulate unavailable WebGL inside SpatialErrorBoundary so real MemoryCosmosLazy
// executes its lazy boundary, fillHeight classes, gold alignment, DetailCard & fallback.
vi.mock("../../memory-3d/MemoryCosmosScene.tsx", () => ({
  MemoryCosmosScene() {
    throw new Error("WebGL context unavailable in test");
  },
}));

vi.mock("../../memory-3d/viewport/ViewportCanvas.tsx", () => ({
  ViewportCanvas() {
    throw new Error("WebGL context unavailable in test");
  },
}));

const NOW = 1_760_000_000_000;

function makeMemory(overrides: Partial<MemoryItemDto>): MemoryItemDto {
  return {
    id: "mem_fact",
    sessionId: "sess_1",
    characterId: "char_1",
    sourceNodeId: "node_1",
    isGlobal: false,
    category: "fact",
    content: "钟楼每逢涨潮会慢三分钟",
    salience: 0.84,
    epistemicType: "fact",
    holders: ["*"],
    isLoopCarryover: false,
    embeddingModel: null,
    embeddingDim: null,
    version: 1,
    createdAtMs: NOW - 60_000,
    updatedAtMs: NOW - 30_000,
    ...overrides,
  };
}

function makeShellFixtures(executionMode: "classic" | "singularity" = "singularity") {
  const memories: MemoryItemDto[] = [
    makeMemory({
      id: "mem_fact",
      sourceNodeId: "node_1",
      content: "钟楼每逢涨潮会慢三分钟",
      epistemicType: "fact",
      holders: ["*"],
      salience: 0.84,
      updatedAtMs: NOW - 10_000,
    }),
    makeMemory({
      id: "mem_belief",
      sourceNodeId: "node_2",
      content: "林暮零以为明信片是老周寄来的",
      epistemicType: "belief",
      holders: ["char"],
      category: "relationship",
      salience: 0.92,
      updatedAtMs: NOW - 5_000,
    }),
    makeMemory({
      id: "mem_loop",
      sourceNodeId: null,
      content: "上一轮回中地下室暗门密码是 0417",
      epistemicType: "fact",
      holders: ["user"],
      isLoopCarryover: true,
      salience: 0.96,
      updatedAtMs: NOW - 2_000,
    }),
  ];

  const graph: MemoryGraphPayload = {
    sessionId: "sess_1",
    projectionMode: "topology-3d",
    nodes: memories.map((m, idx) => ({
      id: m.id,
      content: m.content,
      category: m.category,
      salience: m.salience,
      sourceNodeId: m.sourceNodeId,
      isGlobal: m.isGlobal,
      createdAtMs: m.createdAtMs,
      position3d: [idx * 0.25 - 0.25, 0.1, -0.2],
    })),
    edges: [
      {
        id: "edge_1",
        sourceMemoryId: "mem_fact",
        targetMemoryId: "mem_belief",
        relation: "related",
        weight: 0.7,
      },
    ],
    serverNowMs: NOW,
  };

  const bootstrap: BootstrapResponse = {
    version: "0.1.0",
    devMode: true,
    outboundProxyConfigured: false,
    providers: [
      {
        id: "prov_1",
        name: "Local Faux",
        kind: "faux",
        baseUrl: "http://127.0.0.1:3001",
        apiKeyMask: "••••",
        hasApiKey: true,
        defaultModel: "faux-rp",
        useOutboundProxy: false,
        isBuiltin: true,
        version: 1,
        createdAtMs: NOW,
        updatedAtMs: NOW,
      },
    ],
    slots: [
      {
        slot: "chat",
        providerId: "prov_1",
        modelId: "faux-rp",
        updatedAtMs: NOW,
      },
    ],
    characters: [
      {
        id: "char_1",
        name: "林暮零",
        description: "旧天文台观测员",
        personality: "",
        scenario: "",
        firstMes: "「潮水快涨起来了。」",
        alternateGreetings: [],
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
      },
    ],
    personas: [
      {
        id: "per_1",
        name: "旅人",
        description: "",
        isDefault: true,
        version: 1,
        createdAtMs: NOW,
        updatedAtMs: NOW,
      },
    ],
    sessions: [
      {
        id: "sess_1",
        characterId: "char_1",
        personaId: "per_1",
        title: "雾港钟楼",
        activeLeafId: "node_2",
        samplingParams: { executionMode },
        loopCount: 1,
        messageCount: 2,
        version: 1,
        createdAtMs: NOW,
        updatedAtMs: NOW,
      },
    ],
    serverNowMs: NOW,
  };

  const detail: SessionDetailDto = {
    session: bootstrap.sessions[0]!,
    ancestry: [
      {
        id: "node_1",
        sessionId: "sess_1",
        parentId: null,
        role: "assistant",
        content: "「听见钟楼的慢拍了吗？」",
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: ["node_1"],
        greetingIndex: 0,
        starred: false,
        metadata: {},
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: NOW - 60_000,
        updatedAtMs: NOW - 60_000,
      },
      {
        id: "node_2",
        sessionId: "sess_1",
        parentId: "node_1",
        role: "assistant",
        content: "她把泛黄的明信片翻了过去。",
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: ["node_2"],
        greetingIndex: null,
        starred: true,
        metadata: {},
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: NOW - 30_000,
        updatedAtMs: NOW - 30_000,
      },
    ],
    activeWorldSnapshot: {
      worldTick: "涨潮前夕 · 23:40",
      tension: 0.74,
      chekhovGuns: [
        {
          id: "gun_1",
          title: "泛黄明信片背面的邮戳",
          description: "本地邮戳与她认定的寄件地矛盾",
          stage: "primed",
          plantedAtNodeId: "node_2",
          updatedAtMs: NOW - 5_000,
        },
        {
          id: "gun_2",
          title: "钟楼地下暗门",
          description: "密码仅留存于上一轮回记忆",
          stage: "simmering",
          plantedAtNodeId: "node_1",
          updatedAtMs: NOW - 10_000,
        },
      ],
      prewarmedBrief: "她正试图试探你是否见过邮差，但尚未意识到明信片出自本港。",
      updatedAtMs: NOW - 5_000,
    },
    sleepPending: false,
    serverNowMs: NOW,
  };

  const memoriesResp: SessionMemoriesResponse = {
    memories,
    pendingExtractionCount: 0,
    serverNowMs: NOW,
  };

  return { bootstrap, detail, memoriesResp, graph };
}

function renderShellAt(
  initialUrl: string,
  executionMode: "classic" | "singularity" = "singularity",
) {
  const fixtures = makeShellFixtures(executionMode);
  const patchCalls: Array<{ url: string; body: unknown }> = [];

  vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;
    const method = (init?.method ?? "GET").toUpperCase();

    if (url.endsWith("/api/bootstrap")) {
      return Response.json(fixtures.bootstrap);
    }
    if (url.includes("/api/sessions/sess_1/memory-graph")) {
      return Response.json(fixtures.graph);
    }
    if (url.includes("/api/sessions/sess_1/memories") && method === "GET") {
      return Response.json(fixtures.memoriesResp);
    }
    if (url.includes("/api/sessions/sess_1") && method === "PATCH") {
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      patchCalls.push({ url, body });
      const nextSession = {
        ...fixtures.detail.session,
        samplingParams: {
          ...fixtures.detail.session.samplingParams,
          ...body.samplingParams,
        },
        version: fixtures.detail.session.version + 1,
      };
      fixtures.detail.session = nextSession;
      fixtures.bootstrap.sessions[0] = nextSession;
      return Response.json(nextSession);
    }
    if (url.includes("/api/sessions/sess_1") && method === "GET") {
      return Response.json(fixtures.detail);
    }
    if (url.endsWith("/api/lorebooks")) {
      return Response.json({ lorebooks: [], serverNowMs: NOW });
    }
    if (url.endsWith("/api/presets")) {
      return Response.json({ presets: [], serverNowMs: NOW });
    }
    return new Response("Not Found", { status: 404 });
  });

  const root = createRootRoute({ component: () => <Outlet /> });
  const landing = createRoute({
    getParentRoute: () => root,
    path: "/",
    component: () => <div>Landing</div>,
  });
  const app = createRoute({
    getParentRoute: () => root,
    path: "/app",
    validateSearch: (raw: Record<string, unknown>) =>
      parseWorkspaceRouteSearch(raw),
    component: () => <WorkspaceShell />,
  });
  const testRouter = createRouter({
    routeTree: root.addChildren([landing, app]),
    history: createMemoryHistory({ initialEntries: [initialUrl] }),
  });
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });

  const view = render(
    <QueryClientProvider client={queryClient}>
      <AppToastProvider>
        <RouterProvider router={testRouter} />
      </AppToastProvider>
    </QueryClientProvider>,
  );

  return { ...view, router: testRouter, patchCalls, fixtures };
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("MemoryStage 3-slot header, lazy 3D fallback, filtering & jump-to-chat", () => {
  it("keeps 3-slot header right actions hidden via visibility outside ledger and lazy-loads degraded 3D cosmos with fillHeight & gold DetailCard", async () => {
    // Silence expected React error boundary warning from simulated unavailable WebGL.
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    const { router } = renderShellAt(
      "/app?view=memory&tab=cosmos&session=sess_1",
    );

    await screen.findByTestId("memory-stage");
    const rightSlot = screen.getByTestId("memory-header-actions").parentElement;
    expect(rightSlot?.className).toContain("invisible");

    // Real MemoryCosmosLazy resolves via React.lazy and degrades cleanly inside SpatialErrorBoundary.
    const cosmosStage = await screen.findByTestId("memory-cosmos-stage");
    expect(cosmosStage.getAttribute("data-degraded")).toBe("true");
    expect(cosmosStage.className).toContain("h-full");
    expect(cosmosStage.className).toContain("border-0");

    // Selecting a node shows built-in DetailCard with both 定位至原对话 and 编辑记忆.
    const beliefNodeBtn = screen.getByRole("button", {
      name: /林暮零以为明信片是老周寄来的/,
    });
    fireEvent.click(beliefNodeBtn);
    const detailCard = await screen.findByTestId("memory-cosmos-detail-card");
    expect(detailCard.textContent).toContain("92%");
    expect(detailCard.textContent).toContain("定位至原对话");
    expect(detailCard.textContent).toContain("编辑记忆");

    // Clicking close button dismisses DetailCard; re-selecting & re-clicking toggles off; Escape dismisses.
    fireEvent.click(screen.getByTestId("cosmos-detail-close"));
    await waitFor(() => {
      expect(screen.queryByTestId("memory-cosmos-detail-card")).toBeNull();
    });

    fireEvent.click(beliefNodeBtn);
    await screen.findByTestId("memory-cosmos-detail-card");
    fireEvent.click(beliefNodeBtn);
    await waitFor(() => {
      expect(screen.queryByTestId("memory-cosmos-detail-card")).toBeNull();
    });

    fireEvent.click(beliefNodeBtn);
    await screen.findByTestId("memory-cosmos-detail-card");
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByTestId("memory-cosmos-detail-card")).toBeNull();
    });

    // Re-select and click 编辑记忆 to drill straight into memory-edit view.
    fireEvent.click(beliefNodeBtn);
    await screen.findByTestId("memory-cosmos-detail-card");
    fireEvent.click(screen.getByRole("button", { name: "编辑记忆" }));
    await screen.findByTestId("memory-edit-view");
    expect(router.state.location.search).toMatchObject({
      view: "memory-edit",
      id: "mem_belief",
    });

    // Returning via back breadcrumb lands on ledger tab with right actions visible.
    fireEvent.click(screen.getByTestId("memory-edit-back-btn"));
    await screen.findByTestId("memory-ledger-tab");
    const ledgerRightSlot =
      screen.getByTestId("memory-header-actions").parentElement;
    expect(ledgerRightSlot?.className).not.toContain("invisible");
  });

  it("filters graph payload nodes & connecting edges cleanly by eclipse phase", () => {
    const { graph, memoriesResp } = makeShellFixtures();
    const filtered = filterMemoryGraphPayload(
      graph,
      memoriesResp.memories,
      "belief",
    );
    expect(filtered?.nodes.map((n) => n.id)).toEqual(["mem_belief"]);
    expect(filtered?.edges).toEqual([]);
  });

  it("jumps from Memory ledger directly to Chat source turn with single gold flash highlight", async () => {
    const { router } = renderShellAt(
      "/app?view=memory&tab=ledger&session=sess_1",
    );

    await screen.findByTestId("memory-ledger-tab");
    fireEvent.click(await screen.findByTestId("memory-jump-mem_belief"));

    await waitFor(() => {
      expect(router.state.location.search).toMatchObject({
        view: "chat",
        session: "sess_1",
      });
    });

    const targetRow = await screen.findByTestId("turn-row-node_2");
    expect(targetRow.className).toContain("oa-turn-flash");
  });

  it("renders IME-safe search, phase filter & zero skeleton flicker during background polling in MemoryLedgerTab", async () => {
    const { memoriesResp } = makeShellFixtures();
    const onPhaseChange = vi.fn();
    const { container, rerender } = render(
      <AppToastProvider>
        <ActionTooltipProvider>
          <MemoryLedgerTab
            memories={memoriesResp.memories}
            isInitialLoading={false}
            isError={false}
            pendingExtractionCount={0}
            serverOffsetMs={0}
            phaseFilter="all"
            onPhaseFilterChange={onPhaseChange}
            initialQuery=""
            onQueryChange={vi.fn()}
            initialScrollTop={0}
            onScrollTopChange={vi.fn()}
            onRetry={vi.fn()}
            onCreateMemory={vi.fn()}
            onEditMemory={vi.fn()}
            onJumpToSourceNode={vi.fn()}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );

    const searchInput = screen.getByTestId("memory-ledger-search");
    // During CJK IME composition, typing pinyin does not immediately filter out rows.
    fireEvent.compositionStart(searchInput);
    fireEvent.change(searchInput, { target: { value: "mingxinpian" } });
    expect(screen.getByTestId("memory-row-mem_fact")).toBeTruthy();

    // Upon compositionEnd with committed Chinese term, filter flushes immediately.
    fireEvent.compositionEnd(searchInput, { target: { value: "明信片" } });
    await waitFor(() => {
      expect(screen.queryByTestId("memory-row-mem_fact")).toBeNull();
      expect(screen.getByTestId("memory-row-mem_belief")).toBeTruthy();
    });

    // Silent polling with pendingExtractionCount > 0 keeps rows visible with ZERO skeletons.
    rerender(
      <AppToastProvider>
        <ActionTooltipProvider>
          <MemoryLedgerTab
            memories={memoriesResp.memories}
            isInitialLoading
            isError={false}
            pendingExtractionCount={2}
            serverOffsetMs={0}
            phaseFilter="all"
            onPhaseFilterChange={onPhaseChange}
            initialQuery=""
            onQueryChange={vi.fn()}
            initialScrollTop={0}
            onScrollTopChange={vi.fn()}
            onRetry={vi.fn()}
            onCreateMemory={vi.fn()}
            onEditMemory={vi.fn()}
            onJumpToSourceNode={vi.fn()}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );

    expect(screen.getByTestId("ledger-extraction-status").textContent).toContain(
      "2",
    );
    expect(container.querySelectorAll('[data-skeleton="true"]').length).toBe(0);
    expect(screen.getByTestId("memory-row-mem_belief")).toBeTruthy();
  });

  it("falls back to cosmos tab when visiting retired ?view=memory&tab=telemetry and omits telemetry tab button", async () => {
    renderShellAt("/app?view=memory&tab=telemetry&session=sess_1", "classic");
    expect(await screen.findByTestId("memory-tab-cosmos")).toBeTruthy();
    expect(screen.getByTestId("memory-tab-ledger")).toBeTruthy();
    expect(screen.queryByTestId("memory-tab-telemetry")).toBeNull();
    expect(await screen.findByTestId("memory-cosmos-pane")).toBeTruthy();
  });

  it("displays 412 version conflict bar without wiping dirty draft, and keeps 409 isolated from 412", async () => {
    const baseMem = makeMemory({
      id: "mem_edit_1",
      content: "旧内容",
      version: 2,
    });
    const onUpdate = vi
      .fn()
      // First save returns HTTP 409 stream lock -> must NOT show 412 conflict bar.
      .mockResolvedValueOnce({
        ok: false,
        message: "当前会话正在生成中，请先停止后再修改记忆。",
        isConflict: false,
        isStreamLocked: true,
      })
      // Second save returns HTTP 412 stale version -> shows conflict bar & retains draft.
      .mockResolvedValueOnce({
        ok: false,
        message: "这条记忆已在别处更新，请刷新最新内容或保留本地草稿。",
        isConflict: true,
        isStreamLocked: false,
      })
      // Third save after keeping local draft succeeds with updated expectedVersion = 3.
      .mockResolvedValueOnce({
        ok: true,
        item: { ...baseMem, content: "本地新草稿", version: 4 },
      });

    const onReloadLatest = vi.fn(async () => undefined);
    const onBack = vi.fn();

    const { rerender } = render(
      <AppToastProvider>
        <ActionTooltipProvider>
          <MemoryEditView
            memory={baseMem}
            isCreate={false}
            isMissing={false}
            onBack={onBack}
            onCreate={vi.fn()}
            onUpdate={onUpdate}
            onDelete={vi.fn(async () => true)}
            onReloadLatest={onReloadLatest}
            onJumpToSourceNode={vi.fn()}
            onRegisterDirtyGuard={vi.fn()}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );

    expect(screen.queryByTestId("dirty-save-bar")).toBeNull();
    const textarea = screen.getByTestId(
      "memory-edit-content",
    ) as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: "本地新草稿" } });
    expect(screen.getByTestId("dirty-save-bar")).toBeTruthy();

    // 409 must NOT show 412 conflict bar.
    fireEvent.click(screen.getByRole("button", { name: /保存改动/ }));
    await waitFor(() => expect(onUpdate).toHaveBeenCalledTimes(1));
    expect(screen.queryByTestId("version-conflict-bar")).toBeNull();

    // 412 shows conflict bar & triggers quiet refetch without overwriting dirty draft.
    fireEvent.click(screen.getByRole("button", { name: /保存改动/ }));
    await screen.findByTestId("version-conflict-bar");
    expect(onReloadLatest).toHaveBeenCalledTimes(1);
    expect(textarea.value).toBe("本地新草稿");

    // Simulate background refetch landing version 3 from server — local dirty draft stays intact!
    rerender(
      <AppToastProvider>
        <ActionTooltipProvider>
          <MemoryEditView
            memory={{ ...baseMem, content: "远端版本3内容", version: 3 }}
            isCreate={false}
            isMissing={false}
            onBack={onBack}
            onCreate={vi.fn()}
            onUpdate={onUpdate}
            onDelete={vi.fn(async () => true)}
            onReloadLatest={onReloadLatest}
            onJumpToSourceNode={vi.fn()}
            onRegisterDirtyGuard={vi.fn()}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );
    expect(
      (screen.getByTestId("memory-edit-content") as HTMLTextAreaElement).value,
    ).toBe("本地新草稿");

    // Keep local draft bumps expectedVersion to latest (3) and allows saving cleanly.
    fireEvent.click(screen.getByRole("button", { name: "保留本地草稿" }));
    expect(screen.queryByTestId("version-conflict-bar")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /保存改动/ }));
    await waitFor(() => {
      expect(onUpdate).toHaveBeenLastCalledWith(
        "mem_edit_1",
        expect.objectContaining({
          content: "本地新草稿",
          expectedVersion: 3,
        }),
      );
      expect(onBack).toHaveBeenCalledTimes(1);
    });
  });
});
