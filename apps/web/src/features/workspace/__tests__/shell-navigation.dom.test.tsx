import type {
  BootstrapResponse,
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
  within,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { parseWorkspaceSearch } from "../navigation.ts";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";
import { workspaceStorage } from "../shared/storage.ts";
import {
  type DirtyGuardHandler,
  WorkspaceShell,
} from "../shell/WorkspaceShell.tsx";

const NOW = 1_760_000_000_000;

function makeFixtures(): {
  bootstrap: BootstrapResponse;
  detail: SessionDetailDto;
  memories: SessionMemoriesResponse;
} {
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
        description: "守望雾港旧天文台的观测员",
        personality: "",
        scenario: "",
        firstMes: "「今晚的潮声比平时更近。」",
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
      {
        id: "char_unused",
        name: "未开聊角色",
        description: "尚未开启过任何对话",
        personality: "",
        scenario: "",
        firstMes: "你好",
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
        description: "路过雾港的异乡人",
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
        title: "初冬粥铺",
        activeLeafId: "node_1",
        samplingParams: { executionMode: "singularity" },
        loopCount: 2,
        messageCount: 1,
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
        content: "「今晚的潮声比平时更近。」",
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: ["node_1"],
        greetingIndex: 0,
        starred: false,
        metadata: {},
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: NOW - 30_000,
        updatedAtMs: NOW - 30_000,
      },
    ],
    activeWorldSnapshot: {
      worldTick: "子夜",
      tension: 0.68,
      chekhovGuns: [],
      prewarmedBrief: null,
      updatedAtMs: NOW,
    },
    sleepPending: false,
    serverNowMs: NOW,
  };

  const memories: SessionMemoriesResponse = {
    memories: [],
    pendingExtractionCount: 0,
    serverNowMs: NOW,
  };

  return { bootstrap, detail, memories };
}

function mockWorkspaceFetch() {
  const { bootstrap, detail, memories } = makeFixtures();
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;
    if (url.endsWith("/api/bootstrap")) {
      return Response.json(bootstrap);
    }
    if (url.includes("/api/sessions/sess_1/memories")) {
      return Response.json(memories);
    }
    if (url.includes("/api/sessions/sess_1")) {
      return Response.json(detail);
    }
    if (url.endsWith("/api/lorebooks")) {
      return Response.json({ lorebooks: [], serverNowMs: NOW });
    }
    if (url.endsWith("/api/presets")) {
      return Response.json({ presets: [], serverNowMs: NOW });
    }
    return new Response("Not Found", { status: 404 });
  });
}

function renderShell(options?: {
  initialUrl?: string;
  dirtyGuard?: DirtyGuardHandler | null;
  skipFetchMock?: boolean;
}) {
  if (!options?.skipFetchMock) {
    mockWorkspaceFetch();
  }
  const root = createRootRoute({ component: () => <Outlet /> });
  const landing = createRoute({
    getParentRoute: () => root,
    path: "/",
    component: () => <div data-testid="landing-stub">Landing</div>,
  });
  const app = createRoute({
    getParentRoute: () => root,
    path: "/app",
    validateSearch: (raw: Record<string, unknown>) => parseWorkspaceSearch(raw),
    component: () => (
      <WorkspaceShell dirtyGuardOverride={options?.dirtyGuard ?? null} />
    ),
  });
  const testRouter = createRouter({
    routeTree: root.addChildren([landing, app]),
    history: createMemoryHistory({
      initialEntries: [options?.initialUrl ?? "/app?view=chat&session=sess_1"],
    }),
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

  return { ...view, router: testRouter, queryClient };
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("WorkspaceShell dual-tab rail, Option C footer, Ctrl+K & dirty guard", () => {
  it("switches left rail [对话 | 工坊] without interrupting right chat stage and keeps single aria-current='page'", async () => {
    const { container } = renderShell();

    await screen.findByTestId("chat-stage");
    await screen.findByTestId("session-item-sess_1");

    // Only previously chatted characters appear in Tab A tree.
    const chatsPane = screen.getByTestId("rail-pane-chats");
    expect(within(chatsPane).getByText("林暮零")).toBeTruthy();
    expect(within(chatsPane).queryByText("未开聊角色")).toBeNull();

    // Exactly one aria-current="page" on active session.
    const initialCurrent = container.querySelectorAll('[aria-current="page"]');
    expect(initialCurrent.length).toBe(1);
    expect(initialCurrent[0]?.getAttribute("data-testid")).toBe(
      "session-item-sess_1",
    );

    // Bottom anchor Option C: search pill + landing link (no persona switcher button/modal).
    expect(screen.getByTestId("rail-command-palette-btn")).toBeTruthy();
    const landingLink = screen.getByTestId("rail-landing-link");
    expect(landingLink.getAttribute("aria-label")).toBe("返回星域展示页");
    expect(landingLink.getAttribute("href")).toBe("/");

    // Clicking [工坊] switches left rail ONLY — right chat stage stays mounted.
    fireEvent.click(screen.getByTestId("rail-tab-studio"));
    expect(screen.getByTestId("rail-pane-studio")).toBeTruthy();
    expect(screen.getByTestId("chat-stage")).toBeTruthy();
    expect(container.querySelectorAll('[aria-current="page"]').length).toBe(0);

    // Navigating into 角色卡 moves aria-current="page" to studio-nav-characters & reveals back-to-chat row.
    fireEvent.click(screen.getByTestId("studio-nav-characters"));
    await screen.findByTestId("character-gallery-view");
    const backBanner = screen.getByTestId("back-to-chat-banner");
    expect(backBanner.textContent).toContain("回到对话 · 初冬粥铺");

    const studioCurrent = container.querySelectorAll('[aria-current="page"]');
    expect(studioCurrent.length).toBe(1);
    expect(studioCurrent[0]?.getAttribute("data-testid")).toBe(
      "studio-nav-characters",
    );

    // Switching back to Tab A while staying on 角色卡 never double-highlights background session.
    fireEvent.click(screen.getByTestId("rail-tab-chats"));
    expect(container.querySelectorAll('[aria-current="page"]').length).toBe(0);

    // Returning via back-to-chat row switches back to chat stage.
    fireEvent.click(screen.getByTestId("rail-tab-studio"));
    fireEvent.click(screen.getByTestId("back-to-chat-banner"));
    await screen.findByTestId("chat-stage");
  });

  it("reverse-links rail tab to studio when jumping from chat header context button or persona subtitle", async () => {
    const { router } = renderShell();
    await screen.findByTestId("chat-context-btn");

    fireEvent.click(screen.getByTestId("chat-context-btn"));
    await waitFor(() => {
      expect(router.state.location.searchStr).toContain("view=context");
      expect(router.state.location.searchStr).toContain("tab=params");
    });
    expect(screen.getByTestId("rail-pane-studio")).toBeTruthy();

    // Return to chat and jump via persona subtitle (?view=personas&pick=1).
    fireEvent.click(screen.getByTestId("back-to-chat-banner"));
    await screen.findByTestId("chat-persona-trigger");
    fireEvent.click(screen.getByTestId("chat-persona-trigger"));
    await waitFor(() => {
      expect(router.state.location.search).toMatchObject({
        view: "personas",
        pick: "1",
      });
    });
    expect(screen.getByTestId("rail-pane-studio")).toBeTruthy();
  });

  it("opens top-anchored Ctrl+K command palette and lets IME Escape pass through before closing", async () => {
    renderShell();
    await screen.findByTestId("chat-stage");

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const palette = await screen.findByTestId("command-palette");
    expect(palette.className).toContain("top-[14vh]");

    const input = screen.getByTestId("command-palette-input");
    // Simulate CJK IME composition session — Escape must not close palette.
    fireEvent.compositionStart(input);
    fireEvent.keyDown(input, { key: "Escape", isComposing: true, keyCode: 229 });
    expect(screen.getByTestId("command-palette")).toBeTruthy();

    fireEvent.compositionEnd(input, { target: { value: "角色" } });
    fireEvent.keyDown(input, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByTestId("command-palette")).toBeNull();
    });
  });

  it("intercepts navigation with a three-way AlertDialog when dirtyGuard reports unsaved changes", async () => {
    let dirty = true;
    const discard = vi.fn(() => {
      dirty = false;
    });
    const save = vi.fn(async () => {
      dirty = false;
      return true;
    });

    const { router } = renderShell({
      initialUrl: "/app?view=character-edit&id=char_1&session=sess_1",
      dirtyGuard: {
        isDirty: () => dirty,
        discard,
        save,
        label: "林暮零",
      },
    });

    await screen.findByTestId("character-edit-view");
    fireEvent.click(screen.getByTestId("studio-nav-providers"));

    const dialog = await screen.findByTestId("dirty-leave-dialog");
    expect(dialog.textContent).toContain("林暮零");
    expect(screen.getByRole("button", { name: "继续编辑" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "放弃改动" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "保存并离开" })).toBeTruthy();

    // Cancel keeps current route.
    fireEvent.click(screen.getByRole("button", { name: "继续编辑" }));
    await waitFor(() => {
      expect(screen.queryByTestId("dirty-leave-dialog")).toBeNull();
    });
    expect(router.state.location.searchStr).toContain("view=character-edit");

    // Save & leave calls save() and completes navigation.
    fireEvent.click(screen.getByTestId("studio-nav-providers"));
    await screen.findByTestId("dirty-leave-dialog");
    fireEvent.click(screen.getByRole("button", { name: "保存并离开" }));
    await waitFor(() => {
      expect(save).toHaveBeenCalledTimes(1);
      expect(router.state.location.searchStr).toContain("view=providers");
    });
    expect(discard).not.toHaveBeenCalled();
  });

  it("keeps newly loop-forked session URL stable while bootstrap refetch is pending, expands its collapsed character group, and awaits loop confirmation", async () => {
    const { bootstrap, detail, memories } = makeFixtures();
    const loopSession = {
      ...bootstrap.sessions[0]!,
      id: "sess_loop_2",
      title: "初冬粥铺 · 轮回 3",
      loopCount: 3,
      updatedAtMs: NOW + 1_000,
    };
    const loopDetail: SessionDetailDto = {
      ...detail,
      session: loopSession,
    };

    workspaceStorage.writeCollapsedChars(["char_1"]);

    let bootstrapCalls = 0;
    let resolveLoopFork!: (res: Response) => void;
    const neverEndingBootstrap = new Promise<Response>(() => undefined);

    vi.spyOn(globalThis, "fetch").mockImplementation((input, init) => {
      const url =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url;
      const method = (init?.method ?? "GET").toUpperCase();
      if (url.endsWith("/api/bootstrap")) {
        bootstrapCalls += 1;
        return bootstrapCalls === 1
          ? Promise.resolve(Response.json(bootstrap))
          : neverEndingBootstrap;
      }
      if (url.includes("/api/sessions/sess_1/loop-fork") && method === "POST") {
        return new Promise<Response>((resolve) => {
          resolveLoopFork = resolve;
        });
      }
      if (url.includes("/api/sessions/sess_1/memories")) {
        return Promise.resolve(Response.json(memories));
      }
      if (url.includes("/api/sessions/sess_loop_2/memories")) {
        return Promise.resolve(Response.json(memories));
      }
      if (url.includes("/api/sessions/sess_1")) {
        return Promise.resolve(Response.json(detail));
      }
      if (url.includes("/api/sessions/sess_loop_2")) {
        return Promise.resolve(Response.json(loopDetail));
      }
      return Promise.resolve(new Response("Not Found", { status: 404 }));
    });

    const { router } = renderShell({
      initialUrl: "/app?view=chat&session=sess_1",
      skipFetchMock: true,
    });

    await screen.findByTestId("turn-row-node_1");
    expect(screen.queryByTestId("session-item-sess_1")).toBeNull();

    // Trigger loop-fork from turn overflow menu.
    const row = screen.getByTestId("turn-row-node_1");
    fireEvent.click(within(row).getByRole("button", { name: "更多消息操作" }));
    fireEvent.click(await screen.findByRole("menuitem", { name: /从此轮轮回/ }));
    const dialog = await screen.findByTestId("loop-fork-dialog");
    const confirmBtn = within(dialog).getByRole("button", { name: "开启轮回" });
    fireEvent.click(confirmBtn);

    // Dialog must remain open and busy while the POST is still pending.
    expect(screen.getByTestId("loop-fork-dialog")).toBeTruthy();
    expect(confirmBtn.hasAttribute("disabled")).toBe(true);

    resolveLoopFork(Response.json(loopDetail, { status: 201 }));

    await waitFor(() => {
      expect(screen.queryByTestId("loop-fork-dialog")).toBeNull();
      expect(router.state.location.searchStr).toContain("session=sess_loop_2");
    });
    // Character group automatically expands to reveal the newly forked session even while bootstrap hangs.
    expect(await screen.findByTestId("session-item-sess_loop_2")).toBeTruthy();
  });

  it("does not override a ?session= URL when its sessionDetail cache exists while bootstrap is stale", async () => {
    const { bootstrap, detail, memories } = makeFixtures();
    const freshDetail: SessionDetailDto = {
      ...detail,
      session: {
        ...bootstrap.sessions[0]!,
        id: "sess_cached_new",
        title: "刚创建的对话",
        updatedAtMs: NOW + 2_000,
      },
    };
    const emptyBootstrap: BootstrapResponse = { ...bootstrap, sessions: [] };

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.toString()
            : input.url;
      if (url.endsWith("/api/bootstrap")) {
        return Response.json(emptyBootstrap);
      }
      if (url.includes("/api/sessions/sess_cached_new/memories")) {
        return Response.json(memories);
      }
      if (url.includes("/api/sessions/sess_cached_new")) {
        return Response.json(freshDetail);
      }
      return new Response("Not Found", { status: 404 });
    });

    const { router, queryClient } = renderShell({
      initialUrl: "/app?view=chat&session=sess_cached_new",
      skipFetchMock: true,
    });
    queryClient.setQueryData(["session-detail", "sess_cached_new"], freshDetail);

    await screen.findByTestId("turn-row-node_1");
    expect(router.state.location.searchStr).toContain("session=sess_cached_new");
  });

  it("mounts exactly one expand-rail-btn outside <header> when collapsed, including empty memory and error views", async () => {
    workspaceStorage.writeRailCollapsed(true);

    // 1. Normal chat & providers views
    renderShell({ initialUrl: "/app?view=chat&session=sess_1" });
    await screen.findByTestId("turn-row-node_1");
    let buttons = screen.getAllByTestId("expand-rail-btn");
    expect(buttons).toHaveLength(1);
    expect(buttons[0]?.closest("header")).toBeNull();
    expect(buttons[0]?.closest("main")).not.toBeNull();

    cleanup();
    renderShell({ initialUrl: "/app?view=providers&session=sess_1" });
    await screen.findByTestId("provider-overview-view");
    buttons = screen.getAllByTestId("expand-rail-btn");
    expect(buttons).toHaveLength(1);
    expect(buttons[0]?.closest("header")).toBeNull();

    // 2. Empty memory view (no session)
    cleanup();
    const { bootstrap } = makeFixtures();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      Response.json({ ...bootstrap, sessions: [] }),
    );
    renderShell({ initialUrl: "/app?view=memory", skipFetchMock: true });
    await waitFor(() => {
      expect(screen.getAllByTestId("expand-rail-btn")).toHaveLength(1);
    });
    expect(screen.getByTestId("expand-rail-btn").closest("header")).toBeNull();

    // 3. Bootstrap connection error page
    cleanup();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("Server error", { status: 500 }),
    );
    renderShell({ initialUrl: "/app?view=chat", skipFetchMock: true });
    await waitFor(() => {
      expect(screen.getAllByTestId("expand-rail-btn")).toHaveLength(1);
    });
    expect(screen.getByTestId("expand-rail-btn").closest("header")).toBeNull();
  });
});
