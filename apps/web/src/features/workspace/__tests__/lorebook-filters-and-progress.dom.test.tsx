import type {
  BootstrapResponse,
  CharacterDto,
  LorebookDto,
  LorebookEntryDto,
  LorebookIndexJobStatus,
  SessionDetailDto,
  SessionSummaryDto,
  UserPersonaDto,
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
  StrictMode,
} from "react";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { parseWorkspaceRouteSearch } from "../navigation.ts";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import {
  AppToastProvider,
  appToastManager,
} from "../shared/AppToastProvider.tsx";
import { WorkspaceShell } from "../shell/WorkspaceShell.tsx";

const NOW = 1_760_000_000_000;

function makeCharacter(overrides: Partial<CharacterDto> = {}): CharacterDto {
  return {
    id: "char_1",
    name: "苏澄",
    description: "旧城钟楼书店常客。",
    personality: "",
    scenario: "",
    firstMes: "晚上好。",
    alternateGreetings: [],
    mesExample: "",
    creatorNotes: "",
    systemPrompt: "",
    postHistoryInstructions: "",
    tags: [],
    creator: "",
    characterVersion: "1.0",
    specVersion: "v2",
    hasAvatar: false,
    avatarUrl: null,
    embeddedBookEntryCount: 0,
    embeddedBook: null,
    version: 1,
    createdAtMs: NOW - 100_000,
    updatedAtMs: NOW - 50_000,
    ...overrides,
  };
}

function makePersona(): UserPersonaDto {
  return {
    id: "persona_1",
    name: "旅人",
    description: "",
    isDefault: true,
    version: 1,
    createdAtMs: NOW - 100_000,
    updatedAtMs: NOW - 50_000,
  };
}

function makeEntry(
  lorebookId: string,
  index: number,
  overrides: Partial<LorebookEntryDto> = {},
): LorebookEntryDto {
  return {
    id: `entry_${String(index)}`,
    lorebookId,
    uid: String(index),
    name: `词条 ${String(index)}`,
    keys: [`k${String(index)}`],
    secondaryKeys: [],
    content: `设定正文 ${String(index)}`,
    enabled: true,
    constant: false,
    selective: false,
    selectiveLogic: 0,
    useRegex: false,
    caseSensitive: false,
    matchWholeWords: false,
    preventRecursion: false,
    excludeRecursion: false,
    insertionOrder: index * 10,
    position: "before_char",
    depth: null,
    sticky: 0,
    createdAtMs: NOW - 10_000 + index,
    updatedAtMs: NOW - 10_000 + index,
    ...overrides,
  };
}

function makeLorebook(overrides: Partial<LorebookDto> = {}): LorebookDto {
  return {
    id: "lb_1",
    name: "南城手札",
    description: "旧城记录",
    characterId: null,
    sourceKind: "manual",
    scanDepth: 8,
    tokenBudget: 1024,
    recursiveScanning: true,
    enabled: true,
    entries: [],
    version: 1,
    createdAtMs: NOW - 80_000,
    updatedAtMs: NOW - 20_000,
    ...overrides,
  };
}

function makeSessionSummary(): SessionSummaryDto {
  return {
    id: "sess_1",
    characterId: "char_1",
    personaId: "persona_1",
    title: "苏澄",
    activeLeafId: "node_1",
    messageCount: 1,
    loopCount: 0,
    samplingParams: { executionMode: "singularity" },
    version: 1,
    createdAtMs: NOW - 40_000,
    updatedAtMs: NOW - 10_000,
  };
}

function makeSessionDetail(session: SessionSummaryDto): SessionDetailDto {
  return {
    session,
    ancestry: [
      {
        id: "node_1",
        sessionId: session.id,
        parentId: null,
        role: "assistant",
        content: "晚上好。",
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: ["node_1"],
        greetingIndex: 0,
        starred: false,
        metadata: {},
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: NOW - 40_000,
        updatedAtMs: NOW - 40_000,
      },
    ],
    activeWorldSnapshot: null,
    sleepPending: false,
    serverNowMs: NOW,
  };
}

function makeIndexJob(
  overrides: Partial<LorebookIndexJobStatus> = {},
): LorebookIndexJobStatus {
  const now = Date.now();
  return {
    jobId: 1,
    lorebookId: "lb_1",
    bookName: "南城手札",
    kind: "enrich",
    trigger: "manual",
    phase: "enriching",
    done: 6,
    total: 12,
    currentTitle: "旧城钟楼书店",
    enriched: 6,
    embedded: 0,
    reused: 0,
    failed: 0,
    hasEmbeddingModel: true,
    errorCode: null,
    startedAtMs: now - 1_000,
    updatedAtMs: now,
    finishedAtMs: null,
    ...overrides,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function renderWorkspace(initialUrl: string) {
  const rootRoute = createRootRoute({ component: () => <Outlet /> });
  const appRoute = createRoute({
    getParentRoute: () => rootRoute,
    path: "/app",
    validateSearch: (raw) => parseWorkspaceRouteSearch(raw),
    component: () => <WorkspaceShell />,
  });
  const router = createRouter({
    routeTree: rootRoute.addChildren([appRoute]),
    history: createMemoryHistory({ initialEntries: [initialUrl] }),
  });
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: 60_000 } },
  });
  return render(
    <StrictMode>
      <QueryClientProvider client={queryClient}>
        <AppToastProvider>
          <ActionTooltipProvider>
            <RouterProvider router={router} />
          </ActionTooltipProvider>
        </AppToastProvider>
      </QueryClientProvider>
    </StrictMode>,
  );
}

beforeEach(() => {
  window.localStorage.clear();
  window.matchMedia = vi.fn().mockImplementation((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: vi.fn(),
    removeListener: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    dispatchEvent: vi.fn(),
  }));
});

afterEach(() => {
  cleanup();
  appToastManager.close();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

function stubFetch(config: {
  readonly lorebooks: readonly LorebookDto[];
  readonly getJobs: () => readonly LorebookIndexJobStatus[];
  readonly onStatusPoll?: () => void;
}) {
  const session = makeSessionSummary();
  const bootstrap: BootstrapResponse = {
    providers: [],
    slots: [
      { slot: "chat", providerId: null, modelId: "", updatedAtMs: NOW },
      { slot: "director", providerId: null, modelId: "", updatedAtMs: NOW },
      { slot: "memory", providerId: null, modelId: "", updatedAtMs: NOW },
      { slot: "embedding", providerId: null, modelId: "", updatedAtMs: NOW },
      { slot: "image", providerId: null, modelId: "", updatedAtMs: NOW },
    ],
    characters: [makeCharacter()],
    personas: [makePersona()],
    sessions: [session],
    outboundProxyConfigured: false,
    devMode: false,
    version: "0.1.0",
    serverNowMs: Date.now(),
  };

  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("/api/bootstrap")) {
        return jsonResponse(bootstrap);
      }
      if (url.includes("/api/lorebooks/index-status")) {
        config.onStatusPoll?.();
        return jsonResponse({
          jobs: config.getJobs(),
          serverNowMs: Date.now(),
        });
      }
      if (url.includes("/api/lorebooks")) {
        return jsonResponse({
          lorebooks: config.lorebooks,
          serverNowMs: Date.now(),
        });
      }
      if (url.includes("/api/presets")) {
        return jsonResponse({ presets: [], serverNowMs: Date.now() });
      }
      if (url.includes("/api/sessions/sess_1/memories")) {
        return jsonResponse({
          memories: [],
          pendingExtractionCount: 0,
          serverNowMs: Date.now(),
        });
      }
      if (url.includes("/api/sessions/sess_1")) {
        return jsonResponse(makeSessionDetail(session));
      }
      return jsonResponse({});
    }),
  );
}

describe("lorebook enabled/disabled orthogonal filters", () => {
  it("combines scope/status with enabled filters in both library and detail views and preserves them on back", async () => {
    const books: LorebookDto[] = [
      makeLorebook({
        id: "lb_g_on",
        name: "全局启用书",
        characterId: null,
        enabled: true,
        entries: [
          makeEntry("lb_g_on", 1, { name: "常驻启用", constant: true, enabled: true }),
          makeEntry("lb_g_on", 2, { name: "常驻停用", constant: true, enabled: false }),
          makeEntry("lb_g_on", 3, { name: "关键词启用", constant: false, enabled: true }),
          makeEntry("lb_g_on", 4, { name: "关键词停用", constant: false, enabled: false }),
        ],
      }),
      makeLorebook({
        id: "lb_g_off",
        name: "全局停用书",
        characterId: null,
        enabled: false,
      }),
      makeLorebook({
        id: "lb_c_off",
        name: "角色停用书",
        characterId: "char_1",
        enabled: false,
      }),
    ];
    stubFetch({ lorebooks: books, getJobs: () => [] });

    renderWorkspace("/app?view=lorebooks&session=sess_1");
    await screen.findByTestId("lorebook-row-lb_g_on");

    // Scope `global` updates enabled counters orthogonally (2 total: 1 enabled, 1 disabled).
    fireEvent.click(screen.getByTestId("lorebook-scope-global"));
    expect(screen.getByTestId("lorebook-enabled-enabled").textContent).toContain("1");
    expect(screen.getByTestId("lorebook-enabled-disabled").textContent).toContain("1");

    fireEvent.click(screen.getByTestId("lorebook-enabled-disabled"));
    expect(screen.queryByTestId("lorebook-row-lb_g_on")).toBeNull();
    expect(screen.getByTestId("lorebook-row-lb_g_off")).toBeTruthy();
    expect(screen.queryByTestId("lorebook-row-lb_c_off")).toBeNull();

    // Returning from detail view restores both scopeFilter and enabledFilter.
    fireEvent.click(screen.getByTestId("lorebook-open-lb_g_off"));
    await screen.findByTestId("lorebook-detail-view");
    fireEvent.click(screen.getByTestId("lorebook-detail-back-btn"));
    await screen.findByTestId("lorebook-library-view");
    expect(
      screen.getByTestId("lorebook-scope-global").getAttribute("aria-pressed"),
    ).toBe("true");
    expect(
      screen.getByTestId("lorebook-enabled-disabled").getAttribute("aria-pressed"),
    ).toBe("true");
    expect(screen.getByTestId("lorebook-row-lb_g_off")).toBeTruthy();
    expect(screen.queryByTestId("lorebook-row-lb_g_on")).toBeNull();

    // Switch to `lb_g_on` and combine trigger-status + enabled filter inside detail view.
    fireEvent.click(screen.getByTestId("lorebook-enabled-enabled"));
    fireEvent.click(screen.getByTestId("lorebook-open-lb_g_on"));
    await screen.findByTestId("lore-entry-list");

    fireEvent.click(screen.getByTestId("lore-status-constant"));
    fireEvent.click(screen.getByTestId("lore-entry-enabled-disabled"));
    const list = screen.getByTestId("lore-entry-list");
    expect(within(list).getAllByRole("listitem")).toHaveLength(1);
    expect(screen.getByText("常驻停用")).toBeTruthy();

    // Preserved across Level-3 entry-edit back navigation.
    fireEvent.click(screen.getByTestId("lore-entry-open-entry_2"));
    await screen.findByTestId("lore-entry-edit-view");
    fireEvent.click(screen.getByTestId("lore-entry-back-btn"));
    await screen.findByTestId("lorebook-detail-view");
    expect(
      screen.getByTestId("lore-status-constant").getAttribute("aria-pressed"),
    ).toBe("true");
    expect(
      screen.getByTestId("lore-entry-enabled-disabled").getAttribute("aria-pressed"),
    ).toBe("true");
    expect(screen.getByText("常驻停用")).toBeTruthy();
    expect(screen.queryByText("常驻启用")).toBeNull();
  });
});

describe("inline lorebook indexing progress & sidebar indicator", () => {
  it("renders quiet inline row/banner progress, pulses sidebar dot, stops polling when idle, and emits a single import toast", async () => {
    const books = [makeLorebook({ id: "lb_1", name: "南城手札" })];
    let currentJobs: LorebookIndexJobStatus[] = [
      // Pre-existing terminal job on initial mount must never replay as a toast.
      makeIndexJob({
        jobId: 9,
        trigger: "import",
        kind: "vector",
        phase: "completed",
        embedded: 5,
        total: 5,
        done: 5,
        finishedAtMs: Date.now() - 5_000,
      }),
      makeIndexJob({
        jobId: 10,
        lorebookId: "lb_1",
        bookName: "南城手札",
        kind: "enrich",
        trigger: "manual",
        phase: "enriching",
        done: 4,
        total: 10,
        currentTitle: "旧城钟楼书店",
        startedAtMs: Date.now() - 1_200,
      }),
    ];
    let polls = 0;
    stubFetch({
      lorebooks: books,
      getJobs: () => currentJobs,
      onStatusPoll: () => {
        polls += 1;
      },
    });

    renderWorkspace("/app?view=lorebooks&session=sess_1");

    const rowProgress = await screen.findByTestId("lorebook-row-progress-lb_1");
    expect(rowProgress.textContent).toContain("正在更新目录摘要");
    expect(rowProgress.textContent).toContain("旧城钟楼书店");
    expect(rowProgress.textContent).toContain("4 / 10");
    expect(screen.getByTestId("studio-nav-lorebooks-indexing")).toBeTruthy();
    expect(screen.queryByText(/更新 5 条/)).toBeNull();

    // Switching sidebar to `chats` exposes subtle tooltip summary on the `工坊` tab.
    fireEvent.click(screen.getByTestId("rail-tab-chats"));
    expect(screen.getByTestId("rail-tab-studio").getAttribute("title")).toContain(
      "南城手札",
    );

    // Drilling into the lorebook shows the inline detail banner and disables manual reindex.
    fireEvent.click(screen.getByTestId("lorebook-open-lb_1"));
    const banner = await screen.findByTestId("lorebook-detail-progress");
    expect(within(banner).getByRole("progressbar").getAttribute("aria-valuenow")).toBe(
      "40",
    );
    expect(
      screen.getByTestId("lorebook-reindex-btn").getAttribute("aria-disabled"),
    ).toBe("true");

    // Transition to a completed import job & silent background job (no toast for background success).
    currentJobs = [
      makeIndexJob({
        jobId: 10,
        kind: "vector",
        trigger: "background",
        phase: "completed",
        done: 10,
        total: 10,
        embedded: 10,
        finishedAtMs: Date.now(),
      }),
      makeIndexJob({
        jobId: 11,
        kind: "vector",
        trigger: "import",
        phase: "completed",
        done: 8,
        total: 8,
        embedded: 8,
        finishedAtMs: Date.now(),
      }),
    ];

    await waitFor(
      () => {
        expect(screen.queryByTestId("lorebook-detail-progress")).toBeNull();
      },
      { timeout: 2_500 },
    );
    expect(
      await screen.findByText("「南城手札」向量索引已完成（更新 8 条）"),
    ).toBeTruthy();

    // Once all jobs settle, polling stops completely.
    const settledPolls = polls;
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 1_100));
    });
    expect(polls).toBe(settledPolls);
  });

  it("defers revealing brand-new jobs for 380ms to suppress sub-second flicker", async () => {
    const books = [makeLorebook({ id: "lb_1", name: "南城手札" })];
    const currentJobs: LorebookIndexJobStatus[] = [
      makeIndexJob({
        jobId: 21,
        kind: "vector",
        trigger: "import",
        phase: "embedding",
        done: 2,
        total: 16,
        startedAtMs: Date.now(),
      }),
    ];
    stubFetch({ lorebooks: books, getJobs: () => currentJobs });

    renderWorkspace("/app?view=lorebooks&session=sess_1");
    await screen.findByTestId("lorebook-row-lb_1");
    expect(screen.queryByTestId("lorebook-row-progress-lb_1")).toBeNull();

    const revealed = await screen.findByTestId(
      "lorebook-row-progress-lb_1",
      {},
      { timeout: 1_200 },
    );
    expect(revealed.textContent).toContain("2 / 16");
  });
});
