import type {
  BootstrapResponse,
  CharacterDto,
  LorebookDto,
  LorebookEntryDto,
  MemoryItemDto,
  PromptPresetDto,
  ProviderProfileDto,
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
  useState,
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
import {
  entryMatchesQuery,
  searchLorebookMatches,
} from "../lorebooks/useLorebooks.ts";
import {
  buildWorkspaceSearch,
  getParentViewSearch,
  parseWorkspaceRouteSearch,
  parseWorkspaceSearch,
} from "../navigation.ts";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";
import {
  matchesCharacterQuery,
  matchesPersonaQuery,
  matchesPresetQuery,
} from "../shared/ScopedSearchInput.tsx";
import { useRestoreScroll } from "../shared/useRestoreScroll.ts";
import { WorkspaceShell } from "../shell/WorkspaceShell.tsx";

const NOW = 1_760_000_000_000;

function makeCharacter(overrides: Partial<CharacterDto> = {}): CharacterDto {
  return {
    id: "char_1",
    name: "苏澄",
    description: "旧城钟楼书店常客。",
    personality: "温和细心",
    scenario: "雨夜旧城巷口",
    firstMes: "今晚想喝热茶吗？",
    alternateGreetings: [],
    mesExample: "",
    creatorNotes: "",
    systemPrompt: "",
    postHistoryInstructions: "",
    tags: ["都市"],
    creator: "Alex",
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

function makePersona(overrides: Partial<UserPersonaDto> = {}): UserPersonaDto {
  return {
    id: "persona_1",
    name: "林观星",
    description: "带着便携望远镜的记录者。",
    isDefault: true,
    version: 1,
    createdAtMs: NOW - 100_000,
    updatedAtMs: NOW - 50_000,
    ...overrides,
  };
}

function makePreset(overrides: Partial<PromptPresetDto> = {}): PromptPresetDto {
  return {
    id: "preset_1",
    name: "默认叙事预设",
    isDefault: true,
    antiGodmoddingDefault: true,
    blocks: [
      {
        id: "blk_1",
        presetId: "preset_1",
        identifier: "main",
        name: "文风准则",
        role: "system",
        content: "保持克制、细腻的雾港夜间氛围。",
        enabled: true,
        sortOrder: 10,
      },
    ],
    version: 1,
    createdAtMs: NOW - 100_000,
    updatedAtMs: NOW - 50_000,
    ...overrides,
  };
}

function makeProvider(
  overrides: Partial<ProviderProfileDto> = {},
): ProviderProfileDto {
  return {
    id: "prov_1",
    name: "主推理节点",
    kind: "openai-compatible",
    baseUrl: "https://api.example.invalid/v1",
    apiKeyMask: "****1234",
    hasApiKey: true,
    defaultModel: "example-chat",
    useOutboundProxy: false,
    isBuiltin: false,
    version: 1,
    createdAtMs: NOW - 100_000,
    updatedAtMs: NOW - 50_000,
    ...overrides,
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
    keys: [`关键词${String(index)}`],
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
    name: "港口编年史",
    description: "收录港区地理与民间传说。",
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

function makeMemory(overrides: Partial<MemoryItemDto> = {}): MemoryItemDto {
  return {
    id: "mem_1",
    sessionId: "sess_1",
    characterId: "char_1",
    sourceNodeId: "node_1",
    isGlobal: false,
    category: "episodic",
    content: "两人在天文台屋顶交换了旧怀表。",
    salience: 0.85,
    epistemicType: "fact",
    holders: ["*"],
    isLoopCarryover: false,
    embeddingModel: null,
    embeddingDim: null,
    isSuperseded: false,
    version: 1,
    createdAtMs: NOW - 30_000,
    updatedAtMs: NOW - 15_000,
    ...overrides,
  };
}

function makeSessionSummary(
  overrides: Partial<SessionSummaryDto> = {},
): SessionSummaryDto {
  return {
    id: "sess_1",
    characterId: "char_1",
    personaId: "persona_1",
    title: "苏澄",
    activeLeafId: "node_1",
    messageCount: 1,
    loopCount: 0,
    samplingParams: { executionMode: "singularity" },
    version: 2,
    createdAtMs: NOW - 40_000,
    updatedAtMs: NOW - 10_000,
    ...overrides,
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
        content: "今晚想喝热茶吗？",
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

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function setScrollTop(el: HTMLElement, top: number) {
  el.scrollTop = top;
  fireEvent.scroll(el);
}

function renderWorkspaceStrict(initialUrl: string) {
  const rootRoute = createRootRoute({
    component: () => <Outlet />,
  });
  const appRoute = createRoute({
    getParentRoute: () => rootRoute,
    path: "/app",
    validateSearch: (raw) => parseWorkspaceRouteSearch(raw),
    component: () => <WorkspaceShell />,
  });
  const routeTree = rootRoute.addChildren([appRoute]);
  const router = createRouter({
    routeTree,
    history: createMemoryHistory({ initialEntries: [initialUrl] }),
  });
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, staleTime: 60_000 },
    },
  });
  const result = render(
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
  return { ...result, router };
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
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("scoped search contracts", () => {
  it("separates title and content matches while keeping `all` equal to their union", () => {
    const ch = makeCharacter({
      name: "北极星号船长",
      description: "常年驻守远洋气象台。",
      firstMes: "甲板上的气压计又降了。",
      tags: ["航海"],
    });
    expect(matchesCharacterQuery(ch, "北极星", "title")).toBe(true);
    expect(matchesCharacterQuery(ch, "北极星", "content")).toBe(false);
    expect(matchesCharacterQuery(ch, "气压计", "title")).toBe(false);
    expect(matchesCharacterQuery(ch, "气压计", "content")).toBe(true);
    expect(matchesCharacterQuery(ch, "气象台", "all")).toBe(true);

    const persona = makePersona({ name: "沈星", description: "修理胶片相机" });
    expect(matchesPersonaQuery(persona, "沈星", "title")).toBe(true);
    expect(matchesPersonaQuery(persona, "沈星", "content")).toBe(false);
    expect(matchesPersonaQuery(persona, "胶片", "title")).toBe(false);
    expect(matchesPersonaQuery(persona, "胶片", "content")).toBe(true);

    const preset = makePreset({
      name: "深夜长文",
      blocks: [
        {
          id: "blk_p1",
          presetId: "preset_1",
          identifier: "main",
          name: "节奏控制",
          role: "system",
          content: "禁用省略号堆砌。",
          enabled: true,
          sortOrder: 10,
        },
      ],
    });
    expect(matchesPresetQuery(preset, "节奏", "title")).toBe(true);
    expect(matchesPresetQuery(preset, "节奏", "content")).toBe(false);
    expect(matchesPresetQuery(preset, "省略号", "title")).toBe(false);
    expect(matchesPresetQuery(preset, "省略号", "content")).toBe(true);

    const namedEntry = makeEntry("lb_1", 1, {
      name: "银杏灯塔",
      keys: ["雾笛"],
      content: "潮汐退去后会露出生锈铁梯。",
    });
    expect(entryMatchesQuery(namedEntry, "灯塔", "title")).toBe(true);
    expect(entryMatchesQuery(namedEntry, "灯塔", "content")).toBe(false);
    expect(entryMatchesQuery(namedEntry, "铁梯", "title")).toBe(false);
    expect(entryMatchesQuery(namedEntry, "铁梯", "content")).toBe(true);
    expect(entryMatchesQuery(namedEntry, "雾笛", "title")).toBe(false);
    expect(entryMatchesQuery(namedEntry, "雾笛", "content")).toBe(true);
    expect(entryMatchesQuery(namedEntry, "雾笛", "all")).toBe(true);

    const unnamedEntry = makeEntry("lb_1", 2, {
      name: "  ",
      keys: ["潮汐表", "月相"],
      content: "贴在船坞木门内侧。",
    });
    expect(entryMatchesQuery(unnamedEntry, "潮汐表", "title")).toBe(true);
    expect(entryMatchesQuery(unnamedEntry, "木门", "title")).toBe(false);
    expect(entryMatchesQuery(unnamedEntry, "木门", "content")).toBe(true);

    const book = makeLorebook({
      name: "赤道星历",
      description: "收录古天文台观测笔记。",
      entries: [namedEntry],
    });
    expect(searchLorebookMatches(book, "苏澄", "苏澄", "title").bookMatched).toBe(true);
    expect(searchLorebookMatches(book, "苏澄", "苏澄", "content").bookMatched).toBe(false);
    expect(searchLorebookMatches(book, null, "观测笔记", "title").bookMatched).toBe(false);
    expect(searchLorebookMatches(book, null, "观测笔记", "content").bookMatched).toBe(true);
  });

  it("normalizes and forwards `scope` URL search params across lorebook parent navigation", () => {
    expect(parseWorkspaceSearch({ view: "lorebook-detail", id: "lb_1", scope: "all" })).toEqual({
      view: "lorebook-detail",
      id: "lb_1",
    });
    expect(parseWorkspaceSearch({ view: "lorebook-detail", id: "lb_1", scope: "invalid" })).toEqual({
      view: "lorebook-detail",
      id: "lb_1",
    });
    expect(
      getParentViewSearch(
        buildWorkspaceSearch(
          {
            view: "lore-entry-edit",
            id: "lb_1",
            subId: "e_1",
            q: "灯塔",
            scope: "content",
          },
          "sess_1",
        ),
      ),
    ).toEqual({
      view: "lorebook-detail",
      id: "lb_1",
      q: "灯塔",
      scope: "content",
      session: "sess_1",
    });
  });
});

describe("useRestoreScroll under StrictMode", () => {
  it("waits for content height growth, ignores transient clamped scrolls, and yields on wheel", () => {
    let resizeCb: (() => void) | null = null;
    class FakeResizeObserver {
      constructor(cb: () => void) {
        resizeCb = cb;
      }
      observe() {}
      disconnect() {}
    }
    vi.stubGlobal("ResizeObserver", FakeResizeObserver);

    let scrollHeight = 400;
    let backingScrollTop = 0;
    const reported: number[] = [];

    function Harness({ target }: { readonly target: number }) {
      const [ready, setReady] = useState(false);
      const { scrollRef, handleScroll } = useRestoreScroll({
        scrollKey: "demo",
        initialScrollTop: target,
        isReady: ready,
        onScrollTopChange: (top) => reported.push(top),
      });
      return (
        <>
          <button type="button" onClick={() => setReady(true)}>
            ready
          </button>
          <div
            data-testid="box"
            ref={(node) => {
              scrollRef.current = node;
              if (node && !Object.getOwnPropertyDescriptor(node, "scrollHeight")) {
                Object.defineProperty(node, "clientHeight", {
                  configurable: true,
                  get: () => 200,
                });
                Object.defineProperty(node, "scrollHeight", {
                  configurable: true,
                  get: () => scrollHeight,
                });
                Object.defineProperty(node, "scrollTop", {
                  configurable: true,
                  get: () => backingScrollTop,
                  set: (val: number) => {
                    const max = Math.max(0, scrollHeight - 200);
                    backingScrollTop = Math.max(0, Math.min(val, max));
                  },
                });
              }
            }}
            onScroll={handleScroll}
          />
        </>
      );
    }

    render(
      <StrictMode>
        <Harness target={650} />
      </StrictMode>,
    );

    const box = screen.getByTestId("box");
    // Ready triggers initial clamped attempt (400 - 200 = 200 < 650).
    fireEvent.click(screen.getByRole("button", { name: "ready" }));
    expect(box.scrollTop).toBe(200);

    // Transient scroll event fired while clamped must NOT overwrite saved target.
    fireEvent.scroll(box);
    expect(reported).toEqual([]);

    // Once container grows tall enough, ResizeObserver completes exact restoration.
    scrollHeight = 1400;
    act(() => {
      resizeCb?.();
    });
    expect(box.scrollTop).toBe(650);

    // Subsequent user wheel + scroll is reported normally and never pulled back.
    fireEvent.wheel(box);
    setScrollTop(box, 120);
    expect(box.scrollTop).toBe(120);
    expect(reported.at(-1)).toBe(120);
  });
});

describe("WorkspaceShell scoped search and back-navigation restoration", () => {
  function stubWorkspaceFetch(options?: {
    readonly characters?: readonly CharacterDto[];
    readonly lorebooks?: readonly LorebookDto[];
    readonly personas?: readonly UserPersonaDto[];
    readonly presets?: readonly PromptPresetDto[];
    readonly providers?: readonly ProviderProfileDto[];
    readonly memories?: readonly MemoryItemDto[];
  }) {
    const characters = options?.characters ?? [makeCharacter()];
    const lorebooks = options?.lorebooks ?? [makeLorebook()];
    const personas = options?.personas ?? [makePersona()];
    const presets = options?.presets ?? [makePreset()];
    const providers = options?.providers ?? [makeProvider()];
    const memories = options?.memories ?? [makeMemory()];
    const session = makeSessionSummary({ characterId: characters[0]?.id ?? "char_1" });
    const bootstrap: BootstrapResponse = {
      providers: [...providers],
      slots: [
        {
          slot: "chat",
          providerId: providers[0]?.id ?? null,
          modelId: providers[0]?.defaultModel ?? "",
          updatedAtMs: NOW,
        },
        { slot: "director", providerId: null, modelId: "", updatedAtMs: NOW },
        { slot: "memory", providerId: null, modelId: "", updatedAtMs: NOW },
        { slot: "embedding", providerId: null, modelId: "", updatedAtMs: NOW },
        { slot: "image", providerId: null, modelId: "", updatedAtMs: NOW },
      ],
      characters: [...characters],
      personas: [...personas],
      sessions: [session],
      outboundProxyConfigured: false,
      devMode: false,
      version: "0.1.0",
      serverNowMs: NOW,
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.includes("/api/bootstrap")) {
          return jsonResponse(bootstrap);
        }
        if (url.includes("/api/lorebooks")) {
          return jsonResponse({ lorebooks, serverNowMs: NOW });
        }
        if (url.includes("/api/presets")) {
          return jsonResponse({ presets, serverNowMs: NOW });
        }
        if (url.includes("/api/sessions/sess_1/memories")) {
          return jsonResponse({
            memories,
            pendingExtractionCount: 0,
            serverNowMs: NOW,
          });
        }
        if (url.includes("/api/sessions/sess_1")) {
          return jsonResponse(makeSessionDetail(session));
        }
        return jsonResponse({});
      }),
    );
  }

  it("switches lorebook search scope across library/detail/entry-edit and restores detail pagination + scrollTop", async () => {
    const bookScoped = makeLorebook({
      id: "lb_scoped",
      name: "南城手札",
      entries: [
        makeEntry("lb_scoped", 1, {
          name: "琥珀茶馆",
          keys: ["老茶馆"],
          content: "傍晚供应桂花乌龙。",
        }),
        makeEntry("lb_scoped", 2, {
          name: "旧邮局",
          keys: ["信箱"],
          content: "窗台上摆着一枚琥珀镇纸。",
        }),
        makeEntry("lb_scoped", 3, {
          name: "南码头",
          keys: ["货轮"],
          content: "地下仓库藏着琥珀木箱。",
        }),
      ],
    });
    const bookLong = makeLorebook({
      id: "lb_long",
      name: "长卷设定集",
      entries: Array.from({ length: 35 }, (_, idx) =>
        makeEntry("lb_long", idx + 1, { name: `章节条目 ${String(idx + 1)}` }),
      ),
    });
    stubWorkspaceFetch({ lorebooks: [bookScoped, bookLong] });

    renderWorkspaceStrict("/app?view=lorebooks&session=sess_1");

    const libSearch = await screen.findByTestId("lorebook-library-search");
    fireEvent.change(libSearch, { target: { value: "琥珀" } });
    await waitFor(() => {
      expect(screen.getByTestId("lorebook-hit-count-lb_scoped").textContent).toContain(
        "命中 3 条词条",
      );
    });

    fireEvent.click(screen.getByTestId("lorebook-library-search-scope-title"));
    await waitFor(() => {
      expect(screen.getByTestId("lorebook-hit-count-lb_scoped").textContent).toContain(
        "命中 1 条词条",
      );
    });

    fireEvent.click(screen.getByTestId("lorebook-library-search-scope-content"));
    await waitFor(() => {
      expect(screen.getByTestId("lorebook-hit-count-lb_scoped").textContent).toContain(
        "命中 2 条词条",
      );
    });

    // Save library scroll offset before drilling into lb_scoped.
    setScrollTop(screen.getByTestId("lorebook-library-scroll"), 310);
    fireEvent.click(screen.getByTestId("lorebook-open-lb_scoped"));

    // Scoped search propagates into detail view (only content matches shown).
    await screen.findByTestId("lorebook-detail-view");
    expect(
      screen.getByTestId("lore-entry-search-scope-content").getAttribute("aria-pressed"),
    ).toBe("true");
    expect(screen.queryByText("琥珀茶馆")).toBeNull();
    expect(screen.getByText("旧邮局")).toBeTruthy();
    expect(screen.getByText("南码头")).toBeTruthy();

    // Entry edit inherits scope for prev/next traversal (`entry_2` -> `entry_3`, skipping `entry_1`).
    fireEvent.click(screen.getByTestId("lore-entry-open-entry_2"));
    await screen.findByTestId("lore-entry-edit-view");
    fireEvent.click(screen.getByTestId("lore-next-entry-btn"));
    expect(await screen.findByDisplayValue("南码头")).toBeTruthy();
    fireEvent.click(screen.getByTestId("lore-entry-back-btn"));

    await screen.findByTestId("lorebook-detail-view");
    expect(
      screen.getByTestId("lore-entry-search-scope-content").getAttribute("aria-pressed"),
    ).toBe("true");
    expect(screen.queryByText("琥珀茶馆")).toBeNull();

    // Returning to library restores scrollTop, query, and search scope.
    fireEvent.click(screen.getByTestId("lorebook-detail-back-btn"));
    const restoredLibScroll = await screen.findByTestId("lorebook-library-scroll");
    expect(restoredLibScroll.scrollTop).toBe(310);
    expect(
      (screen.getByTestId("lorebook-library-search") as HTMLInputElement).value,
    ).toBe("琥珀");
    expect(
      screen.getByTestId("lorebook-library-search-scope-content").getAttribute("aria-pressed"),
    ).toBe("true");

    // Clear filter and enter 35-entry lorebook: expand to 35, scroll to 640, edit an entry, and go back.
    fireEvent.click(screen.getByRole("button", { name: "清空搜索" }));
    fireEvent.click(await screen.findByTestId("lorebook-open-lb_long"));

    const initialList = await screen.findByTestId("lore-entry-list");
    expect(within(initialList).getAllByRole("listitem")).toHaveLength(30);
    fireEvent.click(screen.getByTestId("lore-load-more-btn"));
    expect(
      within(screen.getByTestId("lore-entry-list")).getAllByRole("listitem"),
    ).toHaveLength(35);

    setScrollTop(screen.getByTestId("lorebook-detail-scroll"), 640);
    fireEvent.click(screen.getByTestId("lore-entry-open-entry_32"));
    await screen.findByTestId("lore-entry-edit-view");

    fireEvent.click(screen.getByTestId("lore-entry-back-btn"));
    const restoredDetailScroll = await screen.findByTestId("lorebook-detail-scroll");
    expect(
      within(screen.getByTestId("lore-entry-list")).getAllByRole("listitem"),
    ).toHaveLength(35);
    expect(restoredDetailScroll.scrollTop).toBe(640);

    // Drilling downward into the same book from the library starts fresh at top with 30 entries.
    fireEvent.click(screen.getByTestId("lorebook-detail-back-btn"));
    fireEvent.click(await screen.findByTestId("lorebook-open-lb_long"));
    const freshDetailScroll = await screen.findByTestId("lorebook-detail-scroll");
    expect(freshDetailScroll.scrollTop).toBe(0);
    expect(
      within(screen.getByTestId("lore-entry-list")).getAllByRole("listitem"),
    ).toHaveLength(30);
  });

  it("filters characters by title vs content and restores scrollTop, scope, and status filter on back", async () => {
    stubWorkspaceFetch({
      characters: [
        makeCharacter({
          id: "char_1",
          name: "银杏守望者",
          description: "喜欢听老唱片。",
          firstMes: "雨停了。",
        }),
        makeCharacter({
          id: "char_2",
          name: "周暮",
          description: "院子里种着一棵银杏树。",
          firstMes: "茶泡好了。",
        }),
      ],
    });

    renderWorkspaceStrict("/app?view=characters&session=sess_1");

    const input = await screen.findByTestId("char-gallery-search");
    fireEvent.change(input, { target: { value: "银杏" } });

    fireEvent.click(screen.getByTestId("char-search-scope-content"));
    await waitFor(() => {
      expect(screen.queryByTestId("char-card-char_1")).toBeNull();
      expect(screen.getByTestId("char-card-char_2")).toBeTruthy();
    });

    fireEvent.click(screen.getByTestId("char-search-scope-title"));
    await waitFor(() => {
      expect(screen.getByTestId("char-card-char_1")).toBeTruthy();
      expect(screen.queryByTestId("char-card-char_2")).toBeNull();
    });

    fireEvent.click(screen.getByTestId("char-search-scope-all"));
    await waitFor(() => {
      expect(screen.getByTestId("char-card-char_1")).toBeTruthy();
      expect(screen.getByTestId("char-card-char_2")).toBeTruthy();
    });

    fireEvent.click(screen.getByTestId("char-search-scope-title"));
    await waitFor(() => {
      expect(screen.queryByTestId("char-card-char_2")).toBeNull();
    });

    fireEvent.click(screen.getByTestId("char-filter-btn"));
    fireEvent.click(await screen.findByTestId("char-filter-started"));
    setScrollTop(screen.getByTestId("char-gallery-scroll"), 420);
    fireEvent.click(screen.getByTestId("char-card-char_1"));
    await screen.findByTestId("character-edit-view");

    fireEvent.click(screen.getByTestId("char-edit-back-btn"));
    const restoredScroll = await screen.findByTestId("char-gallery-scroll");
    expect(restoredScroll.scrollTop).toBe(420);
    expect(
      (screen.getByTestId("char-gallery-search") as HTMLInputElement).value,
    ).toBe("银杏");
    expect(
      screen.getByTestId("char-search-scope-title").getAttribute("aria-pressed"),
    ).toBe("true");
    expect(screen.getByTestId("char-chip-status").textContent).toContain(
      "已开聊",
    );
    fireEvent.click(screen.getByTestId("char-filter-btn"));
    expect(
      (await screen.findByTestId("char-filter-started")).getAttribute(
        "aria-pressed",
      ),
    ).toBe("true");
  });

  it("supports title/content switching and scroll restore on personas and presets", async () => {
    stubWorkspaceFetch({
      personas: [
        makePersona({ id: "p_1", name: "霜叶", description: "电台编辑" }),
        makePersona({ id: "p_2", name: "顾宁", description: "收藏霜叶标本" }),
      ],
      presets: [
        makePreset({
          id: "pr_1",
          name: "星轨叙事",
          blocks: [
            {
              id: "blk_pr_1",
              presetId: "pr_1",
              identifier: "main",
              name: "总则",
              role: "system",
              content: "简明克制。",
              enabled: true,
              sortOrder: 10,
            },
          ],
        }),
        makePreset({
          id: "pr_2",
          name: "散文模板",
          isDefault: false,
          blocks: [
            {
              id: "blk_pr_2",
              presetId: "pr_2",
              identifier: "main",
              name: "总则",
              role: "system",
              content: "以星轨隐喻时间流逝。",
              enabled: true,
              sortOrder: 10,
            },
          ],
        }),
      ],
    });

    const { unmount } = renderWorkspaceStrict("/app?view=personas&session=sess_1");
    fireEvent.change(await screen.findByTestId("persona-search-input"), {
      target: { value: "霜叶" },
    });
    fireEvent.click(screen.getByTestId("persona-search-scope-title"));
    await waitFor(() => {
      expect(screen.getByTestId("persona-row-p_1")).toBeTruthy();
      expect(screen.queryByTestId("persona-row-p_2")).toBeNull();
    });
    setScrollTop(screen.getByTestId("persona-list-scroll"), 275);
    fireEvent.click(screen.getByTestId("persona-open-p_1"));
    await screen.findByTestId("persona-edit-view");
    fireEvent.click(screen.getByTestId("persona-edit-back-btn"));
    expect((await screen.findByTestId("persona-list-scroll")).scrollTop).toBe(275);
    expect(
      screen.getByTestId("persona-search-scope-title").getAttribute("aria-pressed"),
    ).toBe("true");

    unmount();

    renderWorkspaceStrict("/app?view=presets&session=sess_1");
    fireEvent.change(await screen.findByTestId("preset-search-input"), {
      target: { value: "星轨" },
    });
    fireEvent.click(screen.getByTestId("preset-search-scope-content"));
    await waitFor(() => {
      expect(screen.queryByTestId("preset-row-pr_1")).toBeNull();
      expect(screen.getByTestId("preset-row-pr_2")).toBeTruthy();
    });
    setScrollTop(screen.getByTestId("preset-list-scroll"), 330);
    fireEvent.click(screen.getByTestId("preset-open-pr_2"));
    await screen.findByTestId("preset-edit-view");
    fireEvent.click(screen.getByTestId("preset-edit-back-btn"));
    expect((await screen.findByTestId("preset-list-scroll")).scrollTop).toBe(330);
    expect(
      screen.getByTestId("preset-search-scope-content").getAttribute("aria-pressed"),
    ).toBe("true");
  });

  it("restores memory ledger scrollTop and superseded toggle under StrictMode", async () => {
    stubWorkspaceFetch({
      memories: [
        makeMemory({ id: "mem_1", content: "当前有效记忆。" }),
        makeMemory({
          id: "mem_old",
          content: "已被替代的旧记忆。",
          isSuperseded: true,
        }),
      ],
    });

    renderWorkspaceStrict("/app?view=memory&tab=ledger&session=sess_1");
    const ledger = await screen.findByTestId("memory-ledger-tab");
    fireEvent.click(await screen.findByRole("button", { name: /含已替代/ }));
    expect(await screen.findByTestId("memory-row-mem_old")).toBeTruthy();

    setScrollTop(ledger, 380);
    fireEvent.click(screen.getByTestId("memory-row-edit-mem_old"));
    await screen.findByTestId("memory-edit-view");

    fireEvent.click(screen.getByTestId("memory-edit-back-btn"));
    const restoredLedger = await screen.findByTestId("memory-ledger-tab");
    expect(restoredLedger.scrollTop).toBe(380);
    expect(screen.getByTestId("memory-row-mem_old")).toBeTruthy();
  });

  it("returns from provider-edit to endpoints tab with query and scrollTop intact", async () => {
    stubWorkspaceFetch({
      providers: [
        makeProvider({ id: "prov_1", name: "Alpha 节点" }),
        makeProvider({ id: "prov_2", name: "Beta 节点" }),
      ],
    });

    renderWorkspaceStrict("/app?view=providers&session=sess_1");
    fireEvent.click(await screen.findByTestId("providers-tab-endpoints"));
    fireEvent.change(await screen.findByTestId("provider-search-input"), {
      target: { value: "Beta" },
    });
    expect(screen.queryByTestId("provider-row-prov_1")).toBeNull();
    expect(screen.getByTestId("provider-row-prov_2")).toBeTruthy();

    setScrollTop(screen.getByTestId("provider-overview-scroll"), 510);
    fireEvent.click(screen.getByTestId("provider-open-prov_2"));
    await screen.findByTestId("provider-edit-view");

    fireEvent.click(screen.getByTestId("provider-edit-back-btn"));
    const restoredScroll = await screen.findByTestId("provider-overview-scroll");
    expect(
      screen.getByTestId("providers-tab-endpoints").getAttribute("aria-selected"),
    ).toBe("true");
    expect(restoredScroll.scrollTop).toBe(510);
    expect(
      (screen.getByTestId("provider-search-input") as HTMLInputElement).value,
    ).toBe("Beta");
  });

  it("restores chat reading scrollTop when returning from context view", async () => {
    stubWorkspaceFetch();
    renderWorkspaceStrict("/app?view=chat&session=sess_1");

    const chatScroll = await screen.findByTestId("chat-scroll-container");
    setScrollTop(chatScroll, 860);

    fireEvent.click(screen.getByTestId("chat-context-btn"));
    await screen.findByTestId("context-params-view");

    fireEvent.click(screen.getByTestId("back-to-chat-banner"));
    const restoredChatScroll = await screen.findByTestId("chat-scroll-container");
    expect(restoredChatScroll.scrollTop).toBe(860);
  });
});
