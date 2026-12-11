import type {
  BootstrapResponse,
  CharacterDto,
  LorebookDto,
  LorebookEntryDto,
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
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  MAX_CHARACTER_CARD_BYTES,
  validateCharacterCardFile,
} from "../characters/useCharacters.ts";
import {
  MAX_LOREBOOK_IMPORT_BYTES,
  validateLorebookFile,
} from "../lorebooks/useLorebooks.ts";
import { parseWorkspaceRouteSearch } from "../navigation.ts";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";
import { WorkspaceShell } from "../shell/WorkspaceShell.tsx";

const NOW = 1_760_000_000_000;

function makeCharacter(overrides: Partial<CharacterDto> = {}): CharacterDto {
  return {
    id: "char_1",
    name: "苏澄",
    description: "旧城钟楼书店常客，随身携带牛皮纸笔记本。",
    personality: "温和细心，观察敏锐",
    scenario: "微凉雨夜的旧城巷口",
    firstMes: "今晚想喝蟹虾双拼，还是蚝仔粥？",
    alternateGreetings: ["", "雨停后的骑楼长廊。"],
    mesExample: "",
    creatorNotes: "",
    systemPrompt: "",
    postHistoryInstructions: "",
    tags: ["都市", "日常"],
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
    name: "旅人",
    description: "路过南城的老饕。",
    isDefault: true,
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
    name: "南城风物志",
    description: "记录旧城街区与历史建筑风物。",
    characterId: null,
    sourceKind: "manual",
    scanDepth: 8,
    tokenBudget: 1024,
    recursiveScanning: true,
    enabled: true,
    entries: [
      makeEntry("lb_1", 1, {
        name: "旧城钟楼书店",
        keys: ["钟楼书店", "藏书票"],
        content: "推开木门能闻见旧纸墨香，柜台后收着几匣绝版藏书票。",
        constant: false,
        sticky: 3,
      }),
      makeEntry("lb_1", 2, {
        name: "骑楼钟塔",
        keys: ["钟塔"],
        content: "每逢涨潮会慢三分钟。",
        constant: true,
      }),
    ],
    version: 1,
    createdAtMs: NOW - 80_000,
    updatedAtMs: NOW - 20_000,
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
        content: "今晚想喝蟹虾双拼，还是蚝仔粥？",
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

function renderWorkspace(initialUrl: string) {
  const rootRoute = createRootRoute({
    component: () => <Outlet />,
  });
  const appRoute = createRoute({
    getParentRoute: () => rootRoute,
    path: "/app",
    validateSearch: parseWorkspaceRouteSearch,
    component: () => <WorkspaceShell />,
  });
  const indexRoute = createRoute({
    getParentRoute: () => rootRoute,
    path: "/",
    component: () => <div />,
  });
  const router = createRouter({
    routeTree: rootRoute.addChildren([indexRoute, appRoute]),
    history: createMemoryHistory({ initialEntries: [initialUrl] }),
  });
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, gcTime: 0 },
    },
  });

  const view = render(
    <QueryClientProvider client={queryClient}>
      <AppToastProvider>
        <ActionTooltipProvider>
          <RouterProvider router={router} />
        </ActionTooltipProvider>
      </AppToastProvider>
    </QueryClientProvider>,
  );

  return { ...view, router, queryClient };
}

function makeSizedFile(name: string, size: number, type: string): File {
  const file = new File(["x"], name, { type });
  Object.defineProperty(file, "size", { value: size });
  return file;
}

describe("Step R3 narrative asset drill-down views", () => {
  beforeEach(() => {
    window.localStorage.clear();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("validates character card (20 MB) and lorebook (5 MiB) file constraints", () => {
    const okChar = makeSizedFile("card.png", 1024, "image/png");
    const bigChar = makeSizedFile(
      "huge.png",
      MAX_CHARACTER_CARD_BYTES + 1,
      "image/png",
    );
    const badChar = makeSizedFile("notes.txt", 100, "text/plain");
    expect(validateCharacterCardFile(okChar)).toBeNull();
    expect(validateCharacterCardFile(bigChar)).toContain("20 MB");
    expect(validateCharacterCardFile(badChar)).toContain("PNG 或 JSON");

    const okLore = makeSizedFile("world.json", 512, "application/json");
    const bigLore = makeSizedFile(
      "huge.json",
      MAX_LOREBOOK_IMPORT_BYTES + 1,
      "application/json",
    );
    const badLore = makeSizedFile("world.png", 512, "image/png");
    expect(validateLorebookFile(okLore)).toBeNull();
    expect(validateLorebookFile(bigLore)).toContain("5 MiB");
    expect(validateLorebookFile(badLore)).toContain("JSON");
  });

  it("persists character gallery 3:4 grid/row layout & blurb toggle and rejects >20 MB drop", async () => {
    const char1 = makeCharacter();
    const bootstrap: BootstrapResponse = {
      version: "0.1.0",
      devMode: true,
      outboundProxyConfigured: false,
      characters: [char1],
      personas: [makePersona()],
      sessions: [makeSessionSummary()],
      providers: [
        {
          id: "prov_1",
          name: "Mock",
          kind: "openai-compatible",
          baseUrl: "http://127.0.0.1:4000",
          defaultModel: "mock-1",
          hasApiKey: true,
          apiKeyMask: "sk-***",
          useOutboundProxy: false,
          isBuiltin: false,
          version: 1,
          createdAtMs: NOW,
          updatedAtMs: NOW,
        },
      ],
      slots: [
        {
          slot: "chat",
          providerId: "prov_1",
          modelId: "mock-1",
          updatedAtMs: NOW,
        },
      ],
      serverNowMs: NOW,
    };

    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.endsWith("/api/bootstrap")) {
        return Promise.resolve(jsonResponse(bootstrap));
      }
      if (url.includes("/api/lorebooks")) {
        return Promise.resolve(jsonResponse({ lorebooks: [], serverNowMs: NOW }));
      }
      if (url.includes("/api/presets")) {
        return Promise.resolve(jsonResponse({ presets: [], serverNowMs: NOW }));
      }
      if (url.includes("/memories")) {
        return Promise.resolve(
          jsonResponse({ memories: [], pendingExtractionCount: 0, serverNowMs: NOW }),
        );
      }
      if (url.includes("/api/sessions/sess_1")) {
        return Promise.resolve(
          jsonResponse(makeSessionDetail(makeSessionSummary())),
        );
      }
      return Promise.resolve(jsonResponse({}));
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWorkspace("/app?view=characters&session=sess_1");

    // Default 3:4 vertical grid + 1-line blurb visible
    expect(await screen.findByTestId("char-list-grid")).toBeTruthy();
    expect(screen.getByTestId("char-blurb-char_1")).toBeTruthy();

    // Switch to horizontal row and hide blurb -> persisted in localStorage
    fireEvent.click(screen.getByTestId("char-layout-row"));
    expect(await screen.findByTestId("char-list-row")).toBeTruthy();
    expect(window.localStorage.getItem("parallax.charLayout")).toBe("row");

    fireEvent.click(screen.getByTestId("char-filter-btn"));
    fireEvent.click(await screen.findByTestId("char-blurb-toggle"));
    expect(screen.queryByTestId("char-blurb-char_1")).toBeNull();
    expect(window.localStorage.getItem("parallax.charShowBlurb")).toBe("false");

    // Drop oversized >20 MB card -> rejected client-side without hitting /import
    const gallery = screen.getByTestId("character-gallery-view");
    const bigFile = makeSizedFile(
      "oversized.png",
      MAX_CHARACTER_CARD_BYTES + 1024,
      "image/png",
    );
    fireEvent.drop(gallery, {
      dataTransfer: {
        types: ["Files"],
        files: [bigFile],
      },
    });

    const errBanner = await screen.findByTestId("char-import-error");
    expect(errBanner.textContent).toContain("20 MB");
    expect(
      fetchMock.mock.calls.some(([req]) => String(req).includes("/import")),
    ).toBe(false);
  });

  it("supports starting chat from CharacterEditView CTA, preserves empty greeting slots, and shows 412 conflict bar", async () => {
    const char1 = makeCharacter({ id: "char_1", name: "苏澄", version: 1 });
    const char2 = makeCharacter({
      id: "char_2",
      name: "白川遥",
      firstMes: "欢迎来到天文馆。",
      alternateGreetings: ["", "午夜观测室。"],
      version: 2,
    });
    const sessions: SessionSummaryDto[] = [makeSessionSummary()];
    const bootstrap: BootstrapResponse = {
      version: "0.1.0",
      devMode: true,
      outboundProxyConfigured: false,
      characters: [char1, char2],
      personas: [makePersona()],
      sessions,
      providers: [],
      slots: [],
      serverNowMs: NOW,
    };

    const createdSessions: Array<{ characterId: string }> = [];
    let patchCount = 0;

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = typeof input === "string" ? input : input.toString();
        const method = init?.method ?? "GET";
        if (url.endsWith("/api/bootstrap")) {
          return jsonResponse({ ...bootstrap, sessions });
        }
        if (url.includes("/api/lorebooks")) {
          return jsonResponse({ lorebooks: [], serverNowMs: NOW });
        }
        if (url.includes("/api/presets")) {
          return jsonResponse({ presets: [], serverNowMs: NOW });
        }
        if (url.endsWith("/api/characters/char_2") && method === "PATCH") {
          patchCount += 1;
          const body = JSON.parse(String(init?.body ?? "{}")) as {
            expectedVersion?: number;
            alternateGreetings?: string[];
          };
          if (patchCount === 1) {
            return jsonResponse(
              {
                error: {
                  code: "CONFLICT_STALE_VERSION",
                  message: "Version conflict",
                },
              },
              412,
            );
          }
          const updated: CharacterDto = {
            ...char2,
            alternateGreetings: body.alternateGreetings ?? char2.alternateGreetings,
            version: (body.expectedVersion ?? 2) + 1,
          };
          bootstrap.characters[1] = updated;
          return jsonResponse(updated, 200);
        }
        if (url.endsWith("/api/sessions") && method === "POST") {
          const body = JSON.parse(String(init?.body ?? "{}")) as {
            characterId: string;
          };
          createdSessions.push(body);
          const created = makeSessionSummary({
            id: "sess_new",
            characterId: body.characterId,
            title: "白川遥",
          });
          sessions.push(created);
          return jsonResponse(makeSessionDetail(created), 201);
        }
        if (url.includes("/memories")) {
          return jsonResponse({
            memories: [],
            pendingExtractionCount: 0,
            serverNowMs: NOW,
          });
        }
        if (url.includes("/api/sessions/sess_new")) {
          return jsonResponse(
            makeSessionDetail(
              sessions.find((s) => s.id === "sess_new") ?? makeSessionSummary(),
            ),
          );
        }
        if (url.includes("/api/sessions/sess_1")) {
          return jsonResponse(makeSessionDetail(makeSessionSummary()));
        }
        return jsonResponse({});
      }),
    );

    const { router } = renderWorkspace(
      "/app?view=character-edit&id=char_2&session=sess_1",
    );

    // Switch to greetings tab and verify empty alternate greeting slot #2 is preserved
    fireEvent.click(await screen.findByTestId("char-tab-greetings"));
    const slot2 = (await screen.findByLabelText(
      "备选开场白 #2",
    )) as HTMLTextAreaElement;
    const slot3 = screen.getByLabelText("备选开场白 #3") as HTMLTextAreaElement;
    expect(slot2.value).toBe("");
    expect(slot3.value).toBe("午夜观测室。");

    // Edit slot 3 -> triggers 412 conflict bar on first save -> keep local draft & retry succeeds
    fireEvent.change(slot3, { target: { value: "午夜观测室（修订）。" } });
    const saveBar = await screen.findByTestId("dirty-save-bar");
    fireEvent.click(within(saveBar).getByRole("button", { name: /保存改动/ }));

    expect(await screen.findByTestId("version-conflict-bar")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "保留本地草稿" }));
    fireEvent.click(within(screen.getByTestId("dirty-save-bar")).getByRole("button", { name: /保存改动/ }));

    await waitFor(() => {
      expect(screen.queryByTestId("dirty-save-bar")).toBeNull();
    });

    // Click primary `发起对话` CTA -> creates session and returns directly to chat
    fireEvent.click(screen.getByTestId("char-start-chat-btn"));
    await waitFor(() => {
      expect(createdSessions).toEqual([
        expect.objectContaining({ characterId: "char_2" }),
      ]);
      expect(router.state.location.search).toMatchObject({
        view: "chat",
        session: "sess_new",
      });
    });
  });

  it("auto-returns to chat after picking a persona in ?view=personas&pick=1 mode", async () => {
    const p1 = makePersona({ id: "persona_1", name: "旅人", isDefault: true });
    const p2 = makePersona({
      id: "persona_2",
      name: "天文台学徒",
      description: "随身带着星盘与铜怀表。",
      isDefault: false,
    });
    let session = makeSessionSummary({ personaId: "persona_1", version: 4 });
    const patchCalls: unknown[] = [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = typeof input === "string" ? input : input.toString();
        const method = init?.method ?? "GET";
        if (url.endsWith("/api/bootstrap")) {
          return jsonResponse({
            version: "0.1.0",
            devMode: true,
            outboundProxyConfigured: false,
            characters: [makeCharacter()],
            personas: [p1, p2],
            sessions: [session],
            providers: [],
            slots: [],
            serverNowMs: NOW,
          } satisfies BootstrapResponse);
        }
        if (url.endsWith("/api/sessions/sess_1") && method === "PATCH") {
          const body = JSON.parse(String(init?.body ?? "{}")) as {
            personaId: string | null;
            expectedVersion?: number;
          };
          patchCalls.push(body);
          session = { ...session, personaId: body.personaId, version: 5 };
          return jsonResponse(session, 200);
        }
        if (url.includes("/api/sessions/sess_1/memories")) {
          return jsonResponse({
            memories: [],
            pendingExtractionCount: 0,
            serverNowMs: NOW,
          });
        }
        if (url.includes("/api/sessions/sess_1")) {
          return jsonResponse(makeSessionDetail(session));
        }
        if (url.includes("/api/lorebooks")) {
          return jsonResponse({ lorebooks: [], serverNowMs: NOW });
        }
        if (url.includes("/api/presets")) {
          return jsonResponse({ presets: [], serverNowMs: NOW });
        }
        return jsonResponse({});
      }),
    );

    const { router } = renderWorkspace(
      "/app?view=personas&pick=1&session=sess_1",
    );

    expect(await screen.findByTestId("persona-pick-banner")).toBeTruthy();
    fireEvent.click(await screen.findByTestId("persona-pick-persona_2"));

    await waitFor(() => {
      expect(patchCalls).toEqual([
        { personaId: "persona_2", expectedVersion: 4 },
      ]);
      expect(router.state.location.search).toMatchObject({
        view: "chat",
        session: "sess_1",
      });
    });
  });

  it("supports lorebook cross-book search ?q= passthrough, >10 compact default, 30/page loadMore, optimistic toggle & level-3 dirty paging", async () => {
    const bigEntries: LorebookEntryDto[] = Array.from({ length: 35 }, (_, i) =>
      makeEntry("lb_big", i + 1, {
        name: i === 0 ? "星穹灯塔" : i === 1 ? "潮汐秘道" : `条目指引 ${String(i + 1)}`,
        keys: i === 0 ? ["灯塔", "星穹"] : [`key_${String(i + 1)}`],
        content: i === 0 ? "灯塔顶层藏着旧海图。" : `正文内容 ${String(i + 1)}`,
      }),
    );
    const lbSmall = makeLorebook();
    let lorebooks: LorebookDto[] = [
      lbSmall,
      makeLorebook({
        id: "lb_big",
        name: "港湾档案",
        characterId: "char_1",
        entries: bigEntries,
      }),
    ];

    const entryPatches: Array<{ id: string; body: Record<string, unknown> }> =
      [];

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = typeof input === "string" ? input : input.toString();
        const method = init?.method ?? "GET";
        if (url.endsWith("/api/bootstrap")) {
          return jsonResponse({
            version: "0.1.0",
            devMode: true,
            outboundProxyConfigured: false,
            characters: [makeCharacter()],
            personas: [makePersona()],
            sessions: [makeSessionSummary()],
            providers: [],
            slots: [],
            serverNowMs: NOW,
          } satisfies BootstrapResponse);
        }
        if (url.endsWith("/api/lorebooks") && method === "GET") {
          return jsonResponse({ lorebooks, serverNowMs: NOW });
        }
        if (url.includes("/api/lorebooks/entries/") && method === "PATCH") {
          const entryId = url.split("/").pop() ?? "";
          const body = JSON.parse(String(init?.body ?? "{}")) as Record<
            string,
            unknown
          >;
          entryPatches.push({ id: entryId, body });
          let updatedEntry: LorebookEntryDto | undefined;
          lorebooks = lorebooks.map((book) => ({
            ...book,
            entries: book.entries.map((entry) => {
              if (entry.id !== entryId) {
                return entry;
              }
              updatedEntry = { ...entry, ...body };
              return updatedEntry;
            }),
          }));
          return jsonResponse(updatedEntry ?? bigEntries[0], 200);
        }
        if (url.includes("/api/presets")) {
          return jsonResponse({ presets: [], serverNowMs: NOW });
        }
        if (url.includes("/memories")) {
          return jsonResponse({
            memories: [],
            pendingExtractionCount: 0,
            serverNowMs: NOW,
          });
        }
        if (url.includes("/api/sessions/sess_1")) {
          return jsonResponse(makeSessionDetail(makeSessionSummary()));
        }
        return jsonResponse({});
      }),
    );

    const { router } = renderWorkspace("/app?view=lorebooks&session=sess_1");

    // 1. Cross-book IME search finds entry inside lb_small (`藏书票`) and passes ?q= into Level-2
    const libSearch = await screen.findByTestId("lorebook-library-search");
    fireEvent.change(libSearch, { target: { value: "藏书票" } });

    const hitBadge = await screen.findByTestId("lorebook-hit-count-lb_1");
    expect(hitBadge.textContent).toContain("命中 1 条词条");

    fireEvent.click(screen.getByTestId("lorebook-open-lb_1"));
    const detailSearch = (await screen.findByTestId(
      "lorebook-entry-search",
    )) as HTMLInputElement;
    expect(detailSearch.value).toBe("藏书票");
    expect(screen.getByText("旧城钟楼书店")).toBeTruthy();
    expect(screen.queryByText("骑楼钟塔")).toBeNull();

    // 2. Navigate to 35-entry book -> >10 compact default & 30/page loadMore
    fireEvent.click(screen.getByTestId("lorebook-detail-back-btn"));
    const backLibSearch = await screen.findByTestId("lorebook-library-search");
    fireEvent.change(backLibSearch, { target: { value: "" } });
    fireEvent.click(await screen.findByTestId("lorebook-open-lb_big"));

    const entryList = await screen.findByTestId("lore-entry-list");
    expect(entryList.getAttribute("data-compact")).toBe("true");
    expect(within(entryList).getAllByRole("listitem")).toHaveLength(30);

    const loadMoreBtn = screen.getByTestId("lore-load-more-btn");
    expect(loadMoreBtn.textContent).toContain("剩余 5 条");
    fireEvent.click(loadMoreBtn);
    expect(within(screen.getByTestId("lore-entry-list")).getAllByRole("listitem")).toHaveLength(35);

    // Inline optimistic toggle on entry_1
    const toggle1 = screen.getByTestId("lore-entry-toggle-entry_1");
    fireEvent.click(toggle1);
    await waitFor(() => {
      expect(entryPatches).toContainEqual({
        id: "entry_1",
        body: { enabled: false },
      });
    });

    // 3. Open Level-3 editor -> advanced rules collapsed by default
    fireEvent.click(screen.getByTestId("lore-entry-open-entry_1"));
    await screen.findByTestId("lore-entry-edit-view");
    expect(screen.queryByTestId("lore-entry-edit-sticky")).toBeNull();
    fireEvent.click(screen.getByTestId("lore-advanced-toggle"));
    expect(await screen.findByTestId("lore-entry-edit-sticky")).toBeTruthy();

    // Modify content -> click `下一条 ›` -> triggers 3-way dirty-leave-dialog -> save & advance
    const contentBox = screen.getByTestId("lore-entry-edit-content");
    fireEvent.change(contentBox, { target: { value: "灯塔顶层藏着新版海图。" } });
    fireEvent.click(screen.getByTestId("lore-next-entry-btn"));

    const leaveDialog = await screen.findByTestId("dirty-leave-dialog");
    fireEvent.click(within(leaveDialog).getByRole("button", { name: "保存并离开" }));

    await waitFor(() => {
      expect(entryPatches).toContainEqual({
        id: "entry_1",
        body: { content: "灯塔顶层藏着新版海图。" },
      });
      expect(router.state.location.search).toMatchObject({
        view: "lore-entry-edit",
        id: "lb_big",
        subId: "entry_2",
      });
    });
    expect(await screen.findByDisplayValue("潮汐秘道")).toBeTruthy();
  });
});
