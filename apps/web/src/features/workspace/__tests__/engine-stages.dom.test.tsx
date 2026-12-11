import type {
  BootstrapResponse,
  CharacterDto,
  ModelSlotBindingDto,
  ProbeProviderResponse,
  PromptBlockDto,
  PromptInspectorPayload,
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
    name: "旅人",
    description: "路过南城的老饕。",
    isDefault: true,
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
    id: "prov_openai",
    name: "DeepSeek 官方",
    kind: "openai-compatible",
    baseUrl: "https://api.deepseek.com/v1",
    apiKeyMask: "sk-••••9a1c",
    hasApiKey: true,
    defaultModel: "deepseek-chat",
    useOutboundProxy: false,
    isBuiltin: false,
    version: 1,
    createdAtMs: NOW - 100_000,
    updatedAtMs: NOW - 40_000,
    ...overrides,
  };
}

function makeSlots(
  overrides: Partial<Record<ModelSlotBindingDto["slot"], Partial<ModelSlotBindingDto>>> = {},
): ModelSlotBindingDto[] {
  const base: ModelSlotBindingDto[] = [
    {
      slot: "chat",
      providerId: "prov_openai",
      modelId: "deepseek-chat",
      updatedAtMs: NOW - 10_000,
    },
    {
      slot: "director",
      providerId: null,
      modelId: "",
      updatedAtMs: NOW - 10_000,
    },
    {
      slot: "memory",
      providerId: null,
      modelId: "",
      updatedAtMs: NOW - 10_000,
    },
    {
      slot: "embedding",
      providerId: null,
      modelId: "",
      updatedAtMs: NOW - 10_000,
    },
    {
      slot: "image",
      providerId: null,
      modelId: "",
      updatedAtMs: NOW - 10_000,
    },
  ];
  return base.map((item) => ({
    ...item,
    ...overrides[item.slot],
  }));
}

function makeDefaultBlocks(presetId: string): PromptBlockDto[] {
  return [
    {
      id: `${presetId}_b1`,
      presetId,
      identifier: "main_system",
      name: "主叙事指令",
      role: "system",
      content: "请保持细腻克制的中文叙事，扮演 {{char}}。",
      enabled: true,
      sortOrder: 10,
    },
    {
      id: `${presetId}_b2`,
      presetId,
      identifier: "custom_style",
      name: "文风约束",
      role: "system",
      content: "避免冗长旁白与重复修辞。",
      enabled: true,
      sortOrder: 20,
    },
    {
      id: `${presetId}_b3`,
      presetId,
      identifier: "character_core",
      name: "角色核心",
      role: "system",
      content: "",
      enabled: true,
      sortOrder: 30,
    },
    {
      id: `${presetId}_b4`,
      presetId,
      identifier: "world_knowledge",
      name: "世界与记忆",
      role: "system",
      content: "",
      enabled: true,
      sortOrder: 40,
    },
    {
      id: `${presetId}_b5`,
      presetId,
      identifier: "chat_history",
      name: "历史对话",
      role: "system",
      content: "",
      enabled: true,
      sortOrder: 50,
    },
    {
      id: `${presetId}_b6`,
      presetId,
      identifier: "sandwich_tail",
      name: "后置边界",
      role: "system",
      content: "",
      enabled: true,
      sortOrder: 60,
    },
  ];
}

function makePreset(overrides: Partial<PromptPresetDto> = {}): PromptPresetDto {
  const id = overrides.id ?? "preset_1";
  return {
    id,
    name: "暗房默认预设",
    isDefault: true,
    antiGodmoddingDefault: true,
    version: 1,
    createdAtMs: NOW - 100_000,
    updatedAtMs: NOW - 20_000,
    blocks: makeDefaultBlocks(id),
    ...overrides,
  };
}

function makeSession(
  overrides: Partial<SessionSummaryDto> = {},
): SessionSummaryDto {
  return {
    id: "sess_1",
    title: "苏澄",
    characterId: "char_1",
    personaId: "persona_1",
    activeLeafId: "node_2",
    messageCount: 2,
    loopCount: 0,
    samplingParams: {
      temperature: 0.85,
      maxTokens: 2048,
      executionMode: "singularity",
      antiGodmodding: true,
      directorsNote: "保持微醺夜市的克制节奏",
    },
    version: 3,
    createdAtMs: NOW - 90_000,
    updatedAtMs: NOW - 5_000,
    ...overrides,
  };
}

function makeInspector(
  overrides: Partial<PromptInspectorPayload> = {},
): PromptInspectorPayload {
  return {
    sessionId: "sess_1",
    activeLeafId: "node_2",
    budgetTokens: 10_000,
    usedTokens: 4_200,
    remainingTokens: 5_800,
    calibrationFactor: 1.04,
    antiGodmoddingEnabled: true,
    directorsNote: "保持微醺夜市的克制节奏",
    triggeredLorebookIds: ["entry_porridge"],
    injectedMemoryIds: ["mem_notebook"],
    includedEpisodeSummaries: 1,
    includedVerbatimTurns: 6,
    droppedVerbatimTurns: 2,
    mesExampleIncluded: true,
    sections: [
      {
        id: "core-main",
        label: "主叙事指令",
        tier: "core",
        role: "system",
        tokens: 800,
        included: true,
        truncated: false,
        reason: null,
        preview: "请保持细腻克制的中文叙事。",
      },
      {
        id: "lore-entry_porridge",
        label: "世界书：钟楼书店",
        tier: "knowledge",
        role: "system",
        tokens: 900,
        included: true,
        truncated: false,
        reason: "keyword",
        preview: "深夜十点后蟹虾双拼最受欢迎。",
      },
      {
        id: "memory-mem_notebook",
        label: "长期记忆（设定事实）",
        tier: "knowledge",
        role: "system",
        tokens: 1_250,
        included: true,
        truncated: false,
        reason: "vector",
        preview: "苏澄随身携带牛皮纸笔记本记录摘抄。",
      },
      {
        id: "history-verbatim",
        label: "近期对话消息",
        tier: "history",
        role: "user",
        tokens: 1_050,
        included: true,
        truncated: false,
        reason: null,
        preview: "哇，老吃家",
      },
      {
        id: "tail-guard",
        label: "防抢戏边界",
        tier: "tail",
        role: "system",
        tokens: 200,
        included: true,
        truncated: false,
        reason: null,
        preview: "禁止代写用户台词与动作。",
      },
    ],
    compiledSystemPrompt: "FULL_SYSTEM_PROMPT",
    staticSystemPrefix: "STATIC_PREFIX: 扮演苏澄。",
    dynamicContext: "DYNAMIC_CONTEXT: 召回笔记本记忆与书店设定。",
    postHistoryTail: "POST_TAIL: 保持微醺夜市的克制节奏。",
    compiledMessages: [
      { role: "user", content: "哇，老吃家", tokens: 12 },
      { role: "assistant", content: "不过是平时嘴馋。", tokens: 18 },
    ],
    serverNowMs: NOW,
    ...overrides,
  };
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

function createMemoryStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear() {
      store.clear();
    },
    getItem(key: string) {
      return store.get(key) ?? null;
    },
    key(index: number) {
      return Array.from(store.keys())[index] ?? null;
    },
    removeItem(key: string) {
      store.delete(key);
    },
    setItem(key: string, value: string) {
      store.set(key, value);
    },
  };
}

function renderWorkspaceAt(initialEntry: string) {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false, gcTime: 0 },
      mutations: { retry: false },
    },
  });

  const rootRoute = createRootRoute({
    component: () => <Outlet />,
  });

  const appRoute = createRoute({
    getParentRoute: () => rootRoute,
    path: "/app",
    validateSearch: parseWorkspaceRouteSearch,
    component: () => <WorkspaceShell />,
  });

  const router = createRouter({
    routeTree: rootRoute.addChildren([appRoute]),
    history: createMemoryHistory({ initialEntries: [initialEntry] }),
  });

  const rendered = render(
    <QueryClientProvider client={queryClient}>
      <AppToastProvider>
        <ActionTooltipProvider>
          <RouterProvider router={router} />
        </ActionTooltipProvider>
      </AppToastProvider>
    </QueryClientProvider>,
  );

  return { ...rendered, router, queryClient };
}

interface MockServerState {
  presets: PromptPresetDto[];
  providers: ProviderProfileDto[];
  slots: ModelSlotBindingDto[];
  session: SessionSummaryDto;
  ancestry?: SessionDetailDto["ancestry"];
  inspector: PromptInspectorPayload;
  outboundProxyConfigured: boolean;
  conflictNextPresetPatch?: boolean;
  conflictNextSessionPatch?: boolean;
  probeModels?: string[];
  calls: Array<{ method: string; path: string; body: unknown }>;
}

function installFetchMock(state: MockServerState) {
  const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(
    async (input, init) => {
      const url = new URL(
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.href
            : input.url,
        "http://127.0.0.1:5173",
      );
      const method = (
        init?.method ??
        (input instanceof Request ? input.method : "GET")
      ).toUpperCase();
      let body: unknown = null;
      if (typeof init?.body === "string" && init.body.length > 0) {
        body = JSON.parse(init.body) as unknown;
      }
      state.calls.push({ method, path: url.pathname, body });

      if (url.pathname === "/api/bootstrap" && method === "GET") {
        const payload: BootstrapResponse = {
          version: "1.0.0",
          devMode: true,
          outboundProxyConfigured: state.outboundProxyConfigured,
          providers: state.providers,
          slots: state.slots,
          characters: [makeCharacter()],
          personas: [makePersona()],
          sessions: [state.session],
          serverNowMs: NOW,
        };
        return jsonResponse(payload);
      }

      if (url.pathname === "/api/lorebooks" && method === "GET") {
        return jsonResponse({ lorebooks: [], serverNowMs: NOW });
      }

      if (url.pathname === `/api/sessions/${state.session.id}` && method === "GET") {
        const detail: SessionDetailDto = {
          session: state.session,
          ancestry: state.ancestry ?? [],
          activeWorldSnapshot: null,
          sleepPending: false,
          serverNowMs: NOW,
        };
        return jsonResponse(detail);
      }

      if (
        url.pathname === `/api/sessions/${state.session.id}/memories` &&
        method === "GET"
      ) {
        return jsonResponse({
          memories: [],
          pendingExtractionCount: 0,
          serverNowMs: NOW,
        });
      }

      if (
        url.pathname === `/api/sessions/${state.session.id}/prompt-inspector` &&
        method === "GET"
      ) {
        return jsonResponse(state.inspector);
      }

      if (
        url.pathname === `/api/sessions/${state.session.id}` &&
        method === "PATCH"
      ) {
        if (state.conflictNextSessionPatch) {
          state.conflictNextSessionPatch = false;
          state.session = {
            ...state.session,
            version: state.session.version + 1,
          };
          return jsonResponse(
            {
              error: {
                code: "VERSION_CONFLICT",
                message: "Session version conflict",
              },
            },
            412,
          );
        }
        const patchBody = body as {
          samplingParams?: Record<string, unknown>;
        };
        const nextSampling = { ...state.session.samplingParams } as Record<
          string,
          unknown
        >;
        if (patchBody.samplingParams) {
          for (const [k, v] of Object.entries(patchBody.samplingParams)) {
            if (v === null) {
              delete nextSampling[k];
            } else {
              nextSampling[k] = v;
            }
          }
        }
        state.session = {
          ...state.session,
          samplingParams: nextSampling as SessionSummaryDto["samplingParams"],
          version: state.session.version + 1,
          updatedAtMs: NOW + 1_000,
        };
        return jsonResponse(state.session);
      }

      if (url.pathname === "/api/presets" && method === "GET") {
        return jsonResponse({ presets: state.presets, serverNowMs: NOW });
      }

      if (url.pathname === "/api/presets" && method === "POST") {
        const inputBody = body as {
          name: string;
          isDefault?: boolean;
          antiGodmoddingDefault?: boolean;
        };
        const created = makePreset({
          id: `preset_${String(state.presets.length + 1)}`,
          name: inputBody.name,
          isDefault: Boolean(inputBody.isDefault),
          antiGodmoddingDefault: inputBody.antiGodmoddingDefault ?? true,
        });
        state.presets = [...state.presets, created];
        return jsonResponse(created, 201);
      }

      const presetBlocksMatch = /^\/api\/presets\/([^/]+)\/blocks$/.exec(
        url.pathname,
      );
      if (presetBlocksMatch && method === "PUT") {
        const presetId = presetBlocksMatch[1] ?? "";
        const target = state.presets.find((p) => p.id === presetId);
        if (!target) {
          return jsonResponse(
            { error: { code: "NOT_FOUND", message: "Not found" } },
            404,
          );
        }
        const putBody = body as {
          blocks: Array<{
            id?: string;
            identifier: string;
            name: string;
            role: "system" | "user" | "assistant";
            content: string;
            enabled: boolean;
            sortOrder: number;
          }>;
          expectedVersion?: number;
        };
        if (
          putBody.expectedVersion !== undefined &&
          putBody.expectedVersion !== target.version
        ) {
          return jsonResponse(
            { error: { code: "VERSION_CONFLICT", message: "Conflict" } },
            412,
          );
        }
        const updated: PromptPresetDto = {
          ...target,
          version: target.version + 1,
          blocks: putBody.blocks.map((b, idx) => ({
            id: b.id ?? `${presetId}_nb_${String(idx)}`,
            presetId,
            identifier: b.identifier,
            name: b.name,
            role: b.role,
            content: b.content,
            enabled: b.enabled,
            sortOrder: b.sortOrder,
          })),
        };
        state.presets = state.presets.map((p) =>
          p.id === presetId ? updated : p,
        );
        return jsonResponse(updated);
      }

      const presetMatch = /^\/api\/presets\/([^/]+)$/.exec(url.pathname);
      if (presetMatch && method === "PATCH") {
        const presetId = presetMatch[1] ?? "";
        const target = state.presets.find((p) => p.id === presetId);
        if (!target) {
          return jsonResponse(
            { error: { code: "NOT_FOUND", message: "Not found" } },
            404,
          );
        }
        if (state.conflictNextPresetPatch) {
          state.conflictNextPresetPatch = false;
          const bumped = { ...target, version: target.version + 1 };
          state.presets = state.presets.map((p) =>
            p.id === presetId ? bumped : p,
          );
          return jsonResponse(
            { error: { code: "VERSION_CONFLICT", message: "Preset conflict" } },
            412,
          );
        }
        const patchBody = body as {
          name?: string;
          isDefault?: boolean;
          antiGodmoddingDefault?: boolean;
        };
        const updated: PromptPresetDto = {
          ...target,
          ...(patchBody.name !== undefined ? { name: patchBody.name } : {}),
          ...(patchBody.isDefault !== undefined
            ? { isDefault: patchBody.isDefault }
            : {}),
          ...(patchBody.antiGodmoddingDefault !== undefined
            ? { antiGodmoddingDefault: patchBody.antiGodmoddingDefault }
            : {}),
          version: target.version + 1,
        };
        state.presets = state.presets.map((p) => {
          if (p.id === presetId) {
            return updated;
          }
          return patchBody.isDefault ? { ...p, isDefault: false } : p;
        });
        return jsonResponse(updated);
      }

      if (url.pathname === "/api/providers/probe" && method === "POST") {
        const models = state.probeModels ?? ["deepseek-chat", "deepseek-reasoner"];
        const probeResp: ProbeProviderResponse = {
          ok: true,
          latencyMs: 142,
          statusCode: 200,
          models,
          detail: `连通成功，获取 ${String(models.length)} 个可用模型`,
          serverNowMs: NOW,
        };
        return jsonResponse(probeResp);
      }

      const slotMatch = /^\/api\/providers\/slots\/([^/]+)$/.exec(url.pathname);
      if (slotMatch && method === "PUT") {
        const slotName = slotMatch[1] as ModelSlotBindingDto["slot"];
        const putBody = body as { providerId: string | null; modelId: string };
        const updated: ModelSlotBindingDto = {
          slot: slotName,
          providerId: putBody.providerId,
          modelId: putBody.modelId,
          updatedAtMs: NOW + 500,
        };
        state.slots = state.slots.map((s) => (s.slot === slotName ? updated : s));
        return jsonResponse(updated);
      }

      return jsonResponse(
        { error: { code: "NOT_FOUND", message: `Unhandled ${method} ${url.pathname}` } },
        404,
      );
    },
  );
  return fetchSpy;
}

function makeBaseState(
  overrides: Partial<MockServerState> = {},
): MockServerState {
  return {
    presets: [makePreset()],
    providers: [
      makeProvider(),
      makeProvider({
        id: "prov_anthropic",
        name: "Claude 原生",
        kind: "anthropic",
        baseUrl: "https://api.anthropic.com",
        apiKeyMask: "sk-ant-••••44",
        defaultModel: "claude-sonnet-4-5",
      }),
    ],
    slots: makeSlots(),
    session: makeSession(),
    inspector: makeInspector(),
    outboundProxyConfigured: true,
    calls: [],
    ...overrides,
  };
}

beforeEach(() => {
  Object.defineProperty(window, "localStorage", {
    configurable: true,
    value: createMemoryStorage(),
  });
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("Step R4 engine stages (presets, providers, context & params)", () => {
  it("guards deleting the last prompt preset and supports activating/duplicating when multiple exist", async () => {
    const singleState = makeBaseState({ presets: [makePreset()] });
    installFetchMock(singleState);

    renderWorkspaceAt("/app?view=presets&session=sess_1");

    const deleteBtn = await screen.findByTestId("preset-delete-preset_1");
    expect(deleteBtn.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(deleteBtn);
    expect(screen.queryByText(/确认删除/)).toBeNull();

    fireEvent.focus(deleteBtn);
    await waitFor(() => {
      expect(screen.getByText("至少需保留 1 套提示词预设")).toBeTruthy();
    });

    cleanup();
    vi.restoreAllMocks();

    const multiState = makeBaseState({
      presets: [
        makePreset({ id: "preset_1", name: "暗房默认预设", isDefault: true }),
        makePreset({ id: "preset_2", name: "慢节奏文学预设", isDefault: false }),
      ],
    });
    installFetchMock(multiState);

    renderWorkspaceAt("/app?view=presets&session=sess_1");
    const activateBtn = await screen.findByTestId("preset-activate-preset_2");
    fireEvent.click(activateBtn);

    await waitFor(() => {
      const patchCall = multiState.calls.find(
        (c) => c.method === "PATCH" && c.path === "/api/presets/preset_2",
      );
      expect(patchCall?.body).toMatchObject({ isDefault: true });
    });

    fireEvent.click(screen.getByTestId("preset-duplicate-preset_1"));
    await waitFor(() => {
      expect(
        multiState.calls.some(
          (c) => c.method === "POST" && c.path === "/api/presets",
        ),
      ).toBe(true);
    });
  });

  it("keeps 3-slot PresetEditView header right slot mounted (invisible) on preview tab, protects core anchors, chains meta+blocks versions, and surfaces 412 conflicts", async () => {
    const state = makeBaseState();
    installFetchMock(state);

    renderWorkspaceAt("/app?view=preset-edit&id=preset_1&session=sess_1");

    const headerActions = await screen.findByTestId("preset-header-actions");
    const rightSlot = headerActions.parentElement;
    expect(rightSlot).not.toBeNull();
    expect(rightSlot?.className).not.toContain("invisible");

    // Expand core anchor main_system -> delete button must stay disabled (`focusableWhenDisabled`)
    fireEvent.click(screen.getByTestId("preset-block-expand-main_system"));
    const coreDeleteBtn = await screen.findByTestId(
      "preset-block-delete-main_system",
    );
    expect(coreDeleteBtn.getAttribute("aria-disabled")).toBe("true");
    fireEvent.click(coreDeleteBtn);
    expect(screen.getByTestId("preset-block-item-main_system")).toBeTruthy();

    // Reorder custom_style up via keyboard-accessible button and rename preset
    fireEvent.click(screen.getByTestId("preset-block-up-custom_style"));
    const list = screen.getByTestId("preset-block-list");
    const items = within(list).getAllByTestId(/^preset-block-item-/);
    expect(items[0]?.getAttribute("data-testid")).toBe(
      "preset-block-item-custom_style",
    );

    fireEvent.click(screen.getByTestId("preset-settings-toggle"));
    const nameInput = await screen.findByTestId("preset-edit-name");
    fireEvent.change(nameInput, { target: { value: "暗房精修预设" } });

    // Switch to preview tab -> right slot stays mounted with `invisible` (0px shift) & 4 zones render
    fireEvent.click(screen.getByTestId("preset-tab-preview"));
    await screen.findByTestId("preset-preview-pane");
    expect(screen.getByTestId("preset-header-actions")).toBeTruthy();
    expect(
      screen.getByTestId("preset-header-actions").parentElement?.className,
    ).toContain("invisible");
    expect(screen.getByTestId("preset-preview-group-static")).toBeTruthy();
    expect(screen.getByTestId("preset-preview-group-dynamic")).toBeTruthy();
    expect(screen.getByTestId("preset-preview-group-history")).toBeTruthy();
    expect(screen.getByTestId("preset-preview-group-tail")).toBeTruthy();

    // Save dirty meta + blocks sequentially: PATCH bumps v1 -> v2, PUT receives expectedVersion: 2
    const saveBar = await screen.findByTestId("dirty-save-bar");
    fireEvent.click(within(saveBar).getByRole("button", { name: /保存改动/ }));

    await waitFor(() => {
      const putCall = state.calls.find(
        (c) => c.method === "PUT" && c.path === "/api/presets/preset_1/blocks",
      );
      expect(putCall).toBeDefined();
      expect(
        (putCall?.body as { expectedVersion?: number } | undefined)
          ?.expectedVersion,
      ).toBe(2);
    });

    // Trigger 412 conflict on a subsequent rename -> conflict bar appears without clearing draft
    state.conflictNextPresetPatch = true;
    fireEvent.click(screen.getByTestId("preset-tab-blocks"));
    fireEvent.change(await screen.findByTestId("preset-edit-name"), {
      target: { value: "冲突中的预设名" },
    });
    const dirtyBar2 = await screen.findByTestId("dirty-save-bar");
    fireEvent.click(within(dirtyBar2).getByRole("button", { name: /保存改动/ }));

    const conflictBar = await screen.findByTestId("version-conflict-bar");
    expect(conflictBar).toBeTruthy();
    expect(
      (screen.getByTestId("preset-edit-name") as HTMLInputElement).value,
    ).toBe("冲突中的预设名");
  });

  it("renders 5 provider slots with director fallback, disables anthropic on embedding, probes 120 models with combobox IME filtering, and enforces hidden username + boolean proxy in edit view", async () => {
    const probedList = Array.from(
      { length: 120 },
      (_, idx) => `deepseek-model-${String(idx + 1).padStart(3, "0")}`,
    );
    const state = makeBaseState({ probeModels: probedList });
    installFetchMock(state);

    renderWorkspaceAt("/app?view=providers&session=sess_1");

    await screen.findByTestId("model-slot-row-chat");
    for (const slot of ["chat", "director", "memory", "embedding", "image"]) {
      expect(screen.getByTestId(`model-slot-row-${slot}`)).toBeTruthy();
    }

    // Unbound director is labeled 检索助手 and clearly communicates fallback to main chat slot
    expect(screen.getByTestId("model-slot-row-director").textContent).toContain(
      "离线索引",
    );
    expect(
      screen.getByTestId("slot-director-fallback").textContent,
    ).toBe("未绑定 · 当前跟随「主对话」（建议绑定轻量快模型）");

    // Chat slot OaSelect omits "未绑定端点"; optional embedding slot keeps fallback at bottom & disables Anthropic
    fireEvent.click(screen.getByTestId("slot-provider-chat"));
    const chatOptions = await screen.findAllByRole("option");
    expect(chatOptions.some((o) => o.textContent?.includes("未绑定端点"))).toBe(
      false,
    );
    fireEvent.click(screen.getByTestId("slot-provider-chat"));
    await waitFor(() => {
      expect(screen.queryByRole("listbox")).toBeNull();
    });

    const embeddingSelect = screen.getByTestId("slot-provider-embedding");
    fireEvent.click(embeddingSelect);
    const embeddingListbox = await screen.findByRole("listbox");
    const embeddingOptions = within(embeddingListbox).getAllByRole("option");
    const anthropicOpt = embeddingOptions.find((o) =>
      o.textContent?.includes("Claude 原生"),
    );
    expect(anthropicOpt?.getAttribute("aria-disabled")).toBe("true");
    expect(embeddingOptions[embeddingOptions.length - 1]?.textContent).toContain(
      "仅本地全文检索",
    );
    fireEvent.click(embeddingSelect);
    expect(screen.getByTestId("slot-unsupported-embedding")).toBeTruthy();

    // Switch to Endpoints tab: filter by protocol & IME search, and probe 120 models
    fireEvent.click(screen.getByTestId("providers-tab-endpoints"));
    fireEvent.click(await screen.findByTestId("provider-filter-anthropic"));
    expect(screen.queryByTestId("provider-row-prov_openai")).toBeNull();
    fireEvent.click(screen.getByTestId("provider-filter-all"));

    fireEvent.click(screen.getByTestId("provider-probe-prov_openai"));
    await waitFor(() => {
      expect(
        within(screen.getByTestId("provider-row-prov_openai")).getByText(
          /142\s*ms/,
        ),
      ).toBeTruthy();
    });

    // Switch back to Slots tab and search inside 120 probed models via ModelCombobox respecting IME composition
    fireEvent.click(screen.getByTestId("providers-tab-slots"));
    const chatModelInput = await screen.findByTestId("slot-model-chat");
    fireEvent.focus(chatModelInput);
    fireEvent.compositionStart(chatModelInput);
    fireEvent.change(chatModelInput, { target: { value: "099" } });
    fireEvent.compositionEnd(chatModelInput);

    await waitFor(() => {
      expect(screen.getByText("deepseek-model-099")).toBeTruthy();
    });

    // Drill down into ProviderEditView from Endpoints tab: hidden username anchor inside <form> + boolean proxy switch
    fireEvent.click(screen.getByTestId("providers-tab-endpoints"));
    fireEvent.click(await screen.findByTestId("provider-open-prov_openai"));
    const editView = await screen.findByTestId("provider-edit-view");
    const form = editView.querySelector("form");
    expect(form).not.toBeNull();
    const hiddenUsername = form?.querySelector(
      'input[type="text"][autocomplete="username"]',
    );
    expect(hiddenUsername).not.toBeNull();
    const proxySwitch = within(editView).getByRole("switch");
    expect(proxySwitch).toBeTruthy();
    expect(
      editView.querySelector('input[placeholder*="http://127.0.0.1:8080"]'),
    ).toBeNull();
  });

  it("renders dual-pool scaleX budget bar, lorebook hit reasons, copyable 3-segment preview, explicit null PATCH on cleared overrides, and 412 conflict bar in ContextParamsView", async () => {
    const state = makeBaseState();
    installFetchMock(state);

    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText },
    });

    renderWorkspaceAt("/app?view=context&session=sess_1");

    await screen.findByTestId("context-params-view");

    // S2: helpful product-language default/recommended hints including Anthropic ignore note
    const samplingSection = await screen.findByTestId(
      "context-sampling-section",
    );
    expect(samplingSection.textContent).toContain("默认 12,288");
    expect(samplingSection.textContent).toContain("Anthropic 端点自动忽略");
    expect(
      (screen.getByTestId("param-input-maxTokens") as HTMLInputElement)
        .placeholder,
    ).toBe("默认 12,288");

    // Dead executionMode dropdown is retired in favor of Pi-native toolRetrievalArm.
    expect(screen.queryByTestId("param-select-executionMode")).toBeNull();
    expect(screen.getByTestId("param-select-toolRetrievalArm")).toBeTruthy();
    expect(samplingSection.textContent).not.toContain("活体引擎");
    const memorySwitch = screen.getByTestId("param-switch-memoryExtraction");
    expect(memorySwitch.getAttribute("aria-checked")).toBe("true");

    // Switching tabs across budget & preview keeps ContextParamsFormBody mounted (zero dirty draft loss).
    const maxTokInput = screen.getByTestId(
      "param-input-maxTokens",
    ) as HTMLInputElement;
    fireEvent.change(maxTokInput, { target: { value: "4096" } });
    expect(await screen.findByTestId("dirty-save-bar")).toBeTruthy();
    fireEvent.click(screen.getByTestId("context-tab-budget"));
    fireEvent.click(screen.getByTestId("context-tab-preview"));
    fireEvent.click(screen.getByTestId("context-tab-params"));
    expect(maxTokInput.value).toBe("4096");
    fireEvent.click(
      within(screen.getByTestId("dirty-save-bar")).getByRole("button", {
        name: /还原|放弃/,
      }),
    );

    // Zero native <select> elements remain.
    expect(document.querySelectorAll("select")).toHaveLength(0);

    // scaleX compositor fills on total & dual-pool tracks (memory=1250 > 30% of 3500=1050 -> spill badge)
    const totalFill = await screen.findByTestId("total-budget-fill");
    expect(totalFill.style.transform).toContain("scaleX(0.42)");
    const memFill = screen.getByTestId("dual-pool-memory-fill");
    expect(memFill.style.transform).toContain("scaleX(");
    const loreFill = screen.getByTestId("dual-pool-lore-fill");
    expect(loreFill.style.transform).toContain("scaleX(");
    expect(screen.getByText("弹性借用")).toBeTruthy();

    // Hit breakdown surfaces localized reason badges
    const loreHit = screen.getByTestId("lore-hit-lore-entry_porridge");
    expect(within(loreHit).getByText("钟楼书店")).toBeTruthy();
    expect(within(loreHit).getByText("关键词命中")).toBeTruthy();

    const memHit = screen.getByTestId("memory-hit-memory-mem_notebook");
    expect(within(memHit).getByText("语义召回")).toBeTruthy();

    // 3-segment preview copy button copies exact dynamic segment text
    expect(screen.getByTestId("preview-segment-static")).toBeTruthy();
    expect(screen.getByTestId("preview-segment-dynamic")).toBeTruthy();
    expect(screen.getByTestId("preview-segment-tail")).toBeTruthy();
    fireEvent.click(screen.getByTestId("copy-preview-dynamic"));
    await waitFor(() => {
      expect(writeText).toHaveBeenCalledWith(
        "DYNAMIC_CONTEXT: 召回笔记本记忆与书店设定。",
      );
    });

    // Half-input "0." disables save instead of discarding user keystrokes
    const tempInput = screen.getByTestId("param-input-temperature");
    fireEvent.change(tempInput, { target: { value: "0." } });
    const saveBtnDuringHalf = within(
      await screen.findByTestId("dirty-save-bar"),
    ).getByRole("button", { name: /保存改动/ }) as HTMLButtonElement;
    expect(saveBtnDuringHalf.disabled).toBe(true);

    // Clearing temperature & maxTokens to "" sends explicit null values in PATCH
    fireEvent.change(tempInput, { target: { value: "" } });
    fireEvent.change(screen.getByTestId("param-input-maxTokens"), {
      target: { value: "" },
    });

    const saveBtn = within(screen.getByTestId("dirty-save-bar")).getByRole(
      "button",
      { name: /保存改动/ },
    ) as HTMLButtonElement;
    expect(saveBtn.disabled).toBe(false);
    fireEvent.click(saveBtn);

    await waitFor(() => {
      const patchCall = state.calls.find(
        (c) => c.method === "PATCH" && c.path === "/api/sessions/sess_1",
      );
      expect(patchCall?.body).toEqual({
        samplingParams: {
          temperature: null,
          maxTokens: null,
        },
        expectedVersion: 3,
      });
    });

    // Trigger 412 on subsequent director note update -> conflict bar preserves draft
    state.conflictNextSessionPatch = true;
    const noteArea = screen.getByTestId(
      "param-textarea-directorsNote",
    ) as HTMLTextAreaElement;
    fireEvent.change(noteArea, { target: { value: "新的本地导演备注" } });
    fireEvent.click(
      within(await screen.findByTestId("dirty-save-bar")).getByRole("button", {
        name: /保存改动/,
      }),
    );

    await screen.findByTestId("version-conflict-bar");
    expect(noteArea.value).toBe("新的本地导演备注");
  });

  it("P1: supports thinkingBudgetTokens draft/null-clear, saves new-session thinking defaults, and surfaces sustained >3x thinking ratio hint", async () => {
    window.localStorage.clear();
    const state = makeBaseState();
    state.session = {
      ...state.session,
      samplingParams: {
        ...state.session.samplingParams,
        reasoningEffort: "low",
        thinkingBudgetTokens: 1024,
      },
    };
    state.ancestry = [
      {
        id: "msg_a1",
        sessionId: "sess_1",
        parentId: "msg_u1",
        role: "assistant",
        content: "正".repeat(300),
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: ["msg_a1"],
        greetingIndex: null,
        starred: false,
        metadata: { thinking: "思".repeat(1200), finishReason: "stop" },
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: 1_700_000_000_000,
        updatedAtMs: 1_700_000_000_000,
      },
      {
        id: "msg_a2",
        sessionId: "sess_1",
        parentId: "msg_u2",
        role: "assistant",
        content: "正".repeat(300),
        siblingIndex: 0,
        siblingCount: 1,
        siblingIds: ["msg_a2"],
        greetingIndex: null,
        starred: false,
        metadata: { thinking: "思".repeat(1140), finishReason: "stop" },
        episodeSummary: null,
        memoryExtractedAt: null,
        version: 1,
        createdAtMs: 1_700_000_000_100,
        updatedAtMs: 1_700_000_000_100,
      },
    ];
    installFetchMock(state);

    renderWorkspaceAt("/app?view=context&session=sess_1");
    await screen.findByTestId("context-params-view");

    const budgetInput = (await screen.findByTestId(
      "param-input-thinkingBudgetTokens",
    )) as HTMLInputElement;
    expect(budgetInput.value).toBe("1024");

    // Sustained > 3x thinking ratio hint renders cleanly with natural Chinese copy
    const ratioHint = await screen.findByTestId("thinking-overhead-hint");
    expect(ratioHint.textContent).toContain("3.9×");

    // Save current thinking prefs as new-session default in localStorage
    fireEvent.click(screen.getByTestId("save-default-thinking-prefs"));
    expect(window.localStorage.getItem("parallax.defaultThinkingPrefs")).toContain(
      '"thinkingBudgetTokens":1024',
    );
    expect(window.localStorage.getItem("parallax.defaultThinkingPrefs")).toContain(
      '"reasoningEffort":"low"',
    );

    // Clear thinkingBudgetTokens -> PATCH sends explicit null
    fireEvent.change(budgetInput, { target: { value: "" } });
    fireEvent.click(
      within(await screen.findByTestId("dirty-save-bar")).getByRole("button", {
        name: /保存改动/,
      }),
    );

    await waitFor(() => {
      const patchCall = state.calls.find(
        (c) => c.method === "PATCH" && c.path === "/api/sessions/sess_1",
      );
      expect(patchCall?.body).toEqual({
        samplingParams: {
          thinkingBudgetTokens: null,
        },
        expectedVersion: 3,
      });
    });

    // Clear saved default button removes localStorage key
    fireEvent.click(screen.getByTestId("clear-default-thinking-prefs"));
    expect(window.localStorage.getItem("parallax.defaultThinkingPrefs")).toBeNull();
  });
});
