import type {
  BootstrapResponse,
  PromptPresetDto,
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
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ComposerDock } from "../chat/ComposerDock.tsx";
import { isSafeImageSrc, isSafeLinkHref } from "../chat/SafeRpMarkdown.tsx";
import { useSessionStreamMap } from "../hooks/useSessionStreamMap.ts";
import { parseWorkspaceRouteSearch } from "../navigation.ts";
import { PresetEditView } from "../presets/PresetEditView.tsx";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";
import { AppToastProvider } from "../shared/AppToastProvider.tsx";
import { workspaceStorage } from "../shared/storage.ts";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";
import { WorkspaceShell } from "../shell/WorkspaceShell.tsx";

const NOW = 1_760_000_000_000;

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

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8" },
  });
}

function sseResponse(frames: readonly unknown[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(frame)}\n\n`));
      }
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { "content-type": "text/event-stream; charset=utf-8" },
  });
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
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe("Step R5 adversarial review regression guards", () => {
  it("#10 rejects backslash protocol-relative URLs and whitespace-obfuscated SVG data URIs", () => {
    expect(isSafeImageSrc("/\\evil.com/pixel.png")).toBe(false);
    expect(isSafeLinkHref("/\\evil.com/phish")).toBe(false);
    expect(isSafeImageSrc("data:image/sv\tg+xml;base64,PHN2Zz4=")).toBe(false);
    expect(isSafeImageSrc("data:image/svg\n+xml;utf8,<svg/>")).toBe(false);
    expect(isSafeImageSrc("data:image/png;base64,iVBORw0KGgo=")).toBe(true);
    expect(isSafeImageSrc("/api/media/avatar.png")).toBe(true);
  });

  it("#4 keeps useImeDebouncedSearch firing despite frequent parent re-renders", () => {
    vi.useFakeTimers();

    function Harness({ tick }: { readonly tick: number }) {
      const search = useImeDebouncedSearch("", 120);
      return (
        <div>
          <span data-testid="tick">{String(tick)}</span>
          <input
            data-testid="search"
            value={search.inputValue}
            onChange={(e) => search.setInputValue(e.target.value)}
            {...search.ime.compositionProps}
          />
          <span data-testid="debounced">{search.debouncedValue}</span>
        </div>
      );
    }

    const { rerender } = render(<Harness tick={0} />);
    fireEvent.change(screen.getByTestId("search"), { target: { value: "钟楼书店" } });

    for (let i = 1; i <= 10; i += 1) {
      act(() => {
        vi.advanceTimersByTime(20);
      });
      rerender(<Harness tick={i} />);
    }

    expect(screen.getByTestId("debounced").textContent).toBe("钟楼书店");
  });

  it("#1 & #17 isolates ComposerDock drafts across session switches during assist/send and syncs persisted directorNote on mount", async () => {
    workspaceStorage.writeDirectorDraft("sess_a", "雨夜慢节奏");
    workspaceStorage.writeSessionDraft("sess_b", "会话B的草稿");

    const syncedNotes: string[] = [];
    let pushAssist: ((text: string) => void) | null = null;
    let resolveAssist: ((res: { ok: true }) => void) | null = null;
    let resolveSend:
      | ((res: { ok: false; rolledBack?: boolean }) => void)
      | null = null;

    function Wrap({ sessionId }: { readonly sessionId: string }) {
      return (
        <ActionTooltipProvider>
          <ComposerDock
            sessionId={sessionId}
            characterName="苏澄"
            isStreaming={false}
            isAssistStreaming={false}
            canSend={true}
            onDirectorNoteChange={(note) => syncedNotes.push(note)}
            onSend={async () =>
              new Promise((resolve) => {
                resolveSend = resolve;
              })
            }
            onStop={() => {}}
            onStartAssist={async (_hint, onDelta) => {
              pushAssist = onDelta;
              return new Promise((resolve) => {
                resolveAssist = resolve;
              });
            }}
            onStopAssist={() => {}}
          />
        </ActionTooltipProvider>
      );
    }

    const { rerender } = render(<Wrap sessionId="sess_a" />);
    // #17 persisted directorNote must be synced on initial mount
    expect(syncedNotes).toContain("雨夜慢节奏");

    // Start assist on sess_a, switch to sess_b before chunks arrive
    fireEvent.click(screen.getByTestId("assist-btn"));
    rerender(<Wrap sessionId="sess_b" />);

    const textarea = screen.getByTestId("composer-textarea") as HTMLTextAreaElement;
    expect(textarea.value).toBe("会话B的草稿");

    act(() => {
      pushAssist?.("属于会话A的帮写文本");
    });
    expect(textarea.value).toBe("会话B的草稿");
    expect(workspaceStorage.readSessionDraft("sess_a")).toBe("属于会话A的帮写文本");

    await act(async () => {
      resolveAssist?.({ ok: true });
    });

    // Switch back to sess_a, submit, switch to sess_b before send fails with rollback
    rerender(<Wrap sessionId="sess_a" />);
    fireEvent.change(textarea, { target: { value: "会话A发送失败的消息" } });
    fireEvent.click(screen.getByTestId("composer-send-btn"));
    rerender(<Wrap sessionId="sess_b" />);
    expect(textarea.value).toBe("会话B的草稿");

    await act(async () => {
      resolveSend?.({ ok: false, rolledBack: true });
    });
    expect(textarea.value).toBe("会话B的草稿");
    expect(workspaceStorage.readSessionDraft("sess_a")).toBe("会话A发送失败的消息");
  });

  it("#2 treats omitted userNodeRolledBack after SSE meta as false (committed) and pre-stream HTTP failure as true", async () => {
    const results: Array<{ ok: boolean; userNodeRolledBack?: boolean }> = [];
    let api: ReturnType<typeof useSessionStreamMap> | null = null;

    function Probe() {
      api = useSessionStreamMap();
      return null;
    }

    render(<Probe />);

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        sseResponse([
          {
            type: "meta",
            turnId: "t1",
            userNodeId: "u1",
            assistantNodeId: "a1",
            serverNowMs: NOW,
          },
          { type: "delta", delta: "半截正文" },
          {
            type: "error",
            code: "UPSTREAM_ERROR",
            message: "Provider dropped",
            requestId: "t1",
          },
        ]),
      )
      .mockResolvedValueOnce(
        jsonResponse(
          { error: { code: "BAD_REQUEST", message: "No provider" } },
          400,
        ),
      );

    await act(async () => {
      const r1 = await api!.startStream({
        sessionId: "sess_1",
        kind: "turn",
        url: "/api/sessions/sess_1/turns",
        body: { content: "你好" },
      });
      if (!r1.ok) {
        results.push({ ok: false, userNodeRolledBack: r1.userNodeRolledBack });
      }
      const r2 = await api!.startStream({
        sessionId: "sess_1",
        kind: "turn",
        url: "/api/sessions/sess_1/turns",
        body: { content: "你好" },
      });
      if (!r2.ok) {
        results.push({ ok: false, userNodeRolledBack: r2.userNodeRolledBack });
      }
    });

    expect(results[0]?.userNodeRolledBack).toBe(false);
    expect(results[1]?.userNodeRolledBack).toBe(true);
  });

  it("#9 ignores native text drops on PresetEditView blocks when no block drag is active", () => {
    const preset: PromptPresetDto = {
      id: "preset_1",
      name: "默认预设",
      isDefault: true,
      antiGodmoddingDefault: true,
      version: 1,
      createdAtMs: NOW,
      updatedAtMs: NOW,
      blocks: [
        {
          id: "b1",
          presetId: "preset_1",
          identifier: "main_system",
          name: "主指令",
          role: "system",
          content: "A",
          enabled: true,
          sortOrder: 10,
        },
        {
          id: "b2",
          presetId: "preset_1",
          identifier: "custom_note",
          name: "补充",
          role: "system",
          content: "B",
          enabled: true,
          sortOrder: 20,
        },
      ],
    };

    render(
      <AppToastProvider>
        <ActionTooltipProvider>
          <PresetEditView
            preset={preset}
            isCreate={false}
            isMissing={false}
            totalPresetCount={1}
            activeTab="blocks"
            onTabChange={() => {}}
            onBack={() => {}}
            onCreatePreset={async () => ({ ok: true, preset })}
            onUpdateMeta={async () => ({ ok: true, preset })}
            onSaveBlocks={async () => ({ ok: true, preset })}
            onDeletePreset={async () => true}
            onCreatedNavigate={() => {}}
            onReloadLatest={async () => {}}
            onRegisterDirtyGuard={() => {}}
          />
        </ActionTooltipProvider>
      </AppToastProvider>,
    );

    const secondItem = screen.getByTestId("preset-block-item-custom_note");
    const dropEvent = new Event("drop", { bubbles: true, cancelable: true });
    Object.defineProperty(dropEvent, "dataTransfer", {
      value: { getData: () => "" },
    });
    fireEvent(secondItem, dropEvent);

    const items = within(screen.getByTestId("preset-block-list")).getAllByTestId(
      /^preset-block-item-/,
    );
    expect(items[0]?.getAttribute("data-testid")).toBe(
      "preset-block-item-main_system",
    );
    expect(dropEvent.defaultPrevented).toBe(false);
  });

  it("#3, #7 & #11 prevents duplicate POST on Ctrl+S in create mode, closes leave dialog on 412 conflict, and honors defaultPrevented Escape", async () => {
    let personaPosts = 0;
    let conflictOnPatch = false;
    const personas: UserPersonaDto[] = [
      {
        id: "p1",
        name: "旅人",
        description: "旧简介",
        isDefault: true,
        version: 1,
        createdAtMs: NOW,
        updatedAtMs: NOW,
      },
    ];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = new URL(
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.href
            : input.url,
        "http://127.0.0.1:5173",
      );
      const method = (init?.method ?? "GET").toUpperCase();

      if (url.pathname === "/api/bootstrap" && method === "GET") {
        const boot: BootstrapResponse = {
          version: "1.0.0",
          devMode: true,
          outboundProxyConfigured: false,
          providers: [],
          slots: [],
          characters: [],
          personas,
          sessions: [],
          serverNowMs: NOW,
        };
        return jsonResponse(boot);
      }
      if (url.pathname === "/api/lorebooks") {
        return jsonResponse({ lorebooks: [], serverNowMs: NOW });
      }
      if (url.pathname === "/api/presets") {
        return jsonResponse({ presets: [], serverNowMs: NOW });
      }
      if (url.pathname === "/api/personas" && method === "POST") {
        personaPosts += 1;
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          name: string;
          description?: string;
        };
        const created: UserPersonaDto = {
          id: `p_new_${String(personaPosts)}`,
          name: body.name,
          description: body.description ?? "",
          isDefault: false,
          version: 1,
          createdAtMs: NOW,
          updatedAtMs: NOW,
        };
        personas.push(created);
        return jsonResponse(created, 201);
      }
      if (url.pathname === "/api/personas/p1" && method === "PATCH") {
        if (conflictOnPatch) {
          personas[0] = { ...personas[0]!, version: 2 };
          return jsonResponse(
            { error: { code: "CONFLICT_STALE_VERSION", message: "stale" } },
            412,
          );
        }
        return jsonResponse(personas[0]);
      }
      return jsonResponse({ error: { code: "NOT_FOUND", message: "404" } }, 404);
    });

    function mountAt(initialUrl: string) {
      const qc = new QueryClient({
        defaultOptions: { queries: { retry: false, gcTime: 0 } },
      });
      const rootRoute = createRootRoute({ component: () => <Outlet /> });
      const appRoute = createRoute({
        getParentRoute: () => rootRoute,
        path: "/app",
        validateSearch: parseWorkspaceRouteSearch,
        component: () => <WorkspaceShell />,
      });
      const router = createRouter({
        routeTree: rootRoute.addChildren([appRoute]),
        history: createMemoryHistory({ initialEntries: [initialUrl] }),
      });
      return render(
        <QueryClientProvider client={qc}>
          <AppToastProvider>
            <ActionTooltipProvider>
              <RouterProvider router={router} />
            </ActionTooltipProvider>
          </AppToastProvider>
        </QueryClientProvider>,
      );
    }

    // #3 Ctrl+S twice on persona create mode must only POST once (navigates out of create mode)
    mountAt("/app?view=persona-edit");
    const nameInput = await screen.findByLabelText(/人设名称/);
    fireEvent.change(nameInput, { target: { value: "新访客" } });
    await screen.findByTestId("dirty-save-bar");

    fireEvent.keyDown(window, { key: "s", ctrlKey: true });
    await waitFor(() => {
      expect(personaPosts).toBe(1);
    });
    await screen.findByTestId("persona-list-view");
    fireEvent.keyDown(window, { key: "s", ctrlKey: true });
    expect(personaPosts).toBe(1);

    cleanup();

    // #11 defaultPrevented Escape does not open dirty-leave-dialog; #7 412 closes leave dialog
    conflictOnPatch = true;
    mountAt("/app?view=persona-edit&id=p1");
    const editName = await screen.findByLabelText(/人设名称/);
    await waitFor(() => {
      expect((editName as HTMLInputElement).value).toBe("旅人");
    });
    fireEvent.change(editName, { target: { value: "旅人（改）" } });
    await screen.findByTestId("dirty-save-bar");

    const escEvent = new KeyboardEvent("keydown", {
      key: "Escape",
      bubbles: true,
      cancelable: true,
    });
    escEvent.preventDefault();
    act(() => {
      window.dispatchEvent(escEvent);
    });
    expect(screen.queryByTestId("dirty-leave-dialog")).toBeNull();

    // Real unhandled Escape opens leave dialog; clicking 保存并离开 on 412 closes dialog to reveal conflict bar
    fireEvent.keyDown(window, { key: "Escape" });
    const leaveDialog = await screen.findByTestId("dirty-leave-dialog");
    fireEvent.click(within(leaveDialog).getByRole("button", { name: "保存并离开" }));

    await screen.findByTestId("version-conflict-bar");
    await waitFor(() => {
      expect(screen.queryByTestId("dirty-leave-dialog")).toBeNull();
    });
  });
});
