import { QueryClient } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { LandingShowcase } from "../../landing-3d/LandingShowcase.tsx";
import type { LandingSceneProps } from "../../landing-3d/LandingScene.tsx";
import { prefetchWorkspaceRouteData } from "../hooks/useBootstrapData.ts";

const mockNavigate = vi.fn();
let latestSceneProps: LandingSceneProps | null = null;
let sceneMountCount = 0;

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
  useNavigate: () => mockNavigate,
}));

vi.mock("../../landing-3d/LandingScene.tsx", () => ({
  LandingScene: (props: LandingSceneProps) => {
    latestSceneProps = props;
    sceneMountCount += 1;
    return (
      <div
        data-testid="mock-landing-scene"
        data-paused={props.paused ? "true" : "false"}
      />
    );
  },
}));

afterEach(() => {
  cleanup();
  mockNavigate.mockReset();
  latestSceneProps = null;
  sceneMountCount = 0;
  vi.restoreAllMocks();
});

describe("LandingShowcase keep-alive, pause-on-leave, first-frame reveal, and recovery", () => {
  it("fades in on first frame, pauses on primary Enter click, and ignores Enter while inactive", () => {
    const { rerender } = render(<LandingShowcase active />);

    const canvasLayer = screen.getByTestId("landing-canvas-layer");
    expect(canvasLayer.getAttribute("data-ready")).toBe("false");
    expect(canvasLayer.className).toContain("opacity-0");
    expect(latestSceneProps?.paused).toBe(false);

    act(() => {
      latestSceneProps?.onFirstFrame?.();
    });
    expect(canvasLayer.getAttribute("data-ready")).toBe("true");
    expect(canvasLayer.className).toContain("opacity-100");

    // Ctrl+click opens in new tab and must not pause the active scene
    const enterCta = screen.getByTestId("enter-workspace-cta");
    fireEvent.click(enterCta, { button: 0, ctrlKey: true });
    expect(latestSceneProps?.paused).toBe(false);

    // Primary click pauses rendering immediately to avoid competing with /app mount
    fireEvent.click(enterCta, { button: 0 });
    expect(latestSceneProps?.paused).toBe(true);

    // When kept alive behind /app (active=false), stays paused and suppresses Enter shortcut
    rerender(<LandingShowcase active={false} />);
    expect(latestSceneProps?.paused).toBe(true);
    fireEvent.keyDown(window, { key: "Enter" });
    expect(mockNavigate).not.toHaveBeenCalled();

    // Returning to active resumes without remounting the healthy scene
    const mountsBeforeReturn = sceneMountCount;
    rerender(<LandingShowcase active />);
    expect(latestSceneProps?.paused).toBe(false);
    expect(canvasLayer.getAttribute("data-ready")).toBe("true");
    expect(sceneMountCount).toBe(mountsBeforeReturn + 1); // re-rendered same instance (not remounted)
  });

  it("auto-recovers cleanly on return if WebGL context was lost while hidden", () => {
    const { rerender } = render(<LandingShowcase active />);
    act(() => {
      latestSceneProps?.onFirstFrame?.();
    });
    expect(screen.getByTestId("mock-landing-scene")).toBeTruthy();

    // Hide behind /app and simulate browser dropping the background WebGL context
    rerender(<LandingShowcase active={false} />);
    act(() => {
      latestSceneProps?.onContextLost();
    });
    expect(screen.queryByTestId("mock-landing-scene")).toBeNull();

    // Returning to `/` automatically remounts a fresh scene instead of staying blank
    rerender(<LandingShowcase active />);
    expect(screen.getByTestId("mock-landing-scene")).toBeTruthy();
    expect(screen.getByTestId("landing-canvas-layer").getAttribute("data-ready")).toBe(
      "false",
    );
    act(() => {
      latestSceneProps?.onFirstFrame?.();
    });
    expect(screen.getByTestId("landing-canvas-layer").getAttribute("data-ready")).toBe(
      "true",
    );
  });
});

describe("prefetchWorkspaceRouteData", () => {
  it("warms bootstrap, latest session detail, and session memories in QueryClient cache", async () => {
    const requestedUrls: string[] = [];
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      requestedUrls.push(url);
      if (url.endsWith("/api/bootstrap")) {
        return new Response(
          JSON.stringify({
            characters: [],
            personas: [],
            providers: [],
            slots: [],
            sessions: [
              { id: "s_old", updatedAtMs: 100 },
              { id: "s_latest", updatedAtMs: 500 },
            ],
            serverNowMs: 1000,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/sessions/s_latest")) {
        return new Response(
          JSON.stringify({
            session: { id: "s_latest" },
            ancestry: [],
            activeWorldSnapshot: null,
            sleepPending: false,
            serverNowMs: 1000,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/sessions/s_latest/memories")) {
        return new Response(
          JSON.stringify({
            memories: [],
            pendingExtractionCount: 0,
            serverNowMs: 1000,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("not found", { status: 404 });
    });

    const qc = new QueryClient();
    await prefetchWorkspaceRouteData(qc);

    expect(requestedUrls).toEqual([
      "/api/bootstrap",
      "/api/sessions/s_latest",
      "/api/sessions/s_latest/memories",
    ]);
    expect(qc.getQueryData(queryKeys.bootstrap())).toBeDefined();
    expect(qc.getQueryData(queryKeys.sessionDetail("s_latest"))).toBeDefined();
    expect(qc.getQueryData(queryKeys.sessionMemories("s_latest"))).toBeDefined();
  });

  it("swallows network errors so offline /app navigation falls back to WorkspaceShell retry UI", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new Error("offline"));
    const qc = new QueryClient();
    await expect(prefetchWorkspaceRouteData(qc)).resolves.toBeUndefined();
  });
});
