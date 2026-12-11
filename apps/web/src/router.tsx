import {
  Outlet,
  createRootRoute,
  createRoute,
  createRouter,
  useRouterState,
} from "@tanstack/react-router";
import {
  LandingKeepAliveLayer,
  preloadLandingShowcase,
} from "./features/landing-3d/LandingKeepAliveLayer.tsx";
import { prefetchWorkspaceRouteData } from "./features/workspace/hooks/useBootstrapData.ts";
import { parseWorkspaceRouteSearch } from "./features/workspace/navigation.ts";
import { WorkspaceShell } from "./features/workspace/shell/WorkspaceShell.tsx";
import { appQueryClient } from "./lib/queryClient.ts";

function RootLayout() {
  const pathname = useRouterState({
    select: (state) => state.location.pathname,
  });
  const isLanding = pathname === "/";

  // Primary `<Outlet />` is rendered directly for 0ms `/app` transitions and
  // 0 KB Three.js on direct `/app` loads; `LandingKeepAliveLayer` mounts the
  // lazy 3D showcase only after `/` is visited and pauses it off-screen.
  return (
    <>
      <LandingKeepAliveLayer active={isLanding} />
      <Outlet />
    </>
  );
}

const rootRoute = createRootRoute({
  component: RootLayout,
});

function LandingRoutePlaceholder() {
  return null;
}

const landingRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/",
  loader: ({ preload }) => {
    if (preload) {
      return preloadLandingShowcase();
    }
    return undefined;
  },
  component: LandingRoutePlaceholder,
});

export const appWorkspaceRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/app",
  validateSearch: (search: Record<string, unknown>) =>
    parseWorkspaceRouteSearch(search),
  loaderDeps: ({ search }) => ({ session: search.session }),
  loader: ({ deps, preload }) => {
    const task = prefetchWorkspaceRouteData(appQueryClient, deps.session);
    if (preload) {
      return task;
    }
    void task;
    return undefined;
  },
  component: WorkspaceShell,
});

const routeTree = rootRoute.addChildren([landingRoute, appWorkspaceRoute]);

export const router = createRouter({
  routeTree,
  defaultPreload: "intent",
});

declare module "@tanstack/react-router" {
  interface Register {
    router: typeof router;
  }
}
