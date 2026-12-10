import {
  Outlet,
  createRootRoute,
  createRoute,
  createRouter,
  lazyRouteComponent,
} from "@tanstack/react-router";
import { parseWorkspaceRouteSearch } from "./features/workspace/navigation.ts";
import { WorkspaceShell } from "./features/workspace/shell/WorkspaceShell.tsx";

const rootRoute = createRootRoute({
  component: function RootLayout() {
    // Primary route shell renders the outlet directly for 0ms view transitions.
    return <Outlet />;
  },
});

const landingRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/",
  component: lazyRouteComponent(
    () => import("./features/landing-3d/LandingShowcase.tsx"),
    "LandingShowcase",
  ),
});

export const appWorkspaceRoute = createRoute({
  getParentRoute: () => rootRoute,
  path: "/app",
  validateSearch: (search: Record<string, unknown>) =>
    parseWorkspaceRouteSearch(search),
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
