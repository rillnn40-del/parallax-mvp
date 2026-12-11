import { QueryClientProvider } from "@tanstack/react-query";
import { RouterProvider } from "@tanstack/react-router";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { AppToastProvider } from "./features/workspace/shared/AppToastProvider.tsx";
import { appQueryClient } from "./lib/queryClient.ts";
import { router } from "./router.tsx";
import "./styles/app.css";

const rootEl = document.getElementById("root");
if (!rootEl) {
  throw new Error("Missing #root mount element in index.html");
}

createRoot(rootEl).render(
  <StrictMode>
    <QueryClientProvider client={appQueryClient}>
      <AppToastProvider>
        <RouterProvider router={router} />
      </AppToastProvider>
    </QueryClientProvider>
  </StrictMode>,
);
