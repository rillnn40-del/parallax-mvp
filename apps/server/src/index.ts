import { join, resolve } from "node:path";
import { serve } from "@hono/node-server";
import { createServerRuntime } from "./app.ts";
import { loadLocalEnvFiles } from "./lib/env-loader.ts";
import { hasStaticDistIndex } from "./lib/static-hosting.ts";

const serverRootDir = resolve(import.meta.dirname, "..");
const repoRootDir = resolve(serverRootDir, "../..");
loadLocalEnvFiles([join(serverRootDir, ".env"), join(repoRootDir, ".env")]);

const devMode = process.argv.includes("--dev");
const hostname = process.env["PARALLAX_HOST"] ?? "127.0.0.1";
const rawPort = Number.parseInt(process.env["PARALLAX_PORT"] ?? "3001", 10);
const port = Number.isFinite(rawPort) && rawPort > 0 ? rawPort : 3001;
const dataDir = resolve(process.env["PARALLAX_DATA_DIR"] ?? "data");
const dbPath = join(dataDir, "parallax.db");

let staticDistDir: string | undefined;
if (!devMode) {
  const configuredDistDir = process.env["PARALLAX_WEB_DIST_DIR"]?.trim();
  const candidateDistDir = configuredDistDir
    ? resolve(configuredDistDir)
    : resolve(import.meta.dirname, "../../web/dist");
  if (hasStaticDistIndex(candidateDistDir)) {
    staticDistDir = candidateDistDir;
  } else {
    process.stdout.write(
      `[parallax-server] static web dist not found at ${candidateDistDir}; running in API-only mode.\n`,
    );
  }
}

const runtime = createServerRuntime({
  devMode,
  dbPath,
  requireHostHeader: true,
  staticDistDir,
});

const server = serve(
  {
    fetch: runtime.app.fetch,
    hostname,
    port,
  },
  (info) => {
    process.stdout.write(
      `[parallax-server] listening on http://${info.address}:${info.port} (dev=${String(devMode)}, db=${dbPath}${staticDistDir ? `, static=${staticDistDir}` : ""})\n`,
    );
  },
);

let shuttingDown = false;

function handleShutdown(signal: string): void {
  if (shuttingDown) {
    return;
  }
  shuttingDown = true;
  runtime.setDraining(true);
  // Abort active SSE turns immediately so server.close() does not deadlock.
  runtime.turnRunner.abortAll();
  process.stdout.write(`[parallax-server] received ${signal}, draining...\n`);

  const forceTimer = setTimeout(() => {
    process.stderr.write("[parallax-server] forced exit after drain budget.\n");
    process.exit(1);
  }, 12_000);
  forceTimer.unref();

  let shutdownStarted = false;
  const finalizeShutdown = () => {
    if (shutdownStarted) {
      return;
    }
    shutdownStarted = true;
    void runtime.shutdown(8_000).finally(() => {
      clearTimeout(forceTimer);
      process.exit(0);
    });
  };

  server.close(finalizeShutdown);
  if ("closeIdleConnections" in server && typeof server.closeIdleConnections === "function") {
    server.closeIdleConnections();
  }
  // Guarantee task drain & WAL checkpoint run even if a lingering client socket stalls server.close().
  const closeFallback = setTimeout(finalizeShutdown, 2_000);
  closeFallback.unref();
}

process.on("SIGINT", () => handleShutdown("SIGINT"));
process.on("SIGTERM", () => handleShutdown("SIGTERM"));
