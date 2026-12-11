import { spawn } from "node:child_process";
import {
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
} from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(SCRIPT_DIR, "..");
const WEB_SRC_DIR = join(REPO_ROOT, "apps", "web", "src");
const WEB_DIST_DIR = join(REPO_ROOT, "apps", "web", "dist");
const SERVER_ENTRY = join(REPO_ROOT, "apps", "server", "src", "index.ts");

const THREE_IMPORT_RE =
  /(?:from\s+["'](?:three|@react-three\/)|import\s*\(\s*["'](?:three|@react-three\/))/;
const SCRIPT_SRC_RE = /<script[^>]+src=["']([^"']+\.js)["']/gi;

function walkSourceFiles(dir, results = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const fullPath = join(dir, entry.name);
    if (entry.isDirectory()) {
      walkSourceFiles(fullPath, results);
    } else if (
      entry.isFile() &&
      (entry.name.endsWith(".ts") || entry.name.endsWith(".tsx"))
    ) {
      results.push(fullPath);
    }
  }
  return results;
}

function audit3dSourceBoundary() {
  const files = walkSourceFiles(WEB_SRC_DIR);
  for (const filePath of files) {
    const rel = relative(WEB_SRC_DIR, filePath).replaceAll("\\", "/");
    const isAllowed3dZone =
      rel.startsWith("features/landing-3d/") ||
      rel.startsWith("features/memory-3d/");
    if (isAllowed3dZone) {
      continue;
    }
    const content = readFileSync(filePath, "utf8");
    if (THREE_IMPORT_RE.test(content)) {
      throw new Error(
        `[3D Boundary Violation] Forbidden three/@react-three import in apps/web/src/${rel}. Allowed only in features/landing-3d/** and features/memory-3d/**.`,
      );
    }
  }
}

function audit3dEntryBundle() {
  const distIndex = join(WEB_DIST_DIR, "index.html");
  if (!existsSync(distIndex)) {
    throw new Error(`Missing production build output: ${distIndex}`);
  }
  const indexHtml = readFileSync(distIndex, "utf8");
  const scriptPaths = [];
  for (const match of indexHtml.matchAll(SCRIPT_SRC_RE)) {
    if (match[1]) {
      scriptPaths.push(match[1]);
    }
  }
  if (scriptPaths.length === 0) {
    throw new Error(`No entry <script src="*.js"> found in ${distIndex}`);
  }
  for (const rawAsset of scriptPaths) {
    const assetRel = rawAsset.replace(/^\/+/, "");
    const assetPath = join(WEB_DIST_DIR, ...assetRel.split("/"));
    if (!existsSync(assetPath)) {
      throw new Error(`Entry script referenced by index.html not found: ${assetPath}`);
    }
    const jsContent = readFileSync(assetPath, "utf8");
    if (
      jsContent.includes("WebGLRenderer") &&
      jsContent.includes("PerspectiveCamera")
    ) {
      throw new Error(
        `[3D Bundle Leak] Entry bundle ${assetRel} contains Three.js runtime symbols! /app initial load must remain 0 KB Three.js.`,
      );
    }
  }
}

function allocateFreePort() {
  return new Promise((resolvePort, reject) => {
    const srv = createServer();
    srv.unref();
    srv.on("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      if (!addr || typeof addr === "string") {
        srv.close(() => reject(new Error("Failed to allocate TCP port.")));
        return;
      }
      const { port } = addr;
      srv.close((closeErr) => {
        if (closeErr) {
          reject(closeErr);
        } else {
          resolvePort(port);
        }
      });
    });
  });
}

async function stopChild(child) {
  if (child.exitCode !== null || child.signalCode !== null) {
    return;
  }
  const exitPromise = new Promise((resolveExit) => {
    child.once("exit", () => resolveExit());
  });
  child.kill("SIGTERM");
  const winner = await Promise.race([
    exitPromise.then(() => "exited"),
    delay(5_000).then(() => "timeout"),
  ]);
  if (winner === "timeout" && child.exitCode === null) {
    child.kill("SIGKILL");
    await exitPromise;
  }
}

async function smokeTestEmbeddedServer() {
  const port = await allocateFreePort();
  const tmpDir = mkdtempSync(join(tmpdir(), "parallax-build-smoke-"));
  const outputChunks = [];
  let childExitedEarly = false;

  const child = spawn(process.execPath, [SERVER_ENTRY], {
    cwd: REPO_ROOT,
    env: {
      ...process.env,
      PARALLAX_HOST: "127.0.0.1",
      PARALLAX_PORT: String(port),
      PARALLAX_DATA_DIR: tmpDir,
      PARALLAX_WEB_DIST_DIR: WEB_DIST_DIR,
    },
    stdio: ["ignore", "pipe", "pipe"],
  });

  child.stdout.on("data", (chunk) => outputChunks.push(chunk.toString("utf8")));
  child.stderr.on("data", (chunk) => outputChunks.push(chunk.toString("utf8")));
  child.once("exit", () => {
    childExitedEarly = true;
  });

  const baseUrl = `http://127.0.0.1:${String(port)}`;
  try {
    let healthPayload = null;
    let lastPollInfo = "no response yet";
    const deadline = Date.now() + 15_000;
    while (Date.now() < deadline) {
      if (childExitedEarly) {
        throw new Error(
          `Server exited prematurely before becoming healthy (code=${String(child.exitCode)}).\n${outputChunks.join("")}`,
        );
      }
      try {
        const res = await fetch(`${baseUrl}/api/healthz`);
        if (res.ok) {
          healthPayload = await res.json();
          break;
        }
        lastPollInfo = `HTTP ${String(res.status)}`;
      } catch (err) {
        lastPollInfo = err instanceof Error ? err.message : String(err);
      }
      await delay(150);
    }

    if (
      !healthPayload ||
      healthPayload.status !== "ok" ||
      healthPayload.devMode !== false
    ) {
      throw new Error(
        `Unexpected /api/healthz payload: ${JSON.stringify(healthPayload)} (lastPoll=${lastPollInfo})\n${outputChunks.join("")}`,
      );
    }

    const appRes = await fetch(`${baseUrl}/app`);
    if (appRes.status !== 200) {
      throw new Error(`Expected GET /app to return 200, got ${String(appRes.status)}`);
    }
    const contentType = appRes.headers.get("content-type") ?? "";
    if (!contentType.includes("text/html")) {
      throw new Error(`Expected GET /app text/html content-type, got ${contentType}`);
    }
    const csp = appRes.headers.get("content-security-policy") ?? "";
    if (!csp.includes("default-src 'self'")) {
      throw new Error(`Expected strict embedded CSP on GET /app, got: ${csp}`);
    }
    const html = await appRes.text();
    if (!html.includes('<div id="root">')) {
      throw new Error("Expected embedded /app HTML to contain #root container.");
    }
  } finally {
    await stopChild(child);
    rmSync(tmpDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  }
}

async function main() {
  audit3dSourceBoundary();
  audit3dEntryBundle();
  process.stdout.write("[check:build] 3D source & entry-chunk isolation verified.\n");
  await smokeTestEmbeddedServer();
  process.stdout.write("[check:build] Embedded production server (/api/healthz & /app CSP) verified.\n");
}

main().catch((err) => {
  process.stderr.write(`${err instanceof Error ? err.stack ?? err.message : String(err)}\n`);
  process.exit(1);
});
