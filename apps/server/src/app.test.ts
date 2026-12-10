import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { ApiErrorEnvelopeSchema, HealthResponseSchema } from "@parallax/shared";
import * as v from "valibot";
import { afterEach, describe, expect, it } from "vitest";
import { createApp, createServerRuntime } from "./app.ts";

describe("@parallax/server core baseline", () => {
  it("serves /api/healthz with schema-validated status and nosniff header", async () => {
    const app = createApp({ devMode: true });
    const res = await app.request("http://127.0.0.1:3001/api/healthz");

    expect(res.status).toBe(200);
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    expect(res.headers.get("x-request-id")).toBeTruthy();

    const json: unknown = await res.json();
    const parsed = v.parse(HealthResponseSchema, json);
    expect(parsed.status).toBe("ok");
    expect(parsed.devMode).toBe(true);
  });

  it("returns structured JSON error envelope on unknown routes instead of raw HTML", async () => {
    const app = createApp({ devMode: false });
    const res = await app.request("http://127.0.0.1:3001/api/missing");

    expect(res.status).toBe(404);
    const json: unknown = await res.json();
    const parsed = v.parse(ApiErrorEnvelopeSchema, json);
    expect(parsed.error.code).toBe("NOT_FOUND");
  });

  it("blocks cross-origin state-changing requests (anti-CSWSH/CSRF guard)", async () => {
    const app = createApp({ devMode: true });
    const res = await app.request("http://127.0.0.1:3001/api/healthz", {
      method: "POST",
      headers: {
        Host: "127.0.0.1:3001",
        Origin: "https://attacker.example",
      },
    });

    expect(res.status).toBe(403);
    const json: unknown = await res.json();
    const parsed = v.parse(ApiErrorEnvelopeSchema, json);
    expect(parsed.error.code).toBe("FORBIDDEN_CROSS_ORIGIN");

    // Also block cross-origin Referer fallback when Origin is omitted
    const refererRes = await app.request("http://127.0.0.1:3001/api/healthz", {
      method: "POST",
      headers: {
        Host: "127.0.0.1:3001",
        Referer: "https://attacker.example/csrf.html",
      },
    });
    expect(refererRes.status).toBe(403);
    const refererErr = v.parse(ApiErrorEnvelopeSchema, await refererRes.json());
    expect(refererErr.error.code).toBe("FORBIDDEN_CROSS_ORIGIN");
  });

  it("enforces Host allowlist across all HTTP methods to prevent DNS rebinding (FIX-01)", async () => {
    const app = createApp({ devMode: true });

    // POST with evil Host + matching Origin + same-origin Sec-Fetch-Site must still be rejected
    const postRes = await app.request("http://127.0.0.1:3001/api/healthz", {
      method: "POST",
      headers: {
        Host: "evil.example:3001",
        Origin: "http://evil.example:3001",
        "Sec-Fetch-Site": "same-origin",
      },
    });
    expect(postRes.status).toBe(403);
    expect(v.parse(ApiErrorEnvelopeSchema, await postRes.json()).error.code).toBe(
      "FORBIDDEN_HOST",
    );

    // GET /api/bootstrap with untrusted Host must be rejected
    const getRes = await app.request("http://127.0.0.1:3001/api/bootstrap", {
      headers: { Host: "evil.example" },
    });
    expect(getRes.status).toBe(403);
    expect(v.parse(ApiErrorEnvelopeSchema, await getRes.json()).error.code).toBe(
      "FORBIDDEN_HOST",
    );

    // Malformed Host values (userinfo injection & empty Host) must be rejected
    const userinfoRes = await app.request("http://127.0.0.1:3001/api/healthz", {
      headers: { Host: "evil.example@127.0.0.1:3001" },
    });
    expect(userinfoRes.status).toBe(403);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await userinfoRes.json()).error.code,
    ).toBe("FORBIDDEN_HOST");

    const emptyHostRes = await app.request("http://127.0.0.1:3001/api/healthz", {
      headers: { Host: "" },
    });
    expect(emptyHostRes.status).toBe(403);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await emptyHostRes.json()).error.code,
    ).toBe("FORBIDDEN_HOST");

    // Vite dev proxy port (127.0.0.1:5173) and IPv6 loopback ([::1]:3001) must be allowed
    const viteProxyRes = await app.request("http://127.0.0.1:3001/api/healthz", {
      headers: { Host: "127.0.0.1:5173" },
    });
    expect(viteProxyRes.status).toBe(200);

    const ipv6Res = await app.request("http://127.0.0.1:3001/api/healthz", {
      headers: { Host: "[::1]:3001" },
    });
    expect(ipv6Res.status).toBe(200);

    // requireHostHeader: true rejects requests missing Host header
    const strictApp = createApp({ devMode: true, requireHostHeader: true });
    const missingHostRes = await strictApp.request(
      "http://127.0.0.1:3001/api/healthz",
    );
    expect(missingHostRes.status).toBe(403);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await missingHostRes.json()).error.code,
    ).toBe("FORBIDDEN_HOST");

    // Custom allowedHosts permits explicit LAN hostname while rejecting wildcards
    const customApp = createApp({
      devMode: true,
      allowedHosts: ["parallax.local", "*"],
    });
    const allowedCustomRes = await customApp.request(
      "http://127.0.0.1:3001/api/healthz",
      { headers: { Host: "parallax.local:3001" } },
    );
    expect(allowedCustomRes.status).toBe(200);

    const disallowedCustomRes = await customApp.request(
      "http://127.0.0.1:3001/api/healthz",
      { headers: { Host: "other.local:3001" } },
    );
    expect(disallowedCustomRes.status).toBe(403);
  });

  it("enforces 2 MiB streaming body limit on JSON APIs and bounded maxLength on turn content (FIX-04)", async () => {
    const app = createApp({ devMode: true });

    // Chunked ReadableStream > 2 MiB without Content-Length header
    const chunkSize = 256 * 1024;
    let emitted = 0;
    const targetBytes = 2 * 1024 * 1024 + 512 * 1024;
    const hugeJsonStream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (emitted === 0) {
          const prefix = new TextEncoder().encode(
            '{"name":"big","kind":"openai-compatible","baseUrl":"http://127.0.0.1:11434/v1","apiKey":"',
          );
          emitted += prefix.byteLength;
          controller.enqueue(prefix);
          return;
        }
        if (emitted < targetBytes) {
          const fill = new Uint8Array(chunkSize).fill(0x61); // 'a'
          emitted += fill.byteLength;
          controller.enqueue(fill);
          return;
        }
        const suffix = new TextEncoder().encode('"}');
        emitted += suffix.byteLength;
        controller.enqueue(suffix);
        controller.close();
      },
    });

    const reqInit: RequestInit & { duplex: "half" } = {
      method: "POST",
      headers: {
        Host: "127.0.0.1:3001",
        "Content-Type": "application/json",
      },
      body: hugeJsonStream,
      duplex: "half",
    };

    const bigRes = await app.request(
      new Request("http://127.0.0.1:3001/api/providers", reqInit),
    );
    expect(bigRes.status).toBe(413);
    expect(v.parse(ApiErrorEnvelopeSchema, await bigRes.json()).error.code).toBe(
      "PAYLOAD_TOO_LARGE",
    );

    // Oversized turn content (> 100_000 chars) rejected by Valibot contract with 400 VALIDATION_FAILED
    const overlongTurnRes = await app.request(
      "http://127.0.0.1:3001/api/sessions/sess_nonexistent/turns",
      {
        method: "POST",
        headers: {
          Host: "127.0.0.1:3001",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          content: "a".repeat(100_001),
        }),
      },
    );
    expect(overlongTurnRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await overlongTurnRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");
  });

  it("maps malformed JSON & empty JSON bodies to 400 VALIDATION_FAILED envelope (R3-W4), blocks empty Origin header (R3-N3), and includes dotPath in validation messages (R3-N6)", async () => {
    const app = createApp({ devMode: false });

    // R3-W4: malformed JSON returns 400 VALIDATION_FAILED (never 500)
    const badJsonRes = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: {
        Host: "127.0.0.1:3001",
        "Content-Type": "application/json",
      },
      body: "{bad",
    });
    expect(badJsonRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await badJsonRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");

    // R3-W4: empty JSON body returns 400 VALIDATION_FAILED (never 500)
    const emptyBodyRes = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: {
        Host: "127.0.0.1:3001",
        "Content-Type": "application/json",
      },
      body: "",
    });
    expect(emptyBodyRes.status).toBe(400);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await emptyBodyRes.json()).error.code,
    ).toBe("VALIDATION_FAILED");

    // R3-N3: empty Origin header must NOT bypass Referer cross-origin guard
    const emptyOriginRes = await app.request(
      "http://127.0.0.1:3001/api/providers",
      {
        method: "POST",
        headers: {
          Host: "127.0.0.1:3001",
          Origin: "",
          Referer: "http://evil.example/",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "Bypass Attempt",
          kind: "openai-compatible",
          baseUrl: "http://127.0.0.1:11434/v1",
        }),
      },
    );
    expect(emptyOriginRes.status).toBe(403);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await emptyOriginRes.json()).error.code,
    ).toBe("FORBIDDEN_CROSS_ORIGIN");

    // R3-N6: Valibot validation errors include field dotPath for actionable diagnostics
    const invalidFieldRes = await app.request(
      "http://127.0.0.1:3001/api/providers",
      {
        method: "POST",
        headers: {
          Host: "127.0.0.1:3001",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          name: "",
          kind: "openai-compatible",
          baseUrl: "http://127.0.0.1:11434/v1",
        }),
      },
    );
    expect(invalidFieldRes.status).toBe(400);
    const invalidFieldErr = v.parse(
      ApiErrorEnvelopeSchema,
      await invalidFieldRes.json(),
    );
    expect(invalidFieldErr.error.code).toBe("VALIDATION_FAILED");
    expect(invalidFieldErr.error.message).toMatch(/^name:/);
  });

  it("drains in-flight streaming turns cleanly on shutdown before closing SQLite (R3-W6) and preserves user <think> text for lorebook scanning (R3-W11)", async () => {
    const runtime = createServerRuntime({
      devMode: true,
      fauxChunkDelayMs: 35,
    });

    const charRes = await runtime.app.request(
      "http://127.0.0.1:3001/api/characters",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "停机排空测试角色",
          firstMes: "开场白：星港灯光微亮。",
        }),
      },
    );
    expect(charRes.status).toBe(201);
    const createdChar = (await charRes.json()) as { id: string };

    // Create a lorebook triggered by a keyword inside user <think> text
    const bookRes = await runtime.app.request(
      "http://127.0.0.1:3001/api/lorebooks",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "用户标签测试世界书",
          characterId: createdChar.id,
        }),
      },
    );
    expect(bookRes.status).toBe(201);
    const createdBook = (await bookRes.json()) as { id: string };

    const entryRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/lorebooks/${createdBook.id}/entries`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "暗号条目",
          keys: ["星港暗号"],
          content: "星港暗号代表最高警戒级别。",
        }),
      },
    );
    expect(entryRes.status).toBe(201);
    const createdEntry = (await entryRes.json()) as { id: string };

    const sessRes = await runtime.app.request(
      "http://127.0.0.1:3001/api/sessions",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ characterId: createdChar.id }),
      },
    );
    expect(sessRes.status).toBe(201);
    const createdSess = (await sessRes.json()) as {
      session: { id: string };
      ancestry: Array<{ id: string }>;
    };
    const sessionId = createdSess.session.id;

    // Start a streaming turn whose user message contains <think>星港暗号</think>
    const turnRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/sessions/${sessionId}/turns`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: "<think>星港暗号</think>请解释这个标签。" }),
      },
    );
    expect(turnRes.status).toBe(200);
    expect(runtime.turnRunner.isSessionActive(sessionId)).toBe(true);
    // R3-W6: in-flight turn MUST be registered in taskTracker!
    expect(runtime.taskTracker.inFlightCount()).toBeGreaterThanOrEqual(1);

    // Trigger graceful shutdown while turn is mid-stream -> waits for turn abort & lock release before closing DB
    await new Promise((r) => setTimeout(r, 30));
    await runtime.shutdown(2_000);
    expect(runtime.turnRunner.isSessionActive(sessionId)).toBe(false);
    expect(runtime.taskTracker.inFlightCount()).toBe(0);
    expect(runtime.db.open).toBe(false);

    // R3-W11: Verify lorebook scanning preserves user <think> text while stripping assistant <think> text
    const runtime2 = createServerRuntime({ devMode: true });
    try {
      const char2 = (await (
        await runtime2.app.request("http://127.0.0.1:3001/api/characters", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "扫描测试角色", firstMes: "你好。" }),
        })
      ).json()) as { id: string };
      const book2 = (await (
        await runtime2.app.request("http://127.0.0.1:3001/api/lorebooks", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "扫描世界书", characterId: char2.id }),
        })
      ).json()) as { id: string };
      const entry2 = (await (
        await runtime2.app.request(
          `http://127.0.0.1:3001/api/lorebooks/${book2.id}/entries`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              name: "暗号",
              keys: ["星港暗号"],
              content: "暗号设定内容。",
            }),
          },
        )
      ).json()) as { id: string };
      expect(createdEntry.id).toBeTruthy();

      const sess2 = (await (
        await runtime2.app.request("http://127.0.0.1:3001/api/sessions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ characterId: char2.id }),
        })
      ).json()) as { session: { id: string }; ancestry: Array<{ id: string }> };

      // Add a user message containing <think>星港暗号</think> via turn stream and inspect prompt
      const t2 = await runtime2.app.request(
        `http://127.0.0.1:3001/api/sessions/${sess2.session.id}/turns`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: "<think>星港暗号</think>标签含义" }),
        },
      );
      expect(t2.status).toBe(200);
      await t2.text();

      const inspectRes = await runtime2.app.request(
        `http://127.0.0.1:3001/api/sessions/${sess2.session.id}/prompt-inspector`,
      );
      expect(inspectRes.status).toBe(200);
      const inspector = (await inspectRes.json()) as {
        triggeredLorebookIds: string[];
      };
      expect(inspector.triggeredLorebookIds).toContain(entry2.id);
    } finally {
      await runtime2.shutdown(1_000);
    }
  });
});

const EXPECTED_EMBEDDED_CSP =
  "default-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'";

describe("@parallax/server embedded production static hosting & CSP (ADR §4.3)", () => {
  const tempRoots: string[] = [];

  afterEach(() => {
    while (tempRoots.length > 0) {
      const dir = tempRoots.pop();
      if (dir) {
        rmSync(dir, { recursive: true, force: true });
      }
    }
  });

  function createStaticFixtureDir(): string {
    const root = mkdtempSync(join(tmpdir(), "parallax-static-test-"));
    tempRoots.push(root);
    const distDir = join(root, "dist");
    const assetsDir = join(distDir, "assets");
    mkdirSync(assetsDir, { recursive: true });
    writeFileSync(
      join(distDir, "index.html"),
      '<!doctype html><html lang="zh-CN"><head><title>Parallax</title></head><body><div id="root"></div></body></html>',
      "utf8",
    );
    writeFileSync(
      join(assetsDir, "app.js"),
      'console.log("parallax-bundle");',
      "utf8",
    );
    writeFileSync(
      join(root, "secret.txt"),
      "TOP_SECRET_HOST_FILE_DO_NOT_LEAK",
      "utf8",
    );
    return distDir;
  }

  it("1. serves GET / and GET /app (plus HEAD /) with text/html, no-cache, strict ADR §4.3 CSP, nosniff, and no-referrer", async () => {
    const staticDistDir = createStaticFixtureDir();
    const app = createApp({ devMode: false, staticDistDir });

    for (const path of ["/", "/app"]) {
      const res = await app.request(`http://127.0.0.1:3001${path}`);
      expect(res.status).toBe(200);
      expect(res.headers.get("content-type")).toContain("text/html");
      expect(res.headers.get("content-security-policy")).toBe(
        EXPECTED_EMBEDDED_CSP,
      );
      expect(res.headers.get("x-content-type-options")).toBe("nosniff");
      expect(res.headers.get("referrer-policy")).toBe("no-referrer");
      expect(res.headers.get("cache-control")).toBe("no-cache");
      const html = await res.text();
      expect(html).toContain('<div id="root"></div>');
    }

    const headRes = await app.request("http://127.0.0.1:3001/", {
      method: "HEAD",
    });
    expect(headRes.status).toBe(200);
    expect(headRes.headers.get("content-type")).toContain("text/html");
    expect(headRes.headers.get("content-security-policy")).toBe(
      EXPECTED_EMBEDDED_CSP,
    );
    expect(await headRes.text()).toBe("");
  });

  it("2. serves GET /assets/app.js with application/javascript, immutable cache header, and strict security headers", async () => {
    const staticDistDir = createStaticFixtureDir();
    const app = createApp({ devMode: false, staticDistDir });

    const res = await app.request("http://127.0.0.1:3001/assets/app.js");
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toContain("application/javascript");
    expect(res.headers.get("cache-control")).toBe(
      "public, max-age=31536000, immutable",
    );
    expect(res.headers.get("content-security-policy")).toBe(
      EXPECTED_EMBEDDED_CSP,
    );
    expect(res.headers.get("x-content-type-options")).toBe("nosniff");
    expect(res.headers.get("referrer-policy")).toBe("no-referrer");
    expect(await res.text()).toBe('console.log("parallax-bundle");');
  });

  it("3. returns 404 (never index.html) for missing static assets like /assets/missing.js", async () => {
    const staticDistDir = createStaticFixtureDir();
    const app = createApp({ devMode: false, staticDistDir });

    const missingJs = await app.request(
      "http://127.0.0.1:3001/assets/missing.js",
    );
    expect(missingJs.status).toBe(404);
    expect(missingJs.headers.get("content-type") ?? "").not.toContain(
      "text/html",
    );
    expect(await missingJs.text()).not.toContain("<html");

    const missingCss = await app.request("http://127.0.0.1:3001/missing.css");
    expect(missingCss.status).toBe(404);
    expect(await missingCss.text()).not.toContain("<html");

    const assetsDirRes = await app.request("http://127.0.0.1:3001/assets/");
    expect(assetsDirRes.status).toBe(404);
    expect(await assetsDirRes.text()).not.toContain("<html");
  });

  it("4. keeps unmatched /api/* routes isolated to 404 JSON ApiErrorEnvelope (never falls back to HTML)", async () => {
    const staticDistDir = createStaticFixtureDir();
    const app = createApp({ devMode: false, staticDistDir });

    const res = await app.request("http://127.0.0.1:3001/api/does-not-exist");
    expect(res.status).toBe(404);
    expect(res.headers.get("content-type")).toContain("application/json");
    const parsed = v.parse(ApiErrorEnvelopeSchema, await res.json());
    expect(parsed.error.code).toBe("NOT_FOUND");

    const apiRootRes = await app.request("http://127.0.0.1:3001/api");
    expect(apiRootRes.status).toBe(404);
    expect(apiRootRes.headers.get("content-type")).toContain(
      "application/json",
    );
    expect(
      v.parse(ApiErrorEnvelopeSchema, await apiRootRes.json()).error.code,
    ).toBe("NOT_FOUND");

    // Existing API endpoints remain completely unaffected
    const healthRes = await app.request("http://127.0.0.1:3001/api/healthz");
    expect(healthRes.status).toBe(200);
    expect(v.parse(HealthResponseSchema, await healthRes.json()).status).toBe(
      "ok",
    );
  });

  it("5. rejects directory traversal attempts (/../secret.txt, /%2e%2e/secret.txt, encoded slashes/backslashes) with 404", async () => {
    const staticDistDir = createStaticFixtureDir();
    const app = createApp({ devMode: false, staticDistDir });

    const traversalPaths = [
      "/../secret.txt",
      "/%2e%2e/secret.txt",
      "/%2e%2e%2fsecret.txt",
      "/%2e%2e%2fsecret",
      "/assets/%2e%2e/%2e%2e/secret.txt",
      "/..%5csecret.txt",
      "/.env",
    ];

    for (const path of traversalPaths) {
      const res = await app.request(`http://127.0.0.1:3001${path}`);
      expect(res.status, `expected 404 for ${path}`).toBe(404);
      const body = await res.text();
      expect(body).not.toContain("TOP_SECRET_HOST_FILE_DO_NOT_LEAK");
      expect(body).not.toContain("<html");
    }
  });

  it("6. still enforces Host allowlist (403 FORBIDDEN_HOST) and GET/HEAD-only semantics on static routes", async () => {
    const staticDistDir = createStaticFixtureDir();
    const app = createApp({ devMode: false, staticDistDir });

    const evilHostRes = await app.request("http://127.0.0.1:3001/", {
      headers: { Host: "evil.example" },
    });
    expect(evilHostRes.status).toBe(403);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await evilHostRes.json()).error.code,
    ).toBe("FORBIDDEN_HOST");

    const postStaticRes = await app.request("http://127.0.0.1:3001/app", {
      method: "POST",
      headers: { Host: "127.0.0.1:3001" },
    });
    expect(postStaticRes.status).toBe(404);
    expect(
      v.parse(ApiErrorEnvelopeSchema, await postStaticRes.json()).error.code,
    ).toBe("NOT_FOUND");
  });
});
