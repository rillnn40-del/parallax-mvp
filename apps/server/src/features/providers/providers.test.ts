import { createServer, request as httpRequest } from "node:http";
import type { AddressInfo } from "node:net";
import {
  ApiErrorEnvelopeSchema,
  BootstrapResponseSchema,
  ProbeProviderResponseSchema,
  ProviderProfileDtoSchema,
} from "@parallax/shared";
import * as v from "valibot";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createApp } from "../../app.ts";
import { closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import {
  assertSafeOutboundUrl,
  closeOutboundProxyAgents,
  getConfiguredOutboundProxyUrl,
  isClientPayloadError,
  isOutboundProxyConfigured,
  outboundFetch,
} from "../../lib/outbound.ts";
import { requestEmbedding } from "../memory/embeddings.ts";
import {
  FAUX_CHAT_MODEL,
  FAUX_PROVIDER_ID,
  bindSlot,
  createProvider,
  deleteProvider,
  ensureProviderBaseline,
  listSlots,
  maskApiKey,
  resolveDirectorProvider,
} from "./service.ts";

describe("Slice 1 — Provider profiles, outbound SSRF guard & bootstrap", () => {
  const closers: Array<() => void> = [];

  afterEach(() => {
    for (const close of closers.splice(0)) {
      close();
    }
  });

  it("blocks cloud metadata endpoints and non-HTTP schemes while allowing explicit localhost/LAN endpoints", async () => {
    await expect(
      assertSafeOutboundUrl("http://169.254.169.254/latest/meta-data"),
    ).rejects.toThrow(/metadata|blocked/i);

    await expect(
      assertSafeOutboundUrl("http://[fd00:ec2::254]/latest/meta-data"),
    ).rejects.toThrow(/metadata|blocked/i);

    await expect(
      assertSafeOutboundUrl("http://metadata.google.internal/computeMetadata/v1"),
    ).rejects.toThrow(/metadata|blocked/i);

    await expect(assertSafeOutboundUrl("file:///etc/passwd")).rejects.toThrow(
      /scheme|protocol/i,
    );

    // DNS rebinding returning cloud metadata IP must also be rejected
    await expect(
      assertSafeOutboundUrl("https://evil.rebind.example/v1/models", {
        lookupFn: async () => [{ address: "169.254.169.254", family: 4 }],
      }),
    ).rejects.toThrow(/metadata|blocked/i);

    // Explicit localhost Ollama and LAN vLLM endpoints are permitted
    await expect(
      assertSafeOutboundUrl("http://127.0.0.1:11434/v1", {
        lookupFn: async () => [{ address: "127.0.0.1", family: 4 }],
      }),
    ).resolves.toBeInstanceOf(URL);

    await expect(
      assertSafeOutboundUrl("http://192.168.1.50:8000/v1", {
        lookupFn: async () => [{ address: "192.168.1.50", family: 4 }],
      }),
    ).resolves.toBeInstanceOf(URL);
  });

  it("blocks automatic HTTP redirects on outbound fetches and classifies 4xx payload errors", async () => {
    expect(isClientPayloadError(400)).toBe(true);
    expect(isClientPayloadError(413)).toBe(true);
    expect(isClientPayloadError(422)).toBe(true);
    expect(isClientPayloadError(429)).toBe(false);
    expect(isClientPayloadError(500)).toBe(false);

    await expect(
      outboundFetch("http://127.0.0.1:11434/v1/models", {
        timeoutMs: 2000,
        lookupFn: async () => [{ address: "127.0.0.1", family: 4 }],
        fetchImpl: async (_url, init) => {
          expect(init?.redirect).toBe("manual");
          return new Response(null, {
            status: 302,
            headers: { Location: "http://169.254.169.254/latest/meta-data" },
          });
        },
      }),
    ).rejects.toThrow(/redirect/i);
  });

  it("masks API keys strictly without leaking plaintext", () => {
    expect(maskApiKey("")).toBe("");
    expect(maskApiKey("short")).toBe("******");
    const sampleSecret = "plx-demo-key-9876543210abcd";
    const masked = maskApiKey(sampleSecret);
    expect(masked).not.toContain("9876543210");
    expect(masked.endsWith("abcd")).toBe(true);
  });

  it("seeds Faux provider in --dev mode, enforces API key masking, optimistic 412 locking, slot bindings, and 0-byte 204 delete", async () => {
    const app = createApp({
      devMode: true,
      dbPath: ":memory:",
      outboundFetchImpl: async () =>
        new Response(
          JSON.stringify({ data: [{ id: "deepseek-chat" }, { id: "deepseek-reasoner" }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });

    // 1. Bootstrap returns seeded faux-dev provider and 5 slots (including director) in 1 RTT
    const bootRes = await app.request("http://127.0.0.1:3001/api/bootstrap");
    expect(bootRes.status).toBe(200);
    const boot = v.parse(BootstrapResponseSchema, await bootRes.json());
    expect(boot.devMode).toBe(true);
    expect(boot.providers.some((p) => p.kind === "faux")).toBe(true);
    expect(boot.slots).toHaveLength(6);
    const rerankSlot = boot.slots.find((s) => s.slot === "rerank");
    expect(rerankSlot?.providerId).toBeNull();
    const directorSlot = boot.slots.find((s) => s.slot === "director");
    expect(directorSlot?.providerId).toBe(FAUX_PROVIDER_ID);
    expect(directorSlot?.modelId).toBe(FAUX_CHAT_MODEL);

    // 2. Reject creating a provider targeting cloud metadata IP
    const blockedCreate = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "Evil Metadata",
        kind: "openai-compatible",
        baseUrl: "http://169.254.169.254/latest",
        apiKey: "test-key-xyz",
      }),
    });
    expect(blockedCreate.status).toBe(400);
    const blockedErr = v.parse(ApiErrorEnvelopeSchema, await blockedCreate.json());
    expect(blockedErr.error.code).toBe("OUTBOUND_URL_BLOCKED");

    // 2b. IPv6-mapped IPv4 metadata ([::ffff:169.254.169.254] -> [::ffff:a9fe:a9fe]) and link-local ([fe80::1]) must also be blocked
    for (const bypassUrl of [
      "http://[::ffff:169.254.169.254]/latest",
      "http://[::ffff:a9fe:a9fe]/latest",
      "http://[fe80::1]/v1",
    ]) {
      const bypassRes = await app.request("http://127.0.0.1:3001/api/providers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Bypass Metadata Probe",
          kind: "openai-compatible",
          baseUrl: bypassUrl,
          apiKey: "test-key-xyz",
        }),
      });
      expect(bypassRes.status).toBe(400);
      const bypassErr = v.parse(ApiErrorEnvelopeSchema, await bypassRes.json());
      expect(bypassErr.error.code).toBe("OUTBOUND_URL_BLOCKED");
    }

    // 3. Create OpenAI-compatible provider with secret -> returned DTO must mask secret
    const secretVal = "deepseek-demo-secret-11223344";
    const createRes = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "Local DeepSeek Gateway",
        kind: "openai-compatible",
        baseUrl: "http://127.0.0.1:11434/v1",
        apiKey: secretVal,
        defaultModel: "deepseek-chat",
      }),
    });
    expect(createRes.status).toBe(201);
    const rawCreateText = await createRes.text();
    expect(rawCreateText).not.toContain(secretVal);
    const created = v.parse(ProviderProfileDtoSchema, JSON.parse(rawCreateText));
    expect(created.hasApiKey).toBe(true);
    expect(created.apiKeyMask.endsWith("3344")).toBe(true);
    expect(created.version).toBe(1);

    // 4. PATCH preserves secret when apiKey omitted & rejects stale version with 412
    const patchOk = await app.request(
      `http://127.0.0.1:3001/api/providers/${created.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Renamed Gateway",
          expectedVersion: 1,
        }),
      },
    );
    expect(patchOk.status).toBe(200);
    const patched = v.parse(ProviderProfileDtoSchema, await patchOk.json());
    expect(patched.name).toBe("Renamed Gateway");
    expect(patched.hasApiKey).toBe(true);
    expect(patched.version).toBe(2);

    const patchStale = await app.request(
      `http://127.0.0.1:3001/api/providers/${created.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Stale Write",
          expectedVersion: 1,
        }),
      },
    );
    expect(patchStale.status).toBe(412);
    const staleErr = v.parse(ApiErrorEnvelopeSchema, await patchStale.json());
    expect(staleErr.error.code).toBe("CONFLICT_STALE_VERSION");

    // 5. Probe saved provider succeeds and returns discovered model list
    const probeRes = await app.request("http://127.0.0.1:3001/api/providers/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ providerId: created.id }),
    });
    expect(probeRes.status).toBe(200);
    const probeData = v.parse(ProbeProviderResponseSchema, await probeRes.json());
    expect(probeData.ok).toBe(true);
    expect(probeData.models).toContain("deepseek-chat");

    // 6. Bind chat slot -> delete provider returns strict 0-byte 204 and clears slot providerId
    const bindRes = await app.request(
      "http://127.0.0.1:3001/api/providers/slots/chat",
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          modelId: "deepseek-chat",
        }),
      },
    );
    expect(bindRes.status).toBe(200);

    const delRes = await app.request(
      `http://127.0.0.1:3001/api/providers/${created.id}`,
      { method: "DELETE" },
    );
    expect(delRes.status).toBe(204);
    expect(await delRes.text()).toBe("");

    const bootAfter = v.parse(
      BootstrapResponseSchema,
      await (await app.request("http://127.0.0.1:3001/api/bootstrap")).json(),
    );
    const chatSlot = bootAfter.slots.find((s) => s.slot === "chat");
    expect(chatSlot?.providerId).toBeNull();
  });

  it("blocks saved API key exfiltration when probing a cross-origin baseUrl or altered provider kind", async () => {
    const outboundCalls: Array<{ url: string; headers: Headers }> = [];
    const app = createApp({
      devMode: true,
      dbPath: ":memory:",
      outboundFetchImpl: async (url, init) => {
        outboundCalls.push({
          url: String(url),
          headers: new Headers(init?.headers),
        });
        return new Response(JSON.stringify({ data: [{ id: "model-a" }] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    });

    const savedKey = "saved-secret-key-998877";
    const createRes = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "Saved Local Provider",
        kind: "openai-compatible",
        baseUrl: "http://127.0.0.1:11434/v1",
        apiKey: savedKey,
      }),
    });
    expect(createRes.status).toBe(201);
    const created = v.parse(ProviderProfileDtoSchema, await createRes.json());

    // Cross-origin baseUrl without explicit apiKey must be rejected before outbound fetch
    const crossOriginRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          baseUrl: "http://127.0.0.1:19999/v1",
        }),
      },
    );
    expect(crossOriginRes.status).toBe(400);
    const crossOriginErr = v.parse(
      ApiErrorEnvelopeSchema,
      await crossOriginRes.json(),
    );
    expect(crossOriginErr.error.code).toBe("VALIDATION_FAILED");
    expect(outboundCalls).toHaveLength(0);

    // Altered provider kind without explicit apiKey must be rejected before outbound fetch
    const alteredKindRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          kind: "anthropic",
        }),
      },
    );
    expect(alteredKindRes.status).toBe(400);
    const alteredKindErr = v.parse(
      ApiErrorEnvelopeSchema,
      await alteredKindRes.json(),
    );
    expect(alteredKindErr.error.code).toBe("VALIDATION_FAILED");
    expect(outboundCalls).toHaveLength(0);

    // Malformed baseUrl while reusing saved key must also return 400 VALIDATION_FAILED
    const malformedUrlRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          baseUrl: "not-a-valid-url",
        }),
      },
    );
    expect(malformedUrlRes.status).toBe(400);
    const malformedUrlErr = v.parse(
      ApiErrorEnvelopeSchema,
      await malformedUrlRes.json(),
    );
    expect(malformedUrlErr.error.code).toBe("VALIDATION_FAILED");
    expect(outboundCalls).toHaveLength(0);
  });

  it("allows same-origin path tweaks with saved key and cross-origin probes with explicit apiKey", async () => {
    const outboundCalls: Array<{ url: string; headers: Headers }> = [];
    const app = createApp({
      devMode: true,
      dbPath: ":memory:",
      outboundFetchImpl: async (url, init) => {
        outboundCalls.push({
          url: String(url),
          headers: new Headers(init?.headers),
        });
        return new Response(JSON.stringify({ data: [{ id: "model-a" }] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    });

    const savedKey = "saved-secret-key-998877";
    const createRes = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "Saved Local Provider",
        kind: "openai-compatible",
        baseUrl: "http://127.0.0.1:11434/v1",
        apiKey: savedKey,
      }),
    });
    expect(createRes.status).toBe(201);
    const created = v.parse(ProviderProfileDtoSchema, await createRes.json());

    // Same-origin path tweak without apiKey reuses saved key
    const sameOriginRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          baseUrl: "http://127.0.0.1:11434/v2",
        }),
      },
    );
    expect(sameOriginRes.status).toBe(200);
    const sameOriginData = v.parse(
      ProbeProviderResponseSchema,
      await sameOriginRes.json(),
    );
    expect(sameOriginData.ok).toBe(true);
    expect(outboundCalls).toHaveLength(1);
    expect(outboundCalls[0]?.url).toBe("http://127.0.0.1:11434/v2/models");
    expect(outboundCalls[0]?.headers.get("authorization")).toBe(
      `Bearer ${savedKey}`,
    );

    // Explicit new apiKey with different origin succeeds and uses the new key, not saved key
    const newKeyRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          baseUrl: "http://127.0.0.1:19999/v1",
          apiKey: "new-key",
        }),
      },
    );
    expect(newKeyRes.status).toBe(200);
    const newKeyData = v.parse(
      ProbeProviderResponseSchema,
      await newKeyRes.json(),
    );
    expect(newKeyData.ok).toBe(true);
    expect(outboundCalls).toHaveLength(2);
    expect(outboundCalls[1]?.url).toBe("http://127.0.0.1:19999/v1/models");
    expect(outboundCalls[1]?.headers.get("authorization")).toBe("Bearer new-key");
    expect(outboundCalls[1]?.headers.get("authorization")).not.toContain(savedKey);

    // Explicit empty apiKey (keyless local server) with different origin succeeds without sending saved key
    const keylessRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          baseUrl: "http://127.0.0.1:19999/v1",
          apiKey: "",
        }),
      },
    );
    expect(keylessRes.status).toBe(200);
    const keylessData = v.parse(
      ProbeProviderResponseSchema,
      await keylessRes.json(),
    );
    expect(keylessData.ok).toBe(true);
    expect(outboundCalls).toHaveLength(3);
    expect(outboundCalls[2]?.url).toBe("http://127.0.0.1:19999/v1/models");
    expect(outboundCalls[2]?.headers.get("authorization")).toBeNull();

    // Explicit apiKey with cloud metadata URL is still blocked by assertSafeOutboundUrl
    const metadataRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          baseUrl: "http://169.254.169.254/latest",
          apiKey: "new-key",
        }),
      },
    );
    expect(metadataRes.status).toBe(400);
    const metadataErr = v.parse(
      ApiErrorEnvelopeSchema,
      await metadataRes.json(),
    );
    expect(metadataErr.error.code).toBe("OUTBOUND_URL_BLOCKED");
    expect(outboundCalls).toHaveLength(3);
  });

  it("routes http/https proxy traffic through ProxyAgent, rejects socks5/metadata proxy URLs, and keeps metadata blocking active (FIX-13)", async () => {
    const prevProxy = process.env["PARALLAX_OUTBOUND_PROXY"];
    const targetServer = createServer((_req, res) => {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ data: [{ id: "proxied-model" }] }));
    });
    let proxyHits = 0;
    const proxyServer = createServer((clientReq, clientRes) => {
      proxyHits += 1;
      const targetUrl = new URL(clientReq.url ?? "/");
      const upstream = httpRequest(
        {
          hostname: targetUrl.hostname,
          port: targetUrl.port,
          path: `${targetUrl.pathname}${targetUrl.search}`,
          method: clientReq.method,
          headers: clientReq.headers,
        },
        (upstreamRes) => {
          clientRes.writeHead(
            upstreamRes.statusCode ?? 200,
            upstreamRes.headers,
          );
          upstreamRes.pipe(clientRes);
        },
      );
      upstream.on("error", () => {
        clientRes.writeHead(502);
        clientRes.end();
      });
      clientReq.pipe(upstream);
    });

    try {
      await new Promise<void>((resolve) =>
        targetServer.listen(0, "127.0.0.1", () => resolve()),
      );
      await new Promise<void>((resolve) =>
        proxyServer.listen(0, "127.0.0.1", () => resolve()),
      );

      const targetPort = (targetServer.address() as AddressInfo).port;
      const proxyPort = (proxyServer.address() as AddressInfo).port;

      // 1. socks5:// proxy URL is rejected
      process.env["PARALLAX_OUTBOUND_PROXY"] = "socks5://127.0.0.1:1080";
      expect(isOutboundProxyConfigured()).toBe(false);

      // 2. Cloud metadata proxy URL is rejected
      process.env["PARALLAX_OUTBOUND_PROXY"] = "http://169.254.169.254:8080";
      expect(isOutboundProxyConfigured()).toBe(false);

      // 3. Valid http proxy routes when useOutboundProxy: true and bypasses when false
      process.env["PARALLAX_OUTBOUND_PROXY"] = `http://127.0.0.1:${String(proxyPort)}`;
      expect(isOutboundProxyConfigured()).toBe(true);

      const proxiedRes = await outboundFetch(
        `http://127.0.0.1:${String(targetPort)}/v1/models`,
        { useOutboundProxy: true },
      );
      expect(proxiedRes.status).toBe(200);
      expect(proxyHits).toBe(1);

      const directRes = await outboundFetch(
        `http://127.0.0.1:${String(targetPort)}/v1/models`,
        { useOutboundProxy: false },
      );
      expect(directRes.status).toBe(200);
      expect(proxyHits).toBe(1);

      // 4. Enabling proxy MUST NOT bypass cloud metadata SSRF blocking
      await expect(
        outboundFetch("http://169.254.169.254/latest/meta-data", {
          useOutboundProxy: true,
        }),
      ).rejects.toMatchObject({
        status: 400,
        code: "OUTBOUND_URL_BLOCKED",
      });
      expect(proxyHits).toBe(1);
    } finally {
      if (prevProxy === undefined) {
        delete process.env["PARALLAX_OUTBOUND_PROXY"];
      } else {
        process.env["PARALLAX_OUTBOUND_PROXY"] = prevProxy;
      }
      await closeOutboundProxyAgents();
      await new Promise<void>((resolve) => targetServer.close(() => resolve()));
      await new Promise<void>((resolve) => proxyServer.close(() => resolve()));
    }
  });

  it("cancels non-2xx response bodies, enforces 1 MiB cap on /probe JSON, and warns once on invalid PARALLAX_OUTBOUND_PROXY without leaking credentials (R3-N4)", async () => {
    // 1. /probe cancels non-2xx response body to avoid connection leaks
    let probeErrorBodyCanceled = false;
    const errorStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode("upstream error body"));
      },
      cancel() {
        probeErrorBodyCanceled = true;
      },
    });
    const appErrorBody = createApp({
      devMode: true,
      dbPath: ":memory:",
      lookupFn: async () => [{ address: "127.0.0.1", family: 4 }],
      outboundFetchImpl: async () => new Response(errorStream, { status: 503 }),
    });
    const errProbeRes = await appErrorBody.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kind: "openai-compatible",
          baseUrl: "http://127.0.0.1:11434/v1",
        }),
      },
    );
    expect(errProbeRes.status).toBe(200);
    const errProbeData = v.parse(
      ProbeProviderResponseSchema,
      await errProbeRes.json(),
    );
    expect(errProbeData.ok).toBe(false);
    expect(probeErrorBodyCanceled).toBe(true);

    // 2. /probe enforces 1 MiB response cap and cancels oversized stream early
    let oversizedChunksSent = 0;
    let oversizedCanceled = false;
    const hugeProbeStream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (oversizedChunksSent < 10) {
          oversizedChunksSent += 1;
          controller.enqueue(new Uint8Array(256 * 1024).fill(0x20));
          return;
        }
        controller.close();
      },
      cancel() {
        oversizedCanceled = true;
      },
    });
    const appHugeProbe = createApp({
      devMode: true,
      dbPath: ":memory:",
      lookupFn: async () => [{ address: "127.0.0.1", family: 4 }],
      outboundFetchImpl: async () =>
        new Response(hugeProbeStream, {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
    });
    const hugeProbeRes = await appHugeProbe.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kind: "openai-compatible",
          baseUrl: "http://127.0.0.1:11434/v1",
        }),
      },
    );
    expect(hugeProbeRes.status).toBe(200);
    const hugeProbeData = v.parse(
      ProbeProviderResponseSchema,
      await hugeProbeRes.json(),
    );
    expect(hugeProbeData.ok).toBe(false);
    expect(oversizedCanceled).toBe(true);
    expect(oversizedChunksSent).toBeLessThan(10);

    // 3. requestEmbedding cancels non-2xx response body
    let embedErrorBodyCanceled = false;
    const embedErrorStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new TextEncoder().encode("bad gateway"));
      },
      cancel() {
        embedErrorBodyCanceled = true;
      },
    });
    const embedOut = await requestEmbedding(
      "测试向量取消体",
      {
        provider: {
          id: "prov_embed_cancel",
          name: "Embed Cancel",
          kind: "openai-compatible",
          baseUrl: "https://api.example.test/v1",
          apiKey: "sk-test",
          defaultModel: "embed-test",
          useOutboundProxy: false,
          isBuiltin: false,
        },
        modelId: "embed-test",
      },
      {
        lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
        fetchImpl: async () => new Response(embedErrorStream, { status: 502 }),
      },
    );
    expect(embedOut).toBeNull();
    expect(embedErrorBodyCanceled).toBe(true);

    // 4. Invalid PARALLAX_OUTBOUND_PROXY logs warning once to stderr without printing credentials
    const prevProxy = process.env["PARALLAX_OUTBOUND_PROXY"];
    const stderrChunks: string[] = [];
    const stderrSpy = vi
      .spyOn(process.stderr, "write")
      .mockImplementation((chunk: string | Uint8Array) => {
        stderrChunks.push(
          typeof chunk === "string"
            ? chunk
            : new TextDecoder().decode(chunk),
        );
        return true;
      });
    try {
      process.env["PARALLAX_OUTBOUND_PROXY"] =
        "socks5://alice:top-secret-pass-9988@127.0.0.1:1080";
      expect(getConfiguredOutboundProxyUrl()).toBeNull();
      expect(getConfiguredOutboundProxyUrl()).toBeNull();
      const joined = stderrChunks.join("");
      expect(joined).toContain("ignoring invalid PARALLAX_OUTBOUND_PROXY");
      expect(joined).not.toContain("top-secret-pass-9988");
      expect(stderrChunks).toHaveLength(1);
    } finally {
      stderrSpy.mockRestore();
      if (prevProxy === undefined) {
        delete process.env["PARALLAX_OUTBOUND_PROXY"];
      } else {
        process.env["PARALLAX_OUTBOUND_PROXY"] = prevProxy;
      }
    }
  });

  it("Slice 4A: preserves 405 client payload classification, performs two-stage POST probe fallback on 404/405/501, adds Google pageSize=100, and enforces slot capabilities", async () => {
    // 405 MUST stay classified as a client payload error for inference fault attribution
    expect(isClientPayloadError(405)).toBe(true);

    const calls: Array<{ url: string; method: string; body: string | null }> = [];
    let stage2Status = 200;
    const app = createApp({
      devMode: false,
      dbPath: ":memory:",
      lookupFn: async () => [{ address: "104.16.1.1", family: 4 }],
      outboundFetchImpl: async (input, init) => {
        const url = String(input);
        const method = init?.method ?? "GET";
        const body = typeof init?.body === "string" ? init.body : null;
        calls.push({ url, method, body });

        if (url.includes("generativelanguage.googleapis.com")) {
          return new Response(
            JSON.stringify({ models: [{ name: "models/gemini-4-pro-preview" }] }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (method === "GET" && url.endsWith("/models")) {
          const status = url.includes("status-404")
            ? 404
            : url.includes("status-501")
              ? 501
              : 405;
          return new Response("method not allowed", { status });
        }
        return new Response(
          stage2Status === 200
            ? JSON.stringify({ data: [{ embedding: [0.1, 0.2] }] })
            : "unauthorized",
          { status: stage2Status, headers: { "Content-Type": "application/json" } },
        );
      },
    });

    // 1. CF Workers AI style: GET /models -> 405 falls back to POST /embeddings -> 200
    const cfEmbedOk = await app.request("http://127.0.0.1:3001/api/providers/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kind: "openai-compatible",
        baseUrl: "https://api.cloudflare.com/client/v4/accounts/demo/ai/v1",
        apiKey: "cf-token",
        modelId: "@cf/baai/bge-m3",
      }),
    });
    expect(cfEmbedOk.status).toBe(200);
    const cfEmbedOkDto = v.parse(ProbeProviderResponseSchema, await cfEmbedOk.json());
    expect(cfEmbedOkDto.ok).toBe(true);
    expect(cfEmbedOkDto.models).toEqual(["@cf/baai/bge-m3"]);
    expect(calls.at(-1)?.method).toBe("POST");
    expect(calls.at(-1)?.url).toBe(
      "https://api.cloudflare.com/client/v4/accounts/demo/ai/v1/embeddings",
    );
    expect(JSON.parse(calls.at(-1)!.body!)).toEqual({
      model: "@cf/baai/bge-m3",
      input: "ping",
    });

    // 2. Stage-2 POST /embeddings -> 401 accurately reports auth failure
    stage2Status = 401;
    const cfEmbed401 = await app.request("http://127.0.0.1:3001/api/providers/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kind: "openai-compatible",
        baseUrl: "https://api.cloudflare.com/client/v4/accounts/demo/ai/v1",
        apiKey: "bad-token",
        modelId: "@cf/baai/bge-m3",
        probeKind: "embedding",
      }),
    });
    const cfEmbed401Dto = v.parse(
      ProbeProviderResponseSchema,
      await cfEmbed401.json(),
    );
    expect(cfEmbed401Dto.ok).toBe(false);
    expect(cfEmbed401Dto.statusCode).toBe(401);
    expect(cfEmbed401Dto.detail).toContain("鉴权失败");

    // 3. GET /models -> 404 + chat model falls back to minimal POST /chat/completions (max_tokens: 1)
    stage2Status = 200;
    const chatFallback = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kind: "openai-compatible",
          baseUrl: "https://status-404.example.test/v1",
          apiKey: "key",
          modelId: "deepseek-chat",
        }),
      },
    );
    const chatFallbackDto = v.parse(
      ProbeProviderResponseSchema,
      await chatFallback.json(),
    );
    expect(chatFallbackDto.ok).toBe(true);
    expect(calls.at(-1)?.url).toBe(
      "https://status-404.example.test/v1/chat/completions",
    );
    expect(JSON.parse(calls.at(-1)!.body!)).toMatchObject({
      model: "deepseek-chat",
      max_tokens: 1,
      stream: false,
    });

    // 4. GET /models -> 501 without modelId returns helpful error without POST
    const callsBeforeNoModel = calls.length;
    const noModelRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kind: "openai-compatible",
          baseUrl: "https://status-501.example.test/v1",
        }),
      },
    );
    const noModelDto = v.parse(ProbeProviderResponseSchema, await noModelRes.json());
    expect(noModelDto.ok).toBe(false);
    expect(calls.length).toBe(callsBeforeNoModel + 1);

    // 5. Google GET /models includes pageSize=100
    const googleProbe = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kind: "google",
          baseUrl: "https://generativelanguage.googleapis.com/v1beta",
          apiKey: "gm-key",
        }),
      },
    );
    const googleProbeDto = v.parse(
      ProbeProviderResponseSchema,
      await googleProbe.json(),
    );
    expect(googleProbeDto.ok).toBe(true);
    expect(calls.at(-1)?.url).toBe(
      "https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
    );

    // 6. Clearing slot provider to null clears modelId; anthropic cannot bind embedding slot
    const antRes = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "Claude",
        kind: "anthropic",
        baseUrl: "https://api.anthropic.com",
        apiKey: "ant-key",
        defaultModel: "claude-haiku-4-5",
      }),
    });
    const ant = v.parse(ProviderProfileDtoSchema, await antRes.json());
    const badBind = await app.request(
      "http://127.0.0.1:3001/api/providers/slots/embedding",
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: ant.id,
          modelId: "claude-haiku-4-5",
        }),
      },
    );
    expect(badBind.status).toBe(400);
    expect(v.parse(ApiErrorEnvelopeSchema, await badBind.json()).error.code).toBe(
      "UNSUPPORTED_PROVIDER_SLOT",
    );

    const clearBind = await app.request(
      "http://127.0.0.1:3001/api/providers/slots/chat",
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: null,
          modelId: "stale-model-id",
        }),
      },
    );
    expect(clearBind.status).toBe(200);
    const clearedSlot = (await clearBind.json()) as {
      providerId: string | null;
      modelId: string;
    };
    expect(clearedSlot.providerId).toBeNull();
    expect(clearedSlot.modelId).toBe("");

    // 7. Saved provider without explicit modelId reuses defaultModel and infers embedding from bound slot
    const cfSavedRes = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "CF Saved Vector",
        kind: "openai-compatible",
        baseUrl: "https://api.cloudflare.com/client/v4/accounts/demo/ai/v1",
        apiKey: "cf-saved-key",
        defaultModel: "custom-vector-v2",
      }),
    });
    const cfSaved = v.parse(ProviderProfileDtoSchema, await cfSavedRes.json());
    await app.request("http://127.0.0.1:3001/api/providers/slots/embedding", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        providerId: cfSaved.id,
        modelId: "custom-vector-v2",
      }),
    });
    const savedProbeRes = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ providerId: cfSaved.id }),
      },
    );
    const savedProbeDto = v.parse(
      ProbeProviderResponseSchema,
      await savedProbeRes.json(),
    );
    expect(savedProbeDto.ok).toBe(true);
    expect(calls.at(-1)?.url).toBe(
      "https://api.cloudflare.com/client/v4/accounts/demo/ai/v1/embeddings",
    );
    expect(JSON.parse(calls.at(-1)!.body!)).toEqual({
      model: "custom-vector-v2",
      input: "ping",
    });
  });

  it("resolves director slot with smooth fallback to chat, seeds faux director in --dev, and treats director as chat during fallback probe", async () => {
    const db = openDatabase(":memory:");
    closers.push(() => closeDatabase(db));
    runMigrations(db);
    ensureProviderBaseline(db, false);

    // Neither bound -> null
    expect(resolveDirectorProvider(db)).toBeNull();

    const chatProv = await createProvider(
      { db, lookupFn: async () => [{ address: "127.0.0.1", family: 4 }] },
      {
        name: "Chat Provider",
        kind: "openai-compatible",
        baseUrl: "http://127.0.0.1:11434/v1",
        apiKey: "chat-key",
        defaultModel: "deepseek-chat",
        useOutboundProxy: false,
      },
    );
    const dirProv = await createProvider(
      { db, lookupFn: async () => [{ address: "93.184.216.34", family: 4 }] },
      {
        name: "Director Provider",
        kind: "anthropic",
        baseUrl: "https://api.anthropic.com",
        apiKey: "dir-key",
        defaultModel: "claude-haiku-4-5",
        useOutboundProxy: false,
      },
    );

    // Only chat bound -> resolveDirectorProvider falls back to chat
    bindSlot(db, "chat", { providerId: chatProv.id, modelId: "deepseek-chat" });
    const fallback = resolveDirectorProvider(db);
    expect(fallback?.provider.id).toBe(chatProv.id);
    expect(fallback?.modelId).toBe("deepseek-chat");

    // Explicit director binding takes precedence (empty modelId uses defaultModel)
    bindSlot(db, "director", { providerId: dirProv.id, modelId: "" });
    const explicitDefault = resolveDirectorProvider(db);
    expect(explicitDefault?.provider.id).toBe(dirProv.id);
    expect(explicitDefault?.modelId).toBe("claude-haiku-4-5");

    bindSlot(db, "director", {
      providerId: dirProv.id,
      modelId: "claude-sonnet-4-5",
    });
    const explicitModel = resolveDirectorProvider(db);
    expect(explicitModel?.provider.id).toBe(dirProv.id);
    expect(explicitModel?.modelId).toBe("claude-sonnet-4-5");

    // Clearing director slot falls back to chat again
    bindSlot(db, "director", { providerId: null, modelId: "ignored" });
    expect(resolveDirectorProvider(db)?.provider.id).toBe(chatProv.id);

    // Deleting provider bound to director sets provider_id=NULL and falls back to chat
    bindSlot(db, "director", { providerId: dirProv.id, modelId: "claude-haiku-4-5" });
    deleteProvider(db, dirProv.id);
    expect(resolveDirectorProvider(db)?.provider.id).toBe(chatProv.id);

    // Fallback probe treats director-bound providers as text/chat endpoints (both director-only and director+embedding)
    const probeUrls: string[] = [];
    const app = createApp({
      devMode: false,
      dbPath: ":memory:",
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      outboundFetchImpl: async (input, init) => {
        const url = typeof input === "string" ? input : input.toString();
        probeUrls.push(`${init?.method ?? "GET"} ${url}`);
        if ((init?.method ?? "GET") === "GET") {
          return new Response("not supported", { status: 404 });
        }
        return new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      },
    });

    const createdRes = await app.request("http://127.0.0.1:3001/api/providers", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "Director Gateway",
        kind: "openai-compatible",
        baseUrl: "https://director-only.example.test/v1",
        apiKey: "dir-secret",
        defaultModel: "custom-model-v1",
      }),
    });
    const created = v.parse(ProviderProfileDtoSchema, await createdRes.json());

    // Director-only binding probes /chat/completions
    const bindDirOnly = await app.request(
      "http://127.0.0.1:3001/api/providers/slots/director",
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          modelId: "custom-model-v1",
        }),
      },
    );
    expect(bindDirOnly.status).toBe(200);

    const probeDirOnly = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ providerId: created.id }),
      },
    );
    expect(v.parse(ProbeProviderResponseSchema, await probeDirOnly.json()).ok).toBe(
      true,
    );
    expect(probeUrls.at(-1)).toBe(
      "POST https://director-only.example.test/v1/chat/completions",
    );

    // Also binding embedding keeps fallback probe on /chat/completions because director counts as a text slot
    const bindEmbedAlso = await app.request(
      "http://127.0.0.1:3001/api/providers/slots/embedding",
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          providerId: created.id,
          modelId: "custom-model-v1",
        }),
      },
    );
    expect(bindEmbedAlso.status).toBe(200);

    const probeBoth = await app.request(
      "http://127.0.0.1:3001/api/providers/probe",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ providerId: created.id }),
      },
    );
    expect(v.parse(ProbeProviderResponseSchema, await probeBoth.json()).ok).toBe(
      true,
    );
    expect(probeUrls.at(-1)).toBe(
      "POST https://director-only.example.test/v1/chat/completions",
    );
  });

  it("clears stale builtin faux slot bindings when starting with devMode=false while preserving real providers", async () => {
    const db = openDatabase(":memory:");
    closers.push(() => closeDatabase(db));
    runMigrations(db);
    ensureProviderBaseline(db, true);

    const chatProv = await createProvider(
      { db, lookupFn: async () => [{ address: "93.184.216.34", family: 4 }] },
      {
        name: "Real Chat",
        kind: "openai-compatible",
        baseUrl: "https://real-chat.example.test/v1",
        apiKey: "sk-real-chat",
        defaultModel: "real-chat-v1",
        useOutboundProxy: false,
      },
    );
    bindSlot(db, "chat", { providerId: chatProv.id, modelId: "real-chat-v1" });

    // Before non-dev cleanup, director is still bound to builtin faux
    expect(resolveDirectorProvider(db)?.provider.id).toBe(FAUX_PROVIDER_ID);

    // Booting in non-dev mode clears stale prov_faux_dev bindings while keeping real providers intact
    ensureProviderBaseline(db, false);
    const nonDevSlots = new Map(listSlots(db).map((s) => [s.slot, s]));
    expect(nonDevSlots.get("chat")?.providerId).toBe(chatProv.id);
    expect(nonDevSlots.get("director")?.providerId).toBeNull();
    expect(nonDevSlots.get("director")?.modelId).toBe("");
    expect(nonDevSlots.get("memory")?.providerId).toBeNull();
    expect(nonDevSlots.get("embedding")?.providerId).toBeNull();
    expect(nonDevSlots.get("image")?.providerId).toBeNull();
    // With stale faux director cleared, resolveDirectorProvider smoothly falls back to real chat
    expect(resolveDirectorProvider(db)?.provider.id).toBe(chatProv.id);

    // Re-launching with --dev re-seeds ONLY unbound slots without overriding real chat
    ensureProviderBaseline(db, true);
    const devSlots = new Map(listSlots(db).map((s) => [s.slot, s]));
    expect(devSlots.get("chat")?.providerId).toBe(chatProv.id);
    expect(devSlots.get("director")?.providerId).toBe(FAUX_PROVIDER_ID);
  });
});
