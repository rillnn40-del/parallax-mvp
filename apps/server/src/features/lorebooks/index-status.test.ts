import type { LorebookIndexStatusResponse } from "@parallax/shared";
import { afterEach, describe, expect, it } from "vitest";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { MIGRATIONS, runMigrations } from "../../db/migrations.ts";
import type { ResolvedSlotProvider } from "../memory/embeddings.ts";
import type { ProviderSecretRecord } from "../providers/service.ts";
import {
  createLorebookIndexTracker,
  upgradeLorebookIndexTrigger,
} from "./index-status.ts";
import { createLorebookIndexWarmer } from "./index-store.ts";
import { createLorebookRoutes } from "./routes.ts";

const openDbs: SqliteDb[] = [];

function setupDb(): SqliteDb {
  const db = openDatabase(":memory:");
  runMigrations(db, MIGRATIONS);
  openDbs.push(db);
  return db;
}

function makeEmbeddingSlot(): ResolvedSlotProvider {
  const provider: ProviderSecretRecord = {
    id: "prov_embed",
    name: "Local Embed",
    kind: "openai-compatible",
    baseUrl: "https://embed.example.invalid/v1",
    apiKey: "secret-key-never-leak",
    defaultModel: "embed-test",
    useOutboundProxy: false,
    isBuiltin: false,
  };
  return {
    provider,
    modelId: "embed-test",
  };
}

function makeStWorldInfo(count: number) {
  const entries: Record<
    string,
    {
      readonly uid: number;
      readonly comment: string;
      readonly key: readonly string[];
      readonly content: string;
      readonly disable: boolean;
      readonly constant: boolean;
      readonly order: number;
    }
  > = {};
  for (let i = 0; i < count; i += 1) {
    entries[String(i)] = {
      uid: i,
      comment: `条目 ${String(i + 1)}`,
      key: [`key_${String(i + 1)}`],
      content: `这是第 ${String(i + 1)} 条世界观设定正文。`,
      disable: false,
      constant: false,
      order: i * 10,
    };
  }
  return { entries };
}

function createDeferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

afterEach(() => {
  while (openDbs.length > 0) {
    const db = openDbs.pop();
    if (db) {
      closeDatabase(db);
    }
  }
});

describe("lorebook index status tracker", () => {
  it("sanitizes titles and error codes, clamps progress, prioritizes triggers, and prunes stale terminal jobs", () => {
    expect(upgradeLorebookIndexTrigger("background", "import")).toBe("import");
    expect(upgradeLorebookIndexTrigger("import", "background")).toBe("import");
    expect(upgradeLorebookIndexTrigger("import", "manual")).toBe("manual");

    const tracker = createLorebookIndexTracker();
    const id1 = tracker.begin({
      lorebookId: "lb_1",
      bookName: "  南城\n手札  ",
      kind: "enrich",
      trigger: "manual",
      phase: "enriching",
      nowMs: 1_000,
    });
    tracker.update(id1, {
      done: 99,
      total: 10,
      currentTitle: "  钟楼\t书店 ",
      nowMs: 1_200,
    });
    expect(tracker.snapshot(1_200)[0]).toMatchObject({
      jobId: id1,
      bookName: "南城 手札",
      done: 10,
      total: 10,
      currentTitle: "钟楼 书店",
    });

    tracker.fail(id1, "UPSTREAM_502 https://secret.example?k=abc", 1_500);
    const afterFail = tracker.snapshot(1_500);
    expect(afterFail[0]?.phase).toBe("failed");
    expect(afterFail[0]?.errorCode).not.toContain(" ");
    expect(afterFail[0]?.errorCode).not.toContain("?");
    expect(afterFail[0]?.errorCode).not.toContain(":");

    // Active job always sorts ahead of recently completed/failed jobs.
    const id2 = tracker.begin({
      lorebookId: "lb_2",
      bookName: "活跃世界书",
      kind: "vector",
      trigger: "import",
      phase: "embedding",
      nowMs: 2_000,
    });
    const ordered = tracker.snapshot(2_000);
    expect(ordered.map((j) => j.jobId)).toEqual([id2, id1]);

    // Expired terminal entry (> 60s) is pruned while active job remains.
    const pruned = tracker.snapshot(65_000);
    expect(pruned.map((j) => j.jobId)).toEqual([id2]);
  });
});

describe("lorebook index-status route & warmer batch progress", () => {
  it("tracks import batch embedding progress via GET /index-status and clears entries on delete", async () => {
    const db = setupDb();
    const firstBatchGate = createDeferred<void>();
    let batchCalls = 0;

    const warmer = createLorebookIndexWarmer({
      db,
      resolveEmbeddingProvider: () => makeEmbeddingSlot(),
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async (_url, init) => {
        batchCalls += 1;
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          readonly input: readonly string[];
        };
        if (batchCalls === 1) {
          await firstBatchGate.promise;
        }
        return new Response(
          JSON.stringify({
            model: "embed-test",
            data: body.input.map((_text, index) => ({
              index,
              embedding: [0.5, 0.5, 0.5, 0.5],
            })),
          }),
          {
            status: 200,
            headers: { "content-type": "application/json" },
          },
        );
      },
    });

    const app = createLorebookRoutes({
      db,
      reindexLorebook: (id, signal) =>
        warmer.runSerializedReindex(id, signal, "manual"),
      onLorebookChanged: (id, trigger) => warmer.enqueue(id, trigger),
      onLorebookDeleted: (id) => warmer.clearLorebook(id),
      getIndexStatus: () => warmer.getIndexStatus(),
    });

    // Empty idle snapshot is served directly (never intercepted by GET /:id).
    const idleRes = await app.request("/index-status");
    expect(idleRes.status).toBe(200);
    const idleBody = (await idleRes.json()) as LorebookIndexStatusResponse;
    expect(idleBody.jobs).toEqual([]);

    // Import 18 entries (> EMBEDDING_BATCH_SIZE=16) so 2 embedding batches run.
    const importRes = await app.request("/import?name=ImportBook", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(makeStWorldInfo(18)),
    });
    expect(importRes.status).toBe(201);
    const imported = (await importRes.json()) as { readonly id: string };

    // Wait briefly until first embedding batch pauses at the gate.
    for (let i = 0; i < 40 && batchCalls === 0; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    expect(batchCalls).toBe(1);

    const midRes = await app.request("/index-status");
    expect(midRes.status).toBe(200);
    const midBody = (await midRes.json()) as LorebookIndexStatusResponse;
    expect(midBody.jobs).toHaveLength(1);
    expect(midBody.jobs[0]).toMatchObject({
      lorebookId: imported.id,
      bookName: "ImportBook",
      kind: "vector",
      trigger: "import",
      phase: "embedding",
      done: 0,
      total: 18,
    });

    // Release gate and wait for completion snapshot.
    firstBatchGate.resolve();
    let doneBody: LorebookIndexStatusResponse = midBody;
    for (let i = 0; i < 60; i += 1) {
      const res = await app.request("/index-status");
      doneBody = (await res.json()) as LorebookIndexStatusResponse;
      if (doneBody.jobs[0]?.phase === "completed") {
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    expect(batchCalls).toBe(2);
    expect(doneBody.jobs[0]).toMatchObject({
      lorebookId: imported.id,
      trigger: "import",
      phase: "completed",
      done: 18,
      total: 18,
      embedded: 18,
      failed: 0,
      hasEmbeddingModel: true,
    });

    // Deleting the lorebook clears its tracked status entries.
    const delRes = await app.request(`/${imported.id}`, { method: "DELETE" });
    expect(delRes.status).toBe(204);
    const afterDelRes = await app.request("/index-status");
    const afterDelBody = (await afterDelRes.json()) as LorebookIndexStatusResponse;
    expect(afterDelBody.jobs).toEqual([]);
  });

  it("queues tracked manual enrich behind an in-flight vector pass and reports phase transitions", async () => {
    const db = setupDb();
    const vectorGate = createDeferred<void>();
    const enrichGate = createDeferred<void>();

    const warmer = createLorebookIndexWarmer({
      db,
      resolveEmbeddingProvider: () => makeEmbeddingSlot(),
      lookupFn: async () => [{ address: "93.184.216.34", family: 4 }],
      fetchImpl: async (_url, init) => {
        await vectorGate.promise;
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          readonly input: readonly string[];
        };
        return new Response(
          JSON.stringify({
            model: "embed-test",
            data: body.input.map((_t, index) => ({ index, embedding: [1, 0, 0, 0] })),
          }),
          { status: 200, headers: { "content-type": "application/json" } },
        );
      },
    });

    const app = createLorebookRoutes({
      db,
      onLorebookChanged: (id, trigger) => warmer.enqueue(id, trigger),
      getIndexStatus: () => warmer.getIndexStatus(),
    });
    const importRes = await app.request("/import?name=QueuedBook", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(makeStWorldInfo(2)),
    });
    const imported = (await importRes.json()) as { readonly id: string };

    const enrichPromise = warmer.runExclusive(
      imported.id,
      "lore-enrich",
      async (_signal, report) => {
        report.update({
          phase: "enriching",
          done: 1,
          total: 2,
          currentTitle: "条目 1",
        });
        await enrichGate.promise;
        report.update({ phase: "embedding", done: 2, total: 2, currentTitle: null });
        report.complete({
          total: 2,
          enriched: 2,
          embedded: 2,
          reused: 0,
          failed: 0,
          hasEmbeddingModel: true,
        });
        return "ok";
      },
      undefined,
      { kind: "enrich", trigger: "manual" },
    );

    const queuedJob = warmer
      .getIndexStatus()
      .find((job) => job.kind === "enrich");
    expect(queuedJob?.phase).toBe("queued");

    vectorGate.resolve();
    for (let i = 0; i < 40; i += 1) {
      const current = warmer
        .getIndexStatus()
        .find((job) => job.kind === "enrich");
      if (current?.phase === "enriching") {
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
    expect(
      warmer.getIndexStatus().find((job) => job.kind === "enrich"),
    ).toMatchObject({
      phase: "enriching",
      done: 1,
      total: 2,
      currentTitle: "条目 1",
    });

    enrichGate.resolve();
    expect(await enrichPromise).toBe("ok");
    expect(
      warmer.getIndexStatus().find((job) => job.kind === "enrich"),
    ).toMatchObject({
      phase: "completed",
      enriched: 2,
      embedded: 2,
      failed: 0,
    });
  });
});
