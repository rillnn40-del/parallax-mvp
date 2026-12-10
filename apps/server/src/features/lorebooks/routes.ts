import {
  CreateLorebookEntryInputSchema,
  CreateLorebookInputSchema,
  type LorebookIndexJobStatus,
  type LorebookIndexJobTrigger,
  type LorebookReindexResponse,
  UpdateLorebookEntryInputSchema,
  UpdateLorebookInputSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import { bodyLimit } from "hono/body-limit";
import * as v from "valibot";
import type { SqliteDb } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import {
  MULTIPART_ENVELOPE_HEADROOM_BYTES,
  buildContentDisposition,
  readRequestBytesWithLimit,
} from "../../lib/http-transfer.ts";
import { jsonValidator } from "../../lib/validate.ts";
import { type LorebookIndexDeps, reindexLorebook } from "./index-store.ts";
import {
  MAX_LOREBOOK_IMPORT_BYTES,
  createLorebook,
  createLorebookEntry,
  deleteLorebook,
  deleteLorebookEntry,
  exportLorebookJson,
  getLorebookById,
  importLorebookBuffer,
  listLorebooks,
  updateLorebook,
  updateLorebookEntry,
} from "./service.ts";

export interface LorebookEnrichIndexResponse {
  readonly lorebookId: string;
  readonly total: number;
  readonly enriched: number;
  readonly reused: number;
  readonly failed: number;
  readonly embedded: number;
  readonly indexModel: string | null;
  readonly embeddingModel: string | null;
  readonly serverNowMs: number;
}

const EnrichLorebookIndexBodySchema = v.strictObject({
  force: v.optional(v.boolean()),
  includeEmbeddings: v.optional(v.boolean()),
});

export interface LorebookRouteDeps {
  readonly db: SqliteDb;
  readonly indexDeps?: LorebookIndexDeps;
  readonly reindexLorebook?: (
    lorebookId: string,
    signal?: AbortSignal,
  ) => Promise<LorebookReindexResponse>;
  readonly enrichLorebookIndex?: (
    lorebookId: string,
    options: {
      readonly force?: boolean;
      readonly includeEmbeddings?: boolean;
    },
    signal?: AbortSignal,
  ) => Promise<LorebookEnrichIndexResponse>;
  readonly onLorebookChanged?: (
    lorebookId: string,
    trigger?: LorebookIndexJobTrigger,
  ) => void;
  readonly onLorebookDeleted?: (lorebookId: string) => void;
  readonly getIndexStatus?: () => readonly LorebookIndexJobStatus[];
}

const LOREBOOK_TOO_LARGE_MSG =
  "Lorebook file exceeds the 5 MiB maximum size limit.";

function readOptionalTrimmed(raw: string | undefined): string | undefined {
  if (raw === undefined) {
    return undefined;
  }
  const trimmed = raw.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

export function createLorebookRoutes(deps: LorebookRouteDeps) {
  const importBodyLimit = bodyLimit({
    maxSize: MAX_LOREBOOK_IMPORT_BYTES + MULTIPART_ENVELOPE_HEADROOM_BYTES,
    onError: () => {
      throw new AppError(413, "PAYLOAD_TOO_LARGE", LOREBOOK_TOO_LARGE_MSG);
    },
  });

  return new Hono()
    .get("/", (c) => {
      const characterId = readOptionalTrimmed(c.req.query("characterId"));
      return c.json(
        {
          lorebooks: listLorebooks(deps.db, characterId),
          serverNowMs: Date.now(),
        },
        200,
      );
    })
    .post("/", jsonValidator(CreateLorebookInputSchema), (c) => {
      const input = c.req.valid("json");
      const created = createLorebook(deps.db, input);
      return c.json(created, 201);
    })
    .post("/import", importBodyLimit, async (c) => {
      const contentType = (c.req.header("content-type") ?? "").toLowerCase();
      const queryCharacterId = readOptionalTrimmed(c.req.query("characterId"));
      const queryName = readOptionalTrimmed(c.req.query("name"));

      if (contentType.includes("multipart/form-data")) {
        const contentLengthHeader = c.req.header("content-length");
        if (contentLengthHeader !== null) {
          const parsedLength = Number(contentLengthHeader);
          if (
            Number.isFinite(parsedLength) &&
            parsedLength >
              MAX_LOREBOOK_IMPORT_BYTES + MULTIPART_ENVELOPE_HEADROOM_BYTES
          ) {
            throw new AppError(
              413,
              "PAYLOAD_TOO_LARGE",
              LOREBOOK_TOO_LARGE_MSG,
            );
          }
        }

        let formData: FormData;
        try {
          formData = await c.req.raw.formData();
        } catch {
          throw new AppError(
            400,
            "INVALID_MULTIPART",
            "Failed to parse multipart form upload.",
          );
        }

        const fileEntry = formData.get("file");
        if (
          typeof fileEntry !== "object" ||
          fileEntry === null ||
          !("arrayBuffer" in fileEntry)
        ) {
          throw new AppError(
            400,
            "MISSING_FILE",
            "Multipart form upload must include a 'file' field.",
          );
        }

        if (fileEntry.size > MAX_LOREBOOK_IMPORT_BYTES) {
          throw new AppError(413, "PAYLOAD_TOO_LARGE", LOREBOOK_TOO_LARGE_MSG);
        }

        const rawCharField = formData.get("characterId");
        const rawNameField = formData.get("name");
        const characterId =
          typeof rawCharField === "string"
            ? readOptionalTrimmed(rawCharField)
            : queryCharacterId;
        const nameOverride =
          typeof rawNameField === "string"
            ? readOptionalTrimmed(rawNameField)
            : queryName;
        const filename =
          "name" in fileEntry && typeof fileEntry.name === "string"
            ? fileEntry.name
            : undefined;

        const buffer = new Uint8Array(await fileEntry.arrayBuffer());
        const imported = importLorebookBuffer(deps.db, {
          buffer,
          filename,
          nameOverride,
          characterId: characterId ?? null,
        });
        deps.onLorebookChanged?.(imported.id, "import");
        return c.json(imported, 201);
      }

      if (
        contentType === "" ||
        contentType.includes("application/json") ||
        contentType.includes("text/json") ||
        contentType.includes("application/octet-stream")
      ) {
        const buffer = await readRequestBytesWithLimit(
          c.req.raw,
          MAX_LOREBOOK_IMPORT_BYTES,
          LOREBOOK_TOO_LARGE_MSG,
        );
        const imported = importLorebookBuffer(deps.db, {
          buffer,
          nameOverride: queryName,
          characterId: queryCharacterId ?? null,
        });
        deps.onLorebookChanged?.(imported.id, "import");
        return c.json(imported, 201);
      }

      throw new AppError(
        415,
        "UNSUPPORTED_MEDIA_TYPE",
        "Lorebook import expects multipart/form-data or application/json.",
      );
    })
    .get("/index-status", (c) => {
      return c.json(
        {
          jobs: [...(deps.getIndexStatus?.() ?? [])],
          serverNowMs: Date.now(),
        },
        200,
      );
    })
    .get("/:id", (c) => {
      const lorebook = getLorebookById(deps.db, c.req.param("id"));
      if (!lorebook) {
        throw new AppError(404, "LOREBOOK_NOT_FOUND", "Lorebook not found.");
      }
      return c.json(lorebook, 200);
    })
    .get("/:id/export", (c) => {
      const exported = exportLorebookJson(deps.db, c.req.param("id"));
      c.header("Content-Type", "application/json; charset=utf-8");
      c.header(
        "Content-Disposition",
        buildContentDisposition(exported.filename, "lorebook"),
      );
      c.header("X-Content-Type-Options", "nosniff");
      return c.body(exported.json, 200);
    })
    .post("/:id/reindex", async (c) => {
      const id = c.req.param("id");
      if (deps.reindexLorebook) {
        const result = await deps.reindexLorebook(id, c.req.raw.signal);
        return c.json(result, 200);
      }
      const indexDeps: LorebookIndexDeps = deps.indexDeps ?? {
        db: deps.db,
        resolveEmbeddingProvider: () => null,
      };
      const signal = indexDeps.shutdownSignal
        ? AbortSignal.any([c.req.raw.signal, indexDeps.shutdownSignal])
        : c.req.raw.signal;
      const result = await reindexLorebook(indexDeps, id, { signal });
      return c.json(result, 200);
    })
    .post("/:id/enrich-index", async (c) => {
      if (!deps.enrichLorebookIndex) {
        throw new AppError(
          400,
          "ENRICH_INDEX_UNAVAILABLE",
          "Enriched lorebook indexing is not enabled on this server instance.",
        );
      }
      const id = c.req.param("id");
      const rawBody = (await c.req.text()).trim();
      let opts: { force?: boolean; includeEmbeddings?: boolean } = {};
      if (rawBody.length > 0) {
        let parsedJson: unknown;
        try {
          parsedJson = JSON.parse(rawBody);
        } catch {
          throw new AppError(400, "INVALID_JSON", "Request body must be valid JSON.");
        }
        const validated = v.safeParse(EnrichLorebookIndexBodySchema, parsedJson);
        if (!validated.success) {
          throw new AppError(
            400,
            "VALIDATION_ERROR",
            "Invalid enrich-index request body.",
          );
        }
        opts = validated.output;
      }
      const result = await deps.enrichLorebookIndex(id, opts, c.req.raw.signal);
      return c.json(result, 200);
    })
    .patch("/:id", jsonValidator(UpdateLorebookInputSchema), (c) => {
      const id = c.req.param("id");
      const input = c.req.valid("json");
      const updated = updateLorebook(deps.db, id, input);
      if (
        input.name !== undefined ||
        input.characterId !== undefined ||
        input.enabled === true
      ) {
        deps.onLorebookChanged?.(updated.id);
      }
      return c.json(updated, 200);
    })
    .delete("/:id", (c) => {
      const id = c.req.param("id");
      deleteLorebook(deps.db, id);
      deps.onLorebookDeleted?.(id);
      return c.body(null, 204);
    })
    .post("/:id/entries", jsonValidator(CreateLorebookEntryInputSchema), (c) => {
      const lorebookId = c.req.param("id");
      const input = c.req.valid("json");
      const created = createLorebookEntry(deps.db, lorebookId, input);
      if (created.enabled) {
        deps.onLorebookChanged?.(lorebookId);
      }
      return c.json(created, 201);
    })
    .patch(
      "/entries/:entryId",
      jsonValidator(UpdateLorebookEntryInputSchema),
      (c) => {
        const entryId = c.req.param("entryId");
        const input = c.req.valid("json");
        const updated = updateLorebookEntry(deps.db, entryId, input);
        if (
          input.name !== undefined ||
          input.keys !== undefined ||
          input.content !== undefined ||
          input.enabled !== undefined
        ) {
          deps.onLorebookChanged?.(updated.lorebookId);
        }
        return c.json(updated, 200);
      },
    )
    .delete("/entries/:entryId", (c) => {
      deleteLorebookEntry(deps.db, c.req.param("entryId"));
      return c.body(null, 204);
    });
}
