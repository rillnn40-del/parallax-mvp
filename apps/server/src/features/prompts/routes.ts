import {
  CreatePromptPresetInputSchema,
  type PromptInspectorPayload,
  PromptInspectorPayloadSchema,
  ReplacePromptBlocksInputSchema,
  UpdatePromptPresetInputSchema,
  type WirePrefixDiagnostics,
} from "@parallax/shared";
import { Hono } from "hono";
import * as v from "valibot";
import type { SqliteDb } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import { jsonValidator } from "../../lib/validate.ts";
import {
  createPromptPreset,
  deletePromptPreset,
  getPromptPresetById,
  listPromptPresets,
  replacePromptPresetBlocks,
  updatePromptPreset,
} from "./service.ts";

export interface PromptRoutesDeps {
  readonly db: SqliteDb;
  readonly inspectSessionPrompt: (
    sessionId: string,
    directorsNote?: string,
  ) => PromptInspectorPayload | Promise<PromptInspectorPayload>;
  readonly getPrefixDiagnostics?: (
    sessionId: string,
  ) => WirePrefixDiagnostics | null;
}

const MAX_DIRECTORS_NOTE_LENGTH = 2000;

export function createPromptRoutes(deps: PromptRoutesDeps) {
  return new Hono()
    .get("/presets", (c) => {
      return c.json(
        {
          presets: listPromptPresets(deps.db),
          serverNowMs: Date.now(),
        },
        200,
      );
    })
    .post("/presets", jsonValidator(CreatePromptPresetInputSchema), (c) => {
      const input = c.req.valid("json");
      const created = createPromptPreset(deps.db, input);
      return c.json(created, 201);
    })
    .get("/presets/:id", (c) => {
      const preset = getPromptPresetById(deps.db, c.req.param("id"));
      if (!preset) {
        throw new AppError(404, "PRESET_NOT_FOUND", "Prompt preset not found.");
      }
      return c.json(preset, 200);
    })
    .patch("/presets/:id", jsonValidator(UpdatePromptPresetInputSchema), (c) => {
      const input = c.req.valid("json");
      const updated = updatePromptPreset(deps.db, c.req.param("id"), input);
      return c.json(updated, 200);
    })
    .put(
      "/presets/:id/blocks",
      jsonValidator(ReplacePromptBlocksInputSchema),
      (c) => {
        const input = c.req.valid("json");
        const updated = replacePromptPresetBlocks(
          deps.db,
          c.req.param("id"),
          input,
        );
        return c.json(updated, 200);
      },
    )
    .delete("/presets/:id", (c) => {
      deletePromptPreset(deps.db, c.req.param("id"));
      return c.body(null, 204);
    })
    .get("/sessions/:id/prompt-inspector", async (c) => {
      const rawNote = c.req.query("directorsNote");
      let directorsNote: string | undefined;
      if (rawNote !== undefined) {
        const trimmed = rawNote.trim();
        if (trimmed.length > MAX_DIRECTORS_NOTE_LENGTH) {
          throw new AppError(
            400,
            "VALIDATION_FAILED",
            `directorsNote exceeds maximum length of ${String(MAX_DIRECTORS_NOTE_LENGTH)} characters.`,
          );
        }
        if (trimmed.length > 0) {
          directorsNote = trimmed;
        }
      }

      const sessionId = c.req.param("id");
      const payload = await deps.inspectSessionPrompt(sessionId, directorsNote);
      const prefixDiagnostics = deps.getPrefixDiagnostics?.(sessionId) ?? null;
      const enrichedPayload: PromptInspectorPayload =
        prefixDiagnostics !== null
          ? { ...payload, prefixDiagnostics }
          : payload;
      const validated = v.parse(PromptInspectorPayloadSchema, enrichedPayload);
      return c.json(validated, 200);
    });
}
