import {
  CreateCharacterInputSchema,
  CreatePersonaInputSchema,
  UpdateCharacterInputSchema,
  UpdatePersonaInputSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import { bodyLimit } from "hono/body-limit";
import type { SqliteDb } from "../../db/database.ts";
import { AppError } from "../../lib/errors.ts";
import {
  MULTIPART_ENVELOPE_HEADROOM_BYTES,
  buildContentDisposition,
  readRequestBytesWithLimit,
} from "../../lib/http-transfer.ts";
import { jsonValidator } from "../../lib/validate.ts";
import { MAX_CHARACTER_CARD_BYTES } from "./card-codec.ts";
import {
  type CharacterServiceDeps,
  createCharacter,
  createPersona,
  deleteCharacter,
  deletePersona,
  exportCharacterJson,
  exportCharacterPng,
  getCharacterAvatarPng,
  getCharacterById,
  importCharacterBuffer,
  listCharacters,
  listPersonas,
  updateCharacter,
  updatePersona,
} from "./service.ts";

const CHARACTER_CARD_TOO_LARGE_MSG =
  "Character card file exceeds the 20 MB maximum size limit.";

export function createCharacterRoutes(deps: CharacterServiceDeps) {
  const importBodyLimit = bodyLimit({
    maxSize: MAX_CHARACTER_CARD_BYTES + MULTIPART_ENVELOPE_HEADROOM_BYTES,
    onError: () => {
      throw new AppError(
        413,
        "PAYLOAD_TOO_LARGE",
        "Character card file exceeds the 20 MB maximum size limit.",
      );
    },
  });

  return new Hono()
    .get("/", (c) => {
      return c.json(
        {
          characters: listCharacters(deps.db),
          serverNowMs: Date.now(),
        },
        200,
      );
    })
    .post("/", jsonValidator(CreateCharacterInputSchema), (c) => {
      const input = c.req.valid("json");
      const created = createCharacter(deps, input);
      return c.json(created, 201);
    })
    .post("/import", importBodyLimit, async (c) => {
      const contentType = (c.req.header("content-type") ?? "").toLowerCase();

      if (contentType.includes("multipart/form-data")) {
        const contentLengthHeader = c.req.header("content-length");
        if (contentLengthHeader !== null) {
          const parsedLength = Number(contentLengthHeader);
          if (
            Number.isFinite(parsedLength) &&
            parsedLength >
              MAX_CHARACTER_CARD_BYTES + MULTIPART_ENVELOPE_HEADROOM_BYTES
          ) {
            throw new AppError(
              413,
              "PAYLOAD_TOO_LARGE",
              "Character card file exceeds the 20 MB maximum size limit.",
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

        if (fileEntry.size > MAX_CHARACTER_CARD_BYTES) {
          throw new AppError(
            413,
            "PAYLOAD_TOO_LARGE",
            "Character card file exceeds the 20 MB maximum size limit.",
          );
        }

        const buffer = new Uint8Array(await fileEntry.arrayBuffer());
        const filename =
          "name" in fileEntry && typeof fileEntry.name === "string"
            ? fileEntry.name
            : undefined;
        const imported = importCharacterBuffer(deps, {
          buffer,
          filename,
          contentType: fileEntry.type || undefined,
        });
        return c.json(imported, 201);
      }

      if (contentType.includes("image/png")) {
        const buffer = await readRequestBytesWithLimit(
          c.req.raw,
          MAX_CHARACTER_CARD_BYTES,
          CHARACTER_CARD_TOO_LARGE_MSG,
        );
        const imported = importCharacterBuffer(deps, {
          buffer,
          contentType: "image/png",
        });
        return c.json(imported, 201);
      }

      if (
        contentType.includes("application/json") ||
        contentType.includes("text/json")
      ) {
        const buffer = await readRequestBytesWithLimit(
          c.req.raw,
          MAX_CHARACTER_CARD_BYTES,
          CHARACTER_CARD_TOO_LARGE_MSG,
        );
        const imported = importCharacterBuffer(deps, {
          buffer,
          contentType: "application/json",
        });
        return c.json(imported, 201);
      }

      if (contentType.startsWith("image/")) {
        throw new AppError(
          400,
          "INVALID_PNG",
          "Only PNG character cards and JSON files are supported.",
        );
      }

      if (
        contentType === "" ||
        contentType.includes("application/octet-stream")
      ) {
        const buffer = await readRequestBytesWithLimit(
          c.req.raw,
          MAX_CHARACTER_CARD_BYTES,
          CHARACTER_CARD_TOO_LARGE_MSG,
        );
        const imported = importCharacterBuffer(deps, {
          buffer,
          contentType: contentType || undefined,
        });
        return c.json(imported, 201);
      }

      throw new AppError(
        415,
        "UNSUPPORTED_MEDIA_TYPE",
        "Import expects multipart/form-data, image/png, or application/json.",
      );
    })
    .get("/:id", (c) => {
      const character = getCharacterById(deps.db, c.req.param("id"));
      if (!character) {
        throw new AppError(404, "CHARACTER_NOT_FOUND", "Character not found.");
      }
      return c.json(character, 200);
    })
    .patch("/:id", jsonValidator(UpdateCharacterInputSchema), (c) => {
      const id = c.req.param("id");
      const input = c.req.valid("json");
      const updated = updateCharacter(deps, id, input);
      return c.json(updated, 200);
    })
    .delete("/:id", (c) => {
      const characterId = c.req.param("id");
      if (deps.isCharacterStreaming?.(characterId)) {
        throw new AppError(
          409,
          "SESSION_STREAM_ACTIVE",
          "Stop active session streams for this character before deleting it.",
        );
      }
      deleteCharacter(deps.db, characterId, deps);
      return c.body(null, 204);
    })
    .get("/:id/avatar", (c) => {
      const avatar = getCharacterAvatarPng(deps.db, c.req.param("id"));
      if (!avatar) {
        throw new AppError(
          404,
          "AVATAR_NOT_FOUND",
          "Character avatar not found.",
        );
      }
      c.header("Content-Type", "image/png");
      c.header("X-Content-Type-Options", "nosniff");
      c.header("Cache-Control", "no-cache");
      return c.body(new Uint8Array(avatar), 200);
    })
    .get("/:id/export", (c) => {
      const id = c.req.param("id");
      const format = (c.req.query("format") ?? "json").toLowerCase();

      if (format === "png") {
        const exported = exportCharacterPng(deps.db, id, deps);
        c.header("Content-Type", "image/png");
        c.header(
          "Content-Disposition",
          buildContentDisposition(exported.filename, "character"),
        );
        c.header("X-Content-Type-Options", "nosniff");
        return c.body(new Uint8Array(exported.buffer), 200);
      }

      if (format === "json") {
        const exported = exportCharacterJson(deps.db, id, deps);
        c.header("Content-Type", "application/json; charset=utf-8");
        c.header(
          "Content-Disposition",
          buildContentDisposition(exported.filename, "character"),
        );
        c.header("X-Content-Type-Options", "nosniff");
        return c.body(exported.rawCardJson, 200);
      }

      throw new AppError(
        400,
        "VALIDATION_FAILED",
        "Export format must be 'json' or 'png'.",
      );
    });
}

export interface PersonaRouteDeps {
  readonly db: SqliteDb;
}

export function createPersonaRoutes(deps: PersonaRouteDeps) {
  return new Hono()
    .get("/", (c) => {
      return c.json(
        {
          personas: listPersonas(deps.db),
          serverNowMs: Date.now(),
        },
        200,
      );
    })
    .post("/", jsonValidator(CreatePersonaInputSchema), (c) => {
      const input = c.req.valid("json");
      const created = createPersona(deps.db, input);
      return c.json(created, 201);
    })
    .patch("/:id", jsonValidator(UpdatePersonaInputSchema), (c) => {
      const id = c.req.param("id");
      const input = c.req.valid("json");
      const updated = updatePersona(deps.db, id, input);
      return c.json(updated, 200);
    })
    .delete("/:id", (c) => {
      deletePersona(deps.db, c.req.param("id"));
      return c.body(null, 204);
    });
}
