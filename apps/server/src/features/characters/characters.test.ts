import { randomUUID } from "node:crypto";
import { crc32, deflateSync } from "node:zlib";
import {
  ApiErrorEnvelopeSchema,
  CharacterDtoSchema,
  type EmbeddedCharacterBook,
  UserPersonaDtoSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import textChunk from "png-chunk-text";
import extractChunks from "png-chunks-extract";
import * as v from "valibot";
import { afterEach, describe, expect, it } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import { AppError } from "../../lib/errors.ts";
import {
  MAX_CHARACTER_CARD_BYTES,
  isPngBuffer,
  parseCharacterPng,
  patchRawCardJson,
} from "./card-codec.ts";
import { createCharacterRoutes, createPersonaRoutes } from "./routes.ts";
import {
  ensureDefaultPersona,
  getCharacterRawCard,
  getDefaultPersona,
  importCharacterBuffer,
  sanitizeExportFilename,
} from "./service.ts";

const PNG_SIGNATURE = Uint8Array.from([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
]);

function serializeTestChunk(name: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.byteLength);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.byteLength, false);
  for (let i = 0; i < 4; i++) {
    out[4 + i] = name.charCodeAt(i);
  }
  out.set(data, 8);
  const checksum = crc32(out.subarray(4, 8 + data.byteLength));
  view.setUint32(8 + data.byteLength, checksum, false);
  return out;
}

function buildTestPngWithTextChunks(
  entries: ReadonlyArray<{ readonly keyword: string; readonly text: string }>,
): Uint8Array {
  const ihdrData = new Uint8Array(13);
  const ihdrView = new DataView(ihdrData.buffer);
  ihdrView.setUint32(0, 1, false);
  ihdrView.setUint32(4, 1, false);
  ihdrData[8] = 8;
  ihdrData[9] = 6;

  const idatData = new Uint8Array(deflateSync(Uint8Array.from([0, 32, 48, 64, 255])));

  const rawChunks: Uint8Array[] = [
    PNG_SIGNATURE,
    serializeTestChunk("IHDR", ihdrData),
    serializeTestChunk("IDAT", idatData),
  ];

  for (const entry of entries) {
    const encoded = textChunk.encode(entry.keyword, entry.text);
    rawChunks.push(serializeTestChunk(encoded.name, encoded.data));
  }

  rawChunks.push(serializeTestChunk("IEND", new Uint8Array(0)));

  const totalLength = rawChunks.reduce((sum, part) => sum + part.byteLength, 0);
  const merged = new Uint8Array(totalLength);
  let offset = 0;
  for (const part of rawChunks) {
    merged.set(part, offset);
    offset += part.byteLength;
  }
  return merged;
}

function encodeCardBase64(obj: unknown): string {
  return Buffer.from(JSON.stringify(obj), "utf8").toString("base64");
}

function createTestContext(
  onCharacterBookExtracted?: (characterId: string, book: EmbeddedCharacterBook) => void,
): { readonly app: Hono; readonly db: SqliteDb } {
  const db = openDatabase(":memory:");
  runMigrations(db);
  ensureDefaultPersona(db);

  const base = new Hono();
  base.onError((err, c) => {
    const requestId = randomUUID();
    if (err instanceof AppError) {
      return c.json(
        {
          error: {
            code: err.code,
            message: err.message,
            requestId,
          },
          serverNowMs: Date.now(),
        },
        err.status,
      );
    }
    return c.json(
      {
        error: {
          code: "INTERNAL_ERROR",
          message: err.message,
          requestId,
        },
        serverNowMs: Date.now(),
      },
      500,
    );
  });

  const app = base
    .route(
      "/api/characters",
      createCharacterRoutes({ db, onCharacterBookExtracted }),
    )
    .route("/api/personas", createPersonaRoutes({ db }));

  return { app, db };
}

describe("Slice 2 — SillyTavern Character Cards (V1/V2/V3) & User Personas", () => {
  const openDbs: SqliteDb[] = [];

  afterEach(() => {
    for (const db of openDbs.splice(0)) {
      closeDatabase(db);
    }
  });

  it("imports V1 flat JSON card losslessly and exports both JSON and valid PNG carrier", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const v1Card = {
      name: "克劳德",
      description: "冷静的前线战术顾问。",
      personality: "理性、克制、重承诺",
      scenario: "深夜的雨水敲打着观测站窗棂。",
      first_mes: "行动简报已经放在桌面上了。",
      mes_example: "<START>\n{{user}}: 情况如何？\n{{char}}: 一切仍在控制之内。",
      custom_v1_flag: "keep-me-intact",
      extensions: {
        legacy_marker: { enabled: true, weight: 42 },
      },
    };

    const importRes = await app.request("http://127.0.0.1:3001/api/characters/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(v1Card),
    });
    expect(importRes.status).toBe(201);
    const created = v.parse(CharacterDtoSchema, await importRes.json());
    expect(created.name).toBe("克劳德");
    expect(created.specVersion).toBe("v1");
    expect(created.hasAvatar).toBe(false);
    expect(created.avatarUrl).toBeNull();
    expect(created.firstMes).toBe("行动简报已经放在桌面上了。");

    // No avatar uploaded -> 404
    const avatarRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${created.id}/avatar`,
    );
    expect(avatarRes.status).toBe(404);

    // Export JSON (default format omitted) preserves unknown keys and extensions
    const jsonExportRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${created.id}/export`,
    );
    expect(jsonExportRes.status).toBe(200);
    expect(jsonExportRes.headers.get("content-disposition")).toContain("attachment");
    const exportedJson = (await jsonExportRes.json()) as Record<string, unknown>;
    expect(exportedJson["custom_v1_flag"]).toBe("keep-me-intact");
    expect(exportedJson["extensions"]).toEqual({
      legacy_marker: { enabled: true, weight: 42 },
    });

    // Editing a V1 character updates top-level fields without dropping custom keys or extensions
    const patchV1Res = await app.request(
      `http://127.0.0.1:3001/api/characters/${created.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          description: "冷静的前线战术顾问（已修订）。",
          expectedVersion: 1,
        }),
      },
    );
    expect(patchV1Res.status).toBe(200);
    const rawAfterEdit = getCharacterRawCard(db, created.id);
    expect(rawAfterEdit).not.toBeNull();
    const parsedRawAfterEdit = JSON.parse(rawAfterEdit ?? "{}") as Record<
      string,
      unknown
    >;
    expect(parsedRawAfterEdit["description"]).toBe("冷静的前线战术顾问（已修订）。");
    expect(parsedRawAfterEdit["custom_v1_flag"]).toBe("keep-me-intact");
    expect(parsedRawAfterEdit["extensions"]).toEqual({
      legacy_marker: { enabled: true, weight: 42 },
    });

    // Export PNG synthesizes a valid 1x1 PNG carrier embedding the card
    const pngExportRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${created.id}/export?format=png`,
    );
    expect(pngExportRes.status).toBe(200);
    expect(pngExportRes.headers.get("content-type")).toBe("image/png");
    expect(pngExportRes.headers.get("content-disposition")).toContain("attachment");

    const pngBytes = new Uint8Array(await pngExportRes.arrayBuffer());
    expect(isPngBuffer(pngBytes)).toBe(true);
    const reparsed = parseCharacterPng(pngBytes);
    expect(reparsed.specVersion).toBe("v1");
    expect(reparsed.name).toBe("克劳德");
    const reparsedRaw = JSON.parse(reparsed.rawCardJson) as Record<string, unknown>;
    expect(reparsedRaw["custom_v1_flag"]).toBe("keep-me-intact");
  });

  it("imports V2 PNG (chara) with numeric-keyed character_book object, extracts lorebook hook, serves avatar, and preserves extensions", async () => {
    const extractedBooks: Array<{ characterId: string; book: EmbeddedCharacterBook }> = [];
    const { app, db } = createTestContext((characterId, book) => {
      extractedBooks.push({ characterId, book });
    });
    openDbs.push(db);

    const v2Card = {
      spec: "chara_card_v2",
      spec_version: "2.0",
      data: {
        name: "莉娅",
        description: "星港图书馆的档案管理员。",
        personality: "温和、敏锐、博闻强记",
        scenario: "星港停电后的烛光阅览室。",
        first_mes: "欢迎来到第七档案区，请放轻脚步。",
        alternate_greetings: [
          "这本典籍已经沉睡了三百年。",
          "你也是为了那份遗失的星图而来吗？",
        ],
        mes_example: "<START>\n{{char}}: 请先登记您的通行编号。",
        creator_notes: "SillyTavern V2 测试卡",
        system_prompt: "保持细腻的叙事节奏。",
        post_history_instructions: "避免代替用户决定行动。",
        tags: ["sci-fi", "librarian", "中文标签"],
        creator: "Parallax QA",
        character_version: "2.1",
        extensions: {
          talkativeness: 0.75,
          fav: true,
          depth_prompt: { prompt: "保持沉浸感", depth: 4, role: "system" },
          custom_ext: { nested: [1, 2, 3] },
        },
        character_book: {
          name: "星港典籍",
          description: "关于星港历史与禁区的世界设定",
          scan_depth: 6,
          token_budget: 1024,
          recursive_scanning: true,
          entries: {
            "0": {
              id: 10,
              comment: "第七档案区",
              keys: ["第七档案区", "档案区"],
              secondary_keys: ["禁区"],
              content: "第七档案区存放着旧纪元星舰黑匣子的纸质誊抄本。",
              enabled: true,
              constant: false,
              selective: true,
              use_regex: false,
              case_sensitive: false,
              insertion_order: 20,
              position: "before_char",
              sticky: 3,
            },
            "1": {
              uid: "rule-constant",
              name: "引力常态",
              keys: ["星港"],
              secondary_keys: [],
              content: "星港内部维持 0.85G 人工重力。",
              disable: false,
              constant: true,
              selective: false,
              use_regex: true,
              case_sensitive: true,
              order: 5,
              position: 1,
              extensions: { sticky: 2 },
            },
          },
        },
      },
    };

    const pngBytes = buildTestPngWithTextChunks([
      { keyword: "chara", text: encodeCardBase64(v2Card) },
    ]);

    const formData = new FormData();
    formData.append(
      "file",
      new File([new Uint8Array(pngBytes)], "liya-v2.png", { type: "image/png" }),
    );

    const importRes = await app.request("http://127.0.0.1:3001/api/characters/import", {
      method: "POST",
      body: formData,
    });
    expect(importRes.status).toBe(201);
    const created = v.parse(CharacterDtoSchema, await importRes.json());
    expect(created.name).toBe("莉娅");
    expect(created.specVersion).toBe("v2");
    expect(created.hasAvatar).toBe(true);
    expect(created.avatarUrl).toBe(`/api/characters/${created.id}/avatar`);
    expect(created.alternateGreetings).toEqual([
      "这本典籍已经沉睡了三百年。",
      "你也是为了那份遗失的星图而来吗？",
    ]);
    expect(created.embeddedBookEntryCount).toBe(2);
    expect(created.embeddedBook?.name).toBe("星港典籍");
    expect(created.embeddedBook?.entries).toHaveLength(2);
    expect(created.embeddedBook?.entries[0]).toMatchObject({
      uid: "10",
      name: "第七档案区",
      keys: ["第七档案区", "档案区"],
      secondaryKeys: ["禁区"],
      enabled: true,
      selective: true,
      insertionOrder: 20,
      position: "before_char",
      sticky: 3,
    });
    expect(created.embeddedBook?.entries[1]).toMatchObject({
      uid: "rule-constant",
      name: "引力常态",
      enabled: true,
      constant: true,
      useRegex: true,
      caseSensitive: true,
      insertionOrder: 5,
      position: "after_char",
      sticky: 2,
    });

    // Hook fired with extracted embedded book
    expect(extractedBooks).toHaveLength(1);
    expect(extractedBooks[0]?.characterId).toBe(created.id);
    expect(extractedBooks[0]?.book.entries).toHaveLength(2);

    // Avatar endpoint returns PNG with nosniff header
    const avatarRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${created.id}/avatar`,
    );
    expect(avatarRes.status).toBe(200);
    expect(avatarRes.headers.get("content-type")).toBe("image/png");
    expect(avatarRes.headers.get("x-content-type-options")).toBe("nosniff");
    const avatarBytes = new Uint8Array(await avatarRes.arrayBuffer());
    expect(isPngBuffer(avatarBytes)).toBe(true);
  });

  it("prioritizes ccv3 over chara when both chunks exist, handles array character_book, and preserves extensions across edits and PNG/JSON re-export", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const staleV2 = {
      spec: "chara_card_v2",
      spec_version: "2.0",
      data: {
        name: "旧版占位名",
        description: "应该被 ccv3 覆盖",
      },
    };

    const authoritativeV3 = {
      spec: "chara_card_v3",
      spec_version: "3.0",
      data: {
        name: "星野琉璃",
        description: "轨道观测台的首席星象官。",
        personality: "沉静、专注、偶有冷幽默",
        scenario: "太阳风暴即将掠过近地轨道。",
        first_mes: "太阳耀斑读数正在攀升，要一起看极光吗？",
        alternate_greetings: ["观测日志第 404 号已归档。"],
        mes_example: "",
        creator_notes: "V3 权威数据",
        system_prompt: "",
        post_history_instructions: "",
        tags: ["orbital", "v3"],
        creator: "Studio Parallax",
        character_version: "3.0.1",
        group_only_greetings: ["欢迎大家来到观测台。"],
        assets: [
          {
            type: "icon",
            uri: "ccdefault:",
            name: "main",
            ext: "png",
          },
        ],
        extensions: {
          chub: { full_path: "parallax/ruri", id: 9001 },
          parallax_custom: { mood_matrix: [0.2, 0.8], keep: "yes" },
        },
        character_book: {
          name: "轨道观测档案",
          description: "V3 数组条目",
          scan_depth: 4,
          token_budget: 512,
          recursive_scanning: false,
          entries: [
            {
              id: 1,
              name: "极光协议",
              keys: ["耀斑", "极光"],
              secondary_keys: ["护盾"],
              content: "高能粒子流触发极光协议，外窗自动降下偏振滤光罩。",
              enabled: true,
              constant: false,
              selective: false,
              use_regex: false,
              case_sensitive: false,
              insertion_order: 10,
              position: "after_char",
              sticky: 4,
            },
          ],
        },
      },
      extra_root_field: "do-not-drop",
    };

    const dualChunkPng = buildTestPngWithTextChunks([
      { keyword: "chara", text: encodeCardBase64(staleV2) },
      { keyword: "CCV3", text: encodeCardBase64(authoritativeV3) },
    ]);

    const importRes = await app.request("http://127.0.0.1:3001/api/characters/import", {
      method: "POST",
      headers: { "Content-Type": "image/png" },
      body: new Uint8Array(dualChunkPng),
    });
    expect(importRes.status).toBe(201);
    const imported = v.parse(CharacterDtoSchema, await importRes.json());
    expect(imported.name).toBe("星野琉璃");
    expect(imported.specVersion).toBe("v3");
    expect(imported.embeddedBookEntryCount).toBe(1);
    expect(imported.embeddedBook?.entries[0]?.sticky).toBe(4);

    // Edit V3 character with optimistic version lock
    const patchRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${imported.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "星野琉璃·改",
          description: "轨道观测台首席星象官（修订版）。",
          alternateGreetings: ["观测日志第 405 号已归档。", "备用开场白"],
          expectedVersion: 1,
        }),
      },
    );
    expect(patchRes.status).toBe(200);
    const updated = v.parse(CharacterDtoSchema, await patchRes.json());
    expect(updated.version).toBe(2);
    expect(updated.name).toBe("星野琉璃·改");
    expect(updated.alternateGreetings).toEqual([
      "观测日志第 405 号已归档。",
      "备用开场白",
    ]);

    // Stale version conflict returns 412
    const staleRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${imported.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "过期写入",
          expectedVersion: 1,
        }),
      },
    );
    expect(staleRes.status).toBe(412);
    const staleErr = v.parse(ApiErrorEnvelopeSchema, await staleRes.json());
    expect(staleErr.error.code).toBe("CONFLICT_STALE_VERSION");

    // Re-export JSON & verify edits applied AND extensions/assets/unknown keys preserved
    const exportJsonRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${imported.id}/export?format=json`,
    );
    expect(exportJsonRes.status).toBe(200);
    const exportedObj = (await exportJsonRes.json()) as {
      spec: string;
      extra_root_field: string;
      data: Record<string, unknown>;
    };
    expect(exportedObj.spec).toBe("chara_card_v3");
    expect(exportedObj.extra_root_field).toBe("do-not-drop");
    expect(exportedObj.data["name"]).toBe("星野琉璃·改");
    expect(exportedObj.data["description"]).toBe("轨道观测台首席星象官（修订版）。");
    expect(exportedObj.data["alternate_greetings"]).toEqual([
      "观测日志第 405 号已归档。",
      "备用开场白",
    ]);
    expect(exportedObj.data["extensions"]).toEqual(authoritativeV3.data.extensions);
    expect(exportedObj.data["assets"]).toEqual(authoritativeV3.data.assets);
    expect(exportedObj.data["group_only_greetings"]).toEqual(
      authoritativeV3.data.group_only_greetings,
    );
    expect(exportedObj.data["character_book"]).toEqual(
      authoritativeV3.data.character_book,
    );

    // Re-export PNG & verify fresh ccv3 + chara chunks before IEND and lossless re-parse
    const exportPngRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${imported.id}/export?format=png`,
    );
    expect(exportPngRes.status).toBe(200);
    const exportedPngBytes = new Uint8Array(await exportPngRes.arrayBuffer());
    const chunks = extractChunks(exportedPngBytes);
    expect(chunks[chunks.length - 1]?.name).toBe("IEND");
    const textKeywords = chunks
      .filter((ch) => ch.name === "tEXt")
      .map((ch) => textChunk.decode(ch.data).keyword);
    expect(textKeywords).toEqual(["ccv3", "chara"]);

    const reparsed = parseCharacterPng(exportedPngBytes);
    expect(reparsed.specVersion).toBe("v3");
    expect(reparsed.name).toBe("星野琉璃·改");
    const reparsedObj = JSON.parse(reparsed.rawCardJson) as {
      data: Record<string, unknown>;
    };
    expect(reparsedObj.data["extensions"]).toEqual(authoritativeV3.data.extensions);
  });

  it("rejects spoofed PNG magic bytes with 400 INVALID_PNG, >20MB payloads with 413 PAYLOAD_TOO_LARGE, and supports manual create + 0-byte 204 delete", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    // Direct codec guard checks
    expect(() =>
      parseCharacterPng(Uint8Array.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10])),
    ).toThrow(AppError);
    try {
      parseCharacterPng(Uint8Array.from([0x00, 0x01, 0x02, 0x03]));
    } catch (err) {
      expect(err).toBeInstanceOf(AppError);
      expect((err as AppError).status).toBe(400);
      expect((err as AppError).code).toBe("INVALID_PNG");
    }

    const oversized = new Uint8Array(MAX_CHARACTER_CARD_BYTES + 1);
    try {
      parseCharacterPng(oversized);
    } catch (err) {
      expect(err).toBeInstanceOf(AppError);
      expect((err as AppError).status).toBe(413);
      expect((err as AppError).code).toBe("PAYLOAD_TOO_LARGE");
    }

    // Service-level oversized guard
    expect(() =>
      importCharacterBuffer({ db }, { buffer: oversized, contentType: "image/png" }),
    ).toThrow(AppError);

    // HTTP raw image/png spoofed magic bytes -> 400 INVALID_PNG
    const spoofRawRes = await app.request("http://127.0.0.1:3001/api/characters/import", {
      method: "POST",
      headers: { "Content-Type": "image/png" },
      body: new TextEncoder().encode("NOT_A_REAL_PNG_FILE"),
    });
    expect(spoofRawRes.status).toBe(400);
    const spoofRawErr = v.parse(ApiErrorEnvelopeSchema, await spoofRawRes.json());
    expect(spoofRawErr.error.code).toBe("INVALID_PNG");

    // HTTP multipart .png spoofed magic bytes -> 400 INVALID_PNG
    const spoofForm = new FormData();
    spoofForm.append(
      "file",
      new File([new TextEncoder().encode("<html>spoof</html>")], "spoof.png", {
        type: "image/png",
      }),
    );
    const spoofFormRes = await app.request(
      "http://127.0.0.1:3001/api/characters/import",
      {
        method: "POST",
        body: spoofForm,
      },
    );
    expect(spoofFormRes.status).toBe(400);
    const spoofFormErr = v.parse(ApiErrorEnvelopeSchema, await spoofFormRes.json());
    expect(spoofFormErr.error.code).toBe("INVALID_PNG");

    // Valid PNG without chara/ccv3 metadata returns 400 MISSING_CHARACTER_DATA
    const emptyMetaPng = buildTestPngWithTextChunks([
      { keyword: "Comment", text: "just an avatar" },
    ]);
    const missingMetaRes = await app.request(
      "http://127.0.0.1:3001/api/characters/import",
      {
        method: "POST",
        headers: { "Content-Type": "image/png" },
        body: new Uint8Array(emptyMetaPng),
      },
    );
    expect(missingMetaRes.status).toBe(400);
    const missingMetaErr = v.parse(
      ApiErrorEnvelopeSchema,
      await missingMetaRes.json(),
    );
    expect(missingMetaErr.error.code).toBe("MISSING_CHARACTER_DATA");

    // HTTP >20MB buffer -> 413 PAYLOAD_TOO_LARGE
    const hugeRes = await app.request("http://127.0.0.1:3001/api/characters/import", {
      method: "POST",
      headers: { "Content-Type": "image/png" },
      body: oversized,
    });
    expect(hugeRes.status).toBe(413);
    const hugeErr = v.parse(ApiErrorEnvelopeSchema, await hugeRes.json());
    expect(hugeErr.error.code).toBe("PAYLOAD_TOO_LARGE");

    // Multipart >20MB file -> 413 PAYLOAD_TOO_LARGE
    const hugeForm = new FormData();
    hugeForm.append(
      "file",
      new File([oversized], "huge.png", { type: "image/png" }),
    );
    const hugeFormRes = await app.request(
      "http://127.0.0.1:3001/api/characters/import",
      {
        method: "POST",
        body: hugeForm,
      },
    );
    expect(hugeFormRes.status).toBe(413);
    const hugeFormErr = v.parse(ApiErrorEnvelopeSchema, await hugeFormRes.json());
    expect(hugeFormErr.error.code).toBe("PAYLOAD_TOO_LARGE");

    // Manual POST create + GET list + GET by id + 0-byte 204 DELETE
    const createRes = await app.request("http://127.0.0.1:3001/api/characters", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "新建角色",
        description: "手动创建的角色卡",
        firstMes: "你好，初次见面。",
        tags: ["original"],
      }),
    });
    expect(createRes.status).toBe(201);
    const created = v.parse(CharacterDtoSchema, await createRes.json());
    expect(created.name).toBe("新建角色");
    expect(created.specVersion).toBe("v2");

    const listRes = await app.request("http://127.0.0.1:3001/api/characters");
    expect(listRes.status).toBe(200);
    const listBody = (await listRes.json()) as {
      characters: unknown[];
      serverNowMs: number;
    };
    expect(listBody.characters).toHaveLength(1);
    expect(typeof listBody.serverNowMs).toBe("number");

    const getRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${created.id}`,
    );
    expect(getRes.status).toBe(200);
    expect(v.parse(CharacterDtoSchema, await getRes.json()).id).toBe(created.id);

    const delRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${created.id}`,
      { method: "DELETE" },
    );
    expect(delRes.status).toBe(204);
    expect(await delRes.text()).toBe("");

    const afterDelRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${created.id}`,
    );
    expect(afterDelRes.status).toBe(404);
  });

  it("manages user personas with default seeding, atomic default switch, 412 conflict, 0-byte 204 delete, and newest-remaining promotion", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    // Calling ensureDefaultPersona again is idempotent
    ensureDefaultPersona(db);

    const initialListRes = await app.request("http://127.0.0.1:3001/api/personas");
    expect(initialListRes.status).toBe(200);
    const initialBody = (await initialListRes.json()) as {
      personas: unknown[];
      serverNowMs: number;
    };
    expect(initialBody.personas).toHaveLength(1);
    const defaultSeed = v.parse(UserPersonaDtoSchema, initialBody.personas[0]);
    expect(defaultSeed.name).toBe("旅人");
    expect(defaultSeed.isDefault).toBe(true);

    // Create second persona as default -> atomically clears first persona's default flag
    const p2Res = await app.request("http://127.0.0.1:3001/api/personas", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "深海调查员",
        description: "携带着防水笔记本的探险者。",
        isDefault: true,
      }),
    });
    expect(p2Res.status).toBe(201);
    const p2 = v.parse(UserPersonaDtoSchema, await p2Res.json());
    expect(p2.isDefault).toBe(true);

    const afterP2 = (await (
      await app.request("http://127.0.0.1:3001/api/personas")
    ).json()) as { personas: Array<v.InferOutput<typeof UserPersonaDtoSchema>> };
    const defaultOnesAfterP2 = afterP2.personas.filter((p) => p.isDefault);
    expect(defaultOnesAfterP2).toHaveLength(1);
    expect(defaultOnesAfterP2[0]?.id).toBe(p2.id);

    // Create third persona (non-default)
    const p3Res = await app.request("http://127.0.0.1:3001/api/personas", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: "边境学者",
        description: "熟悉古文字与边境地理。",
        isDefault: false,
      }),
    });
    expect(p3Res.status).toBe(201);
    const p3 = v.parse(UserPersonaDtoSchema, await p3Res.json());
    expect(p3.isDefault).toBe(false);

    // PATCH with optimistic concurrency check + atomic default switch to p3
    const patchP3Ok = await app.request(
      `http://127.0.0.1:3001/api/personas/${p3.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          description: "熟悉古文字、星图与边境地理。",
          isDefault: true,
          expectedVersion: 1,
        }),
      },
    );
    expect(patchP3Ok.status).toBe(200);
    const p3Updated = v.parse(UserPersonaDtoSchema, await patchP3Ok.json());
    expect(p3Updated.version).toBe(2);
    expect(p3Updated.isDefault).toBe(true);
    expect(getDefaultPersona(db)?.id).toBe(p3.id);

    // Stale version conflict returns 412
    const patchP3Stale = await app.request(
      `http://127.0.0.1:3001/api/personas/${p3.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "过期修改",
          expectedVersion: 1,
        }),
      },
    );
    expect(patchP3Stale.status).toBe(412);
    const staleErr = v.parse(ApiErrorEnvelopeSchema, await patchP3Stale.json());
    expect(staleErr.error.code).toBe("CONFLICT_STALE_VERSION");

    // Delete active default (p3) -> strict 0-byte 204 & promotes newest remaining (p2) to default
    const delP3Res = await app.request(
      `http://127.0.0.1:3001/api/personas/${p3.id}`,
      { method: "DELETE" },
    );
    expect(delP3Res.status).toBe(204);
    expect(await delP3Res.text()).toBe("");

    const promotedDefault = getDefaultPersona(db);
    expect(promotedDefault?.id).toBe(p2.id);
    expect(promotedDefault?.isDefault).toBe(true);
  });

  it("rejects chunked multipart upload exceeding 20 MiB + headroom without Content-Length before buffering full stream (FIX-04)", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const boundary = "----ParallaxChunkedBoundary";
    const encoder = new TextEncoder();
    const headerBytes = encoder.encode(
      `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="huge.png"\r\nContent-Type: image/png\r\n\r\n`,
    );
    const footerBytes = encoder.encode(`\r\n--${boundary}--\r\n`);
    const chunkSize = 512 * 1024; // 512 KiB
    // Stream would emit 24 MiB if not aborted early
    const maxEmittableChunks = 48;
    let chunksEmitted = 0;
    let sentHeader = false;
    let sentFooter = false;

    const stream = new ReadableStream<Uint8Array>({
      pull(controller) {
        if (!sentHeader) {
          sentHeader = true;
          controller.enqueue(headerBytes);
          return;
        }
        if (chunksEmitted < maxEmittableChunks) {
          chunksEmitted += 1;
          controller.enqueue(new Uint8Array(chunkSize).fill(0x41));
          return;
        }
        if (!sentFooter) {
          sentFooter = true;
          controller.enqueue(footerBytes);
          controller.close();
        }
      },
    });

    const reqInit: RequestInit & { duplex: "half" } = {
      method: "POST",
      headers: {
        "Content-Type": `multipart/form-data; boundary=${boundary}`,
      },
      body: stream,
      duplex: "half",
    };

    const res = await app.request(
      new Request("http://127.0.0.1:3001/api/characters/import", reqInit),
    );
    expect(res.status).toBe(413);
    const err = v.parse(ApiErrorEnvelopeSchema, await res.json());
    expect(err.error.code).toBe("PAYLOAD_TOO_LARGE");
    // Must stop early once 20 MiB + 64 KiB cap is exceeded instead of draining all 48 chunks (24 MiB)
    expect(chunksEmitted).toBeLessThan(maxEmittableChunks);
  });

  it("exports JSON and PNG with valid Content-Disposition for astral-boundary and lone-surrogate character names (FIX-17)", async () => {
    const { app, db } = createTestContext();
    openDbs.push(db);

    const astralBoundaryName = `${"a".repeat(79)}🌟`;
    const loneSurrogateName = "星象官\uD83D档案";

    const createAstralRes = await app.request(
      "http://127.0.0.1:3001/api/characters",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: astralBoundaryName,
          description: "Astral boundary export filename test",
        }),
      },
    );
    expect(createAstralRes.status).toBe(201);
    const astralChar = v.parse(CharacterDtoSchema, await createAstralRes.json());

    const createSurrogateRes = await app.request(
      "http://127.0.0.1:3001/api/characters",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: loneSurrogateName,
          description: "Lone surrogate export filename test",
        }),
      },
    );
    expect(createSurrogateRes.status).toBe(201);
    const surrogateChar = v.parse(
      CharacterDtoSchema,
      await createSurrogateRes.json(),
    );

    const extractUtf8Filename = (header: string | null): string => {
      expect(header).not.toBeNull();
      const match = /filename\*=UTF-8''([^;\s]+)/.exec(header ?? "");
      expect(match?.[1]).toBeDefined();
      return decodeURIComponent(match![1]!);
    };

    const astralJsonRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${astralChar.id}/export?format=json`,
    );
    expect(astralJsonRes.status).toBe(200);
    expect(
      extractUtf8Filename(astralJsonRes.headers.get("content-disposition")),
    ).toBe(`${astralBoundaryName}.json`);

    const astralPngRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${astralChar.id}/export?format=png`,
    );
    expect(astralPngRes.status).toBe(200);
    expect(
      extractUtf8Filename(astralPngRes.headers.get("content-disposition")),
    ).toBe(`${astralBoundaryName}.png`);

    const surrogateJsonRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${surrogateChar.id}/export?format=json`,
    );
    expect(surrogateJsonRes.status).toBe(200);
    const decodedSurrogateJson = extractUtf8Filename(
      surrogateJsonRes.headers.get("content-disposition"),
    );
    expect(decodedSurrogateJson).toBe("星象官\uFFFD档案.json");

    const surrogatePngRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${surrogateChar.id}/export?format=png`,
    );
    expect(surrogatePngRes.status).toBe(200);
    const decodedSurrogatePng = extractUtf8Filename(
      surrogatePngRes.headers.get("content-disposition"),
    );
    expect(decodedSurrogatePng).toBe("星象官\uFFFD档案.png");

    // Direct helper coverage for unpaired high/low surrogates and astral truncation
    expect(sanitizeExportFilename(loneSurrogateName, "json")).toBe(
      "星象官\uFFFD档案.json",
    );
    expect(sanitizeExportFilename("星象官\uDC00档案", "png")).toBe(
      "星象官\uFFFD档案.png",
    );
    expect(sanitizeExportFilename("星象官\uD83D", "json")).toBe("星象官\uFFFD.json");
    expect(sanitizeExportFilename(`${astralBoundaryName}extra`, "json")).toBe(
      `${astralBoundaryName}.json`,
    );
  });

  it("commits character import and embedded lorebook sync atomically in a single transaction without nested BEGIN IMMEDIATE (R3-N5)", async () => {
    const { db } = createTestContext();
    openDbs.push(db);

    const cardWithBook = {
      spec: "chara_card_v2",
      spec_version: "2.0",
      data: {
        name: "原子导入测试角色",
        description: "附带内嵌世界书。",
        character_book: {
          name: "测试内嵌世界书",
          description: "验证单事务回滚",
          entries: [
            {
              id: 1,
              name: "条目1",
              keys: ["测试"],
              content: "条目正文",
              enabled: true,
            },
          ],
        },
      },
    };
    const jsonBytes = new TextEncoder().encode(JSON.stringify(cardWithBook));

    // When onCharacterBookExtractedInTx throws, character row MUST roll back to 0
    expect(() =>
      importCharacterBuffer(
        {
          db,
          onCharacterBookExtractedInTx: () => {
            throw new Error("simulated_lorebook_sync_failure");
          },
        },
        { buffer: jsonBytes, filename: "atomic.json", contentType: "application/json" },
      ),
    ).toThrow("simulated_lorebook_sync_failure");

    const charCount = db
      .prepare("SELECT COUNT(*) AS cnt FROM characters")
      .get() as { cnt: number };
    expect(charCount.cnt).toBe(0);

    // End-to-end via createServerRuntime succeeds without nested transaction error and syncs lorebook atomically
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);
    const importRes = await runtime.app.request(
      "http://127.0.0.1:3001/api/characters/import",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cardWithBook),
      },
    );
    expect(importRes.status).toBe(201);
    const imported = v.parse(CharacterDtoSchema, await importRes.json());
    const syncedBooks = runtime.db
      .prepare("SELECT id, name FROM lorebooks WHERE character_id = ?")
      .all(imported.id) as Array<{ id: string; name: string }>;
    expect(syncedBooks).toHaveLength(1);
    expect(syncedBooks[0]?.name).toBe("测试内嵌世界书");
  });

  it("losslessly parses SillyTavern selectiveLogic, recursion flags, match_whole_words, and at_depth (4) into embeddedBook & lorebook_entries", async () => {
    const runtime = createServerRuntime({ devMode: true });
    openDbs.push(runtime.db);

    const stCard = {
      spec: "chara_card_v2",
      spec_version: "2.0",
      data: {
        name: "茶楼阿婆",
        description: "经营老字号早茶铺。",
        character_book: {
          name: "粤点图鉴",
          scan_depth: 4,
          token_budget: 2048,
          recursive_scanning: true,
          entries: [
            {
              uid: "dimsum-1",
              comment: "水晶虾饺",
              key: ["虾饺", "Har Gow"],
              keysecondary: ["外卖", "打包"],
              content: "现蒸水晶虾饺仅限堂食。",
              selective: true,
              selectiveLogic: 2,
              prevent_recursion: true,
              exclude_recursion: false,
              match_whole_words: true,
              order: 250,
              position: 4,
              depth: 0,
              sticky: 2,
            },
            {
              uid: "dimsum-2",
              comment: "叉烧包",
              keys: ["叉烧包"],
              secondary_keys: ["蜜汁", "老面"],
              content: "蜜汁老面叉烧包。",
              selective: true,
              position: "before_char",
              insertion_order: 180,
              extensions: {
                selectiveLogic: 3,
                prevent_recursion: false,
                exclude_recursion: true,
                match_whole_words: null,
                position: 4,
                depth: 3,
                sticky: 1,
              },
            },
          ],
        },
      },
    };

    const res = await runtime.app.request("http://127.0.0.1:3001/api/characters/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(stCard),
    });
    expect(res.status).toBe(201);
    const created = v.parse(CharacterDtoSchema, await res.json());
    expect(created.embeddedBook?.entries[0]).toMatchObject({
      uid: "dimsum-1",
      selectiveLogic: 2,
      preventRecursion: true,
      excludeRecursion: false,
      matchWholeWords: true,
      position: "at_depth",
      depth: 0,
      sticky: 2,
    });
    expect(created.embeddedBook?.entries[1]).toMatchObject({
      uid: "dimsum-2",
      selectiveLogic: 3,
      preventRecursion: false,
      excludeRecursion: true,
      matchWholeWords: false,
      position: "at_depth",
      depth: 3,
      sticky: 1,
    });

    const loreRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/lorebooks?characterId=${encodeURIComponent(created.id)}`,
    );
    expect(loreRes.status).toBe(200);
    const loreBody = (await loreRes.json()) as {
      lorebooks: Array<{
        entries: Array<{
          uid: string;
          selectiveLogic: number;
          preventRecursion: boolean;
          excludeRecursion: boolean;
          matchWholeWords: boolean;
          position: string;
          depth: number | null;
        }>;
      }>;
    };
    const byUid = new Map(
      loreBody.lorebooks[0]!.entries.map((entry) => [entry.uid, entry]),
    );
    expect(byUid.get("dimsum-1")).toMatchObject({
      selectiveLogic: 2,
      preventRecursion: true,
      excludeRecursion: false,
      matchWholeWords: true,
      position: "at_depth",
      depth: 0,
    });
    expect(byUid.get("dimsum-2")).toMatchObject({
      selectiveLogic: 3,
      preventRecursion: false,
      excludeRecursion: true,
      matchWholeWords: false,
      position: "at_depth",
      depth: 3,
    });

    // Simulate pre-0007 stored embedded_book_json missing the new keys
    runtime.db
      .prepare("UPDATE characters SET embedded_book_json = ? WHERE id = ?")
      .run(
        JSON.stringify({
          name: "Legacy",
          description: "",
          scanDepth: 4,
          tokenBudget: 512,
          recursiveScanning: false,
          entries: [
            {
              uid: "old-1",
              name: "Old",
              keys: ["k"],
              secondaryKeys: [],
              content: "legacy",
              enabled: true,
              constant: false,
              selective: false,
              useRegex: false,
              caseSensitive: false,
              insertionOrder: 100,
              position: "before_char",
              sticky: 0,
            },
          ],
        }),
        created.id,
      );
    const rereadRes = await runtime.app.request(
      `http://127.0.0.1:3001/api/characters/${encodeURIComponent(created.id)}`,
    );
    expect(rereadRes.status).toBe(200);
    const reread = v.parse(CharacterDtoSchema, await rereadRes.json());
    expect(reread.embeddedBookEntryCount).toBe(1);
    expect(reread.embeddedBook?.entries[0]?.selectiveLogic).toBe(0);
    expect(reread.embeddedBook?.entries[0]?.depth).toBeNull();
  });

  it("syncs edited character-linked lorebook back into character_book on JSON/PNG export and preserves empty alternate greeting slots (Slice 4D)", async () => {
    const runtime = createServerRuntime();
    openDbs.push(runtime.db);
    const { app } = runtime;

    const v3Card = {
      spec: "chara_card_v3",
      spec_version: "3.0",
      data: {
        name: "茶楼掌柜",
        description: "守着百年老字号茶楼。",
        first_mes: "请进。",
        alternate_greetings: ["", "午市开场白", "", "晚市开场白"],
        extensions: { custom_plugin: { keep: 42 } },
        character_book: {
          name: "茶楼原典",
          description: "初始简介",
          scan_depth: 6,
          token_budget: 1024,
          recursive_scanning: false,
          extensions: { book_meta: "preserve-me" },
          entries: [
            {
              id: 1,
              name: "旧词条",
              keys: ["旧词"],
              secondary_keys: [],
              content: "旧内容",
              enabled: true,
              constant: false,
              selective: false,
              insertion_order: 100,
              position: "before_char",
              use_regex: false,
              extensions: {
                position: 0,
                vendor_flag: "keep-entry-ext",
              },
            },
            {
              id: 2,
              name: "待删词条",
              keys: ["删除"],
              secondary_keys: [],
              content: "将会删除",
              enabled: true,
              constant: false,
              selective: false,
              insertion_order: 200,
              position: "after_char",
              use_regex: false,
            },
          ],
        },
      },
    };

    const importRes = await app.request(
      "http://127.0.0.1:3001/api/characters/import",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(v3Card),
      },
    );
    expect(importRes.status).toBe(201);
    const imported = v.parse(CharacterDtoSchema, await importRes.json());
    expect(imported.alternateGreetings).toEqual([
      "",
      "午市开场白",
      "",
      "晚市开场白",
    ]);

    // Update character keeping empty alternate greeting slots intact
    const patchCharRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${imported.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          alternateGreetings: ["", "午市开场白·改", "", "晚市开场白"],
        }),
      },
    );
    expect(patchCharRes.status).toBe(200);
    expect(
      v.parse(CharacterDtoSchema, await patchCharRes.json()).alternateGreetings,
    ).toEqual(["", "午市开场白·改", "", "晚市开场白"]);

    // Modify linked embedded lorebook: rename book, edit entry #1, delete entry #2, add entry #3
    const booksRes = await app.request(
      `http://127.0.0.1:3001/api/lorebooks?characterId=${encodeURIComponent(imported.id)}`,
    );
    const booksBody = (await booksRes.json()) as {
      lorebooks: Array<{
        id: string;
        entries: Array<{ id: string; uid: string; name: string }>;
      }>;
    };
    const book = booksBody.lorebooks[0]!;
    const entry1 = book.entries.find((e) => e.uid === "1")!;
    const entry2 = book.entries.find((e) => e.uid === "2")!;

    await app.request(`http://127.0.0.1:3001/api/lorebooks/${book.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: "茶楼修订典籍", scanDepth: 14 }),
    });
    await app.request(
      `http://127.0.0.1:3001/api/lorebooks/entries/${entry1.id}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: "最新修订内容",
          selective: true,
          selectiveLogic: 3,
          sticky: 5,
        }),
      },
    );
    await app.request(
      `http://127.0.0.1:3001/api/lorebooks/entries/${entry2.id}`,
      { method: "DELETE" },
    );
    await app.request(
      `http://127.0.0.1:3001/api/lorebooks/${book.id}/entries`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "新增虾饺",
          keys: ["虾饺"],
          content: "现包现蒸。",
          position: "at_depth",
          depth: 2,
          insertionOrder: 150,
        }),
      },
    );

    // Export JSON reflects latest lorebook edits AND preserves card/book/entry extensions
    const jsonExportRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${imported.id}/export?format=json`,
    );
    expect(jsonExportRes.status).toBe(200);
    const exportedJson = (await jsonExportRes.json()) as {
      data: {
        extensions: Record<string, unknown>;
        alternate_greetings: string[];
        character_book: {
          name: string;
          scan_depth: number;
          extensions: Record<string, unknown>;
          entries: Array<Record<string, unknown>>;
        };
      };
    };
    expect(exportedJson.data.extensions).toEqual({ custom_plugin: { keep: 42 } });
    expect(exportedJson.data.alternate_greetings).toEqual([
      "",
      "午市开场白·改",
      "",
      "晚市开场白",
    ]);
    expect(exportedJson.data.character_book.name).toBe("茶楼修订典籍");
    expect(exportedJson.data.character_book.scan_depth).toBe(14);
    expect(exportedJson.data.character_book.extensions).toEqual({
      book_meta: "preserve-me",
    });
    expect(exportedJson.data.character_book.entries).toHaveLength(2);
    expect(exportedJson.data.character_book.entries[0]?.["content"]).toBe(
      "最新修订内容",
    );
    expect(
      (
        exportedJson.data.character_book.entries[0]?.["extensions"] as Record<
          string,
          unknown
        >
      )?.["vendor_flag"],
    ).toBe("keep-entry-ext");
    expect(exportedJson.data.character_book.entries[1]?.["name"]).toBe("新增虾饺");

    // Export PNG also carries synced latest lorebook
    const pngExportRes = await app.request(
      `http://127.0.0.1:3001/api/characters/${imported.id}/export?format=png`,
    );
    expect(pngExportRes.status).toBe(200);
    const parsedPng = parseCharacterPng(
      new Uint8Array(await pngExportRes.arrayBuffer()),
    );
    expect(parsedPng.embeddedBook?.name).toBe("茶楼修订典籍");
    expect(parsedPng.embeddedBook?.entries).toHaveLength(2);
    expect(parsedPng.embeddedBook?.entries[0]?.content).toBe("最新修订内容");
    expect(parsedPng.embeddedBook?.entries[0]?.selectiveLogic).toBe(3);
    expect(parsedPng.embeddedBook?.entries[0]?.sticky).toBe(5);
    expect(parsedPng.embeddedBook?.entries[1]).toMatchObject({
      name: "新增虾饺",
      position: "at_depth",
      depth: 2,
    });

    // Deleting the linked embedded lorebook removes stale character_book on export
    await app.request(`http://127.0.0.1:3001/api/lorebooks/${book.id}`, {
      method: "DELETE",
    });
    const afterDelExport = (await (
      await app.request(
        `http://127.0.0.1:3001/api/characters/${imported.id}/export?format=json`,
      )
    ).json()) as { data: Record<string, unknown> };
    expect(afterDelExport.data["character_book"]).toBeUndefined();
  });

  it("preserves corrupt or non-object raw_card_json verbatim instead of wiping it during edits", () => {
    const stderrChunks: string[] = [];
    const origWrite = process.stderr.write.bind(process.stderr);
    process.stderr.write = ((chunk: string | Uint8Array) => {
      stderrChunks.push(
        typeof chunk === "string" ? chunk : Buffer.from(chunk).toString("utf8"),
      );
      return true;
    }) as typeof process.stderr.write;
    try {
      const corrupt = "{corrupt-card-secret-payload";
      expect(patchRawCardJson(corrupt, "v2", { name: "新名字" })).toBe(corrupt);
      expect(patchRawCardJson("[1,2,3]", "v1", { name: "新名字" })).toBe("[1,2,3]");
      const badData = JSON.stringify({ spec: "chara_card_v2", data: "not-an-object" });
      expect(patchRawCardJson(badData, "v2", { name: "新名字" })).toBe(badData);
    } finally {
      process.stderr.write = origWrite;
    }
    expect(stderrChunks.join("")).not.toContain("corrupt-card-secret-payload");
  });
});
