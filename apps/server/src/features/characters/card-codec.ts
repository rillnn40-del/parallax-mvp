import { crc32, deflateSync } from "node:zlib";
import {
  type CharacterSpecVersion,
  type CreateCharacterInput,
  type EmbeddedCharacterBook,
} from "@parallax/shared";
import textChunk from "png-chunk-text";
import extractChunks, { type PngChunk } from "png-chunks-extract";
import { AppError } from "../../lib/errors.ts";
import { normalizeCharacterBook } from "../../lib/st-book-codec.ts";

export { normalizeCharacterBook };

export const MAX_CHARACTER_CARD_BYTES = 20 * 1024 * 1024;

const PNG_SIGNATURE = Uint8Array.from([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a,
]);

export interface ParsedCharacterCard {
  readonly name: string;
  readonly description: string;
  readonly personality: string;
  readonly scenario: string;
  readonly firstMes: string;
  readonly alternateGreetings: string[];
  readonly mesExample: string;
  readonly creatorNotes: string;
  readonly systemPrompt: string;
  readonly postHistoryInstructions: string;
  readonly tags: string[];
  readonly creator: string;
  readonly characterVersion: string;
  readonly specVersion: CharacterSpecVersion;
  readonly embeddedBook: EmbeddedCharacterBook | null;
  readonly rawCardJson: string;
}

export interface CharacterCardPatch {
  readonly name?: string;
  readonly description?: string;
  readonly personality?: string;
  readonly scenario?: string;
  readonly firstMes?: string;
  readonly alternateGreetings?: string[];
  readonly mesExample?: string;
  readonly creatorNotes?: string;
  readonly systemPrompt?: string;
  readonly postHistoryInstructions?: string;
  readonly tags?: string[];
  readonly creator?: string;
  readonly characterVersion?: string;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function isPngBuffer(buf: Uint8Array): boolean {
  if (buf.byteLength < PNG_SIGNATURE.byteLength) {
    return false;
  }
  for (let i = 0; i < PNG_SIGNATURE.byteLength; i++) {
    if (buf[i] !== PNG_SIGNATURE[i]) {
      return false;
    }
  }
  return true;
}

/**
 * Validates chunk framing bounds before handing the buffer to `png-chunks-extract`
 * so a malformed length header cannot trigger oversized allocations.
 */
function assertPngChunkBounds(buf: Uint8Array): void {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let offset = PNG_SIGNATURE.byteLength;
  let foundIend = false;

  while (offset < buf.byteLength) {
    if (offset + 12 > buf.byteLength) {
      throw new AppError(
        400,
        "INVALID_PNG",
        "PNG file is truncated before chunk header completion.",
      );
    }
    const chunkLength = view.getUint32(offset, false);
    const nextOffset = offset + 12 + chunkLength;
    if (nextOffset > buf.byteLength || nextOffset < offset + 12) {
      throw new AppError(
        400,
        "INVALID_PNG",
        "PNG chunk length exceeds file bounds.",
      );
    }
    const name = String.fromCharCode(
      buf[offset + 4] ?? 0,
      buf[offset + 5] ?? 0,
      buf[offset + 6] ?? 0,
      buf[offset + 7] ?? 0,
    );
    offset = nextOffset;
    if (name === "IEND") {
      foundIend = true;
      break;
    }
  }

  if (!foundIend) {
    throw new AppError(400, "INVALID_PNG", "PNG file is missing IEND trailer.");
  }
}

function readStringField(
  source: Record<string, unknown>,
  root: Record<string, unknown>,
  key: string,
): string {
  const primary = source[key];
  if (typeof primary === "string") {
    return primary;
  }
  if (source !== root) {
    const fallback = root[key];
    if (typeof fallback === "string") {
      return fallback;
    }
  }
  return "";
}

function readStringArrayField(
  source: Record<string, unknown>,
  root: Record<string, unknown>,
  key: string,
): string[] {
  const raw =
    source[key] !== undefined
      ? source[key]
      : source !== root
        ? root[key]
        : undefined;
  if (!Array.isArray(raw)) {
    return [];
  }
  return raw.filter((item): item is string => typeof item === "string");
}

export function parseCharacterCardJson(rawObj: unknown): ParsedCharacterCard {
  if (!isPlainObject(rawObj)) {
    throw new AppError(
      400,
      "INVALID_CHARACTER_CARD",
      "Character card JSON must be an object.",
    );
  }

  let rawCardJson: string;
  try {
    rawCardJson = JSON.stringify(rawObj);
  } catch {
    throw new AppError(
      400,
      "INVALID_CHARACTER_CARD",
      "Character card JSON could not be serialized.",
    );
  }

  const spec = rawObj["spec"];
  const rawData = rawObj["data"];

  let specVersion: CharacterSpecVersion;
  let source: Record<string, unknown>;

  if (spec === "chara_card_v3") {
    if (!isPlainObject(rawData)) {
      throw new AppError(
        400,
        "INVALID_CHARACTER_CARD",
        "SillyTavern V3 card is missing a valid 'data' object.",
      );
    }
    specVersion = "v3";
    source = rawData;
  } else if (
    spec === "chara_card_v2" ||
    (isPlainObject(rawData) && typeof rawData["name"] === "string")
  ) {
    if (!isPlainObject(rawData)) {
      throw new AppError(
        400,
        "INVALID_CHARACTER_CARD",
        "SillyTavern V2 card is missing a valid 'data' object.",
      );
    }
    specVersion = "v2";
    source = rawData;
  } else if (typeof rawObj["name"] === "string") {
    specVersion = "v1";
    source = rawObj;
  } else {
    throw new AppError(
      400,
      "INVALID_CHARACTER_CARD",
      "Unrecognized character card structure; expected SillyTavern V1, V2, or V3 format.",
    );
  }

  const name = readStringField(source, rawObj, "name").trim();
  if (name.length === 0) {
    throw new AppError(
      400,
      "INVALID_CHARACTER_CARD",
      "Character card must provide a non-empty character name.",
    );
  }

  const bookRaw =
    source["character_book"] !== undefined
      ? source["character_book"]
      : source !== rawObj
        ? rawObj["character_book"]
        : undefined;

  return {
    name,
    description: readStringField(source, rawObj, "description"),
    personality: readStringField(source, rawObj, "personality"),
    scenario: readStringField(source, rawObj, "scenario"),
    firstMes: readStringField(source, rawObj, "first_mes"),
    alternateGreetings: readStringArrayField(
      source,
      rawObj,
      "alternate_greetings",
    ),
    mesExample: readStringField(source, rawObj, "mes_example"),
    creatorNotes: readStringField(source, rawObj, "creator_notes"),
    systemPrompt: readStringField(source, rawObj, "system_prompt"),
    postHistoryInstructions: readStringField(
      source,
      rawObj,
      "post_history_instructions",
    ),
    tags: readStringArrayField(source, rawObj, "tags"),
    creator: readStringField(source, rawObj, "creator"),
    characterVersion: readStringField(source, rawObj, "character_version"),
    specVersion,
    embeddedBook: normalizeCharacterBook(bookRaw),
    rawCardJson,
  };
}

export function parseCharacterPng(buf: Uint8Array): ParsedCharacterCard {
  if (buf.byteLength > MAX_CHARACTER_CARD_BYTES) {
    throw new AppError(
      413,
      "PAYLOAD_TOO_LARGE",
      "Character card file exceeds the 20 MB maximum size limit.",
    );
  }

  if (!isPngBuffer(buf)) {
    throw new AppError(
      400,
      "INVALID_PNG",
      "Uploaded file does not have a valid PNG magic signature.",
    );
  }

  assertPngChunkBounds(buf);

  let chunks: PngChunk[];
  try {
    chunks = extractChunks(buf);
  } catch (err) {
    const detail = err instanceof Error ? err.message : "Corrupted PNG chunks.";
    throw new AppError(400, "INVALID_PNG", `Invalid PNG structure: ${detail}`);
  }

  let ccv3Text: string | null = null;
  let charaText: string | null = null;

  for (const chunk of chunks) {
    if (chunk.name !== "tEXt") {
      continue;
    }
    try {
      const decoded = textChunk.decode(chunk.data);
      const keyword = decoded.keyword.toLowerCase();
      if (keyword === "ccv3" && decoded.text.trim().length > 0) {
        ccv3Text = decoded.text;
      } else if (keyword === "chara" && decoded.text.trim().length > 0) {
        charaText = decoded.text;
      }
    } catch {
      // Ignore unrelated malformed tEXt chunks; failure triggers below if neither card chunk is present.
    }
  }

  const selectedEncoded = ccv3Text ?? charaText;
  if (!selectedEncoded) {
    throw new AppError(
      400,
      "MISSING_CHARACTER_DATA",
      "PNG file does not contain SillyTavern 'ccv3' or 'chara' metadata chunks.",
    );
  }

  let parsedJson: unknown;
  try {
    const jsonString = Buffer.from(selectedEncoded.trim(), "base64").toString(
      "utf8",
    );
    parsedJson = JSON.parse(jsonString);
  } catch {
    throw new AppError(
      400,
      "INVALID_CHARACTER_CARD",
      "PNG character chunk is not valid base64-encoded UTF-8 JSON.",
    );
  }

  return parseCharacterCardJson(parsedJson);
}

const V1_MIRROR_FIELDS: ReadonlyArray<
  readonly [keyof CharacterCardPatch, string]
> = [
  ["name", "name"],
  ["description", "description"],
  ["personality", "personality"],
  ["scenario", "scenario"],
  ["firstMes", "first_mes"],
  ["mesExample", "mes_example"],
];

const ALL_CARD_PATCH_FIELDS: ReadonlyArray<
  readonly [keyof CharacterCardPatch, string]
> = [
  ["name", "name"],
  ["description", "description"],
  ["personality", "personality"],
  ["scenario", "scenario"],
  ["firstMes", "first_mes"],
  ["alternateGreetings", "alternate_greetings"],
  ["mesExample", "mes_example"],
  ["creatorNotes", "creator_notes"],
  ["systemPrompt", "system_prompt"],
  ["postHistoryInstructions", "post_history_instructions"],
  ["tags", "tags"],
  ["creator", "creator"],
  ["characterVersion", "character_version"],
];

export function patchRawCardJson(
  rawCardJson: string,
  specVersion: CharacterSpecVersion,
  patch: CharacterCardPatch,
): string {
  let root: Record<string, unknown>;
  try {
    const parsed: unknown = JSON.parse(rawCardJson);
    if (!isPlainObject(parsed)) {
      process.stderr.write(
        `${JSON.stringify({ component: "character-codec", event: "raw_card_json_non_object_preserved", specVersion })}\n`,
      );
      return rawCardJson;
    }
    root = parsed;
  } catch {
    process.stderr.write(
      `${JSON.stringify({ component: "character-codec", event: "raw_card_json_parse_failed_preserved", specVersion })}\n`,
    );
    return rawCardJson;
  }

  if (specVersion === "v1") {
    for (const [patchKey, jsonKey] of ALL_CARD_PATCH_FIELDS) {
      const value = patch[patchKey];
      if (value !== undefined) {
        root[jsonKey] = Array.isArray(value) ? [...value] : value;
      }
    }
    return JSON.stringify(root);
  }

  if (!isPlainObject(root["data"])) {
    process.stderr.write(
      `${JSON.stringify({ component: "character-codec", event: "raw_card_data_non_object_preserved", specVersion })}\n`,
    );
    return rawCardJson;
  }
  const data = root["data"] as Record<string, unknown>;

  if (typeof root["spec"] !== "string") {
    root["spec"] = specVersion === "v3" ? "chara_card_v3" : "chara_card_v2";
  }
  if (typeof root["spec_version"] !== "string") {
    root["spec_version"] = specVersion === "v3" ? "3.0" : "2.0";
  }

  for (const [patchKey, jsonKey] of ALL_CARD_PATCH_FIELDS) {
    const value = patch[patchKey];
    if (value !== undefined) {
      data[jsonKey] = Array.isArray(value) ? [...value] : value;
    }
  }

  // Keep optional top-level V1 mirror fields in sync only if already present on the card
  for (const [patchKey, jsonKey] of V1_MIRROR_FIELDS) {
    const value = patch[patchKey];
    if (value !== undefined && Object.prototype.hasOwnProperty.call(root, jsonKey)) {
      root[jsonKey] = value;
    }
  }

  return JSON.stringify(root);
}

export function buildDefaultRawCardJson(input: CreateCharacterInput): string {
  return JSON.stringify({
    spec: "chara_card_v2",
    spec_version: "2.0",
    data: {
      name: input.name,
      description: input.description,
      personality: input.personality,
      scenario: input.scenario,
      first_mes: input.firstMes,
      alternate_greetings: [...input.alternateGreetings],
      mes_example: input.mesExample,
      creator_notes: input.creatorNotes,
      system_prompt: input.systemPrompt,
      post_history_instructions: input.postHistoryInstructions,
      tags: [...input.tags],
      creator: input.creator,
      character_version: input.characterVersion,
      extensions: {},
    },
  });
}

function createMinimalCarrierChunks(): PngChunk[] {
  const ihdrData = new Uint8Array(13);
  const ihdrView = new DataView(ihdrData.buffer);
  ihdrView.setUint32(0, 1, false); // width = 1
  ihdrView.setUint32(4, 1, false); // height = 1
  ihdrData[8] = 8; // bit depth = 8
  ihdrData[9] = 6; // color type = RGBA
  ihdrData[10] = 0; // compression = deflate
  ihdrData[11] = 0; // filter = adaptive
  ihdrData[12] = 0; // interlace = none

  // Filter byte (0) + single dark neutral pixel (RGBA)
  const rawScanline = Uint8Array.from([0, 24, 24, 27, 255]);
  const idatData = new Uint8Array(deflateSync(rawScanline));

  return [
    { name: "IHDR", data: ihdrData },
    { name: "IDAT", data: idatData },
    { name: "IEND", data: new Uint8Array(0) },
  ];
}

function serializePngChunks(chunks: readonly PngChunk[]): Uint8Array {
  let totalSize = PNG_SIGNATURE.byteLength;
  for (const chunk of chunks) {
    totalSize += 12 + chunk.data.byteLength;
  }

  const output = new Uint8Array(totalSize);
  const view = new DataView(output.buffer);
  output.set(PNG_SIGNATURE, 0);

  let offset = PNG_SIGNATURE.byteLength;
  for (const chunk of chunks) {
    const dataLen = chunk.data.byteLength;
    view.setUint32(offset, dataLen, false);
    const typeStart = offset + 4;
    for (let i = 0; i < 4; i++) {
      output[typeStart + i] = chunk.name.charCodeAt(i);
    }
    output.set(chunk.data, offset + 8);
    const crcStart = offset + 8 + dataLen;
    const checksum = crc32(output.subarray(typeStart, crcStart));
    view.setUint32(crcStart, checksum, false);
    offset = crcStart + 4;
  }

  return output;
}

export function encodeCharacterPng(
  basePng: Uint8Array | null,
  rawCardJson: string,
  specVersion: CharacterSpecVersion,
): Uint8Array {
  let sourceChunks: PngChunk[];
  if (basePng && basePng.byteLength > 0) {
    if (!isPngBuffer(basePng)) {
      throw new AppError(
        400,
        "INVALID_PNG",
        "Stored avatar buffer does not have a valid PNG signature.",
      );
    }
    assertPngChunkBounds(basePng);
    try {
      sourceChunks = extractChunks(basePng);
    } catch (err) {
      const detail =
        err instanceof Error ? err.message : "Corrupted base PNG image.";
      throw new AppError(400, "INVALID_PNG", detail);
    }
  } else {
    sourceChunks = createMinimalCarrierChunks();
  }

  const preservedBeforeIend: PngChunk[] = [];
  let iendChunk: PngChunk = { name: "IEND", data: new Uint8Array(0) };

  for (const chunk of sourceChunks) {
    if (chunk.name === "IEND") {
      iendChunk = chunk;
      continue;
    }
    if (chunk.name === "tEXt") {
      try {
        const decoded = textChunk.decode(chunk.data);
        const keyword = decoded.keyword.toLowerCase();
        if (keyword === "chara" || keyword === "ccv3") {
          continue;
        }
      } catch {
        // Keep unrecognized tEXt chunks intact.
      }
    }
    preservedBeforeIend.push(chunk);
  }

  const base64Payload = Buffer.from(rawCardJson, "utf8").toString("base64");
  const injectedChunks: PngChunk[] = [];

  if (specVersion === "v3") {
    injectedChunks.push(textChunk.encode("ccv3", base64Payload));
    injectedChunks.push(textChunk.encode("chara", base64Payload));
  } else {
    injectedChunks.push(textChunk.encode("chara", base64Payload));
  }

  return serializePngChunks([
    ...preservedBeforeIend,
    ...injectedChunks,
    iendChunk,
  ]);
}
