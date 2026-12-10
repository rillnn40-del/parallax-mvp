import { AppError } from "./errors.ts";

export const MULTIPART_ENVELOPE_HEADROOM_BYTES = 64 * 1024;

const FORBIDDEN_FILENAME_CHARS = new Set([
  "/",
  "\\",
  ":",
  "*",
  "?",
  '"',
  "<",
  ">",
  "|",
]);

function toWellFormedString(input: string): string {
  let out = "";
  for (let i = 0; i < input.length; i += 1) {
    const code = input.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff) {
      if (i + 1 < input.length) {
        const next = input.charCodeAt(i + 1);
        if (next >= 0xdc00 && next <= 0xdfff) {
          out += input.slice(i, i + 2);
          i += 1;
          continue;
        }
      }
      out += "\uFFFD";
    } else if (code >= 0xdc00 && code <= 0xdfff) {
      out += "\uFFFD";
    } else {
      out += input.charAt(i);
    }
  }
  return out;
}

export function sanitizeExportFilename(
  name: string,
  ext: string,
  fallbackBase = "export",
): string {
  let sanitized = "";
  for (const ch of name) {
    const code = ch.charCodeAt(0);
    if (code < 0x20 || code === 0x7f || FORBIDDEN_FILENAME_CHARS.has(ch)) {
      sanitized += "_";
    } else {
      sanitized += ch;
    }
  }
  const normalized = toWellFormedString(sanitized)
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^\.+|\.+$/g, "");
  const cleaned = Array.from(normalized).slice(0, 80).join("");
  const base = cleaned.length > 0 ? cleaned : fallbackBase;
  return `${base}.${ext}`;
}

export function buildContentDisposition(
  filename: string,
  fallbackAsciiBase = "export",
): string {
  const dotIdx = filename.lastIndexOf(".");
  const ext = dotIdx > 0 ? filename.slice(dotIdx) : "";
  const rawBase = dotIdx > 0 ? filename.slice(0, dotIdx) : filename;
  const asciiBase = rawBase
    .replace(/[^A-Za-z0-9._ -]/g, "_")
    .replace(/^_+|_+$/g, "");
  const safeAscii = `${asciiBase.length > 0 ? asciiBase : fallbackAsciiBase}${ext}`;
  const encodedUtf8 = encodeURIComponent(filename);
  return `attachment; filename="${safeAscii}"; filename*=UTF-8''${encodedUtf8}`;
}

export async function readRequestBytesWithLimit(
  req: Request,
  maxBytes: number,
  tooLargeMessage: string,
): Promise<Uint8Array> {
  const contentLengthHeader = req.headers.get("content-length");
  if (contentLengthHeader !== null) {
    const parsedLength = Number(contentLengthHeader);
    if (Number.isFinite(parsedLength) && parsedLength > maxBytes) {
      throw new AppError(413, "PAYLOAD_TOO_LARGE", tooLargeMessage);
    }
  }

  if (!req.body) {
    return new Uint8Array(0);
  }

  const reader = req.body.getReader();
  const chunks: Uint8Array[] = [];
  let totalBytes = 0;

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      if (!value) {
        continue;
      }
      totalBytes += value.byteLength;
      if (totalBytes > maxBytes) {
        await reader.cancel();
        throw new AppError(413, "PAYLOAD_TOO_LARGE", tooLargeMessage);
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }

  const merged = new Uint8Array(totalBytes);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}
