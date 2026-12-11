import { describe, expect, it } from "vitest";
import {
  ApiHttpError,
  downloadLorebookExport,
  downloadSessionExport,
  formatCalibratedRelativeTime,
  importLorebookJsonPayload,
  isConflictError,
  parseDownloadFilename,
  uploadLorebookJsonFile,
} from "./api.ts";
import { queryKeys } from "./queryKeys.ts";

describe("formatCalibratedRelativeTime", () => {
  it("renders em-dash for missing values and clamps negative clock skew to zero", () => {
    expect(formatCalibratedRelativeTime(null, 1_000_000)).toBe("—");
    expect(formatCalibratedRelativeTime(Number.NaN, 1_000_000)).toBe("—");

    // Client clock lags server by 10 seconds -> never renders negative "-10s"
    expect(formatCalibratedRelativeTime(1_010_000, 1_000_000, 0)).toBe("刚刚");
    expect(formatCalibratedRelativeTime(1_000_000, 1_025_000, 0)).toBe("25 秒前");
    expect(formatCalibratedRelativeTime(1_000_000, 1_300_000, 0)).toBe("5 分钟前");

    const hourMs = 3_600_000;
    const baseNow = 100 * hourMs;
    expect(formatCalibratedRelativeTime(baseNow - 23 * hourMs, baseNow, 0)).toBe(
      "23 小时前",
    );
    expect(formatCalibratedRelativeTime(baseNow - 24 * hourMs, baseNow, 0)).toBe(
      "昨天",
    );
    expect(formatCalibratedRelativeTime(baseNow - 47 * hourMs, baseNow, 0)).toBe(
      "昨天",
    );
    expect(formatCalibratedRelativeTime(baseNow - 59 * hourMs, baseNow, 0)).toBe(
      "2 天前",
    );
    expect(formatCalibratedRelativeTime(baseNow - 72 * hourMs, baseNow, 0)).toBe(
      "3 天前",
    );
  });
});

describe("isConflictError (Slice 4C)", () => {
  it("matches strictly HTTP 412 or CONFLICT_STALE_VERSION and never misclassifies 409 stream locks", () => {
    expect(
      isConflictError(new ApiHttpError("stale", 412, "PRECONDITION_FAILED")),
    ).toBe(true);
    expect(
      isConflictError(new ApiHttpError("stale", 412, "CONFLICT_STALE_VERSION")),
    ).toBe(true);
    expect(
      isConflictError(new ApiHttpError("stale", 409, "CONFLICT_STALE_VERSION")),
    ).toBe(true);

    // 409 operational locks MUST NOT trigger optimistic-version conflict banners
    expect(
      isConflictError(
        new ApiHttpError("streaming", 409, "SESSION_STREAM_ACTIVE"),
      ),
    ).toBe(false);
    expect(
      isConflictError(
        new ApiHttpError("reindexing", 409, "MEMORY_REINDEX_IN_PROGRESS"),
      ),
    ).toBe(false);
    expect(isConflictError(new ApiHttpError("busy", 409, "CONFLICT"))).toBe(
      false,
    );
    expect(isConflictError(new Error("stale"))).toBe(false);
    expect(isConflictError(undefined)).toBe(false);
  });
});

describe("Slice 4D import/export API wrappers & presets queryKeys", () => {
  it("exposes stable presets query keys", () => {
    expect(queryKeys.presets()).toEqual(["prompt-presets"]);
    expect(queryKeys.preset("preset_1")).toEqual(["prompt-presets", "preset_1"]);
    expect(queryKeys.preset(null)).toEqual(["prompt-presets", null]);
  });

  it("uploads lorebook JSON files via multipart/form-data with optional characterId and name", async () => {
    let capturedUrl = "";
    let capturedInit: RequestInit | undefined;
    const fakeBook = {
      id: "lbk_1",
      name: "茶楼典籍",
      description: "",
      characterId: "char_1",
      sourceKind: "imported",
      scanDepth: 8,
      tokenBudget: 1024,
      recursiveScanning: true,
      enabled: true,
      entries: [],
      version: 1,
      createdAtMs: 1,
      updatedAtMs: 1,
    };

    const mockFetch: typeof fetch = async (input, init) => {
      capturedUrl = String(input);
      capturedInit = init;
      return new Response(JSON.stringify(fakeBook), {
        status: 201,
        headers: { "Content-Type": "application/json" },
      });
    };

    const file = new File(['{"entries":[]}'], "book.json", {
      type: "application/json",
    });
    const res = await uploadLorebookJsonFile(file, {
      characterId: "char_1",
      name: "茶楼典籍",
      fetchImpl: mockFetch,
    });
    expect(res.id).toBe("lbk_1");
    expect(capturedUrl).toBe("/api/lorebooks/import");
    expect(capturedInit?.method).toBe("POST");
    expect(capturedInit?.credentials).toBe("same-origin");
    expect(capturedInit?.body).toBeInstanceOf(FormData);
    const fd = capturedInit?.body as FormData;
    expect(fd.get("characterId")).toBe("char_1");
    expect(fd.get("name")).toBe("茶楼典籍");
    expect(fd.get("file")).toBeInstanceOf(File);
  });

  it("imports raw JSON lorebook payloads with encoded query params and throws ApiHttpError on 413", async () => {
    const urls: string[] = [];
    const okFetch: typeof fetch = async (input) => {
      urls.push(String(input));
      return new Response(JSON.stringify({ id: "lbk_2", name: "测试" }), {
        status: 201,
        headers: { "Content-Type": "application/json" },
      });
    };

    await importLorebookJsonPayload(
      { entries: {} },
      { characterId: "char_9", name: "雾港", fetchImpl: okFetch },
    );
    expect(urls[0]).toBe(
      "/api/lorebooks/import?characterId=char_9&name=%E9%9B%BE%E6%B8%AF",
    );

    const tooLargeFetch: typeof fetch = async () =>
      new Response(
        JSON.stringify({
          error: {
            code: "PAYLOAD_TOO_LARGE",
            message: "Lorebook exceeds 5 MiB",
            requestId: "req_1",
          },
          serverNowMs: 1000,
        }),
        { status: 413, headers: { "Content-Type": "application/json" } },
      );

    await expect(
      importLorebookJsonPayload({ entries: {} }, { fetchImpl: tooLargeFetch }),
    ).rejects.toMatchObject({ status: 413, code: "PAYLOAD_TOO_LARGE" });
  });

  it("downloads lorebook and session exports (json & jsonl) decoding UTF-8 Content-Disposition filenames", async () => {
    const mockFetch: typeof fetch = async (input) => {
      const url = String(input);
      if (url.includes("/api/lorebooks/")) {
        return new Response('{"entries":{}}', {
          status: 200,
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Content-Disposition":
              "attachment; filename=\"lorebook.json\"; filename*=UTF-8''%E8%8C%B6%E6%A5%BC.json",
          },
        });
      }
      return new Response('{"type":"meta"}\n', {
        status: 200,
        headers: {
          "Content-Type": "application/x-ndjson; charset=utf-8",
          "Content-Disposition":
            "attachment; filename=\"session.jsonl\"; filename*=UTF-8''%E5%AF%B9%E8%AF%9D%E5%A4%87%E4%BB%BD.jsonl",
        },
      });
    };

    const bookOut = await downloadLorebookExport("lbk_1", "fallback", mockFetch);
    expect(bookOut.filename).toBe("茶楼.json");
    expect(await bookOut.blob.text()).toBe('{"entries":{}}');

    const sessOut = await downloadSessionExport(
      "sess_1",
      "jsonl",
      "fallback",
      mockFetch,
    );
    expect(sessOut.filename).toBe("对话备份.jsonl");
    expect(await sessOut.blob.text()).toBe('{"type":"meta"}\n');
    expect(parseDownloadFilename(null, "我的会话", "jsonl")).toBe(
      "我的会话.jsonl",
    );
  });
});
