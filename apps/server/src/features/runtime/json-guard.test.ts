import * as v from "valibot";
import { describe, expect, it } from "vitest";
import {
  decodeStructuredJsonObject,
  extractBalancedJsonObject,
} from "./json-guard.ts";

const SamplePayloadSchema = v.object({
  worldTick: v.pipe(v.string(), v.minLength(1)),
  tension: v.pipe(v.number(), v.minValue(0), v.maxValue(1)),
  chekhovGuns: v.optional(
    v.array(
      v.object({
        title: v.string(),
        stage: v.picklist(["planted", "simmering", "primed", "fired"]),
      }),
    ),
    [],
  ),
  prewarmedBrief: v.pipe(v.string(), v.minLength(1)),
});

describe("S1 — json-guard structured JSON extraction, repair & error attribution", () => {
  it("parses valid strict JSON object without invoking repair", () => {
    const raw = JSON.stringify({
      worldTick: "海雾低垂，钟楼发条发出轻微的金属呻吟。",
      tension: 0.45,
      prewarmedBrief: "陆怀舟按住桌角，静静等待对方开口。",
    });
    const res = decodeStructuredJsonObject({
      raw,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(res).toEqual({
      ok: true,
      repaired: false,
      value: {
        worldTick: "海雾低垂，钟楼发条发出轻微的金属呻吟。",
        tension: 0.45,
        chekhovGuns: [],
        prewarmedBrief: "陆怀舟按住桌角，静静等待对方开口。",
      },
    });
  });

  it("strips <think>/<thought> tags and markdown fences and scans balanced braces ignoring trailing chatter", () => {
    const raw = [
      "<think>先分析当前张力 {内部思考不完整</think>",
      "下面是结果：",
      "```json",
      '{"worldTick":"雨声敲打铜窗 {不该打断括号}","tension":0.52,"prewarmedBrief":"氛围凝滞。"}',
      "```",
      "附注：多余的 } 与 {\"ignored\": true}",
    ].join("\n");

    const extracted = extractBalancedJsonObject(raw);
    expect(extracted).toBe(
      '{"worldTick":"雨声敲打铜窗 {不该打断括号}","tension":0.52,"prewarmedBrief":"氛围凝滞。"}',
    );

    const res = decodeStructuredJsonObject({
      raw,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.repaired).toBe(false);
      expect(res.value.tension).toBe(0.52);
    }
  });

  it("repairs trailing commas, comments, and fenced minor syntax glitches when stopReason !== length", () => {
    const raw = [
      "```json",
      "{",
      '  "worldTick": "雾笛拉响。", // inline comment',
      '  "tension": 0.61,',
      '  "chekhovGuns": [',
      '    { "title": "备用铜钥匙", "stage": "simmering", },',
      "  ],",
      '  "prewarmedBrief": "林栀抬灯示意，神色克制。",',
      "}",
      "```",
    ].join("\n");

    const res = decodeStructuredJsonObject({
      raw,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(res.ok).toBe(true);
    if (res.ok) {
      expect(res.repaired).toBe(true);
      expect(res.value.chekhovGuns).toEqual([
        { title: "备用铜钥匙", stage: "simmering" },
      ]);
    }
  });

  it("classifies truncated JSON with stopReason=length as truncated_length without calling jsonrepair", () => {
    const truncated =
      '{"worldTick":"潮汐退去，礁石露出半截缆绳。","tension":0.48,"prewarmedBrief":"被预算截断的半截简报';
    const res = decodeStructuredJsonObject({
      raw: truncated,
      stopReason: "length",
      schema: SamplePayloadSchema,
    });
    expect(res).toEqual({
      ok: false,
      reason: "truncated_length",
      repaired: false,
    });
  });

  it("classifies empty outputs, missing objects, invalid JSON, and schema mismatches with safe dot paths", () => {
    expect(
      decodeStructuredJsonObject({
        raw: "   <think>only thought</think>  ",
        stopReason: "stop",
        schema: SamplePayloadSchema,
      }),
    ).toEqual({
      ok: false,
      reason: "empty_output",
      repaired: false,
    });

    expect(
      decodeStructuredJsonObject({
        raw: "NOT VALID JSON AT ALL",
        stopReason: "stop",
        schema: SamplePayloadSchema,
      }),
    ).toEqual({
      ok: false,
      reason: "missing_json_object",
      repaired: false,
    });

    expect(
      decodeStructuredJsonObject({
        raw: "[1, 2, 3]",
        stopReason: "stop",
        schema: SamplePayloadSchema,
      }),
    ).toEqual({
      ok: false,
      reason: "missing_json_object",
      repaired: false,
    });

    const unbalancedRes = decodeStructuredJsonObject({
      raw: "{broken",
      stopReason: "stop",
      schema: SamplePayloadSchema,
      repairJson: () => {
        throw new Error("cannot repair");
      },
    });
    expect(unbalancedRes).toEqual({
      ok: false,
      reason: "unbalanced_json",
      repaired: false,
    });

    const invalidRes = decodeStructuredJsonObject({
      raw: "{broken}",
      stopReason: "stop",
      schema: SamplePayloadSchema,
      repairJson: () => {
        throw new Error("cannot repair");
      },
    });
    expect(invalidRes).toEqual({
      ok: false,
      reason: "invalid_json",
      repaired: false,
    });

    const mismatchRes = decodeStructuredJsonObject({
      raw: JSON.stringify({
        worldTick: "secret-prose-must-not-leak",
        tension: 0.4,
        chekhovGuns: [{ title: "铜钥匙", stage: "unknown_stage" }],
        prewarmedBrief: "ok",
      }),
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(mismatchRes).toEqual({
      ok: false,
      reason: "schema_mismatch",
      repaired: false,
      validationPath: "chekhovGuns.0.stage",
    });
    expect(JSON.stringify(mismatchRes)).not.toContain(
      "secret-prose-must-not-leak",
    );
  });

  it("refuses to silently repair truncated JSON even when stopReason is stop (DeepSeek false-stop guard)", () => {
    // 1) Truncated mid-string with no closing brace -> unbalanced_json
    const truncatedMidString =
      '{"worldTick":"海雾低垂。","tension":0.4,"prewarmedBrief":"被截断的半截简';
    expect(
      decodeStructuredJsonObject({
        raw: truncatedMidString,
        stopReason: "stop",
        schema: SamplePayloadSchema,
      }),
    ).toEqual({
      ok: false,
      reason: "unbalanced_json",
      repaired: false,
    });

    // 2) Truncated inside second array object -> unbalanced_json (must NOT slice at 1st object's '}' and drop trailing hooks)
    const truncatedMidArray =
      '{"worldTick":"海雾低垂。","tension":0.4,"prewarmedBrief":"完整简报。","chekhovGuns":[{"title":"铜钥匙","stage":"planted"},{"title":"未完';
    expect(
      decodeStructuredJsonObject({
        raw: truncatedMidArray,
        stopReason: "stop",
        schema: SamplePayloadSchema,
      }),
    ).toEqual({
      ok: false,
      reason: "unbalanced_json",
      repaired: false,
    });

    // 3) Complete object with odd unescaped inner quote still repairs safely
    const completeOddQuote =
      '{"worldTick":"门框刻着 6" 划痕。","tension":0.45,"prewarmedBrief":"气氛紧绷。"}';
    const oddQuoteRes = decodeStructuredJsonObject({
      raw: completeOddQuote,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(oddQuoteRes.ok).toBe(true);
    if (oddQuoteRes.ok) {
      expect(oddQuoteRes.repaired).toBe(true);
    }

    // 4) Complete object with paired unescaped ASCII double quotes inside RP dialogue repairs safely
    const completeDialogueQuotes =
      '{"worldTick":"陆怀舟低声说："别碰那扇门。"","tension":0.45,"prewarmedBrief":"气氛紧绷。"}';
    const dialogueQuoteRes = decodeStructuredJsonObject({
      raw: completeDialogueQuotes,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(dialogueQuoteRes.ok).toBe(true);
    if (dialogueQuoteRes.ok) {
      expect(dialogueQuoteRes.repaired).toBe(true);
      expect(dialogueQuoteRes.value.worldTick).toContain("别碰那扇门");
    }

    // 5) Commented and single-quoted truncated objects must NOT descend into nested child objects
    //    (even under an all-optional defaulted schema!)
    const allOptionalSchema = v.object({
      memories: v.optional(v.array(v.object({ content: v.string() })), []),
    });
    const commentedTruncated = [
      "{",
      "  // leading comment before truncated memories array",
      '  "memories": [{"content": "陆怀舟"}, {"content": "未完',
    ].join("\n");
    expect(
      decodeStructuredJsonObject({
        raw: commentedTruncated,
        stopReason: "stop",
        schema: allOptionalSchema,
      }),
    ).toEqual({
      ok: false,
      reason: "unbalanced_json",
      repaired: false,
    });

    const singleQuotedTruncated =
      "{'memories':[{'content':'陆怀舟'},{'content':'未完";
    expect(
      decodeStructuredJsonObject({
        raw: singleQuotedTruncated,
        stopReason: "stop",
        schema: allOptionalSchema,
      }),
    ).toEqual({
      ok: false,
      reason: "unbalanced_json",
      repaired: false,
    });

    // 6) Complete odd-quote JSON with URL `https://` or trailing commentary still repairs cleanly
    const oddQuoteWithUrl =
      '{"worldTick":"门框刻着 6" 划痕 https://example.test/log","tension":0.45,"prewarmedBrief":"气氛紧绷。"}';
    const urlRes = decodeStructuredJsonObject({
      raw: oddQuoteWithUrl,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(urlRes.ok).toBe(true);
    if (urlRes.ok) {
      expect(urlRes.repaired).toBe(true);
      expect(urlRes.value.worldTick).toContain("https://example.test/log");
    }

    const oddQuoteWithTrailingProse =
      '{"worldTick":"门框刻着 6" 划痕。","tension":0.45,"prewarmedBrief":"气氛紧绷。"}\n以上为本轮结果。';
    const trailingRes = decodeStructuredJsonObject({
      raw: oddQuoteWithTrailingProse,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(trailingRes.ok).toBe(true);
    if (trailingRes.ok) {
      expect(trailingRes.repaired).toBe(true);
    }

    // 7) Fenced truncated JSON must NOT be masked as invalid_json by an earlier prose {placeholder}
    const proseThenTruncatedFence = [
      "Format {worldTick}:",
      "```json",
      '{"worldTick":"海雾低垂。","tension":0.4,"prewarmedBrief":"未完',
      "```",
    ].join("\n");
    expect(
      decodeStructuredJsonObject({
        raw: proseThenTruncatedFence,
        stopReason: "stop",
        schema: SamplePayloadSchema,
      }),
    ).toEqual({
      ok: false,
      reason: "unbalanced_json",
      repaired: false,
    });
  });

  it("recovers valid JSON objects after preamble braces or earlier non-JSON fences and clamps raw validation keys", () => {
    const withPlaceholder =
      'Format {worldTick}: {"worldTick":"潮声渐近。","tension":0.42,"prewarmedBrief":"静候回应。"}';
    const res1 = decodeStructuredJsonObject({
      raw: withPlaceholder,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(res1.ok).toBe(true);
    if (res1.ok) {
      expect(res1.repaired).toBe(false);
      expect(res1.value.worldTick).toBe("潮声渐近。");
    }

    const withStrayOpenBrace =
      'Note { draft: {"worldTick":"灯火晃动。","tension":0.38,"prewarmedBrief":"暗流涌动。"}';
    const res2 = decodeStructuredJsonObject({
      raw: withStrayOpenBrace,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(res2.ok).toBe(true);
    if (res2.ok) {
      expect(res2.value.worldTick).toBe("灯火晃动。");
    }

    const multiFence = [
      "```txt",
      "{placeholder_not_json}",
      "```",
      "```json",
      '{"worldTick":"第二围栏生效。","tension":0.5,"prewarmedBrief":"正常推进。"}',
      "```",
    ].join("\n");
    const res3 = decodeStructuredJsonObject({
      raw: multiFence,
      stopReason: "stop",
      schema: SamplePayloadSchema,
    });
    expect(res3.ok).toBe(true);
    if (res3.ok) {
      expect(res3.value.worldTick).toBe("第二围栏生效。");
    }

    // Clamp unexpected/sensitive keys under v.record / v.strictObject
    const recordSchema = v.record(v.string(), v.number());
    const recordMismatch = decodeStructuredJsonObject({
      raw: JSON.stringify({
        "sensitive key sk-secret prose with spaces": "not-a-number",
      }),
      stopReason: "stop",
      schema: recordSchema,
    });
    expect(recordMismatch.ok).toBe(false);
    if (!recordMismatch.ok) {
      expect(recordMismatch.reason).toBe("schema_mismatch");
      expect(recordMismatch.validationPath).toBe("[key]");
      expect(JSON.stringify(recordMismatch)).not.toContain("sk-secret");
    }
  });
});
