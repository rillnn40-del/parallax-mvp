import { cleanup, render, screen } from "@testing-library/react";
import { createElement } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { applyVoiceWrap } from "../chat/ComposerDock.tsx";
import {
  SafeRpMarkdown,
  isSafeImageSrc,
  isSafeLinkHref,
} from "../chat/SafeRpMarkdown.tsx";
import {
  buildWorkspaceSearch,
  getActiveStudioKey,
  getParentViewSearch,
  getRailTabForView,
  parseWorkspaceSearch,
} from "../navigation.ts";
import {
  parseCommaList,
  parseFiniteNumberDraft,
  parseIntegerDraft,
  parseNullableNumberPatch,
  parseOptionalNumberDraft,
} from "../shared/numberDraft.ts";
import { workspaceStorage } from "../shared/storage.ts";
import { isImeConfirmBlocked } from "../shared/useImeGuard.ts";

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.restoreAllMocks();
});

describe("numberDraft utilities", () => {
  it("handles half-input states, clamping, and negative zero", () => {
    expect(parseIntegerDraft("", 1, 100, 10)).toEqual({
      valid: false,
      halfInput: true,
      value: 10,
    });
    expect(parseIntegerDraft("-", -10, 10, 0)).toEqual({
      valid: false,
      halfInput: true,
      value: 0,
    });
    expect(parseIntegerDraft("150", 1, 100, 10)).toEqual({
      valid: true,
      halfInput: false,
      value: 100,
    });
    expect(parseIntegerDraft("-0", -10, 10, 1).value).toBe(0);

    expect(parseFiniteNumberDraft("1.", 0.7, { min: 0, max: 2 })).toEqual({
      valid: false,
      halfInput: true,
      value: 0.7,
    });
    expect(
      parseFiniteNumberDraft("1.236", 0.7, { min: 0, max: 2, decimals: 2 }),
    ).toEqual({
      valid: true,
      halfInput: false,
      value: 1.24,
    });
  });

  it("maps empty drafts to null in parseNullableNumberPatch to delete saved overrides", () => {
    expect(
      parseNullableNumberPatch("", { min: 0, max: 2, integer: false }),
    ).toEqual({
      valid: true,
      halfInput: false,
      value: null,
    });
    expect(
      parseNullableNumberPatch("   ", { min: 64, max: 32_768, integer: true }),
    ).toEqual({
      valid: true,
      halfInput: false,
      value: null,
    });
    expect(
      parseNullableNumberPatch(".", { min: 0, max: 2, integer: false }),
    ).toEqual({
      valid: false,
      halfInput: true,
      value: undefined,
    });
    expect(
      parseNullableNumberPatch("0.85", { min: 0, max: 2, integer: false }),
    ).toEqual({
      valid: true,
      halfInput: false,
      value: 0.85,
    });
    expect(
      parseOptionalNumberDraft("", { min: 0, max: 1, integer: false }),
    ).toEqual({
      valid: true,
      halfInput: false,
      value: undefined,
    });
  });

  it("splits and deduplicates comma lists across ASCII and CJK commas", () => {
    expect(parseCommaList("雾港, 钟楼，雾港, , 雨夜")).toEqual([
      "雾港",
      "钟楼",
      "雨夜",
    ]);
  });
});

describe("navigation URL query codec", () => {
  it("normalizes invalid views and preserves trailing spaces in query text", () => {
    expect(parseWorkspaceSearch({ view: "unknown" })).toEqual({ view: "chat" });
    expect(
      parseWorkspaceSearch({
        view: "lorebook-detail",
        id: "lb_1",
        q: "雾港 ",
        session: "s_1",
      }),
    ).toEqual({
      view: "lorebook-detail",
      id: "lb_1",
      q: "雾港 ",
      session: "s_1",
    });
    expect(
      parseWorkspaceSearch({ view: "memory", tab: "invalid" }),
    ).toEqual({ view: "memory" });
    expect(
      parseWorkspaceSearch({ view: "memory", tab: "telemetry" }),
    ).toEqual({ view: "memory" });
    expect(
      parseWorkspaceSearch({ view: "personas", pick: "1", session: "s_1" }),
    ).toEqual({ view: "personas", pick: "1", session: "s_1" });
  });

  it("derives rail tabs, studio keys, and parent drill-down routes accurately", () => {
    expect(getRailTabForView("chat")).toBe("chats");
    expect(getRailTabForView("new-chat")).toBe("chats");
    expect(getRailTabForView("memory")).toBe("studio");
    expect(getRailTabForView("lore-entry-edit")).toBe("studio");

    expect(getActiveStudioKey("lore-entry-edit")).toBe("lorebooks");
    expect(getActiveStudioKey("memory-edit")).toBe("memory");
    expect(getActiveStudioKey("chat")).toBeNull();

    expect(
      getParentViewSearch(
        buildWorkspaceSearch(
          { view: "lore-entry-edit", id: "lb_1", subId: "e_2", q: "钟楼" },
          "s_9",
        ),
      ),
    ).toEqual({
      view: "lorebook-detail",
      id: "lb_1",
      q: "钟楼",
      session: "s_9",
    });
    expect(
      getParentViewSearch({ view: "memory-edit", id: "m_1", session: "s_9" }),
    ).toEqual({
      view: "memory",
      tab: "ledger",
      session: "s_9",
    });
  });
});

describe("workspaceStorage fallback safety", () => {
  it("persists and clears drafts and preferences cleanly", () => {
    workspaceStorage.writePinnedSessions(["s_1", "s_2", "s_1"]);
    expect(workspaceStorage.readPinnedSessions()).toEqual(["s_1", "s_2"]);

    workspaceStorage.writeSessionDraft("s_1", "半截台词");
    expect(workspaceStorage.readSessionDraft("s_1")).toBe("半截台词");
    workspaceStorage.writeSessionDraft("s_1", "");
    expect(window.localStorage.getItem("parallax.draft.s_1")).toBeNull();

    workspaceStorage.writeCharLayout("row");
    expect(workspaceStorage.readCharLayout()).toBe("row");
    workspaceStorage.writeCharShowBlurb(false);
    expect(workspaceStorage.readCharShowBlurb()).toBe(false);
  });

  it("never throws when localStorage fails under privacy mode or quota exhaustion", () => {
    const throwingStorage = {
      getItem() {
        throw new DOMException("Denied", "SecurityError");
      },
      setItem() {
        throw new DOMException("Full", "QuotaExceededError");
      },
      removeItem() {
        throw new DOMException("Denied", "SecurityError");
      },
    };
    const original = Object.getOwnPropertyDescriptor(window, "localStorage");
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      get: () => throwingStorage,
    });
    try {
      expect(() => workspaceStorage.writePinnedSessions(["s_1"])).not.toThrow();
      expect(workspaceStorage.readPinnedSessions()).toEqual([]);
      expect(workspaceStorage.readCharLayout()).toBe("grid");
      expect(workspaceStorage.readShowMarginNotes()).toBe(true);
    } finally {
      if (original) {
        Object.defineProperty(window, "localStorage", original);
      }
    }
  });
});

describe("SafeRpMarkdown security & three-voice typography", () => {
  it("blocks external HTTP/HTTPS images, protocol-relative URLs, and SVG data URLs", () => {
    expect(isSafeImageSrc("/api/characters/1/avatar")).toBe(true);
    expect(isSafeImageSrc("blob:http://127.0.0.1:5173/abc")).toBe(true);
    expect(isSafeImageSrc("data:image/png;base64,AAAA")).toBe(true);
    expect(isSafeImageSrc("https://evil.example/a.png")).toBe(false);
    expect(isSafeImageSrc("http://evil.example/a.png")).toBe(false);
    expect(isSafeImageSrc("//evil.example/a.png")).toBe(false);
    expect(isSafeImageSrc("data:image/svg+xml;base64,PHN2Zz4=")).toBe(false);
    expect(isSafeImageSrc("javascript:alert(1)")).toBe(false);

    expect(isSafeLinkHref("https://example.com")).toBe(true);
    expect(isSafeLinkHref("/app?view=chat")).toBe(true);
    expect(isSafeLinkHref("javascript:alert(1)")).toBe(false);
    expect(isSafeLinkHref("//evil.example")).toBe(false);
  });

  it("maps dialogue, narration, and inner thought voices while sanitizing XSS & external images", () => {
    const sample =
      '她推开木门，「今晚起雾了。」（希望他还记得约定）*轻轻叹气*\n\n![外链](https://evil.example/track.png)\n\n<script>window.__xss=1</script>';
    const { container } = render(
      createElement(SafeRpMarkdown, { content: sample }),
    );

    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("img")).toBeNull();
    expect(screen.getByText("[已拦截外部图片：外链]")).toBeTruthy();

    const dialogue = screen.getByText("「今晚起雾了。」");
    expect(dialogue.className).toContain("oa-voice-dialogue");

    const thoughtParen = screen.getByText("（希望他还记得约定）");
    expect(thoughtParen.className).toContain("oa-voice-thought");

    const thoughtEm = screen.getByText("轻轻叹气");
    expect(thoughtEm.className).toContain("oa-voice-thought");
    expect(thoughtEm.className).toContain("not-italic");
  });
});

describe("applyVoiceWrap & IME guard", () => {
  it("inserts empty delimiter pair with caret centered and wraps selected text", () => {
    expect(applyVoiceWrap("", 0, 0, "「", "」")).toEqual({
      nextValue: "「」",
      selectionStart: 1,
      selectionEnd: 1,
    });
    expect(applyVoiceWrap("她微笑点头", 1, 3, "*", "*")).toEqual({
      nextValue: "她*微笑*点头",
      selectionStart: 2,
      selectionEnd: 4,
    });
  });

  it("detects CJK IME composition flags across ref, event, and keyCode 229", () => {
    expect(isImeConfirmBlocked({ isComposing: false }, true)).toBe(true);
    expect(isImeConfirmBlocked({ isComposing: true }, false)).toBe(true);
    expect(
      isImeConfirmBlocked({ nativeEvent: { isComposing: true } }, false),
    ).toBe(true);
    expect(isImeConfirmBlocked({ keyCode: 229 }, false)).toBe(true);
    expect(isImeConfirmBlocked({ key: "Enter", keyCode: 13 }, false)).toBe(
      false,
    );
  });
});
