import type { LorebookDto } from "@parallax/shared";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LorebookDetailView } from "../lorebooks/LorebookDetailView.tsx";
import { ActionTooltipProvider } from "../shared/ActionTooltip.tsx";

const NOW = 1_770_000_000_000;

function makeBook(overrides?: Partial<LorebookDto>): LorebookDto {
  return {
    id: "lbk_1",
    name: "雾钟港志",
    description: "港口风物",
    characterId: null,
    sourceKind: "manual",
    scanDepth: 8,
    tokenBudget: 2048,
    recursiveScanning: false,
    enabled: true,
    staticPrefixMode: "auto",
    entries: [],
    version: 3,
    createdAtMs: NOW,
    updatedAtMs: NOW,
    ...overrides,
  };
}

const BANNED_JARGON_RE =
  /\b(Slice\s*\d|Phase\s*\d|FTS5|BM25|trigram|vec0|RRF|PPR|bge-m3|Epistemic|Fail-Open|Singularity|SleepEngine|HippoRAG|Archivist|Sidecar|Steward|SceneLedger|watermark|ring buffer|reasoningTokens|search_archive|read_entry|SHA-256)\b/i;

afterEach(() => {
  cleanup();
});

describe("S2 LorebookDetailView static prefix mode selector & reindex trigger", () => {
  it("edits staticPrefixMode inside book settings and triggers onUpdateLorebook with natural Chinese hint and zero jargon", async () => {
    const onUpdateLorebook = vi.fn(async (_id: string, input: Record<string, unknown>) => ({
      ok: true as const,
      lorebook: makeBook({
        staticPrefixMode: (input["staticPrefixMode"] as "auto" | "always" | "never") ?? "auto",
        version: 4,
      }),
    }));
    const onReindexLorebook = vi.fn(async () => true);

    const { container } = render(
      <ActionTooltipProvider>
        <LorebookDetailView
          lorebook={makeBook()}
          isCreate={false}
          isMissing={false}
          characters={[]}
          initialQuery=""
          onQueryChange={vi.fn()}
          onBack={vi.fn()}
          onCreateLorebook={vi.fn(async () => ({ ok: true as const, lorebook: makeBook() }))}
          onUpdateLorebook={onUpdateLorebook}
          onDeleteLorebook={vi.fn(async () => true)}
          onExportLorebook={vi.fn(async () => true)}
          onReindexLorebook={onReindexLorebook}
          isReindexing={false}
          onToggleEntryEnabled={vi.fn(async () => true)}
          onCreateEntry={vi.fn()}
          onOpenEntry={vi.fn()}
          onCreatedNavigate={vi.fn()}
          onReloadLatest={vi.fn(async () => undefined)}
          onRegisterDirtyGuard={vi.fn()}
        />
      </ActionTooltipProvider>,
    );

    expect(container.textContent ?? "").not.toMatch(BANNED_JARGON_RE);

    fireEvent.click(screen.getByTestId("lorebook-settings-toggle"));
    expect(container.textContent ?? "").not.toMatch(BANNED_JARGON_RE);

    const neverOption = screen.getByTestId("lorebook-static-prefix-never");
    fireEvent.click(neverOption);
    fireEvent.click(screen.getByRole("button", { name: /保存设置/ }));

    expect(onUpdateLorebook).toHaveBeenCalledWith("lbk_1", {
      expectedVersion: 3,
      staticPrefixMode: "never",
    });

    const reindexBtn = screen.getByTestId("lorebook-reindex-btn");
    fireEvent.click(reindexBtn);
    expect(onReindexLorebook).toHaveBeenCalledWith("lbk_1", "雾钟港志");
    expect(screen.queryByTestId("lorebook-enrich-btn")).toBeNull();
  });

  it("keeps reindex button focusable when disabled during active reindexing", () => {
    render(
      <ActionTooltipProvider>
        <LorebookDetailView
          lorebook={makeBook({ staticPrefixMode: "always" })}
          isCreate={false}
          isMissing={false}
          characters={[]}
          initialQuery=""
          onQueryChange={vi.fn()}
          onBack={vi.fn()}
          onCreateLorebook={vi.fn(async () => ({ ok: true as const, lorebook: makeBook() }))}
          onUpdateLorebook={vi.fn(async () => ({ ok: true as const, lorebook: makeBook() }))}
          onDeleteLorebook={vi.fn(async () => true)}
          onExportLorebook={vi.fn(async () => true)}
          onReindexLorebook={vi.fn(async () => true)}
          isReindexing={true}
          onToggleEntryEnabled={vi.fn(async () => true)}
          onCreateEntry={vi.fn()}
          onOpenEntry={vi.fn()}
          onCreatedNavigate={vi.fn()}
          onReloadLatest={vi.fn(async () => undefined)}
          onRegisterDirtyGuard={vi.fn()}
        />
      </ActionTooltipProvider>,
    );

    expect(screen.getByText("始终常驻")).toBeTruthy();
    const reindexBtn = screen.getByTestId("lorebook-reindex-btn");
    expect(reindexBtn.getAttribute("aria-disabled")).toBe("true");
  });
});
