import { randomUUID } from "node:crypto";
import {
  ApiErrorEnvelopeSchema,
  type EmbeddedCharacterBook,
  type LorebookDto,
  LorebookDtoSchema,
  type LorebookEntryDto,
  LorebookEntryDtoSchema,
} from "@parallax/shared";
import { Hono } from "hono";
import * as v from "valibot";
import { afterEach, describe, expect, it } from "vitest";
import { createServerRuntime } from "../../app.ts";
import { type SqliteDb, closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import { AppError } from "../../lib/errors.ts";
import { createCharacter, deleteCharacter } from "../characters/service.ts";
import {
  RECENT_DIRECT_LORE_WINDOW_MESSAGES,
  evaluateLorebooks,
} from "./evaluator.ts";
import { createLorebookRoutes } from "./routes.ts";
import {
  createLorebook,
  createLorebookEntry,
  deleteLorebookEntry,
  getLorebookById,
  importLorebookBuffer,
  listLorebooks,
  syncEmbeddedCharacterBook,
  updateLorebook,
  updateLorebookEntry,
} from "./service.ts";

function createTestContext(): { readonly app: Hono; readonly db: SqliteDb } {
  const db = openDatabase(":memory:");
  runMigrations(db);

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

  const app = base.route("/api/lorebooks", createLorebookRoutes({ db }));
  return { app, db };
}

function seedCharacter(db: SqliteDb, name: string) {
  return createCharacter(
    { db },
    {
      name,
      description: "Test character for lorebook ownership.",
      personality: "",
      scenario: "",
      firstMes: "Hello.",
      alternateGreetings: [],
      mesExample: "",
      creatorNotes: "",
      systemPrompt: "",
      postHistoryInstructions: "",
      tags: [],
      creator: "Parallax",
      characterVersion: "1.0",
    },
  );
}

function makeEntry(
  overrides: Partial<LorebookEntryDto> & {
    readonly id: string;
    readonly content: string;
  },
): LorebookEntryDto {
  return {
    lorebookId: overrides.lorebookId ?? "lbk_1",
    uid: overrides.uid ?? overrides.id,
    name: overrides.name ?? overrides.id,
    keys: overrides.keys ?? [],
    secondaryKeys: overrides.secondaryKeys ?? [],
    enabled: overrides.enabled ?? true,
    constant: overrides.constant ?? false,
    selective: overrides.selective ?? false,
    selectiveLogic: overrides.selectiveLogic ?? 0,
    useRegex: overrides.useRegex ?? false,
    caseSensitive: overrides.caseSensitive ?? false,
    matchWholeWords: overrides.matchWholeWords ?? false,
    preventRecursion: overrides.preventRecursion ?? false,
    excludeRecursion: overrides.excludeRecursion ?? false,
    insertionOrder: overrides.insertionOrder ?? 100,
    position: overrides.position ?? "before_char",
    depth: overrides.depth ?? null,
    sticky: overrides.sticky ?? 0,
    createdAtMs: overrides.createdAtMs ?? 1000,
    updatedAtMs: overrides.updatedAtMs ?? 1000,
    ...overrides,
  };
}

function makeBook(
  overrides: Partial<LorebookDto> & { readonly entries: LorebookEntryDto[] },
): LorebookDto {
  const id = overrides.id ?? "lbk_1";
  return {
    id,
    name: overrides.name ?? "World Lore",
    description: overrides.description ?? "",
    characterId: overrides.characterId ?? null,
    sourceKind: overrides.sourceKind ?? "manual",
    scanDepth: overrides.scanDepth ?? 8,
    tokenBudget: overrides.tokenBudget ?? 1024,
    recursiveScanning: overrides.recursiveScanning ?? true,
    enabled: overrides.enabled ?? true,
    version: overrides.version ?? 1,
    createdAtMs: overrides.createdAtMs ?? 1000,
    updatedAtMs: overrides.updatedAtMs ?? 1000,
    ...overrides,
    entries: overrides.entries.map((entry) => ({
      ...entry,
      lorebookId: entry.lorebookId || id,
    })),
  };
}

describe("Slice 4 — Lorebooks Evaluator, Service & Routes", () => {
  const openDbs: SqliteDb[] = [];

  afterEach(() => {
    for (const db of openDbs.splice(0)) {
      closeDatabase(db);
    }
  });

  describe("evaluator", () => {
    it("always includes enabled constant entries and skips disabled entries or disabled books", () => {
      const enabledBook = makeBook({
        id: "lbk_active",
        entries: [
          makeEntry({
            id: "e_const",
            lorebookId: "lbk_active",
            constant: true,
            content: "Always active world axiom.",
          }),
          makeEntry({
            id: "e_const_disabled",
            lorebookId: "lbk_active",
            constant: true,
            enabled: false,
            content: "Disabled constant entry.",
          }),
          makeEntry({
            id: "e_kw",
            lorebookId: "lbk_active",
            keys: ["never-mentioned"],
            content: "Keyword entry.",
          }),
        ],
      });

      const disabledBook = makeBook({
        id: "lbk_off",
        enabled: false,
        entries: [
          makeEntry({
            id: "e_off_const",
            lorebookId: "lbk_off",
            constant: true,
            content: "Should not trigger from disabled book.",
          }),
        ],
      });

      const result = evaluateLorebooks({
        books: [enabledBook, disabledBook],
        ancestryContents: [],
        tokenEstimator: (text) => text.length,
      });

      expect(result.triggered).toHaveLength(1);
      expect(result.triggered[0]?.entry.id).toBe("e_const");
      expect(result.triggered[0]?.triggerReason).toBe("constant");
      expect(result.totalTokens).toBe("Always active world axiom.".length);
      expect(result.droppedCount).toBe(0);
    });

    it("supports keyword matching, scanDepth, case sensitivity, selective secondary keys, and regex with safety guard", () => {
      const book = makeBook({
        id: "lbk_rules",
        scanDepth: 2,
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_ci",
            lorebookId: "lbk_rules",
            keys: ["", "   ", "Obsidian"],
            caseSensitive: false,
            content: "Case-insensitive obsidian lore.",
            insertionOrder: 10,
          }),
          makeEntry({
            id: "e_cs_miss",
            lorebookId: "lbk_rules",
            keys: ["Obsidian"],
            caseSensitive: true,
            content: "Case-sensitive miss.",
            insertionOrder: 20,
          }),
          makeEntry({
            id: "e_cs_hit",
            lorebookId: "lbk_rules",
            keys: ["Citadel"],
            caseSensitive: true,
            content: "Case-sensitive citadel hit.",
            insertionOrder: 30,
          }),
          makeEntry({
            id: "e_depth_miss",
            lorebookId: "lbk_rules",
            keys: ["ancient-relic"],
            content: "Beyond scanDepth window.",
            insertionOrder: 40,
          }),
          makeEntry({
            id: "e_selective_miss",
            lorebookId: "lbk_rules",
            keys: ["citadel"],
            secondaryKeys: ["midnight"],
            selective: true,
            content: "Needs both citadel and midnight.",
            insertionOrder: 50,
          }),
          makeEntry({
            id: "e_selective_hit",
            lorebookId: "lbk_rules",
            keys: ["citadel"],
            secondaryKeys: ["aurora", "eclipse"],
            selective: true,
            content: "Triggered with both citadel and aurora.",
            insertionOrder: 60,
          }),
          makeEntry({
            id: "e_regex_slash",
            lorebookId: "lbk_rules",
            keys: ["/sector-\\d{2}/i"],
            useRegex: true,
            content: "Slash-delimited regex matched.",
            insertionOrder: 70,
          }),
          makeEntry({
            id: "e_regex_raw_and_bad",
            lorebookId: "lbk_rules",
            keys: ["[unclosed-regex", "orbit\\s+#\\d+"],
            useRegex: true,
            content: "Malformed regex safely skipped; sibling raw regex matched.",
            insertionOrder: 80,
          }),
          makeEntry({
            id: "e_regex_redos",
            lorebookId: "lbk_rules",
            keys: [
              "(?=orbit)orbit",
              "(\\w+)\\1+",
              "a{1,9999}a{1,9999}b",
              "a".repeat(201),
            ],
            useRegex: true,
            content: "Unsupported non-linear or oversized regex must be skipped.",
            insertionOrder: 90,
          }),
          makeEntry({
            id: "e_selective_bad_sec_regex",
            lorebookId: "lbk_rules",
            keys: ["citadel"],
            secondaryKeys: ["[broken-secondary"],
            selective: true,
            useRegex: true,
            content: "Malformed secondary regex must not fail open.",
            insertionOrder: 95,
          }),
        ],
      });

      const result = evaluateLorebooks({
        books: [book],
        ancestryContents: [
          "We spoke of the ancient-relic long ago.",
          "The obsidian spire of the Citadel gleams under the aurora.",
          "Approach SECTOR-07 at orbit #42 and aaaaaaaaaaaaaaaaaaaaaaaaaa!",
        ],
        tokenEstimator: () => 10,
      });

      expect(
        result.triggered.map((item) => ({
          id: item.entry.id,
          reason: item.triggerReason,
        })),
      ).toEqual([
        { id: "e_ci", reason: "keyword" },
        { id: "e_cs_hit", reason: "keyword" },
        { id: "e_selective_hit", reason: "keyword" },
        { id: "e_regex_slash", reason: "regex" },
        { id: "e_regex_raw_and_bad", reason: "regex" },
      ]);
    });

    it("enforces strict 1-hop recursion cap and respects recursiveScanning = false", () => {
      const entries = [
        makeEntry({
          id: "e_a",
          lorebookId: "lbk_rec",
          keys: ["alpha"],
          content: "Entry A mentions beta gateway.",
          insertionOrder: 10,
        }),
        makeEntry({
          id: "e_b",
          lorebookId: "lbk_rec",
          keys: ["beta"],
          content: "Entry B mentions gamma vault.",
          insertionOrder: 20,
        }),
        makeEntry({
          id: "e_c",
          lorebookId: "lbk_rec",
          keys: ["gamma"],
          content: "Entry C should NOT trigger on hop 2.",
          insertionOrder: 30,
        }),
      ];

      const enabledRecBook = makeBook({
        id: "lbk_rec",
        recursiveScanning: true,
        entries,
      });

      const recResult = evaluateLorebooks({
        books: [enabledRecBook],
        ancestryContents: ["We just activated alpha."],
        tokenEstimator: () => 10,
      });

      expect(
        recResult.triggered.map((item) => ({
          id: item.entry.id,
          reason: item.triggerReason,
        })),
      ).toEqual([
        { id: "e_a", reason: "keyword" },
        { id: "e_b", reason: "recursive" },
      ]);

      const disabledRecBook = makeBook({
        id: "lbk_rec",
        recursiveScanning: false,
        entries,
      });

      const nonRecResult = evaluateLorebooks({
        books: [disabledRecBook],
        ancestryContents: ["We just activated alpha."],
        tokenEstimator: () => 10,
      });

      expect(
        nonRecResult.triggered.map((item) => ({
          id: item.entry.id,
          reason: item.triggerReason,
        })),
      ).toEqual([{ id: "e_a", reason: "keyword" }]);
    });

    it("persists sticky entries for N turns, expires on turn N+1, and stays branch-isolated on sibling forks", () => {
      const book = makeBook({
        id: "lbk_sticky",
        scanDepth: 1,
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_sticky",
            lorebookId: "lbk_sticky",
            keys: ["eclipse"],
            sticky: 2,
            content: "Eclipse ritual rules stay active for two subsequent turns.",
          }),
        ],
      });

      // Turn 1: direct match
      const turn1 = evaluateLorebooks({
        books: [book],
        ancestryContents: ["The eclipse begins over the sea."],
        tokenEstimator: () => 10,
      });
      expect(turn1.triggered).toHaveLength(1);
      expect(turn1.triggered[0]?.triggerReason).toBe("keyword");

      // Turn 2: sticky active (k = 1)
      const turn2 = evaluateLorebooks({
        books: [book],
        ancestryContents: [
          "The eclipse begins over the sea.",
          "We cross the stone bridge quietly.",
        ],
        tokenEstimator: () => 10,
      });
      expect(turn2.triggered).toHaveLength(1);
      expect(turn2.triggered[0]?.triggerReason).toBe("sticky");

      // Turn 3: sticky active (k = 2)
      const turn3 = evaluateLorebooks({
        books: [book],
        ancestryContents: [
          "The eclipse begins over the sea.",
          "We cross the stone bridge quietly.",
          "She lights a lantern inside the tower.",
        ],
        tokenEstimator: () => 10,
      });
      expect(turn3.triggered).toHaveLength(1);
      expect(turn3.triggered[0]?.triggerReason).toBe("sticky");

      // Turn 4: sticky expired (k = 3 > 2)
      const turn4 = evaluateLorebooks({
        books: [book],
        ancestryContents: [
          "The eclipse begins over the sea.",
          "We cross the stone bridge quietly.",
          "She lights a lantern inside the tower.",
          "Dawn breaks over the quiet harbor.",
        ],
        tokenEstimator: () => 10,
      });
      expect(turn4.triggered).toHaveLength(0);

      // Sibling branch without turn 1's keyword immediately drops sticky state
      const siblingBranch = evaluateLorebooks({
        books: [book],
        ancestryContents: [
          "Clear skies greet us over the sea.",
          "We cross the stone bridge quietly.",
        ],
        tokenEstimator: () => 10,
      });
      expect(siblingBranch.triggered).toHaveLength(0);

      // Sticky entry triggered in hop 0 can trigger 1-hop recursion, still capped at 1 hop
      const stickyRecursiveBook = makeBook({
        id: "lbk_sticky_rec",
        scanDepth: 1,
        recursiveScanning: true,
        entries: [
          makeEntry({
            id: "e_s1",
            lorebookId: "lbk_sticky_rec",
            keys: ["eclipse"],
            sticky: 2,
            content: "Eclipse invokes lunar-tide.",
            insertionOrder: 10,
          }),
          makeEntry({
            id: "e_s2",
            lorebookId: "lbk_sticky_rec",
            keys: ["lunar-tide"],
            content: "Lunar-tide unlocks deep-vault.",
            insertionOrder: 20,
          }),
          makeEntry({
            id: "e_s3",
            lorebookId: "lbk_sticky_rec",
            keys: ["deep-vault"],
            content: "Must not trigger on hop 2.",
            insertionOrder: 30,
          }),
        ],
      });

      const stickyRecResult = evaluateLorebooks({
        books: [stickyRecursiveBook],
        ancestryContents: [
          "The eclipse begins over the sea.",
          "We wait in silence.",
        ],
        tokenEstimator: () => 10,
      });
      expect(
        stickyRecResult.triggered.map((item) => ({
          id: item.entry.id,
          reason: item.triggerReason,
        })),
      ).toEqual([
        { id: "e_s1", reason: "sticky" },
        { id: "e_s2", reason: "recursive" },
      ]);
    });

    it("sorts candidates deterministically and enforces per-book and global token budgets with droppedCount", () => {
      const bookA = makeBook({
        id: "lbk_a",
        tokenBudget: 70,
        entries: [
          makeEntry({
            id: "e_low_order",
            lorebookId: "lbk_a",
            keys: ["trigger"],
            constant: false,
            insertionOrder: 5,
            createdAtMs: 100,
            content: "T30-1", // 30 tokens
          }),
          makeEntry({
            id: "e_const_b",
            lorebookId: "lbk_a",
            constant: true,
            insertionOrder: 50,
            createdAtMs: 200,
            content: "T25-2", // 25 tokens
          }),
          makeEntry({
            id: "e_const_a",
            lorebookId: "lbk_a",
            constant: true,
            insertionOrder: 50,
            createdAtMs: 200,
            content: "T25-1", // 25 tokens
          }),
          makeEntry({
            id: "e_too_big_for_book_a",
            lorebookId: "lbk_a",
            keys: ["trigger"],
            insertionOrder: 10,
            createdAtMs: 100,
            content: "T40-1", // 40 tokens -> exceeds bookA remaining (20)
          }),
          makeEntry({
            id: "e_fits_book_a",
            lorebookId: "lbk_a",
            keys: ["trigger"],
            insertionOrder: 20,
            createdAtMs: 100,
            content: "T15-1", // 15 tokens -> fits bookA remaining (20)
          }),
        ],
      });

      const bookB = makeBook({
        id: "lbk_b",
        tokenBudget: 100,
        entries: [
          makeEntry({
            id: "e_book_b_ok",
            lorebookId: "lbk_b",
            keys: ["trigger"],
            insertionOrder: 15,
            createdAtMs: 100,
            content: "T20-1", // 20 tokens -> total would be 25+25+20=70 <= global 85
          }),
          makeEntry({
            id: "e_book_b_over_global",
            lorebookId: "lbk_b",
            keys: ["trigger"],
            insertionOrder: 25,
            createdAtMs: 100,
            content: "T30-2", // 30 tokens -> exceeds global remaining
          }),
        ],
      });

      const tokenEstimator = (text: string) => {
        const match = /^T(\d+)-/.exec(text);
        return match ? Number(match[1]) : 10;
      };

      const result = evaluateLorebooks({
        books: [bookA, bookB],
        ancestryContents: ["trigger"],
        tokenEstimator,
        globalTokenBudget: 85,
      });

      // Deterministic selection order before budgeting (constant > direct > sticky > recursive, insertionOrder DESC):
      // 1. e_const_a (const, order 50, ts 200, id e_const_a) -> 25 (bookA 25/70, global 25/85) INCLUDED
      // 2. e_const_b (const, order 50, ts 200, id e_const_b) -> 25 (bookA 50/70, global 50/85) INCLUDED
      // 3. e_book_b_over_global (direct, order 25) -> 30 (bookB 30/100, global 80/85) INCLUDED
      // 4. e_fits_book_a (direct, order 20) -> 15 (global 95 > 85) DROPPED
      // 5. e_book_b_ok (direct, order 15) -> 20 (global 100 > 85) DROPPED
      // 6. e_too_big_for_book_a (direct, order 10) -> 40 (bookA 90 > 70) DROPPED
      // 7. e_low_order (direct, order 5) -> 30 (bookA 80 > 70) DROPPED
      // Final render order is insertionOrder ASC:
      expect(result.triggered.map((item) => item.entry.id)).toEqual([
        "e_book_b_over_global",
        "e_const_a",
        "e_const_b",
      ]);
      expect(result.totalTokens).toBe(80);
      expect(result.droppedCount).toBe(4);
    });

    it("rejects non-linear RE2-unsupported constructs and excessive repeat bounds while executing backtracking bombs in linear time", () => {
      const rejectedCases: ReadonlyArray<readonly [string, string]> = [
        ["(\\w+)\\1+", "aaaa"],
        ["(?<tok>\\w+)-\\k<tok>", "foo-foo"],
        ["(?=sword)sword", "sword"],
        ["(?!shield)sword", "sword"],
        ["(?<=iron )sword", "iron sword"],
        ["(?<!wood )sword", "iron sword"],
        ["a{1,9999}a{1,9999}a{1,9999}b", "aaab"],
        ["a{1,500}a{1,500}a{1,500}b", "aaab"],
        ["a{1,100}a{1,100}a{1,100}b", "aaab"],
        ["(a{100}){100}", "a".repeat(100)],
      ];

      for (const [pattern, matchingSample] of rejectedCases) {
        const book = makeBook({
          id: "lbk_rejected_regex",
          recursiveScanning: false,
          entries: [
            makeEntry({
              id: "e_rejected",
              lorebookId: "lbk_rejected_regex",
              keys: [pattern],
              useRegex: true,
              content: "Non-linear or excessive repeat regex must be skipped.",
            }),
          ],
        });

        const res = evaluateLorebooks({
          books: [book],
          ancestryContents: [matchingSample],
          tokenEstimator: () => 10,
        });

        expect(
          res.triggered,
          `disallowed pattern ${pattern} must be skipped`,
        ).toHaveLength(0);
      }

      const adversarialBook = makeBook({
        id: "lbk_adversarial",
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_bombs",
            lorebookId: "lbk_adversarial",
            keys: [
              "^(a|a?)+c$",
              "(a|a)+$",
              "(?:a|aa)+$",
              "(a+)+$",
              "(?:[a-z]+)*c$",
              "((a|b)c)+$",
              "(a?)+c$",
              "a+a+a+a+b",
              ".*.*b",
              "\\w+\\s*\\w+b",
              ".*a.*b",
              ".*a.*a.*b",
              "a{1,100}a{1,100}b",
              "a{1,9999}a{1,9999}a{1,9999}b",
              "(\\w+)\\1+",
            ],
            useRegex: true,
            content: "Adversarial regex bombs must never stall.",
          }),
        ],
      });

      for (const payload of [`${"a".repeat(32)}!`, `${"a".repeat(8_192)}!`]) {
        const startedAt = performance.now();
        const res = evaluateLorebooks({
          books: [adversarialBook],
          ancestryContents: [payload],
          tokenEstimator: () => 10,
        });
        const elapsedMs = performance.now() - startedAt;

        expect(res.triggered).toHaveLength(0);
        expect(elapsedMs).toBeLessThan(50);
      }

      const safeBook = makeBook({
        id: "lbk_safe_regex",
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_sword_blade",
            lorebookId: "lbk_safe_regex",
            keys: ["/\\b(sword|blade)\\b/i"],
            useRegex: true,
            content: "Sword or blade lore.",
            insertionOrder: 10,
          }),
          makeEntry({
            id: "e_three_weapons",
            lorebookId: "lbk_safe_regex",
            keys: ["/\\b(sword|blade|dagger)\\b/i"],
            useRegex: true,
            content: "Three-way weapon alternation.",
            insertionOrder: 20,
          }),
          makeEntry({
            id: "e_orbit",
            lorebookId: "lbk_safe_regex",
            keys: ["orbit\\s+#\\d+"],
            useRegex: true,
            content: "Orbit coordinate lore.",
            insertionOrder: 30,
          }),
          makeEntry({
            id: "e_sector",
            lorebookId: "lbk_safe_regex",
            keys: ["/sector-\\d{2}/i"],
            useRegex: true,
            content: "Sector code lore.",
            insertionOrder: 40,
          }),
          makeEntry({
            id: "e_dragons",
            lorebookId: "lbk_safe_regex",
            keys: ["/\\bdragons?\\b/i"],
            useRegex: true,
            content: "Dragon optional plural lore.",
            insertionOrder: 50,
          }),
          makeEntry({
            id: "e_magic_tower",
            lorebookId: "lbk_safe_regex",
            keys: ["/magic.*obsidian.*tower/i"],
            useRegex: true,
            content: "Multi-wildcard magic tower lore runs safely in linear time.",
            insertionOrder: 60,
          }),
          makeEntry({
            id: "e_named_capture",
            lorebookId: "lbk_safe_regex",
            keys: ["/(?<weapon>steel\\s+dagger)/i"],
            useRegex: true,
            content: "JS named capture groups translate cleanly to RE2.",
            insertionOrder: 70,
          }),
          makeEntry({
            id: "e_cjk_dotall",
            lorebookId: "lbk_safe_regex",
            keys: ["/星轨.*遗迹/s"],
            useRegex: true,
            content: "CJK + dotall multiline lore.",
            insertionOrder: 80,
          }),
        ],
      });

      const safeResult = evaluateLorebooks({
        books: [safeBook],
        ancestryContents: [
          "She drew her Blade and steel dagger near orbit   #42 in SECTOR-09 as dragons circled the magic obsidian tower.\n穿过星轨\n深处的遗迹。",
        ],
        tokenEstimator: () => 10,
      });

      expect(
        safeResult.triggered.map((item) => ({
          id: item.entry.id,
          reason: item.triggerReason,
        })),
      ).toEqual([
        { id: "e_sword_blade", reason: "regex" },
        { id: "e_three_weapons", reason: "regex" },
        { id: "e_orbit", reason: "regex" },
        { id: "e_sector", reason: "regex" },
        { id: "e_dragons", reason: "regex" },
        { id: "e_magic_tower", reason: "regex" },
        { id: "e_named_capture", reason: "regex" },
        { id: "e_cjk_dotall", reason: "regex" },
      ]);
    });

    it("caps regex scanning to the trailing 8192 characters of the haystack while keeping tail matches active", () => {
      const book = makeBook({
        id: "lbk_tail_cap",
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_early",
            lorebookId: "lbk_tail_cap",
            keys: ["/early_beacon/i"],
            useRegex: true,
            content: "Early match outside 8KB tail window.",
            insertionOrder: 10,
          }),
          makeEntry({
            id: "e_tail",
            lorebookId: "lbk_tail_cap",
            keys: ["/tail_beacon/i"],
            useRegex: true,
            content: "Recent match inside 8KB tail window.",
            insertionOrder: 20,
          }),
        ],
      });

      const beyondTailResult = evaluateLorebooks({
        books: [book],
        ancestryContents: [`early_beacon ${"x".repeat(8_192)}`],
        tokenEstimator: () => 10,
      });
      expect(beyondTailResult.triggered).toHaveLength(0);

      const insideTailResult = evaluateLorebooks({
        books: [book],
        ancestryContents: [`${"x".repeat(8_192)} tail_beacon`],
        tokenEstimator: () => 10,
      });
      expect(
        insideTailResult.triggered.map((item) => ({
          id: item.entry.id,
          reason: item.triggerReason,
        })),
      ).toEqual([{ id: "e_tail", reason: "regex" }]);

      const exactBoundary = `early_beacon${"x".repeat(8_192 - "early_beacon".length)}`;
      expect(exactBoundary.length).toBe(8_192);
      const atBoundaryResult = evaluateLorebooks({
        books: [book],
        ancestryContents: [exactBoundary],
        tokenEstimator: () => 10,
      });
      expect(atBoundaryResult.triggered.map((item) => item.entry.id)).toEqual([
        "e_early",
      ]);

      const pastBoundary = `early_beacon${"x".repeat(8_192 - "early_beacon".length + 1)}`;
      expect(pastBoundary.length).toBe(8_193);
      const pastBoundaryResult = evaluateLorebooks({
        books: [book],
        ancestryContents: [pastBoundary],
        tokenEstimator: () => 10,
      });
      expect(pastBoundaryResult.triggered).toHaveLength(0);
    });

    it("executes polynomial and large-brace regex patterns in linear time (< 50ms) without ReDoS stalls", () => {
      const polyBook = makeBook({
        id: "lbk_poly_redos",
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_two_wildcards",
            lorebookId: "lbk_poly_redos",
            keys: [".*a.*b"],
            useRegex: true,
            content: "Two-wildcard linear-time check.",
            insertionOrder: 10,
          }),
          makeEntry({
            id: "e_three_wildcards",
            lorebookId: "lbk_poly_redos",
            keys: [".*a.*a.*b"],
            useRegex: true,
            content: "Three-wildcard linear-time check.",
            insertionOrder: 20,
          }),
          makeEntry({
            id: "e_large_braces",
            lorebookId: "lbk_poly_redos",
            keys: ["a{1,9999}a{1,9999}a{1,9999}b"],
            useRegex: true,
            content: "Large bounded-brace check.",
            insertionOrder: 30,
          }),
        ],
      });

      const startedAt = performance.now();
      const res = evaluateLorebooks({
        books: [polyBook],
        ancestryContents: [`${"a".repeat(8_192)}!`],
        tokenEstimator: () => 10,
      });
      const elapsedMs = performance.now() - startedAt;

      expect(res.triggered).toHaveLength(0);
      expect(elapsedMs).toBeLessThan(50);
    });

    it("enforces selection priority (constant > direct > sticky > recursive), insertionOrder DESC survival, insertionOrder ASC output, <=35% recursion cap, and prevent/excludeRecursion", () => {
      const book = makeBook({
        id: "lbk_prio",
        scanDepth: 1,
        tokenBudget: 100, // recursive sub-cap = floor(100 * 0.35) = 35
        recursiveScanning: true,
        entries: [
          makeEntry({
            id: "e_const",
            lorebookId: "lbk_prio",
            constant: true,
            insertionOrder: 10,
            content: "T20:const mentions rec_high rec_low rec_excluded",
          }),
          makeEntry({
            id: "e_direct_high",
            lorebookId: "lbk_prio",
            keys: ["虾饺"],
            insertionOrder: 200,
            preventRecursion: true,
            content: "T20:direct_high mentions rec_blocked_by_prevent",
          }),
          makeEntry({
            id: "e_direct_low_dropped",
            lorebookId: "lbk_prio",
            keys: ["虾饺"],
            insertionOrder: 50,
            content: "T45:direct_low_dropped mentions rec_from_dropped_hop0",
          }),
          makeEntry({
            id: "e_sticky_mid",
            lorebookId: "lbk_prio",
            keys: ["茶壶"],
            sticky: 2,
            insertionOrder: 150,
            content: "T25:sticky_mid",
          }),
          makeEntry({
            id: "e_rec_high",
            lorebookId: "lbk_prio",
            keys: ["rec_high"],
            insertionOrder: 300,
            content: "T20:rec_high",
          }),
          makeEntry({
            id: "e_rec_over_35_cap",
            lorebookId: "lbk_prio",
            keys: ["rec_low"],
            insertionOrder: 250,
            content: "T20:rec_low exceeds 35% recursive cap (20+20=40 > 35)",
          }),
          makeEntry({
            id: "e_rec_excluded",
            lorebookId: "lbk_prio",
            keys: ["rec_excluded"],
            excludeRecursion: true,
            insertionOrder: 400,
            content: "T5:must never be triggered by recursion",
          }),
          makeEntry({
            id: "e_rec_prevented",
            lorebookId: "lbk_prio",
            keys: ["rec_blocked_by_prevent"],
            insertionOrder: 400,
            content: "T5:source entry has preventRecursion=true",
          }),
          makeEntry({
            id: "e_rec_from_dropped",
            lorebookId: "lbk_prio",
            keys: ["rec_from_dropped_hop0"],
            insertionOrder: 400,
            content: "T5:source hop0 entry was dropped by budget",
          }),
        ],
      });

      const tokenEstimator = (text: string) => {
        const m = /^T(\d+):/.exec(text);
        return m ? Number(m[1]) : 10;
      };

      // Hop 0 survivors:
      // - e_const (20, used=20)
      // - e_direct_high (20, used=40)
      // - e_direct_low_dropped (45, 40+45=85<=100? Wait -> give it T65 so it overflows!)
      const adjustedBook: LorebookDto = {
        ...book,
        entries: book.entries.map((entry) =>
          entry.id === "e_direct_low_dropped"
            ? {
                ...entry,
                content: "T65:direct_low_dropped mentions rec_from_dropped_hop0",
              }
            : entry,
        ),
      };

      const res = evaluateLorebooks({
        books: [adjustedBook],
        ancestryContents: ["先泡一壶茶壶里的普洱。", "再来一笼虾饺。"],
        tokenEstimator,
      });

      // Hop-0 kept: e_const(20) + e_direct_high(20) + e_sticky_mid(25) = 65 (remaining 35)
      // Hop-1 candidates from surviving non-preventRecursion hop-0:
      //   e_rec_high(20, order 300) -> recUsed=20 <= 35, total=85 <= 100 KEPT
      //   e_rec_over_35_cap(20, order 250) -> recUsed=40 > 35 DROPPED
      // Output ordered by insertionOrder ASC: e_const(10), e_sticky_mid(150), e_direct_high(200), e_rec_high(300)
      expect(
        res.triggered.map((item) => ({
          id: item.entry.id,
          reason: item.triggerReason,
        })),
      ).toEqual([
        { id: "e_const", reason: "constant" },
        { id: "e_sticky_mid", reason: "sticky" },
        { id: "e_direct_high", reason: "keyword" },
        { id: "e_rec_high", reason: "recursive" },
      ]);
      expect(res.totalTokens).toBe(85);
      expect(res.droppedCount).toBe(2);
    });

    it("evaluates stateless O(N) non-refreshing DP sticky replay correctly when sticky < scanDepth (scanDepth=4, sticky=2) and supports cross-message selective windows", () => {
      const book = makeBook({
        id: "lbk_dp_sticky",
        scanDepth: 4,
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_eclipse",
            lorebookId: "lbk_dp_sticky",
            keys: ["eclipse"],
            sticky: 2,
            content: "Eclipse stays sticky for 2 messages after sliding out of scanDepth=4.",
          }),
        ],
      });

      const msgs = [
        "msg0: eclipse starts",
        "msg1: walking",
        "msg2: talking",
        "msg3: tea",
        "msg4: fifth message (msg0 just left scanDepth=4)",
        "msg5: sixth message",
        "msg6: seventh message (sticky expired)",
      ];

      // 4th message (len=4): direct keyword match (msg0 still inside scanDepth=4)
      const at4 = evaluateLorebooks({
        books: [book],
        ancestryContents: msgs.slice(0, 4),
        tokenEstimator: () => 10,
      });
      expect(at4.triggered.map((t) => t.triggerReason)).toEqual(["keyword"]);

      // 5th message (len=5): msg0 slid out of scanDepth=4 -> STILL active via sticky!
      const at5 = evaluateLorebooks({
        books: [book],
        ancestryContents: msgs.slice(0, 5),
        tokenEstimator: () => 10,
      });
      expect(at5.triggered.map((t) => t.triggerReason)).toEqual(["sticky"]);

      // 6th message (len=6): STILL active via sticky!
      const at6 = evaluateLorebooks({
        books: [book],
        ancestryContents: msgs.slice(0, 6),
        tokenEstimator: () => 10,
      });
      expect(at6.triggered.map((t) => t.triggerReason)).toEqual(["sticky"]);

      // 7th message (len=7): expired!
      const at7 = evaluateLorebooks({
        books: [book],
        ancestryContents: msgs.slice(0, 7),
        tokenEstimator: () => 10,
      });
      expect(at7.triggered).toHaveLength(0);

      // Non-refreshing verification (scanDepth=1, sticky=2):
      // t=0 hits -> stickyUntil=2; t=1 also hits while sticky active -> MUST NOT refresh to 3!
      const nonRefreshBook = makeBook({
        id: "lbk_non_refresh",
        scanDepth: 1,
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_nr",
            lorebookId: "lbk_non_refresh",
            keys: ["lantern"],
            sticky: 2,
            content: "Lantern lore.",
          }),
        ],
      });
      expect(
        evaluateLorebooks({
          books: [nonRefreshBook],
          ancestryContents: ["lantern", "lantern", "quiet"],
          tokenEstimator: () => 10,
        }).triggered.map((t) => t.triggerReason),
      ).toEqual(["sticky"]);
      expect(
        evaluateLorebooks({
          books: [nonRefreshBook],
          ancestryContents: ["lantern", "lantern", "quiet", "quiet"],
          tokenEstimator: () => 10,
        }).triggered,
      ).toHaveLength(0);

      // Cross-message selective window + sticky replay
      const selectiveStickyBook = makeBook({
        id: "lbk_sel_sticky",
        scanDepth: 3,
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_sel",
            lorebookId: "lbk_sel_sticky",
            keys: ["citadel"],
            secondaryKeys: ["aurora"],
            selective: true,
            selectiveLogic: 0,
            sticky: 2,
            content: "Cross-message selective sticky entry.",
          }),
        ],
      });
      // Primary at t=0, secondary at t=2 -> matches window [0..2] at t=2 -> stickyUntil=4
      expect(
        evaluateLorebooks({
          books: [selectiveStickyBook],
          ancestryContents: ["citadel", "pause", "aurora", "pause", "pause"],
          tokenEstimator: () => 10,
        }).triggered.map((t) => t.triggerReason),
      ).toEqual(["sticky"]);
      expect(
        evaluateLorebooks({
          books: [selectiveStickyBook],
          ancestryContents: ["citadel", "pause", "aurora", "pause", "pause", "pause"],
          tokenEstimator: () => 10,
        }).triggered,
      ).toHaveLength(0);
    });

    it("covers full truth tables for selectiveLogic 0 (AND_ANY), 1 (NOT_ALL), 2 (NOT_ANY), 3 (AND_ALL) and fails closed on invalid secondary regex", () => {
      const expectedByLogic: Readonly<
        Record<0 | 1 | 2 | 3, readonly [boolean, boolean, boolean, boolean]>
      > = {
        // [neither, only S1, only S2, both S1 & S2]
        0: [false, true, true, true], // AND_ANY
        1: [true, true, true, false], // NOT_ALL
        2: [true, false, false, false], // NOT_ANY
        3: [false, false, false, true], // AND_ALL
      };
      const haystacks = [
        "primary only",
        "primary secA",
        "primary secB",
        "primary secA secB",
      ] as const;

      for (const logic of [0, 1, 2, 3] as const) {
        const book = makeBook({
          id: `lbk_logic_${String(logic)}`,
          recursiveScanning: false,
          entries: [
            makeEntry({
              id: "e_logic",
              lorebookId: `lbk_logic_${String(logic)}`,
              keys: ["primary"],
              secondaryKeys: ["secA", "secB"],
              selective: true,
              selectiveLogic: logic,
              content: "Logic test entry.",
            }),
          ],
        });

        const actual = haystacks.map(
          (text) =>
            evaluateLorebooks({
              books: [book],
              ancestryContents: [text],
              tokenEstimator: () => 10,
            }).triggered.length === 1,
        );
        expect(actual, `selectiveLogic=${String(logic)}`).toEqual([
          ...expectedByLogic[logic],
        ]);

        // Malformed sole secondary regex must fail closed for all 4 modes
        const badRegexBook = makeBook({
          id: `lbk_bad_${String(logic)}`,
          recursiveScanning: false,
          entries: [
            makeEntry({
              id: "e_bad",
              lorebookId: `lbk_bad_${String(logic)}`,
              keys: ["primary"],
              secondaryKeys: ["[broken"],
              selective: true,
              selectiveLogic: logic,
              useRegex: true,
              content: "Must fail closed.",
            }),
          ],
        });
        expect(
          evaluateLorebooks({
            books: [badRegexBook],
            ancestryContents: ["primary"],
            tokenEstimator: () => 10,
          }).triggered,
          `malformed secondary regex must fail closed for logic=${String(logic)}`,
        ).toHaveLength(0);
      }
    });

    it("supports English matchWholeWords without breaking CJK substring matching, and expands {{char}}/{{user}} in lorebook keys", () => {
      const book = makeBook({
        id: "lbk_mww_macro",
        recursiveScanning: false,
        entries: [
          makeEntry({
            id: "e_cat",
            lorebookId: "lbk_mww_macro",
            keys: ["cat"],
            matchWholeWords: true,
            content: "Whole word cat.",
            insertionOrder: 10,
          }),
          makeEntry({
            id: "e_cjk",
            lorebookId: "lbk_mww_macro",
            keys: ["虾饺"],
            matchWholeWords: true,
            content: "CJK substring unaffected by matchWholeWords.",
            insertionOrder: 20,
          }),
          makeEntry({
            id: "e_macro_kw",
            lorebookId: "lbk_mww_macro",
            keys: ["{{CHAR}}的怀表"],
            secondaryKeys: ["{{user}}"],
            selective: true,
            selectiveLogic: 0,
            content: "Macro expanded keyword entry.",
            insertionOrder: 30,
          }),
          makeEntry({
            id: "e_macro_regex",
            lorebookId: "lbk_mww_macro",
            keys: ["/{{char}}\\s+badge/i"],
            useRegex: true,
            content: "Escaped regex macro entry.",
            insertionOrder: 40,
          }),
        ],
      });

      // Substring inside English word MUST NOT match
      const partialRes = evaluateLorebooks({
        books: [book],
        ancestryContents: ["A bobcat fell into a category. 我想吃虾饺和烧卖。"],
        tokenEstimator: () => 10,
        charName: "Dr. A (Jr.)",
        userName: "林澈",
      });
      expect(partialRes.triggered.map((t) => t.entry.id)).toEqual(["e_cjk"]);

      // Standalone English word + CJK-adjacent English + macro keys match cleanly
      const hitRes = evaluateLorebooks({
        books: [book],
        ancestryContents: [
          "category then a cat; 林澈拿起了Dr. A (Jr.)的怀表 and Dr. A (Jr.) badge!",
        ],
        tokenEstimator: () => 10,
        charName: "Dr. A (Jr.)",
        userName: "林澈",
      });
      expect(hitRes.triggered.map((t) => t.entry.id)).toEqual([
        "e_cat",
        "e_macro_kw",
        "e_macro_regex",
      ]);

      // CJK surrounding English whole word also matches
      const mixedRes = evaluateLorebooks({
        books: [book],
        ancestryContents: ["我买了一只cat玩偶"],
        tokenEstimator: () => 10,
      });
      expect(mixedRes.triggered.map((t) => t.entry.id)).toEqual(["e_cat"]);
    });
  });

  describe("service & syncEmbeddedCharacterBook", () => {
    it("idempotently syncs embedded SillyTavern character books on create, re-sync, and update", () => {
      const { db } = createTestContext();
      openDbs.push(db);

      const charA = seedCharacter(db, "Lyra");
      const charB = seedCharacter(db, "Orpheus");

      const embedded: EmbeddedCharacterBook = {
        name: "Observatory Codex",
        description: "Embedded lorebook from character card.",
        scanDepth: null,
        tokenBudget: 2048,
        recursiveScanning: true,
        entries: [
          {
            uid: "u1",
            name: "Astrolabe",
            keys: ["astrolabe", "star-map"],
            secondaryKeys: [],
            content: "The bronze astrolabe maps orbital anomalies.",
            enabled: true,
            constant: false,
            selective: false,
            selectiveLogic: 0,
            useRegex: false,
            caseSensitive: false,
            matchWholeWords: false,
            preventRecursion: false,
            excludeRecursion: false,
            insertionOrder: 20,
            position: "before_char",
            depth: null,
            sticky: 2,
          },
          {
            uid: "u2",
            name: "Station Axiom",
            keys: [],
            secondaryKeys: [],
            content: "Gravity on deck three is 0.8g.",
            enabled: true,
            constant: true,
            selective: false,
            selectiveLogic: 0,
            useRegex: false,
            caseSensitive: false,
            matchWholeWords: false,
            preventRecursion: false,
            excludeRecursion: false,
            insertionOrder: 10,
            position: "before_char",
            depth: null,
            sticky: 0,
          },
        ],
      };

      const first = syncEmbeddedCharacterBook(db, charA.id, embedded);
      const parsedFirst = v.parse(LorebookDtoSchema, first);
      expect(parsedFirst.characterId).toBe(charA.id);
      expect(parsedFirst.scanDepth).toBe(8);
      expect(parsedFirst.tokenBudget).toBe(2048);
      expect(parsedFirst.entries.map((e) => e.uid)).toEqual(["u2", "u1"]);

      // Identical re-sync must be strictly idempotent
      const second = syncEmbeddedCharacterBook(db, charA.id, embedded);
      expect(second.id).toBe(first.id);
      expect(second.version).toBe(first.version);
      expect(second.entries.map((e) => e.id)).toEqual(
        first.entries.map((e) => e.id),
      );
      expect(listLorebooks(db, charA.id)).toHaveLength(1);

      // Update sync: modify u1, remove u2, add u3
      const updatedEmbedded: EmbeddedCharacterBook = {
        ...embedded,
        name: "Observatory Codex v2",
        scanDepth: 12,
        entries: [
          {
            ...embedded.entries[0]!,
            content: "The gilded astrolabe predicts solar storms.",
            sticky: 4,
          },
          {
            uid: "u3",
            name: "Aurora Signal",
            keys: ["aurora"],
            secondaryKeys: ["signal"],
            content: "Aurora broadcasts encode archival coordinates.",
            enabled: true,
            constant: false,
            selective: true,
            selectiveLogic: 0,
            useRegex: false,
            caseSensitive: false,
            matchWholeWords: false,
            preventRecursion: false,
            excludeRecursion: false,
            insertionOrder: 5,
            position: "after_char",
            depth: null,
            sticky: 1,
          },
        ],
      };

      const third = syncEmbeddedCharacterBook(db, charA.id, updatedEmbedded);
      expect(third.id).toBe(first.id);
      expect(third.version).toBe(first.version + 1);
      expect(third.name).toBe("Observatory Codex v2");
      expect(third.scanDepth).toBe(12);
      expect(third.entries.map((e) => e.uid)).toEqual(["u3", "u1"]);
      const u1Before = first.entries.find((e) => e.uid === "u1");
      const u1After = third.entries.find((e) => e.uid === "u1");
      expect(u1After?.id).toBe(u1Before?.id);
      expect(u1After?.content).toBe("The gilded astrolabe predicts solar storms.");
      expect(u1After?.sticky).toBe(4);

      // Global lorebook + character filtering
      const globalBook = createLorebook(db, {
        name: "Global Physics",
        description: "Shared across characters",
        characterId: null,
        scanDepth: 6,
        tokenBudget: 512,
        recursiveScanning: true,
        enabled: true,
      });

      const forCharA = listLorebooks(db, charA.id);
      expect(forCharA.map((b) => b.id).sort()).toEqual(
        [first.id, globalBook.id].sort(),
      );

      const forCharB = listLorebooks(db, charB.id);
      expect(forCharB.map((b) => b.id)).toEqual([globalBook.id]);

      // Deleting character cascades its character-linked lorebook while keeping global books
      deleteCharacter(db, charA.id);
      expect(getLorebookById(db, first.id)).toBeNull();
      expect(getLorebookById(db, globalBook.id)).not.toBeNull();

      expect(() =>
        syncEmbeddedCharacterBook(db, "char_missing", embedded),
      ).toThrowError(AppError);
    });

    it("advances parent lorebook updatedAtMs on entry create, update, and delete without bumping parent version (FIX-17)", () => {
      const { db } = createTestContext();
      openDbs.push(db);

      const book = createLorebook(db, {
        name: "Orbital Almanac",
        description: "Parent timestamp tracking test.",
        characterId: null,
        scanDepth: 8,
        tokenBudget: 1024,
        recursiveScanning: true,
        enabled: true,
      });

      const initialUpdatedAtMs = book.updatedAtMs;
      const initialVersion = book.version;

      const createdEntry = createLorebookEntry(db, book.id, {
        name: "Tidal Lock",
        keys: ["tide"],
        secondaryKeys: [],
        content: "The inner moon stays tidally locked to the station.",
        enabled: true,
        constant: false,
        selective: false,
        selectiveLogic: 0,
        useRegex: false,
        caseSensitive: false,
        matchWholeWords: false,
        preventRecursion: false,
        excludeRecursion: false,
        insertionOrder: 10,
        position: "before_char",
        depth: null,
        sticky: 0,
      });

      const afterCreate = getLorebookById(db, book.id);
      expect(afterCreate).not.toBeNull();
      expect(afterCreate!.updatedAtMs).toBeGreaterThan(initialUpdatedAtMs);
      expect(afterCreate!.version).toBe(initialVersion);

      updateLorebookEntry(db, createdEntry.id, {
        content: "The inner moon stays tidally locked above sector four.",
      });

      const afterUpdate = getLorebookById(db, book.id);
      expect(afterUpdate).not.toBeNull();
      expect(afterUpdate!.updatedAtMs).toBeGreaterThan(afterCreate!.updatedAtMs);
      expect(afterUpdate!.version).toBe(initialVersion);

      deleteLorebookEntry(db, createdEntry.id);

      const afterDelete = getLorebookById(db, book.id);
      expect(afterDelete).not.toBeNull();
      expect(afterDelete!.updatedAtMs).toBeGreaterThan(afterUpdate!.updatedAtMs);
      expect(afterDelete!.version).toBe(initialVersion);

      // Metadata save using original expectedVersion must still succeed without 412
      const renamed = updateLorebook(db, book.id, {
        name: "Orbital Almanac Revised",
        expectedVersion: initialVersion,
      });
      expect(renamed.version).toBe(initialVersion + 1);
    });
  });

  describe("HTTP routes", () => {
    it("supports full lorebook & entry CRUD, characterId filter, 412 optimistic lock, and 0-byte 204 deletes", async () => {
      const { app, db } = createTestContext();
      openDbs.push(db);

      const character = seedCharacter(db, "Sera");

      // Validation failure returns 400 VALIDATION_FAILED; missing character returns 404
      const invalidRes = await app.request("/api/lorebooks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: "   " }),
      });
      expect(invalidRes.status).toBe(400);
      const invalidErr = v.parse(ApiErrorEnvelopeSchema, await invalidRes.json());
      expect(invalidErr.error.code).toBe("VALIDATION_FAILED");

      const missingCharRes = await app.request("/api/lorebooks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Orphan Book",
          characterId: "char_does_not_exist",
        }),
      });
      expect(missingCharRes.status).toBe(404);
      const missingCharErr = v.parse(
        ApiErrorEnvelopeSchema,
        await missingCharRes.json(),
      );
      expect(missingCharErr.error.code).toBe("CHARACTER_NOT_FOUND");

      // Create character-scoped lorebook
      const createRes = await app.request("/api/lorebooks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Harbor Chronicles",
          description: "Coastal setting details",
          characterId: character.id,
          scanDepth: 5,
          tokenBudget: 512,
          recursiveScanning: true,
          enabled: true,
        }),
      });
      expect(createRes.status).toBe(201);
      const created = v.parse(LorebookDtoSchema, await createRes.json());
      expect(created.name).toBe("Harbor Chronicles");
      expect(created.version).toBe(1);
      expect(created.entries).toEqual([]);

      // Create global lorebook
      const globalRes = await app.request("/api/lorebooks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Universal Rules",
        }),
      });
      expect(globalRes.status).toBe(201);
      const globalCreated = v.parse(LorebookDtoSchema, await globalRes.json());
      expect(globalCreated.characterId).toBeNull();

      // List filtered by characterId
      const listRes = await app.request(
        `/api/lorebooks?characterId=${encodeURIComponent(character.id)}`,
      );
      expect(listRes.status).toBe(200);
      const listPayload = (await listRes.json()) as {
        lorebooks: LorebookDto[];
        serverNowMs: number;
      };
      expect(typeof listPayload.serverNowMs).toBe("number");
      expect(listPayload.lorebooks.map((b) => b.id).sort()).toEqual(
        [created.id, globalCreated.id].sort(),
      );

      // GET /:id
      const getRes = await app.request(`/api/lorebooks/${created.id}`);
      expect(getRes.status).toBe(200);
      const fetched = v.parse(LorebookDtoSchema, await getRes.json());
      expect(fetched.id).toBe(created.id);

      // PATCH /:id succeeds with matching expectedVersion
      const patchRes = await app.request(`/api/lorebooks/${created.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Harbor Chronicles Revised",
          scanDepth: 10,
          expectedVersion: 1,
        }),
      });
      expect(patchRes.status).toBe(200);
      const patched = v.parse(LorebookDtoSchema, await patchRes.json());
      expect(patched.name).toBe("Harbor Chronicles Revised");
      expect(patched.scanDepth).toBe(10);
      expect(patched.version).toBe(2);

      // PATCH /:id rejects stale expectedVersion with 412 CONFLICT_STALE_VERSION
      const staleRes = await app.request(`/api/lorebooks/${created.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name: "Stale Overwrite",
          expectedVersion: 1,
        }),
      });
      expect(staleRes.status).toBe(412);
      const staleErr = v.parse(ApiErrorEnvelopeSchema, await staleRes.json());
      expect(staleErr.error.code).toBe("CONFLICT_STALE_VERSION");

      // POST /:id/entries
      const entryRes = await app.request(
        `/api/lorebooks/${created.id}/entries`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name: "Lighthouse",
            keys: ["lighthouse", "beacon"],
            secondaryKeys: ["fog"],
            content: "The cliffside lighthouse rotates every seven seconds.",
            selective: true,
            selectiveLogic: 2,
            preventRecursion: true,
            excludeRecursion: false,
            matchWholeWords: true,
            position: "at_depth",
            depth: 4,
            sticky: 3,
            insertionOrder: 15,
          }),
        },
      );
      expect(entryRes.status).toBe(201);
      const createdEntry = v.parse(
        LorebookEntryDtoSchema,
        await entryRes.json(),
      );
      expect(createdEntry.lorebookId).toBe(created.id);
      expect(createdEntry.keys).toEqual(["lighthouse", "beacon"]);
      expect(createdEntry.selective).toBe(true);
      expect(createdEntry.selectiveLogic).toBe(2);
      expect(createdEntry.preventRecursion).toBe(true);
      expect(createdEntry.excludeRecursion).toBe(false);
      expect(createdEntry.matchWholeWords).toBe(true);
      expect(createdEntry.position).toBe("at_depth");
      expect(createdEntry.depth).toBe(4);
      expect(createdEntry.sticky).toBe(3);

      // Invalid selectiveLogic -> 400 VALIDATION_FAILED
      const badLogicRes = await app.request(
        `/api/lorebooks/entries/${createdEntry.id}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ selectiveLogic: 9 }),
        },
      );
      expect(badLogicRes.status).toBe(400);

      // PATCH /entries/:entryId
      const patchEntryRes = await app.request(
        `/api/lorebooks/entries/${createdEntry.id}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            content: "The cliffside lighthouse rotates every ten seconds.",
            sticky: 5,
            useRegex: true,
            selectiveLogic: 3,
            excludeRecursion: true,
            depth: null,
          }),
        },
      );
      expect(patchEntryRes.status).toBe(200);
      const patchedEntry = v.parse(
        LorebookEntryDtoSchema,
        await patchEntryRes.json(),
      );
      expect(patchedEntry.content).toBe(
        "The cliffside lighthouse rotates every ten seconds.",
      );
      expect(patchedEntry.sticky).toBe(5);
      expect(patchedEntry.useRegex).toBe(true);
      expect(patchedEntry.selectiveLogic).toBe(3);
      expect(patchedEntry.preventRecursion).toBe(true);
      expect(patchedEntry.excludeRecursion).toBe(true);
      expect(patchedEntry.depth).toBeNull();

      // DELETE /entries/:entryId returns strict 0-byte 204
      const deleteEntryRes = await app.request(
        `/api/lorebooks/entries/${createdEntry.id}`,
        { method: "DELETE" },
      );
      expect(deleteEntryRes.status).toBe(204);
      expect((await deleteEntryRes.arrayBuffer()).byteLength).toBe(0);

      // Deleting the same entry again returns 404
      const deleteMissingEntryRes = await app.request(
        `/api/lorebooks/entries/${createdEntry.id}`,
        { method: "DELETE" },
      );
      expect(deleteMissingEntryRes.status).toBe(404);

      // DELETE /:id returns strict 0-byte 204
      const deleteBookRes = await app.request(`/api/lorebooks/${created.id}`, {
        method: "DELETE",
      });
      expect(deleteBookRes.status).toBe(204);
      expect((await deleteBookRes.arrayBuffer()).byteLength).toBe(0);
      expect(getLorebookById(db, created.id)).toBeNull();

      // Missing lorebook GET / DELETE -> 404
      const missingGetRes = await app.request(`/api/lorebooks/${created.id}`);
      expect(missingGetRes.status).toBe(404);
      const missingErr = v.parse(
        ApiErrorEnvelopeSchema,
        await missingGetRes.json(),
      );
      expect(missingErr.error.code).toBe("LOREBOOK_NOT_FOUND");
    });
  });

  describe("Slice 4D — ST JSON import/export, 5 MiB limit, characterId rebinding & source_kind isolation", () => {
    it("imports ST object & array World Info JSON (including multipart), round-trips export losslessly, and enforces 5 MiB limit", async () => {
      const runtime = createServerRuntime();
      openDbs.push(runtime.db);
      const { app, db } = runtime;
      const char = seedCharacter(db, "雾港书商");

      // 1. Standard SillyTavern `{ entries: { "0": ..., "1": ... } }` JSON payload
      const stObjectPayload = {
        name: "粤式茶楼风物志",
        description: "广府点心与暗语词条",
        scan_depth: 12,
        token_budget: 2048,
        recursive_scanning: true,
        entries: {
          "1": {
            uid: 1,
            comment: "叉烧包",
            key: ["叉烧包", "蜜汁"],
            keysecondary: ["冷掉"],
            content: "热气腾腾的开口叉烧包。",
            constant: false,
            selective: true,
            selectiveLogic: 2,
            order: 220,
            position: 4,
            depth: 3,
            disable: false,
            use_regex: true,
            caseSensitive: true,
            matchWholeWords: true,
            preventRecursion: true,
            excludeRecursion: false,
            sticky: 4,
          },
          "0": {
            uid: 0,
            comment: "茶楼规矩",
            key: ["规矩"],
            keysecondary: [],
            content: "扣指谢茶是老字号的暗号。",
            constant: true,
            selective: false,
            selectiveLogic: 0,
            order: 50,
            position: 0,
            disable: true,
            excludeRecursion: true,
            sticky: 0,
          },
        },
      };

      const importObjRes = await app.request(
        `http://127.0.0.1:3001/api/lorebooks/import?characterId=${encodeURIComponent(char.id)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(stObjectPayload),
        },
      );
      expect(importObjRes.status).toBe(201);
      const importedObj = v.parse(LorebookDtoSchema, await importObjRes.json());
      expect(importedObj.name).toBe("粤式茶楼风物志");
      expect(importedObj.characterId).toBe(char.id);
      expect(importedObj.sourceKind).toBe("imported");
      expect(importedObj.scanDepth).toBe(12);
      expect(importedObj.tokenBudget).toBe(2048);
      expect(importedObj.recursiveScanning).toBe(true);
      expect(importedObj.entries).toHaveLength(2);
      expect(importedObj.entries[0]).toMatchObject({
        uid: "0",
        name: "茶楼规矩",
        enabled: false,
        constant: true,
        position: "before_char",
        depth: null,
        excludeRecursion: true,
      });
      expect(importedObj.entries[1]).toMatchObject({
        uid: "1",
        name: "叉烧包",
        keys: ["叉烧包", "蜜汁"],
        secondaryKeys: ["冷掉"],
        selective: true,
        selectiveLogic: 2,
        insertionOrder: 220,
        position: "at_depth",
        depth: 3,
        useRegex: true,
        caseSensitive: true,
        matchWholeWords: true,
        preventRecursion: true,
        excludeRecursion: false,
        sticky: 4,
      });

      // 2. Export standard ST World Info JSON and round-trip re-import
      const exportRes = await app.request(
        `http://127.0.0.1:3001/api/lorebooks/${encodeURIComponent(importedObj.id)}/export`,
      );
      expect(exportRes.status).toBe(200);
      expect(exportRes.headers.get("content-type")).toContain("application/json");
      expect(exportRes.headers.get("content-disposition")).toContain("attachment");
      expect(exportRes.headers.get("x-content-type-options")).toBe("nosniff");
      const exportedSt = (await exportRes.json()) as {
        name: string;
        scan_depth: number;
        token_budget: number;
        recursive_scanning: boolean;
        entries: Record<string, Record<string, unknown>>;
      };
      expect(exportedSt.name).toBe("粤式茶楼风物志");
      expect(exportedSt.scan_depth).toBe(12);
      expect(Object.keys(exportedSt.entries)).toEqual(["0", "1"]);

      const reimportRes = await app.request(
        "http://127.0.0.1:3001/api/lorebooks/import",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(exportedSt),
        },
      );
      expect(reimportRes.status).toBe(201);
      const reimported = v.parse(LorebookDtoSchema, await reimportRes.json());
      expect(reimported.characterId).toBeNull();
      expect(reimported.sourceKind).toBe("imported");
      expect(reimported.entries.map((e) => ({
        name: e.name,
        keys: e.keys,
        secondaryKeys: e.secondaryKeys,
        content: e.content,
        enabled: e.enabled,
        constant: e.constant,
        selective: e.selective,
        selectiveLogic: e.selectiveLogic,
        useRegex: e.useRegex,
        caseSensitive: e.caseSensitive,
        matchWholeWords: e.matchWholeWords,
        preventRecursion: e.preventRecursion,
        excludeRecursion: e.excludeRecursion,
        insertionOrder: e.insertionOrder,
        position: e.position,
        depth: e.depth,
        sticky: e.sticky,
      }))).toEqual(
        importedObj.entries.map((e) => ({
          name: e.name,
          keys: e.keys,
          secondaryKeys: e.secondaryKeys,
          content: e.content,
          enabled: e.enabled,
          constant: e.constant,
          selective: e.selective,
          selectiveLogic: e.selectiveLogic,
          useRegex: e.useRegex,
          caseSensitive: e.caseSensitive,
          matchWholeWords: e.matchWholeWords,
          preventRecursion: e.preventRecursion,
          excludeRecursion: e.excludeRecursion,
          insertionOrder: e.insertionOrder,
          position: e.position,
          depth: e.depth,
          sticky: e.sticky,
        })),
      );

      // 3. Array-based `{ entries: [...] }` via multipart upload derives fallback name from filename
      const form = new FormData();
      form.append(
        "file",
        new File(
          [
            JSON.stringify({
              entries: [
                {
                  keys: ["虾饺"],
                  content: "水晶皮裹鲜虾。",
                  order: 100,
                },
              ],
            }),
          ],
          "早茶词条集.json",
          { type: "application/json" },
        ),
      );
      const mpRes = await app.request(
        "http://127.0.0.1:3001/api/lorebooks/import",
        {
          method: "POST",
          body: form,
        },
      );
      expect(mpRes.status).toBe(201);
      const mpImported = v.parse(LorebookDtoSchema, await mpRes.json());
      expect(mpImported.name).toBe("早茶词条集");
      expect(mpImported.entries).toHaveLength(1);

      // 4. Bare array `[...]` JSON is also supported
      const bareArrRes = await app.request(
        "http://127.0.0.1:3001/api/lorebooks/import?name=%E7%BA%AF%E6%95%B0%E7%BB%84%E4%B9%A6",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify([{ keys: ["肠粉"], content: "米浆现蒸。" }]),
        },
      );
      expect(bareArrRes.status).toBe(201);
      const bareArr = v.parse(LorebookDtoSchema, await bareArrRes.json());
      expect(bareArr.name).toBe("纯数组书");
      expect(bareArr.entries[0]?.keys).toEqual(["肠粉"]);

      // 5. Rejects unrelated JSON without `entries` and missing characterId (atomically, no rows written)
      const beforeCount = listLorebooks(db).length;
      const badJsonRes = await app.request(
        "http://127.0.0.1:3001/api/lorebooks/import",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ unrelated: true }),
        },
      );
      expect(badJsonRes.status).toBe(400);

      const missingCharRes = await app.request(
        "http://127.0.0.1:3001/api/lorebooks/import?characterId=char_does_not_exist",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ entries: [{ keys: ["x"], content: "y" }] }),
        },
      );
      expect(missingCharRes.status).toBe(404);
      expect(listLorebooks(db)).toHaveLength(beforeCount);

      // 6. Allows payloads between 2 MiB and 5 MiB (bypassing global 2 MiB cap), rejects > 5 MiB with 413
      const mediumPayload = JSON.stringify({
        name: "大体积世界书",
        entries: [
          {
            keys: ["big"],
            content: "a".repeat(2_400_000),
          },
        ],
      });
      const mediumRes = await app.request(
        "http://127.0.0.1:3001/api/lorebooks/import",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: mediumPayload,
        },
      );
      expect(mediumRes.status).toBe(201);

      const oversizedPayload = JSON.stringify({
        name: "超限世界书",
        entries: [{ keys: ["huge"], content: "b".repeat(5 * 1024 * 1024 + 128) }],
      });
      const oversizedRes = await app.request(
        "http://127.0.0.1:3001/api/lorebooks/import",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: oversizedPayload,
        },
      );
      expect(oversizedRes.status).toBe(413);
      expect(
        v.parse(ApiErrorEnvelopeSchema, await oversizedRes.json()).error.code,
      ).toBe("PAYLOAD_TOO_LARGE");

      // 7. Exporting nonexistent lorebook returns 404
      const missingExport = await app.request(
        "http://127.0.0.1:3001/api/lorebooks/lbk_missing/export",
      );
      expect(missingExport.status).toBe(404);
    });

    it("supports PATCH characterId rebinding (global <-> character) with existence check and isolates source_kind during embedded sync", async () => {
      const { app, db } = createTestContext();
      openDbs.push(db);
      const charA = seedCharacter(db, "角色甲");
      const charB = seedCharacter(db, "角色乙");

      const manualBook = createLorebook(db, {
        name: "手动专属书",
        description: "人工维护",
        characterId: null,
        scanDepth: 8,
        tokenBudget: 1024,
        recursiveScanning: true,
        enabled: true,
      });
      expect(manualBook.sourceKind).toBe("manual");
      createLorebookEntry(db, manualBook.id, {
        name: "手工词条",
        keys: ["手工"],
        secondaryKeys: [],
        content: "绝不能被重导内嵌书覆盖。",
        enabled: true,
        constant: false,
        selective: false,
        selectiveLogic: 0,
        useRegex: false,
        caseSensitive: false,
        matchWholeWords: false,
        preventRecursion: false,
        excludeRecursion: false,
        insertionOrder: 100,
        position: "before_char",
        depth: null,
        sticky: 0,
      });

      // Bind global -> charA
      const bindARes = await app.request(`/api/lorebooks/${manualBook.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          characterId: charA.id,
          expectedVersion: manualBook.version,
        }),
      });
      expect(bindARes.status).toBe(200);
      const boundA = v.parse(LorebookDtoSchema, await bindARes.json());
      expect(boundA.characterId).toBe(charA.id);
      expect(boundA.version).toBe(2);

      // Rebinding to nonexistent character -> 404
      const badBindRes = await app.request(`/api/lorebooks/${manualBook.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ characterId: "char_missing" }),
      });
      expect(badBindRes.status).toBe(404);

      // Syncing an embedded character book on charA MUST NOT overwrite the manual book bound to charA
      const embeddedPayload: EmbeddedCharacterBook = {
        name: "角色卡自带典籍",
        description: "随卡提取",
        scanDepth: 6,
        tokenBudget: 512,
        recursiveScanning: false,
        entries: [
          {
            uid: "emb-1",
            name: "内嵌词条",
            keys: ["内嵌"],
            secondaryKeys: [],
            content: "内嵌内容 v1",
            enabled: true,
            constant: false,
            selective: false,
            selectiveLogic: 0,
            useRegex: false,
            caseSensitive: false,
            matchWholeWords: false,
            preventRecursion: false,
            excludeRecursion: false,
            insertionOrder: 100,
            position: "before_char",
            depth: null,
            sticky: 0,
          },
        ],
      };
      const synced1 = syncEmbeddedCharacterBook(db, charA.id, embeddedPayload);
      expect(synced1.id).not.toBe(manualBook.id);
      expect(synced1.sourceKind).toBe("embedded");

      // Re-sync updates ONLY the embedded book, preserving the manual book untouched
      const synced2 = syncEmbeddedCharacterBook(db, charA.id, {
        ...embeddedPayload,
        entries: [{ ...embeddedPayload.entries[0]!, content: "内嵌内容 v2" }],
      });
      expect(synced2.id).toBe(synced1.id);
      expect(synced2.entries[0]?.content).toBe("内嵌内容 v2");
      const manualAfter = getLorebookById(db, manualBook.id);
      expect(manualAfter?.name).toBe("手动专属书");
      expect(manualAfter?.entries[0]?.content).toBe("绝不能被重导内嵌书覆盖。");

      // Rebind charA -> charB -> global (null)
      const bindBRes = await app.request(`/api/lorebooks/${manualBook.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ characterId: charB.id }),
      });
      expect(bindBRes.status).toBe(200);
      expect(v.parse(LorebookDtoSchema, await bindBRes.json()).characterId).toBe(
        charB.id,
      );

      const unbindRes = await app.request(`/api/lorebooks/${manualBook.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ characterId: null }),
      });
      expect(unbindRes.status).toBe(200);
      expect(
        v.parse(LorebookDtoSchema, await unbindRes.json()).characterId,
      ).toBeNull();
    });

    it("defaults omitted token_budget to 8192 on embedded and standalone imports while honoring explicit values", () => {
      const { db } = createTestContext();
      openDbs.push(db);

      const charA = seedCharacter(db, "大少女乐队时代");
      const synced = syncEmbeddedCharacterBook(db, charA.id, {
        name: "It_s_Carbonband",
        description: "Embedded book omitting token_budget",
        scanDepth: null,
        tokenBudget: null,
        recursiveScanning: false,
        entries: [
          {
            uid: "0",
            name: "世界氛围",
            keys: [],
            secondaryKeys: [],
            content: "旧港区与青崖一带的街区日常氛围。".repeat(80),
            enabled: true,
            constant: true,
            selective: false,
            selectiveLogic: 0,
            useRegex: false,
            caseSensitive: false,
            matchWholeWords: false,
            preventRecursion: false,
            excludeRecursion: false,
            insertionOrder: 1,
            position: "before_char",
            depth: null,
            sticky: 0,
          },
        ],
      });
      expect(synced.tokenBudget).toBe(8_192);

      const standaloneOmitted = importLorebookBuffer(db, {
        filename: "no-budget.json",
        buffer: Buffer.from(
          JSON.stringify({
            name: "未填预算世界书",
            entries: [
              { uid: 0, comment: "总纲", key: [], content: "设定正文", constant: true },
            ],
          }),
          "utf8",
        ),
      });
      expect(standaloneOmitted.tokenBudget).toBe(8_192);

      const standaloneExplicit = importLorebookBuffer(db, {
        filename: "explicit-budget.json",
        buffer: Buffer.from(
          JSON.stringify({
            name: "显式预算世界书",
            token_budget: 2048,
            entries: [
              { uid: 0, comment: "词条", key: ["茶楼"], content: "正文" },
            ],
          }),
          "utf8",
        ),
      });
      expect(standaloneExplicit.tokenBudget).toBe(2_048);
    });

    it("prioritizes in-scene keyword-matched constant entries over unmentioned higher-order constants when budget overflows", () => {
      const primary = makeEntry({
        id: "e_qinghe",
        lorebookId: "lbk_const_prio",
        uid: "3",
        name: "林青禾",
        keys: ["青禾", "林氏"],
        content: "X".repeat(60),
        constant: true,
        insertionOrder: 6,
      });
      const secondary = makeEntry({
        id: "e_mingxi",
        lorebookId: "lbk_const_prio",
        uid: "22",
        name: "周明溪",
        keys: ["明溪", "周氏"],
        content: "Y".repeat(60),
        constant: true,
        insertionOrder: 16,
      });
      const book = makeBook({
        id: "lbk_const_prio",
        tokenBudget: 80,
        entries: [primary, secondary],
      });
      const charEstimator = (text: string) => text.length;

      // When "林氏" is mentioned in the scan window, lower-order active constant survives
      const activeRes = evaluateLorebooks({
        books: [book],
        ancestryContents: ["你好，请问是林氏的青禾女士吗？"],
        tokenEstimator: charEstimator,
      });
      expect(activeRes.triggered.map((t) => t.entry.id)).toEqual(["e_qinghe"]);
      expect(activeRes.triggered[0]?.triggerReason).toBe("constant");
      expect(activeRes.droppedCount).toBe(1);

      // When neither constant matches, preserve ST insertionOrder DESC eviction order
      const idleRes = evaluateLorebooks({
        books: [book],
        ancestryContents: ["今天旧港口的风很冷。"],
        tokenEstimator: charEstimator,
      });
      expect(idleRes.triggered.map((t) => t.entry.id)).toEqual(["e_mingxi"]);
      expect(idleRes.droppedCount).toBe(1);

      // When budget fits both, preserve insertionOrder ASC render order
      const fullRes = evaluateLorebooks({
        books: [{ ...book, tokenBudget: 200 }],
        ancestryContents: ["你好，请问是林氏的青禾女士吗？"],
        tokenEstimator: charEstimator,
      });
      expect(fullRes.triggered.map((t) => t.entry.id)).toEqual(["e_qinghe", "e_mingxi"]);
    });

    it("ranks direct hits by hitRecencyTier (0 latest user > 1 recent2 > 2 older window) before insertionOrder DESC while preserving ASC render order", () => {
      const eSelective = makeEntry({
        id: "e_selective",
        lorebookId: "lbk_recency",
        uid: "1",
        name: "交叉选择条",
        keys: ["知南"],
        secondaryKeys: ["星图钥匙"],
        selective: true,
        selectiveLogic: 0,
        content: "S".repeat(60),
        insertionOrder: 5,
      });
      const eLatest = makeEntry({
        id: "e_latest",
        lorebookId: "lbk_recency",
        uid: "2",
        name: "最新主角",
        keys: ["知南"],
        content: "L".repeat(60),
        insertionOrder: 6,
      });
      const eRecent = makeEntry({
        id: "e_recent",
        lorebookId: "lbk_recency",
        uid: "3",
        name: "近两句配角",
        keys: ["黑崎"],
        content: "R".repeat(60),
        insertionOrder: 20,
      });
      const eOld = makeEntry({
        id: "e_old",
        lorebookId: "lbk_recency",
        uid: "4",
        name: "旧窗高权重",
        keys: ["白川家主"],
        content: "O".repeat(60),
        insertionOrder: 30,
      });
      const ancestryContents = [
        "旧线索：白川家主曾提及星图钥匙。",
        "中段日常：电车穿过高架桥。",
        "前一句回复：月丘女校的黑崎发来问候。",
        "最新玩家消息：抱住知南！",
      ];
      const charEstimator = (text: string) => text.length;

      const full = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_recency",
            scanDepth: 8,
            tokenBudget: 500,
            entries: [eOld, eRecent, eLatest, eSelective],
          }),
        ],
        ancestryContents,
        latestUserIndex: 3,
        tokenEstimator: charEstimator,
      });
      expect(full.triggered.map((t) => t.entry.id)).toEqual([
        "e_selective",
        "e_latest",
        "e_recent",
        "e_old",
      ]);
      expect(
        Object.fromEntries(full.triggered.map((t) => [t.entry.id, t.hitRecencyTier])),
      ).toEqual({
        e_selective: 0,
        e_latest: 0,
        e_recent: 1,
        e_old: 2,
      });
      expect(full.droppedDirectMatchedIds).toEqual([]);

      // Tight budget for 1 entry: tier 0 breaks tie by insertionOrder DESC (e_latest 6 > e_selective 5)
      const oneSlot = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_recency",
            scanDepth: 8,
            tokenBudget: 80,
            entries: [eOld, eRecent, eLatest, eSelective],
          }),
        ],
        ancestryContents,
        latestUserIndex: 3,
        tokenEstimator: charEstimator,
      });
      expect(oneSlot.triggered.map((t) => t.entry.id)).toEqual(["e_latest"]);
      expect(oneSlot.droppedDirectMatchedIds).toEqual([
        "e_selective",
        "e_recent",
        "e_old",
      ]);

      // Budget for 3 entries: drops oldest high-order e_old (tier=2, order=30)
      const threeSlots = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_recency",
            scanDepth: 8,
            tokenBudget: 190,
            entries: [eOld, eRecent, eLatest, eSelective],
          }),
        ],
        ancestryContents,
        latestUserIndex: 3,
        tokenEstimator: charEstimator,
      });
      expect(threeSlots.triggered.map((t) => t.entry.id)).toEqual([
        "e_selective",
        "e_latest",
        "e_recent",
      ]);
      expect(threeSlots.droppedDirectMatchedIds).toEqual(["e_old"]);

      // Legacy callers omitting latestUserIndex keep pure insertionOrder DESC
      const legacy = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_recency",
            scanDepth: 8,
            tokenBudget: 80,
            entries: [eOld, eRecent, eLatest, eSelective],
          }),
        ],
        ancestryContents,
        tokenEstimator: charEstimator,
      });
      expect(legacy.triggered.map((t) => t.entry.id)).toEqual(["e_old"]);
      expect(legacy.triggered[0]?.hitRecencyTier).toBeUndefined();
    });

    it("droppedDirectMatchedIds includes only budget-evicted keyword/regex entries (never constant, pinned, sticky, recursive, or included)", () => {
      const eConst = makeEntry({
        id: "e_const",
        lorebookId: "lbk_drop",
        uid: "1",
        name: "常驻",
        constant: true,
        preventRecursion: false,
        content: `trigger_rec ${"C".repeat(28)}`, // 40 chars
        insertionOrder: 1,
      });
      const ePin = makeEntry({
        id: "e_pin",
        lorebookId: "lbk_drop",
        uid: "2",
        name: "置顶",
        keys: ["never_hit"],
        content: "P".repeat(40),
        insertionOrder: 1,
      });
      const eKwKeep = makeEntry({
        id: "e_kw_keep",
        lorebookId: "lbk_drop",
        uid: "3",
        name: "保留关键词",
        keys: ["alpha"],
        content: "K".repeat(40),
        insertionOrder: 30,
      });
      const eKwDrop = makeEntry({
        id: "e_kw_drop",
        lorebookId: "lbk_drop",
        uid: "4",
        name: "淘汰关键词",
        keys: ["beta"],
        content: "B".repeat(50),
        insertionOrder: 10,
      });
      const eRxDrop = makeEntry({
        id: "e_rx_drop",
        lorebookId: "lbk_drop",
        uid: "5",
        name: "淘汰正则",
        keys: ["/gamma-\\d+/i"],
        useRegex: true,
        content: "G".repeat(50),
        insertionOrder: 5,
      });
      const eStickyDrop = makeEntry({
        id: "e_sticky_drop",
        lorebookId: "lbk_drop",
        uid: "6",
        name: "淘汰粘性",
        keys: ["old_sticky"],
        sticky: 2,
        content: "T".repeat(50),
        insertionOrder: 2,
      });
      const eRecDrop = makeEntry({
        id: "e_rec_drop",
        lorebookId: "lbk_drop",
        uid: "7",
        name: "淘汰递归",
        keys: ["trigger_rec"],
        excludeRecursion: false,
        content: "R".repeat(50),
        insertionOrder: 50,
      });
      const charEstimator = (text: string) => text.length;

      const byBookBudget = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_drop",
            scanDepth: 1,
            tokenBudget: 140,
            recursiveScanning: true,
            entries: [eConst, ePin, eKwKeep, eKwDrop, eRxDrop, eStickyDrop, eRecDrop],
          }),
        ],
        ancestryContents: ["old_sticky", "alpha beta gamma-42"],
        pinnedEntryIds: ["e_pin"],
        tokenEstimator: charEstimator,
      });
      expect(byBookBudget.triggered.map((t) => t.entry.id)).toEqual([
        "e_const",
        "e_pin",
        "e_kw_keep",
      ]);
      expect(byBookBudget.droppedDirectMatchedIds).toEqual(["e_kw_drop", "e_rx_drop"]);
      expect(byBookBudget.droppedCount).toBe(4);

      // Eviction via globalTokenBudget also records direct hits, while dropped constant/pinned are excluded
      const byGlobalBudget = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_drop",
            scanDepth: 1,
            tokenBudget: 1_000,
            recursiveScanning: false,
            entries: [eConst, ePin, eKwKeep],
          }),
        ],
        ancestryContents: ["alpha"],
        pinnedEntryIds: ["e_pin"],
        globalTokenBudget: 10,
        tokenEstimator: charEstimator,
      });
      expect(byGlobalBudget.triggered).toEqual([]);
      expect(byGlobalBudget.droppedDirectMatchedIds).toEqual(["e_kw_keep"]);
      expect(byGlobalBudget.droppedCount).toBe(3);
    });

    it("imported/embedded ST use_regex compiles only /pattern/flags keys as RE2, avoids 8KB truncation on bare keys, preserves manual raw regex, and expands <user>/<char> key macros", () => {
      const charEstimator = (text: string) => text.length;
      const metaEntry = makeEntry({
        id: "e_meta",
        lorebookId: "lbk_st_imp",
        uid: "1",
        name: "Pastel*Palettes",
        keys: ["Pastel*Palettes"],
        useRegex: true,
        content: "偶像乐队设定。",
        insertionOrder: 3,
      });
      const slashRegexEntry = makeEntry({
        id: "e_slash",
        lorebookId: "lbk_st_imp",
        uid: "2",
        name: "扇区正则",
        keys: ["/sector-\\d{2}/i"],
        useRegex: true,
        content: "扇区资料。",
        insertionOrder: 4,
      });
      const badSlashRegexEntry = makeEntry({
        id: "e_bad_slash",
        lorebookId: "lbk_st_imp",
        uid: "3",
        name: "畸形斜杠正则",
        keys: ["/[unclosed/i"],
        useRegex: true,
        content: "应静默失败。",
        insertionOrder: 5,
      });
      const longWindowEntry = makeEntry({
        id: "e_long",
        lorebookId: "lbk_st_imp",
        uid: "4",
        name: "长窗首词",
        keys: ["星轨钥匙"],
        useRegex: true,
        content: "超过8KB仍命中。",
        insertionOrder: 6,
      });
      const macroKeyEntry = makeEntry({
        id: "e_macro_key",
        lorebookId: "lbk_st_imp",
        uid: "5",
        name: "宏键",
        keys: ["{{char}}", "<user>"],
        useRegex: true,
        content: "宏键命中。",
        insertionOrder: 7,
      });

      const importedBook = makeBook({
        id: "lbk_st_imp",
        sourceKind: "embedded",
        tokenBudget: 1_000,
        entries: [
          metaEntry,
          slashRegexEntry,
          badSlashRegexEntry,
          longWindowEntry,
          macroKeyEntry,
        ],
      });

      // Bare key with `*` must NOT behave as regex quantifier ("PastellllPalettes" / "PastelPalettes" must NOT hit)
      const falseQuantifier = evaluateLorebooks({
        books: [importedBook],
        ancestryContents: ["昨晚去听了 PastelPalettes 和 PastellllPalettes 的演出。"],
        tokenEstimator: charEstimator,
      });
      expect(falseQuantifier.triggered.map((t) => t.entry.id)).not.toContain(
        "e_meta",
      );

      // Exact literal Pastel*Palettes hits as keyword; /sector-\d{2}/i hits as regex; bad slash regex fails closed
      const exactAndSlash = evaluateLorebooks({
        books: [importedBook],
        ancestryContents: ["Pastel*Palettes 在 SECTOR-42 举办演出。"],
        tokenEstimator: charEstimator,
      });
      expect(
        exactAndSlash.triggered.map((t) => [t.entry.id, t.triggerReason]),
      ).toEqual([
        ["e_meta", "keyword"],
        ["e_slash", "regex"],
      ]);

      // Standalone `imported` sourceKind shares exact ST semantics & avoids 8,192-char regex tail truncation
      const over8kMessage = `星轨钥匙在很久以前提到过。${"日常对话填充内容。".repeat(1_100)}`;
      expect(over8kMessage.length).toBeGreaterThan(9_000);
      const longRes = evaluateLorebooks({
        books: [{ ...importedBook, sourceKind: "imported" }],
        ancestryContents: [over8kMessage],
        tokenEstimator: charEstimator,
      });
      expect(longRes.triggered.map((t) => t.entry.id)).toContain("e_long");

      // Unescaped {{char}} containing regex metachar & <user> angle-bracket macro
      const macroCharHit = evaluateLorebooks({
        books: [importedBook],
        ancestryContents: ["今天聊起 Star*Light 乐队。"],
        charName: "Star*Light",
        userName: "Alex",
        tokenEstimator: charEstimator,
      });
      expect(macroCharHit.triggered.map((t) => t.entry.id)).toContain("e_macro_key");

      const macroUserHit = evaluateLorebooks({
        books: [importedBook],
        ancestryContents: ["你好，Alex！"],
        charName: "Star*Light",
        userName: "Alex",
        tokenEstimator: charEstimator,
      });
      expect(macroUserHit.triggered.map((t) => t.entry.id)).toContain("e_macro_key");

      // Empty `//` in imported book stays literal keyword (not failed empty regex)
      const emptySlashRes = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_empty_slash",
            sourceKind: "imported",
            tokenBudget: 1_000,
            entries: [
              makeEntry({
                id: "e_double_slash",
                lorebookId: "lbk_empty_slash",
                uid: "1",
                name: "双斜杠",
                keys: ["//"],
                useRegex: true,
                content: "注释标记。",
                insertionOrder: 1,
              }),
            ],
          }),
        ],
        ancestryContents: ["笔记 // 备忘"],
        tokenEstimator: charEstimator,
      });
      expect(emptySlashRes.triggered.map((t) => [t.entry.id, t.triggerReason])).toEqual([
        ["e_double_slash", "keyword"],
      ]);

      // Manual books retain raw non-slash regex & fail-closed behavior
      const manualBook = makeBook({
        id: "lbk_manual_rx",
        sourceKind: "manual",
        tokenBudget: 1_000,
        entries: [
          makeEntry({
            id: "e_manual_ok",
            lorebookId: "lbk_manual_rx",
            uid: "1",
            name: "手动裸正则",
            keys: ["orbit\\s+#\\d+"],
            useRegex: true,
            content: "手动正则命中。",
            insertionOrder: 10,
          }),
          makeEntry({
            id: "e_manual_bad",
            lorebookId: "lbk_manual_rx",
            uid: "2",
            name: "手动畸形正则",
            keys: ["[unclosed-regex"],
            useRegex: true,
            content: "应静默失败。",
            insertionOrder: 11,
          }),
        ],
      });
      const manualRes = evaluateLorebooks({
        books: [manualBook],
        ancestryContents: ["Heading toward ORBIT  #09 now."],
        tokenEstimator: charEstimator,
      });
      expect(manualRes.triggered.map((t) => [t.entry.id, t.triggerReason])).toEqual([
        ["e_manual_ok", "regex"],
      ]);
    });

    it("guards <=3-char pure ASCII/numeric short keys on imported/embedded books against timestamp/number/substring false triggers without hurting CJK or manual books", () => {
      const charEstimator = (text: string) => text.length;
      const entries = [
        makeEntry({
          id: "e_42",
          lorebookId: "lbk_short",
          uid: "1",
          name: "角色42",
          keys: ["42"],
          useRegex: true,
          content: "角色42。",
          insertionOrder: 1,
        }),
        makeEntry({
          id: "e_739",
          lorebookId: "lbk_short",
          uid: "2",
          name: "角色739",
          keys: ["739"],
          useRegex: true,
          content: "角色739。",
          insertionOrder: 2,
        }),
        makeEntry({
          id: "e_fox",
          lorebookId: "lbk_short",
          uid: "3",
          name: "场馆fox",
          keys: ["fox"],
          useRegex: true,
          content: "场馆fox。",
          insertionOrder: 3,
        }),
        makeEntry({
          id: "e_kai",
          lorebookId: "lbk_short",
          uid: "4",
          name: "角色Kai",
          keys: ["Kai"],
          useRegex: true,
          content: "角色Kai。",
          insertionOrder: 4,
        }),
        makeEntry({
          id: "e_cjk",
          lorebookId: "lbk_short",
          uid: "5",
          name: "沈知南",
          keys: ["知南"],
          useRegex: true,
          content: "中文短键。",
          insertionOrder: 5,
        }),
      ];
      const importedBook = makeBook({
        id: "lbk_short",
        sourceKind: "embedded",
        tokenBudget: 1_000,
        entries,
      });

      // False-trigger inputs MUST NOT match any short ASCII/numeric key
      const falseRes = evaluateLorebooks({
        books: [importedBook],
        ancestryContents: [
          "今晚20:42或20：42在车站集合，带4200元与1,739元，版本3.42，日期2020-04-42，听foxed录音，偶遇Kail。",
        ],
        tokenEstimator: charEstimator,
      });
      expect(falseRes.triggered).toEqual([]);

      // True standalone references & space-less CJK references DO match
      const trueRes = evaluateLorebooks({
        books: [importedBook],
        ancestryContents: [
          "去找42和 739 聊天，晚上去 fox LIVE 看Kai演出，顺便叫上沈知南。",
        ],
        tokenEstimator: charEstimator,
      });
      expect(trueRes.triggered.map((t) => t.entry.id)).toEqual([
        "e_42",
        "e_739",
        "e_fox",
        "e_kai",
        "e_cjk",
      ]);

      // Manual book with explicit matchWholeWords=false preserves raw substring semantics
      const manualBook = makeBook({
        id: "lbk_short_manual",
        sourceKind: "manual",
        tokenBudget: 1_000,
        entries: [
          makeEntry({
            id: "e_m_fox",
            lorebookId: "lbk_short_manual",
            uid: "1",
            name: "manual fox",
            keys: ["fox"],
            useRegex: false,
            matchWholeWords: false,
            content: "manual.",
            insertionOrder: 1,
          }),
        ],
      });
      const manualSub = evaluateLorebooks({
        books: [manualBook],
        ancestryContents: ["foxed track"],
        tokenEstimator: charEstimator,
      });
      expect(manualSub.triggered.map((t) => t.entry.id)).toEqual(["e_m_fox"]);
    });

    it("tracks matchedInRecentMessages and droppedRecentDirectMatchedIds strictly within the last 4 messages while keeping droppedDirectMatchedIds intact", () => {
      expect(RECENT_DIRECT_LORE_WINDOW_MESSAGES).toBe(4);
      const charEstimator = (text: string) => text.length;
      const makeCharEntry = (id: string, key: string, order: number) =>
        makeEntry({
          id,
          lorebookId: "lbk_g3_recency",
          uid: id,
          name: key,
          keys: [key],
          content: "设定".repeat(40), // 80 chars
          insertionOrder: order,
        });
      const eOffstage = makeCharEntry("e_qinghe", "青禾", 50);
      const eEdgeIn = makeCharEntry("e_zhiwei", "知微", 40);
      const eLatest = makeCharEntry("e_subaru", "安和昴", 30);

      // 7 messages: indices 0..6; last 4 messages are indices 3, 4, 5, 6
      const ancestry = [
        "root",
        "青禾在咖啡馆告别离开。", // idx 1 (6 messages back -> outside last 4)
        "青禾的背影消失在街角。", // idx 2 (5 messages back -> outside last 4)
        "许知微抱着吉他推门进来。", // idx 3 (4th from end -> INSIDE last 4)
        "知微轻轻点了点头。", // idx 4
        "今天排练室很安静。", // idx 5
        "安和昴在楼梯口转角出现。", // idx 6 (latest user)
      ];

      // Tight budget fits only 1 entry (e_subaru wins by recency tier 0)
      const tight = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_g3_recency",
            scanDepth: 16,
            tokenBudget: 90,
            entries: [eOffstage, eEdgeIn, eLatest],
          }),
        ],
        ancestryContents: ancestry,
        latestUserIndex: 6,
        tokenEstimator: charEstimator,
      });
      expect(tight.triggered.map((t) => t.entry.id)).toEqual(["e_subaru"]);
      expect(tight.triggered[0]?.matchedInRecentMessages).toBe(true);
      // Legacy droppedDirectMatchedIds retains all evicted direct matches
      expect(tight.droppedDirectMatchedIds).toContain("e_qinghe");
      expect(tight.droppedDirectMatchedIds).toContain("e_zhiwei");
      // droppedRecentDirectMatchedIds includes ONLY entries mentioned in last 4 messages
      expect(tight.droppedRecentDirectMatchedIds).toEqual(["e_zhiwei"]);
      expect(tight.droppedRecentDirectMatchedIds).not.toContain("e_qinghe");

      // Full budget marks matchedInRecentMessages per entry for Tier-2 eviction checks
      const full = evaluateLorebooks({
        books: [
          makeBook({
            id: "lbk_g3_recency",
            scanDepth: 16,
            tokenBudget: 1_000,
            entries: [eOffstage, eEdgeIn, eLatest],
          }),
        ],
        ancestryContents: ancestry,
        latestUserIndex: 6,
        tokenEstimator: charEstimator,
      });
      const recencyMap = Object.fromEntries(
        full.triggered.map((t) => [t.entry.id, t.matchedInRecentMessages]),
      );
      expect(recencyMap).toEqual({
        e_qinghe: false,
        e_zhiwei: true,
        e_subaru: true,
      });
    });
  });
});
