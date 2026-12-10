import {
  MAX_THINKING_BUDGET_TOKENS,
  type ReasoningEffort,
} from "@parallax/shared";

export type CharacterLayoutMode = "grid" | "row";

export interface DefaultThinkingPrefs {
  readonly reasoningEffort?: ReasoningEffort;
  readonly thinkingBudgetTokens?: number;
}

const VALID_REASONING_EFFORTS: ReadonlySet<string> = new Set<ReasoningEffort>([
  "auto",
  "off",
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
]);

const KEYS = {
  pinnedSessions: "parallax.pinnedSessions",
  collapsedChars: "parallax.collapsedChars",
  charLayout: "parallax.charLayout",
  charShowBlurb: "parallax.charShowBlurb",
  railCollapsed: "parallax.railCollapsed",
  showMarginNotes: "parallax.showMarginNotes",
  defaultThinkingPrefs: "parallax.defaultThinkingPrefs",
  probedModels: "parallax.probedModels",
} as const;

function getStorage(): Storage | null {
  try {
    if (typeof window === "undefined") {
      return null;
    }
    return window.localStorage;
  } catch {
    return null;
  }
}

function readStringArray(key: string): string[] {
  const storage = getStorage();
  if (!storage) {
    return [];
  }
  try {
    const raw = storage.getItem(key);
    if (!raw) {
      return [];
    }
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }
    const seen = new Set<string>();
    const out: string[] = [];
    for (const item of parsed) {
      if (typeof item === "string" && item.length > 0 && !seen.has(item)) {
        seen.add(item);
        out.push(item);
      }
    }
    return out;
  } catch {
    return [];
  }
}

function writeStringArray(key: string, items: readonly string[]): void {
  const storage = getStorage();
  if (!storage) {
    return;
  }
  try {
    storage.setItem(key, JSON.stringify(Array.from(new Set(items))));
  } catch {
    // Ignore quota or privacy-mode storage failures.
  }
}

function readBoolean(key: string, fallback: boolean): boolean {
  const storage = getStorage();
  if (!storage) {
    return fallback;
  }
  try {
    const raw = storage.getItem(key);
    if (raw === "true") {
      return true;
    }
    if (raw === "false") {
      return false;
    }
    return fallback;
  } catch {
    return fallback;
  }
}

function writeBoolean(key: string, value: boolean): void {
  const storage = getStorage();
  if (!storage) {
    return;
  }
  try {
    storage.setItem(key, value ? "true" : "false");
  } catch {
    // Ignore quota or privacy-mode storage failures.
  }
}

function readText(key: string): string {
  const storage = getStorage();
  if (!storage) {
    return "";
  }
  try {
    return storage.getItem(key) ?? "";
  } catch {
    return "";
  }
}

function writeText(key: string, value: string): void {
  const storage = getStorage();
  if (!storage) {
    return;
  }
  try {
    if (value.length === 0) {
      storage.removeItem(key);
    } else {
      storage.setItem(key, value);
    }
  } catch {
    // Ignore quota or privacy-mode storage failures.
  }
}

export const workspaceStorage = {
  readPinnedSessions(): string[] {
    return readStringArray(KEYS.pinnedSessions);
  },
  writePinnedSessions(ids: readonly string[]): void {
    writeStringArray(KEYS.pinnedSessions, ids);
  },

  readCollapsedChars(): string[] {
    return readStringArray(KEYS.collapsedChars);
  },
  writeCollapsedChars(ids: readonly string[]): void {
    writeStringArray(KEYS.collapsedChars, ids);
  },

  readSessionDraft(sessionId: string): string {
    return readText(`parallax.draft.${sessionId}`);
  },
  writeSessionDraft(sessionId: string, text: string): void {
    writeText(`parallax.draft.${sessionId}`, text);
  },

  readDirectorDraft(sessionId: string): string {
    return readText(`parallax.director.${sessionId}`);
  },
  writeDirectorDraft(sessionId: string, text: string): void {
    writeText(`parallax.director.${sessionId}`, text);
  },

  readCharLayout(): CharacterLayoutMode {
    const storage = getStorage();
    if (!storage) {
      return "grid";
    }
    try {
      return storage.getItem(KEYS.charLayout) === "row" ? "row" : "grid";
    } catch {
      return "grid";
    }
  },
  writeCharLayout(mode: CharacterLayoutMode): void {
    writeText(KEYS.charLayout, mode);
  },

  readCharShowBlurb(): boolean {
    return readBoolean(KEYS.charShowBlurb, true);
  },
  writeCharShowBlurb(show: boolean): void {
    writeBoolean(KEYS.charShowBlurb, show);
  },

  readRailCollapsed(): boolean {
    return readBoolean(KEYS.railCollapsed, false);
  },
  writeRailCollapsed(collapsed: boolean): void {
    writeBoolean(KEYS.railCollapsed, collapsed);
  },

  readShowMarginNotes(): boolean {
    return readBoolean(KEYS.showMarginNotes, true);
  },
  writeShowMarginNotes(show: boolean): void {
    writeBoolean(KEYS.showMarginNotes, show);
  },

  readDefaultThinkingPrefs(): DefaultThinkingPrefs {
    const storage = getStorage();
    if (!storage) {
      return {};
    }
    try {
      const raw = storage.getItem(KEYS.defaultThinkingPrefs);
      if (!raw) {
        return {};
      }
      const parsed: unknown = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return {};
      }
      const record = parsed as Record<string, unknown>;
      const rawEffort = record["reasoningEffort"];
      const rawBudget = record["thinkingBudgetTokens"];
      const reasoningEffort =
        typeof rawEffort === "string" && VALID_REASONING_EFFORTS.has(rawEffort)
          ? (rawEffort as ReasoningEffort)
          : undefined;
      const thinkingBudgetTokens =
        typeof rawBudget === "number" &&
        Number.isInteger(rawBudget) &&
        rawBudget >= 0 &&
        rawBudget <= MAX_THINKING_BUDGET_TOKENS
          ? rawBudget
          : undefined;
      return {
        ...(reasoningEffort !== undefined ? { reasoningEffort } : {}),
        ...(thinkingBudgetTokens !== undefined ? { thinkingBudgetTokens } : {}),
      };
    } catch {
      return {};
    }
  },
  writeDefaultThinkingPrefs(prefs: DefaultThinkingPrefs): void {
    const storage = getStorage();
    if (!storage) {
      return;
    }
    const clean: {
      reasoningEffort?: ReasoningEffort;
      thinkingBudgetTokens?: number;
    } = {};
    if (
      prefs.reasoningEffort !== undefined &&
      VALID_REASONING_EFFORTS.has(prefs.reasoningEffort)
    ) {
      clean.reasoningEffort = prefs.reasoningEffort;
    }
    if (
      typeof prefs.thinkingBudgetTokens === "number" &&
      Number.isInteger(prefs.thinkingBudgetTokens) &&
      prefs.thinkingBudgetTokens >= 0 &&
      prefs.thinkingBudgetTokens <= MAX_THINKING_BUDGET_TOKENS
    ) {
      clean.thinkingBudgetTokens = prefs.thinkingBudgetTokens;
    }
    try {
      if (
        clean.reasoningEffort === undefined &&
        clean.thinkingBudgetTokens === undefined
      ) {
        storage.removeItem(KEYS.defaultThinkingPrefs);
      } else {
        storage.setItem(KEYS.defaultThinkingPrefs, JSON.stringify(clean));
      }
    } catch {
      // Ignore quota or privacy-mode storage failures.
    }
  },

  /** Reads cached public model IDs keyed by providerId (never stores credentials). */
  readProbedModels(): Record<string, string[]> {
    const storage = getStorage();
    if (!storage) {
      return {};
    }
    try {
      const raw = storage.getItem(KEYS.probedModels);
      if (!raw) {
        return {};
      }
      const parsed: unknown = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return {};
      }
      const out: Record<string, string[]> = {};
      for (const [providerId, entry] of Object.entries(
        parsed as Record<string, unknown>,
      )) {
        if (!providerId || !entry || typeof entry !== "object") {
          continue;
        }
        const rawModels = (entry as { readonly models?: unknown }).models;
        if (!Array.isArray(rawModels)) {
          continue;
        }
        const models = Array.from(
          new Set(
            rawModels
              .filter((m): m is string => typeof m === "string")
              .map((m) => m.trim())
              .filter((m) => m.length > 0),
          ),
        );
        if (models.length > 0) {
          out[providerId] = models;
        }
      }
      return out;
    } catch {
      return {};
    }
  },
  writeProbedModels(providerId: string, models: readonly string[]): void {
    const storage = getStorage();
    if (!storage || !providerId) {
      return;
    }
    const cleanModels = Array.from(
      new Set(models.map((m) => m.trim()).filter((m) => m.length > 0)),
    );
    try {
      const raw = storage.getItem(KEYS.probedModels);
      const existing: Record<
        string,
        { readonly models: string[]; readonly updatedAtMs: number }
      > = {};
      if (raw) {
        const parsed: unknown = JSON.parse(raw);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          for (const [key, val] of Object.entries(
            parsed as Record<string, unknown>,
          )) {
            if (val && typeof val === "object" && Array.isArray((val as { models?: unknown }).models)) {
              const record = val as { models: unknown[]; updatedAtMs?: unknown };
              existing[key] = {
                models: record.models.filter((m): m is string => typeof m === "string"),
                updatedAtMs:
                  typeof record.updatedAtMs === "number"
                    ? record.updatedAtMs
                    : Date.now(),
              };
            }
          }
        }
      }
      if (cleanModels.length === 0) {
        delete existing[providerId];
      } else {
        existing[providerId] = { models: cleanModels, updatedAtMs: Date.now() };
      }
      storage.setItem(KEYS.probedModels, JSON.stringify(existing));
    } catch {
      // Ignore quota or privacy-mode storage failures.
    }
  },
  removeProbedModels(providerId: string): void {
    this.writeProbedModels(providerId, []);
  },
} as const;
