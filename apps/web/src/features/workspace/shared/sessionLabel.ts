import type { SessionSummaryDto } from "@parallax/shared";

export type SessionLabelInput = Pick<
  SessionSummaryDto,
  "id" | "characterId" | "title" | "createdAtMs"
>;

export interface SessionDisplayMeta {
  /** Deduplicated title suitable for headers, banners, and tooltips. */
  readonly cleanTitle: string;
  /** Compact label under a character group (or pinned row with character subtitle). */
  readonly sidebarTitle: string;
  /** Non-null ("存档 N") when the session has not been renamed away from its character name. */
  readonly archiveLabel: string | null;
}

const CONSECUTIVE_LOOP_SUFFIX_RE =
  /((?:\s*[（(]轮回\s*#?(\d+)[）)]){2,})$/;

const SINGLE_LOOP_TAG_RE = /[（(]轮回\s*#?(\d+)[）)]/g;

/**
 * Collapses chained loop-fork suffixes such as
 * `"林霖零 (轮回 #1) (轮回 #2)"` into `"林霖零 (轮回 #2)"` for display only
 * without mutating persisted session titles.
 */
export function dedupeSessionTitle(rawTitle: string): string {
  const trimmed = rawTitle.trim();
  if (trimmed.length === 0) {
    return "";
  }
  const match = CONSECUTIVE_LOOP_SUFFIX_RE.exec(trimmed);
  if (!match) {
    return trimmed;
  }
  const suffixRun = match[1] ?? "";
  let lastNum = "";
  for (const tag of suffixRun.matchAll(SINGLE_LOOP_TAG_RE)) {
    if (tag[1]) {
      lastNum = tag[1];
    }
  }
  if (!lastNum) {
    return trimmed;
  }
  const prefix = trimmed.slice(0, match.index).trimEnd();
  return prefix.length > 0
    ? `${prefix} (轮回 #${lastNum})`
    : `轮回 #${lastNum}`;
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildArchiveIndexMap(
  sessions: readonly SessionLabelInput[],
): Map<string, number> {
  const byChar = new Map<string, SessionLabelInput[]>();
  for (const session of sessions) {
    const list = byChar.get(session.characterId);
    if (list) {
      list.push(session);
    } else {
      byChar.set(session.characterId, [session]);
    }
  }

  const indexMap = new Map<string, number>();
  for (const list of byChar.values()) {
    list.sort(
      (a, b) => a.createdAtMs - b.createdAtMs || a.id.localeCompare(b.id),
    );
    list.forEach((item, idx) => {
      indexMap.set(item.id, idx + 1);
    });
  }
  return indexMap;
}

function resolveWithIndex(
  session: SessionLabelInput,
  archiveIndex: number,
  characterName: string | null | undefined,
): SessionDisplayMeta {
  const trimmedRaw = session.title.trim();
  const trimmedChar = (characterName ?? "").trim();
  const cleanTitle =
    dedupeSessionTitle(trimmedRaw) || trimmedChar || "未命名对话";

  if (trimmedChar.length > 0 && trimmedRaw === trimmedChar) {
    const archiveLabel = `存档 ${String(archiveIndex)}`;
    return {
      cleanTitle,
      sidebarTitle: archiveLabel,
      archiveLabel,
    };
  }

  if (trimmedChar.length > 0) {
    const charLoopPattern = new RegExp(
      `^${escapeRegExp(trimmedChar)}\\s*[（(](轮回\\s*#?\\d+)[）)]$`,
    );
    const loopMatch = charLoopPattern.exec(cleanTitle);
    if (loopMatch?.[1]) {
      const normalizedLoop = loopMatch[1].replace(/\s+/g, " ").trim();
      return {
        cleanTitle,
        sidebarTitle: normalizedLoop,
        archiveLabel: null,
      };
    }
  }

  return {
    cleanTitle,
    sidebarTitle: cleanTitle,
    archiveLabel: null,
  };
}

/**
 * Computes display titles and stable chronological archive indices (`存档 N`)
 * for all sessions in one pass so sidebar rows and the chat header always agree.
 */
export function buildSessionDisplayMetaMap(
  sessions: readonly SessionLabelInput[],
  characterNameById: ReadonlyMap<string, string>,
): Map<string, SessionDisplayMeta> {
  const archiveIndexMap = buildArchiveIndexMap(sessions);
  const result = new Map<string, SessionDisplayMeta>();
  for (const session of sessions) {
    const idx = archiveIndexMap.get(session.id) ?? 1;
    result.set(
      session.id,
      resolveWithIndex(
        session,
        idx,
        characterNameById.get(session.characterId),
      ),
    );
  }
  return result;
}

/**
 * Resolves the display metadata for a single active session against all known
 * sessions for the same character.
 */
export function resolveSessionDisplayMeta(
  session: SessionLabelInput,
  allSessions: readonly SessionLabelInput[],
  characterName: string | null | undefined,
): SessionDisplayMeta {
  const siblings = allSessions.filter(
    (item) => item.characterId === session.characterId,
  );
  const hasSelf = siblings.some((item) => item.id === session.id);
  const pool = hasSelf ? siblings : [...siblings, session];
  pool.sort(
    (a, b) => a.createdAtMs - b.createdAtMs || a.id.localeCompare(b.id),
  );
  const idx = pool.findIndex((item) => item.id === session.id) + 1;
  return resolveWithIndex(session, idx > 0 ? idx : 1, characterName);
}
