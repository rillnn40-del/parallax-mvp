import { readFileSync } from "node:fs";
import { parseEnv } from "node:util";

export interface LoadLocalEnvResult {
  readonly loadedFiles: readonly string[];
  readonly appliedKeys: readonly string[];
}

function isEnoentError(err: unknown): boolean {
  return (
    typeof err === "object" &&
    err !== null &&
    "code" in err &&
    (err as { code?: unknown }).code === "ENOENT"
  );
}

/**
 * Loads `.env` files in priority order (first file wins) using Node 22's built-in
 * `util.parseEnv` without overwriting keys already present in `targetEnv`.
 * Missing files (`ENOENT`) are silently skipped.
 */
export function loadLocalEnvFiles(
  candidatePaths: readonly string[],
  targetEnv: Record<string, string | undefined> = process.env,
): LoadLocalEnvResult {
  const loadedFiles: string[] = [];
  const appliedKeys: string[] = [];

  for (const filePath of candidatePaths) {
    let raw: string;
    try {
      raw = readFileSync(filePath, "utf8");
    } catch (err) {
      if (isEnoentError(err)) {
        continue;
      }
      throw err;
    }

    const parsed = parseEnv(raw);
    loadedFiles.push(filePath);
    for (const [key, value] of Object.entries(parsed)) {
      if (value !== undefined && targetEnv[key] === undefined) {
        targetEnv[key] = value;
        appliedKeys.push(key);
      }
    }
  }

  return { loadedFiles, appliedKeys };
}
