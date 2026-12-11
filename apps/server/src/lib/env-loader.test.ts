import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { loadLocalEnvFiles } from "./env-loader.ts";

describe("loadLocalEnvFiles", () => {
  const tempDirs: string[] = [];

  function makeTempDir(): string {
    const dir = mkdtempSync(join(tmpdir(), "parallax-env-loader-"));
    tempDirs.push(dir);
    return dir;
  }

  afterEach(() => {
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop();
      if (dir) {
        rmSync(dir, { recursive: true, force: true });
      }
    }
  });

  it("loads repo-root .env values without overwriting explicit process env vars", () => {
    const dir = makeTempDir();
    const envPath = join(dir, ".env");
    writeFileSync(
      envPath,
      [
        "# Parallax config",
        "PARALLAX_HOST=127.0.0.1",
        "PARALLAX_PORT=3200",
        'PARALLAX_DATA_DIR="./custom-data"',
        "PARALLAX_OUTBOUND_PROXY=http://127.0.0.1:7890",
      ].join("\n"),
      "utf8",
    );

    const targetEnv: Record<string, string | undefined> = {
      PARALLAX_PORT: "3101",
    };

    const result = loadLocalEnvFiles([envPath], targetEnv);

    expect(result.loadedFiles).toEqual([envPath]);
    expect(targetEnv["PARALLAX_PORT"]).toBe("3101");
    expect(targetEnv["PARALLAX_HOST"]).toBe("127.0.0.1");
    expect(targetEnv["PARALLAX_DATA_DIR"]).toBe("./custom-data");
    expect(targetEnv["PARALLAX_OUTBOUND_PROXY"]).toBe("http://127.0.0.1:7890");
    expect(result.appliedKeys).not.toContain("PARALLAX_PORT");
  });

  it("applies candidate files in priority order and skips missing files cleanly", () => {
    const dir = makeTempDir();
    const serverEnv = join(dir, "server.env");
    const rootEnv = join(dir, "root.env");
    const missingEnv = join(dir, "missing.env");

    writeFileSync(serverEnv, "PARALLAX_PORT=3099\n", "utf8");
    writeFileSync(
      rootEnv,
      "PARALLAX_PORT=3001\nPARALLAX_HOST=127.0.0.1\n",
      "utf8",
    );

    const targetEnv: Record<string, string | undefined> = {};
    const result = loadLocalEnvFiles([missingEnv, serverEnv, rootEnv], targetEnv);

    expect(result.loadedFiles).toEqual([serverEnv, rootEnv]);
    expect(targetEnv["PARALLAX_PORT"]).toBe("3099");
    expect(targetEnv["PARALLAX_HOST"]).toBe("127.0.0.1");
  });
});
