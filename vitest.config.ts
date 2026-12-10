import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    passWithNoTests: false,
    projects: [
      {
        test: {
          name: "node",
          include: [
            "packages/**/src/**/*.test.ts",
            "apps/server/src/**/*.test.ts",
          ],
          environment: "node",
        },
      },
      {
        test: {
          name: "web",
          include: [
            "apps/web/src/**/*.test.ts",
            "apps/web/src/**/*.test.tsx",
          ],
          environment: "happy-dom",
        },
      },
    ],
  },
});
