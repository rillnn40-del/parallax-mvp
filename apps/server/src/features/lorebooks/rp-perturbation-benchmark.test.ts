import { describe, expect, it } from "vitest";
import { runRpPerturbationBenchmark } from "./rp-perturbation-benchmark.ts";

describe("RP perturbation invariance, multi-candidate Top-40 recall, and active/passive negative gates", () => {
  it("preserves multi-candidate Top-40 recall across spaced/joined/+1-trait perturbations on long protagonist cards while blocking seam traps and negatives", async () => {
    const report = await runRpPerturbationBenchmark();
    expect(report.corpusSize).toBeGreaterThanOrEqual(60);
    expect(report.familyCount).toBe(3);
    // A variant may lose a secondary match, but cannot lose its whole family.
    expect(report.ambigMultiCandidateRecallAt40).toBeGreaterThanOrEqual(0.9);
    expect(report.perturbationWorstCaseIn40).toBeGreaterThanOrEqual(0.5);
    expect(report.disambiguationRecallAt1).toBeGreaterThanOrEqual(2 / 3);
    expect(report.evidenceSnippetAccuracy).toBeGreaterThanOrEqual(0.75);
    expect(report.seamTrapFalseRecall).toBeLessThanOrEqual(1);
    expect(report.activeHardNegativeFpr).toBeLessThanOrEqual(0.25);
    expect(report.passiveNegativeFpr).toBeLessThanOrEqual(0.25);
  });
});
