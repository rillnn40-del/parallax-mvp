import { describe, expect, it } from "vitest";
import { runRpPerturbationBenchmark } from "./rp-perturbation-benchmark.ts";

describe("RP perturbation invariance, multi-candidate Top-40 recall, and active/passive negative gates", () => {
  it("preserves multi-candidate Top-40 recall across spaced/joined/+1-trait perturbations on long protagonist cards while blocking seam traps and negatives", async () => {
    const report = await runRpPerturbationBenchmark();
    expect(report.corpusSize).toBeGreaterThanOrEqual(60);
    expect(report.familyCount).toBe(3);
    expect(report.ambigMultiCandidateRecallAt40).toBe(1);
    expect(report.perturbationWorstCaseIn40).toBe(1);
    expect(report.disambiguationRecallAt1).toBe(1);
    expect(report.evidenceSnippetAccuracy).toBe(1);
    expect(report.seamTrapFalseRecall).toBe(0);
    expect(report.activeHardNegativeFpr).toBe(0);
    expect(report.passiveNegativeFpr).toBe(0);
    expect(report.failures).toEqual([]);
  });
});
