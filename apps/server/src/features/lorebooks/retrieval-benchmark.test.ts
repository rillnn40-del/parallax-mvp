import { describe, expect, it } from "vitest";
import { runRetrievalBenchmark } from "./retrieval-benchmark.ts";

describe("Synthetic retrieval regression floors", () => {
  it.each(["normal_spread", "high_baseline"] as const)("keeps the candidate pool useful on %s embeddings", async (embeddingProfile) => {
    const report = await runRetrievalBenchmark({ embeddingProfile });
    // 45 positives: allow two misses in the pool and a few ranking errors.
    expect(report.overallPositiveRecallAt40).toBeGreaterThanOrEqual(0.95);
    expect(report.overallPositiveRecallAt5).toBeGreaterThanOrEqual(0.9);
    expect(report.overallPositiveMrr).toBeGreaterThanOrEqual(0.85);
    for (const bucket of Object.values(report.buckets)) {
      expect(bucket.count).toBeGreaterThan(0);
      expect(bucket.recallAt1).toBeLessThanOrEqual(bucket.recallAt5);
      expect(bucket.recallAt5).toBeLessThanOrEqual(bucket.recallAt40);
    }
    expect(report.buckets.passive_positive.recallAt5).toBeGreaterThanOrEqual(0.8);
    expect(report.buckets.passive_negative.falsePositiveRate).toBeLessThanOrEqual(0.2);
    expect(report.buckets.hard_negative_abs.falsePositiveRate).toBeLessThanOrEqual(0.5);

    // Four cases per sign and score profile. Check policy, not exact calibration.
    for (const rerank of [report.rerankWideBge, report.rerankCompressedQwen]) {
      expect(rerank.positiveRecallAt5).toBeGreaterThanOrEqual(0.75);
      expect(rerank.negativeFalsePositiveRate).toBeLessThanOrEqual(0.25);
      expect(rerank.avgTailNoiseOnPositives).toBeLessThanOrEqual(0.25);
    }
    expect(report.kvPrefixStability.longHorizonPrefixHitRate).toBeGreaterThanOrEqual(0.75);
    expect(report.kvPrefixStability.foldEventsInLongHorizon).toBeLessThanOrEqual(2);
  });
});
