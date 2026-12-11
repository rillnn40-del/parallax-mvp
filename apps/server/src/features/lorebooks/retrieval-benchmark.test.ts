import { describe, expect, it } from "vitest";
import { runRetrievalBenchmark } from "./retrieval-benchmark.ts";

describe("Stage 0 & Stage 1 golden retrieval, reranker abstention, and KV prefix stability gates", () => {
  it("meets positive recall, negative abstention, reranker denoising, and KV prefix hit-rate gates across normal and high-baseline embeddings", async () => {
    const normal = await runRetrievalBenchmark({
      embeddingProfile: "normal_spread",
    });
    expect(normal.overallPositiveRecallAt5).toBeGreaterThanOrEqual(0.98);
    expect(normal.overallPositiveRecallAt40).toBe(1);
    expect(normal.overallPositiveMrr).toBeGreaterThanOrEqual(0.95);
    expect(normal.buckets.passive_negative.falsePositiveRate).toBeLessThanOrEqual(0.15);
    expect(normal.buckets.hard_negative_abs.falsePositiveRate).toBeLessThanOrEqual(0.5);
    expect(normal.rerankWideBge.positiveRecallAt5).toBe(1);
    expect(normal.rerankWideBge.negativeFalsePositiveRate).toBe(0);
    expect(normal.rerankWideBge.avgTailNoiseOnPositives).toBe(0);
    expect(normal.rerankCompressedQwen.positiveRecallAt5).toBe(1);
    expect(normal.rerankCompressedQwen.negativeFalsePositiveRate).toBe(0);
    expect(normal.rerankCompressedQwen.avgTailNoiseOnPositives).toBe(0);
    expect(normal.kvPrefixStability.longHorizonPrefixHitRate).toBeGreaterThanOrEqual(0.75);
    expect(normal.kvPrefixStability.foldEventsInLongHorizon).toBeLessThanOrEqual(2);

    const highBaseline = await runRetrievalBenchmark({
      embeddingProfile: "high_baseline",
    });
    expect(highBaseline.overallPositiveRecallAt5).toBeGreaterThanOrEqual(0.98);
    expect(highBaseline.overallPositiveMrr).toBeGreaterThanOrEqual(0.95);
    expect(highBaseline.buckets.passive_positive.recallAt5).toBe(1);
    expect(highBaseline.buckets.passive_negative.falsePositiveRate).toBeLessThanOrEqual(0.2);
    expect(highBaseline.buckets.hard_negative_abs.falsePositiveRate).toBeLessThanOrEqual(0.35);
  });
});
