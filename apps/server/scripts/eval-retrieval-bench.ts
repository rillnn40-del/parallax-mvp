#!/usr/bin/env node
/**
 * Deterministic Stage 0 offline golden benchmark & RSF/DBSF/RRF parameter sweep
 * for Parallax lorebook hybrid retrieval, reranker abstention, and KV prefix stability.
 *
 * Usage (from repo root):
 *   node apps/server/scripts/eval-retrieval-bench.ts [--sweep] [--json]
 */
import type { LoreFusionStrategy } from "../src/features/lorebooks/bm25f-retriever.ts";
import {
  type EvalEmbeddingProfile,
  type RetrievalBenchmarkReport,
  runRetrievalBenchmark,
} from "../src/features/lorebooks/retrieval-benchmark.ts";

function pct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function printReport(report: RetrievalBenchmarkReport): void {
  console.log(
    `\n=== Retrieval Benchmark [${report.embeddingProfile}] strategy=${report.strategy} alpha=${String(report.convexVectorAlpha)} z=${String(report.activeMinZScore)} ===`,
  );
  console.log(
    `Corpus: ${String(report.corpusSize)} entries | Queries: ${String(report.queryCount)} | Avg latency: ${report.avgLatencyMs.toFixed(2)} ms`,
  );
  console.log(
    `Overall Positive: R@5=${pct(report.overallPositiveRecallAt5)} R@40=${pct(report.overallPositiveRecallAt40)} MRR=${report.overallPositiveMrr.toFixed(3)} | Overall Negative FPR=${pct(report.overallNegativeFpr)}`,
  );

  const rows = Object.entries(report.buckets).map(([bucket, m]) => ({
    bucket,
    n: m.count,
    "R@1": pct(m.recallAt1),
    "R@5": pct(m.recallAt5),
    "R@40": pct(m.recallAt40),
    MRR: m.mrr.toFixed(3),
    FPR: pct(m.falsePositiveRate),
  }));
  console.table(rows);

  console.log(
    `Reranker (wide_bge):         R@5=${pct(report.rerankWideBge.positiveRecallAt5)} MRR=${report.rerankWideBge.positiveMrr.toFixed(3)} avgTailNoise=${report.rerankWideBge.avgTailNoiseOnPositives.toFixed(2)} negFPR=${pct(report.rerankWideBge.negativeFalsePositiveRate)}`,
  );
  console.log(
    `Reranker (compressed_qwen3): R@5=${pct(report.rerankCompressedQwen.positiveRecallAt5)} MRR=${report.rerankCompressedQwen.positiveMrr.toFixed(3)} avgTailNoise=${report.rerankCompressedQwen.avgTailNoiseOnPositives.toFixed(2)} negFPR=${pct(report.rerankCompressedQwen.negativeFalsePositiveRate)}`,
  );
  console.log(
    `KV Prefix Stability (24t):   overall=${pct(report.kvPrefixStability.overallPrefixHitRate)} longHorizon(t>13)=${pct(report.kvPrefixStability.longHorizonPrefixHitRate)} foldEvents=${String(report.kvPrefixStability.foldEventsInLongHorizon)} maxUnfoldedAge=${String(report.kvPrefixStability.maxUnfoldedToolTurns)}`,
  );
}

async function main(): Promise<void> {
  const args = new Set(process.argv.slice(2));
  const asJson = args.has("--json");
  const runSweep = args.has("--sweep");

  const profiles: readonly EvalEmbeddingProfile[] = [
    "normal_spread",
    "high_baseline",
  ];
  const reports: RetrievalBenchmarkReport[] = [];
  for (const embeddingProfile of profiles) {
    reports.push(await runRetrievalBenchmark({ embeddingProfile }));
  }

  if (asJson && !runSweep) {
    console.log(JSON.stringify(reports, null, 2));
    return;
  }

  for (const r of reports) {
    printReport(r);
  }

  if (runSweep) {
    const strategies: readonly LoreFusionStrategy[] = ["rsf", "dbsf", "rrf"];
    const alphas = [0.15, 0.2, 0.25, 0.35];
    const sweepRows: Array<Record<string, string | number>> = [];
    for (const embeddingProfile of profiles) {
      for (const strategy of strategies) {
        const alphaGrid = strategy === "rrf" ? [0] : alphas;
        for (const convexVectorAlpha of alphaGrid) {
          const r = await runRetrievalBenchmark({
            embeddingProfile,
            strategy,
            convexVectorAlpha,
          });
          sweepRows.push({
            profile: embeddingProfile,
            strategy,
            alpha: convexVectorAlpha,
            "Pos R@5": pct(r.overallPositiveRecallAt5),
            "Pos R@40": pct(r.overallPositiveRecallAt40),
            MRR: Number(r.overallPositiveMrr.toFixed(3)),
            "Sem R@5": pct(r.buckets.semantic_paraphrase.recallAt5),
            "PasPos R@5": pct(r.buckets.passive_positive.recallAt5),
            "PasNeg FPR": pct(r.buckets.passive_negative.falsePositiveRate),
            "AbsNeg FPR": pct(r.buckets.hard_negative_abs.falsePositiveRate),
          });
        }
      }
    }
    console.log("\n=== Fusion Parameter Sweep (RSF vs DBSF vs RRF) ===");
    console.table(sweepRows);
  }
}

await main();
