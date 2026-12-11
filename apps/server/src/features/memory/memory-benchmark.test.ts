import { describe, expect, it } from "vitest";
import { runMemoryBenchmark } from "./memory-benchmark.ts";

describe("Stage 2 LongMemEval-style memory retrieval & epistemic firewall gates", () => {
  it("achieves 100% IE 2-char CJK, MR multi-hop PPR, KU supersedes, TR timeline recency, and zero-leak firewall on real SQLite", async () => {
    const report = await runMemoryBenchmark();
    expect(report.ieTwoCharRecallAt1).toBe(1);
    expect(report.mrMultiHopRecallAt5).toBe(1);
    expect(report.kuSupersedesCleanRate).toBe(1);
    expect(report.trRecencyOrderAccuracy).toBe(1);
    expect(report.firewallZeroLeakPassed).toBe(true);
    expect(report.oodNoPhantomPprPassed).toBe(true);
    expect(report.avgLatencyMs).toBeLessThan(50);
  });
});
