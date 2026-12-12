import { describe, expect, it } from "vitest";
import { runMemoryBenchmark } from "./memory-benchmark.ts";

describe("Stage 2 LongMemEval-style memory retrieval & epistemic firewall gates", () => {
  it("bounds ranking misses while enforcing supersession, timeline order and firewall isolation on real SQLite", async () => {
    const report = await runMemoryBenchmark();
    expect(report.ieTwoCharRecallAt1).toBeGreaterThanOrEqual(5 / 6);
    expect(report.mrMultiHopRecallAt5).toBeGreaterThanOrEqual(0.75);
    expect(report.kuSupersedesCleanRate).toBe(1);
    expect(report.trRecencyOrderAccuracy).toBe(1);
    expect(report.firewallZeroLeakPassed).toBe(true);
    expect(report.oodNoPhantomPprPassed).toBe(true);
    expect(report.avgLatencyMs).toBeLessThan(50);
  });
});
