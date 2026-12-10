import { describe, expect, it } from "vitest";
import {
  type DialogTurn,
  type SummaryCandidate,
  allocateHistoryAndExamples,
} from "./compiler-history.ts";

function makeOverflowTurns(count: number): DialogTurn[] {
  const turns: DialogTurn[] = [];
  for (let i = 0; i < count; i += 1) {
    turns.push({
      ancestryIndex: i,
      id: `msg_${String(i)}`,
      role: i % 2 === 0 ? "user" : "assistant",
      content: `第 ${String(i)} 轮对话内容。`,
      tokens: 45,
    });
  }
  return turns;
}

describe("episode summary budget allocation contiguity", () => {
  it("stops walking backward at the first over-budget summary to avoid narrative gaps", () => {
    const dialogTurns = makeOverflowTurns(12);
    const longMiddle = "中段关键调查记录包含大量涉案人物时间线与证物编号。".repeat(6);
    const summaries: SummaryCandidate[] = [
      { ancestryIndex: 1, nodeId: "s1", summary: "旧段短摘要。" },
      { ancestryIndex: 3, nodeId: "s2", summary: longMiddle },
      { ancestryIndex: 5, nodeId: "s3", summary: "新段短摘要。" },
    ];

    const res = allocateHistoryAndExamples({
      dialogTurns,
      allSummaries: summaries,
      presetRoleBlocks: [],
      mesExample: "",
      modeDirective: null,
      historyBudget: 300, // maxSummaryBudget = 66
      expand: (text) => text,
      calibrationFactor: 1,
    });

    expect(res.includedSummaries.map((item) => item.nodeId)).toEqual(["s3"]);

    // When the newest eligible summary itself exceeds remaining summary budget, do not skip backward to an older one.
    const leadingGapRes = allocateHistoryAndExamples({
      dialogTurns,
      allSummaries: summaries.slice(0, 2),
      presetRoleBlocks: [],
      mesExample: "",
      modeDirective: null,
      historyBudget: 300,
      expand: (text) => text,
      calibrationFactor: 1,
    });

    expect(leadingGapRes.includedSummaries).toEqual([]);
  });
});
