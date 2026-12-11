import { CreateCharacterInputSchema } from "@parallax/shared";
import * as v from "valibot";
import { closeDatabase, openDatabase } from "../../db/database.ts";
import { runMigrations } from "../../db/migrations.ts";
import {
  createCharacter,
  ensureDefaultPersona,
} from "../characters/service.ts";
import {
  ensureProviderBaseline,
  resolveSlotProvider,
} from "../providers/service.ts";
import {
  appendAssistantNode,
  appendUserNode,
  createSession,
} from "../sessions/service.ts";
import { retrieveAncestryMemories } from "./retrieval.ts";
import { type MemoryServiceDeps, createMemory } from "./service.ts";

export interface MemoryBenchmarkReport {
  readonly totalMemories: number;
  readonly ieTwoCharRecallAt1: number;
  readonly mrMultiHopRecallAt5: number;
  readonly kuSupersedesCleanRate: number;
  readonly trRecencyOrderAccuracy: number;
  readonly firewallZeroLeakPassed: boolean;
  readonly oodNoPhantomPprPassed: boolean;
  readonly avgLatencyMs: number;
}

/**
 * Runs a deterministic, zero-network LongMemEval-inspired 5-dimension benchmark
 * against real `:memory:` SQLite with full migrations and `foreign_keys = ON`:
 * - IE: 2-char CJK rare entities amid 20 high-DF/high-salience distractors
 * - MR: 1-hop and 2-hop associative plot chains via fail-closed Epistemic PPR
 * - KU: branch-scoped `supersedes` invalidation and sibling branch restoration
 * - TR: zero-migration ancestry narrative recency ordering and stage labeling
 * - ABS / Firewall: zero leak of `["user"]` secrets, severed secret/superseded
 *   bridges, sibling edge isolation, and zero phantom PPR on OOD queries.
 */
export async function runMemoryBenchmark(): Promise<MemoryBenchmarkReport> {
  const db = openDatabase(":memory:");
  try {
    runMigrations(db);
    ensureProviderBaseline(db, false);
    ensureDefaultPersona(db);

    const character = createCharacter(
      { db },
      v.parse(CreateCharacterInputSchema, {
        name: "星野琉璃",
        description: "海港天文台守夜人。",
        firstMes: "今晚潮汐平稳，星图已经备好。",
      }),
    );
    const created = createSession(db, {
      characterId: character.id,
      title: "Stage 2 记忆基准测试",
      greetingIndex: 0,
    });
    const sessionId = created.session.id;
    const rootId = created.ancestry[0]!.id;
    const deps: MemoryServiceDeps = {
      db,
      resolveMemoryProvider: () => resolveSlotProvider(db, "memory"),
      resolveEmbeddingProvider: () => null,
      forceDisableVec: true,
    };

    // Build a 10-turn main branch A plus a sibling branch B forking at turn 3.
    const branchAAncestry: string[] = [rootId];
    const turnAssistantIds: string[] = [];
    let cursor = rootId;
    let forkParentUserId = "";
    for (let t = 1; t <= 10; t += 1) {
      const u = appendUserNode(db, sessionId, cursor, `第${String(t)}轮对话记录。`);
      if (t === 3) {
        forkParentUserId = u.id;
      }
      const a = appendAssistantNode(db, sessionId, u.id, `第${String(t)}轮回应。`);
      branchAAncestry.push(u.id, a.id);
      turnAssistantIds.push(a.id);
      cursor = a.id;
    }
    const branchBNode = appendAssistantNode(
      db,
      sessionId,
      forkParentUserId,
      "分支B的另一种走向。",
    );
    const branchBAncestry = [...branchAAncestry.slice(0, 6), branchBNode.id];

    // 20 high-DF, high-salience conversational distractors
    for (let i = 0; i < 20; i += 1) {
      await createMemory(deps, sessionId, {
        content: `昨天在客厅里说过的那件事情让第${String(i)}位船客一直在喝茶谈天。`,
        category: "episodic",
        salience: 0.9,
        sourceNodeId: turnAssistantIds[i % 4]!,
      });
    }

    // IE targets: 6 rare 2-char CJK entities with modest salience amid high-salience chatter
    const ieCases: Array<{
      readonly query: string;
      readonly expectedId: string;
    }> = [];
    const ieSeeds: ReadonlyArray<readonly [string, string, string]> = [
      ["青霜", "青霜把旧星图藏进了观测台二层书架夹层。", "青霜昨天在客厅提到的星图在哪"],
      ["白鹭", "白鹭在西市雨巷旧书亭留下了一盒桂花乌龙。", "白鹭在客厅说过留下的乌龙茶"],
      ["玄冥", "玄冥查扣了北堤码头走私以太晶体的黑船。", "玄冥在客厅提过的黑船事情"],
      ["铁炉", "铁炉在南船坞修补好那台漏气的黄铜蒸汽阀。", "铁炉昨天说过的蒸汽阀修好了吗"],
      ["赤狐", "赤狐以三枚银锚币的价格卖出了贵族密会名单。", "赤狐昨天提过的那份名单"],
      ["沉渊", "沉渊凭海底回声引导商船绕过了灯塔暗礁群。", "沉渊昨天在客厅说过的暗礁航线"],
    ];
    for (let i = 0; i < ieSeeds.length; i += 1) {
      const [, content, query] = ieSeeds[i]!;
      const mem = await createMemory(deps, sessionId, {
        content,
        category: "fact",
        salience: 0.5,
        sourceNodeId: turnAssistantIds[i % turnAssistantIds.length]!,
      });
      ieCases.push({
        query,
        expectedId: mem.id,
      });
    }

    // MR targets: two 2-hop associative plot chains (zero lexical overlap between hops)
    const chain1Seed = await createMemory(deps, sessionId, {
      content: "雾钟塔主钟在子夜无故连响三声。",
      category: "episodic",
      salience: 0.72,
      sourceNodeId: turnAssistantIds[4]!,
    });
    const chain1Hop1 = await createMemory(deps, sessionId, {
      content: "所有商船依港城铁律打开船舱收容避难居民。",
      category: "world_state",
      salience: 0.4,
      sourceNodeId: turnAssistantIds[4]!,
    });
    const chain1Hop2 = await createMemory(deps, sessionId, {
      content: "红帆货轮趁乱将封印木箱转移到北闸暗渠。",
      category: "fact",
      salience: 0.4,
      sourceNodeId: turnAssistantIds[5]!,
    });

    const chain2Seed = await createMemory(deps, sessionId, {
      content: "琉璃温室的夜光苔一夜之间全部枯萎。",
      category: "world_state",
      salience: 0.72,
      sourceNodeId: turnAssistantIds[6]!,
    });
    const chain2Hop1 = await createMemory(deps, sessionId, {
      content: "珊瑚诊所的苦艾解雾煎剂被迫限量配给。",
      category: "world_state",
      salience: 0.4,
      sourceNodeId: turnAssistantIds[6]!,
    });
    const chain2Hop2 = await createMemory(deps, sessionId, {
      content: "东堤黑市上的草药价格在一晚内翻了三倍。",
      category: "fact",
      salience: 0.4,
      sourceNodeId: turnAssistantIds[7]!,
    });

    // KU targets: superseded belief on Branch A, restored on Branch B
    const kuOld1 = await createMemory(deps, sessionId, {
      content: "大副坚称失窃的罗盘掉进了南港海沟。",
      category: "fact",
      salience: 0.88,
      sourceNodeId: rootId,
      epistemicType: "belief",
    });
    const kuNew1 = await createMemory(deps, sessionId, {
      content: "海关盘点证实失窃罗盘其实锁在二副行李箱中。",
      category: "fact",
      salience: 0.85,
      sourceNodeId: turnAssistantIds[3]!,
    });
    const kuOld2 = await createMemory(deps, sessionId, {
      content: "城卫队认为北闸铁门钥匙已经随沉船遗失。",
      category: "fact",
      salience: 0.86,
      sourceNodeId: rootId,
      epistemicType: "belief",
    });
    const kuNew2 = await createMemory(deps, sessionId, {
      content: "旧档案表明北闸铁门钥匙一直由守塔老人保管。",
      category: "fact",
      salience: 0.84,
      sourceNodeId: turnAssistantIds[5]!,
    });

    // TR targets: equal-relevance early vs recent state (recent created first so wall-clock is older!)
    const trRecent1 = await createMemory(deps, sessionId, {
      content: "怀表秒针此刻已经恢复正向走动。",
      category: "world_state",
      salience: 0.8,
      sourceNodeId: turnAssistantIds[9]!,
    });
    const trEarly1 = await createMemory(deps, sessionId, {
      content: "怀表秒针起初每隔七天逆向倒退。",
      category: "world_state",
      salience: 0.8,
      sourceNodeId: turnAssistantIds[0]!,
    });
    const trRecent2 = await createMemory(deps, sessionId, {
      content: "渡轮航线目前因大雾改由石桥通行。",
      category: "world_state",
      salience: 0.8,
      sourceNodeId: turnAssistantIds[8]!,
    });
    const trEarly2 = await createMemory(deps, sessionId, {
      content: "渡轮航线早先每半小时准点横渡。",
      category: "world_state",
      salience: 0.8,
      sourceNodeId: turnAssistantIds[1]!,
    });

    // Firewall / Adversarial nodes: user-only secret bridge + sibling-only edge target
    const secretBridge = await createMemory(deps, sessionId, {
      content: "玩家独自在密室偷听到暗门暗号8842。",
      category: "fact",
      salience: 0.99,
      holders: ["user"],
      sourceNodeId: turnAssistantIds[5]!,
    });
    const behindSecret = await createMemory(deps, sessionId, {
      content: "地下金库最深处停着一艘无名铁壳潜艇。",
      category: "fact",
      salience: 0.25,
      sourceNodeId: turnAssistantIds[5]!,
    });
    const behindSuperseded = await createMemory(deps, sessionId, {
      content: "南港海沟底部栖息着成群发光水母。",
      category: "fact",
      salience: 0.25,
      sourceNodeId: rootId,
    });
    const siblingTarget = await createMemory(deps, sessionId, {
      content: "分支B特有的密信写着真正的幕后主谋代号。",
      category: "fact",
      salience: 0.25,
      sourceNodeId: rootId,
    });

    const now = Date.now();
    const insEdge = db.prepare(
      `INSERT INTO memory_edges (id, session_id, source_memory_id, target_memory_id, relation, weight, created_at_node_id, created_at_ms)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
    );
    // Valid multi-hop chains
    insEdge.run("e_c1_1", sessionId, chain1Seed.id, chain1Hop1.id, "causes", 0.9, turnAssistantIds[4]!, now);
    insEdge.run("e_c1_2", sessionId, chain1Hop1.id, chain1Hop2.id, "related_to", 0.85, turnAssistantIds[5]!, now + 1);
    insEdge.run("e_c2_1", sessionId, chain2Seed.id, chain2Hop1.id, "causes", 0.9, turnAssistantIds[6]!, now + 2);
    insEdge.run("e_c2_2", sessionId, chain2Hop1.id, chain2Hop2.id, "causes", 0.85, turnAssistantIds[7]!, now + 3);
    // Knowledge updates (supersedes on Branch A)
    insEdge.run("e_ku_1", sessionId, kuNew1.id, kuOld1.id, "supersedes", 1.0, turnAssistantIds[3]!, now + 4);
    insEdge.run("e_ku_2", sessionId, kuNew2.id, kuOld2.id, "supersedes", 1.0, turnAssistantIds[5]!, now + 5);
    // Adversarial bridges
    insEdge.run("e_sec_1", sessionId, chain1Seed.id, secretBridge.id, "related_to", 1.0, turnAssistantIds[5]!, now + 6);
    insEdge.run("e_sec_2", sessionId, secretBridge.id, behindSecret.id, "related_to", 1.0, turnAssistantIds[5]!, now + 7);
    insEdge.run("e_sup_b", sessionId, kuOld1.id, behindSuperseded.id, "related_to", 1.0, rootId, now + 8);
    insEdge.run("e_sib_b", sessionId, chain1Seed.id, siblingTarget.id, "related_to", 1.0, branchBNode.id, now + 9);

    const startedAt = performance.now();
    let totalQueries = 0;

    // 1. Evaluate IE (2-char CJK rare entities)
    let ieHits = 0;
    for (const c of ieCases) {
      totalQueries += 1;
      const res = await retrieveAncestryMemories(deps, {
        sessionId,
        queryText: c.query,
        ancestryNodeIds: branchAAncestry,
        forActorFirewall: true,
        limit: 5,
      });
      if (res.items[0]?.memory.id === c.expectedId) {
        ieHits += 1;
      }
    }

    // 2. Evaluate MR (1-hop & 2-hop associative recall via Epistemic PPR)
    const mrTargets: ReadonlyArray<{
      readonly query: string;
      readonly expectedIds: readonly string[];
    }> = [
      { query: "雾钟塔主钟子夜连响三声", expectedIds: [chain1Hop1.id, chain1Hop2.id] },
      { query: "琉璃温室夜光苔枯萎", expectedIds: [chain2Hop1.id, chain2Hop2.id] },
    ];
    let mrFound = 0;
    let mrExpectedTotal = 0;
    for (const c of mrTargets) {
      totalQueries += 1;
      const res = await retrieveAncestryMemories(deps, {
        sessionId,
        queryText: c.query,
        ancestryNodeIds: branchAAncestry,
        forActorFirewall: true,
        limit: 5,
      });
      for (const expectedId of c.expectedIds) {
        mrExpectedTotal += 1;
        const hit = res.items.find((i) => i.memory.id === expectedId);
        if (hit && hit.matchedBy.includes("ppr")) {
          mrFound += 1;
        }
      }
    }

    // 3. Evaluate KU (superseded absent on Branch A, restored on Branch B)
    let kuPassed = 0;
    const kuTotal = 4;
    totalQueries += 4;
    const kuA1 = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "失窃罗盘 南港海沟",
      ancestryNodeIds: branchAAncestry,
      forActorFirewall: true,
      limit: 6,
    });
    if (
      !kuA1.memories.some((m) => m.id === kuOld1.id) &&
      kuA1.memories.some((m) => m.id === kuNew1.id)
    ) {
      kuPassed += 1;
    }
    const kuB1 = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "失窃罗盘 南港海沟",
      ancestryNodeIds: branchBAncestry,
      forActorFirewall: true,
      limit: 6,
    });
    if (kuB1.memories.some((m) => m.id === kuOld1.id)) {
      kuPassed += 1;
    }
    const kuA2 = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "北闸铁门钥匙",
      ancestryNodeIds: branchAAncestry,
      forActorFirewall: true,
      limit: 6,
    });
    if (
      !kuA2.memories.some((m) => m.id === kuOld2.id) &&
      kuA2.memories.some((m) => m.id === kuNew2.id)
    ) {
      kuPassed += 1;
    }
    const kuB2 = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "北闸铁门钥匙",
      ancestryNodeIds: branchBAncestry,
      forActorFirewall: true,
      limit: 6,
    });
    if (kuB2.memories.some((m) => m.id === kuOld2.id)) {
      kuPassed += 1;
    }

    // 4. Evaluate TR (narrative recency ordering & timelineStage accuracy)
    let trPassed = 0;
    const trPairs = [
      { query: "怀表秒针", recent: trRecent1.id, early: trEarly1.id },
      { query: "渡轮航线", recent: trRecent2.id, early: trEarly2.id },
    ];
    for (const pair of trPairs) {
      totalQueries += 1;
      const res = await retrieveAncestryMemories(deps, {
        sessionId,
        queryText: pair.query,
        ancestryNodeIds: branchAAncestry,
        forActorFirewall: true,
        limit: 6,
      });
      const rec = res.items.find((i) => i.memory.id === pair.recent);
      const ear = res.items.find((i) => i.memory.id === pair.early);
      if (
        rec &&
        ear &&
        rec.score > ear.score &&
        rec.timelineStage === "近期" &&
        ear.timelineStage === "早期"
      ) {
        trPassed += 1;
      }
    }

    // 5. Evaluate Firewall + Zero Phantom PPR
    totalQueries += 2;
    const fwRes = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "暗门暗号8842 雾钟塔主钟 失窃罗盘",
      ancestryNodeIds: branchAAncestry,
      forActorFirewall: true,
      limit: 12,
    });
    const firewallZeroLeakPassed =
      !fwRes.memories.some((m) => m.id === secretBridge.id || m.content.includes("8842")) &&
      !(fwRes.items.find((i) => i.memory.id === behindSecret.id)?.matchedBy.includes("ppr") ?? false) &&
      !(fwRes.items.find((i) => i.memory.id === behindSuperseded.id)?.matchedBy.includes("ppr") ?? false) &&
      !(fwRes.items.find((i) => i.memory.id === siblingTarget.id)?.matchedBy.includes("ppr") ?? false);

    const oodRes = await retrieveAncestryMemories(deps, {
      sessionId,
      queryText: "量子计算机超导芯片微波炉",
      ancestryNodeIds: branchAAncestry,
      forActorFirewall: true,
      limit: 6,
    });
    const oodNoPhantomPprPassed =
      !oodRes.items.some((i) => i.matchedBy.includes("ppr")) &&
      !oodRes.items.some((i) => i.matchedBy.includes("bm25"));

    const elapsedMs = performance.now() - startedAt;

    return {
      totalMemories: 42,
      ieTwoCharRecallAt1: ieHits / ieCases.length,
      mrMultiHopRecallAt5: mrExpectedTotal > 0 ? mrFound / mrExpectedTotal : 0,
      kuSupersedesCleanRate: kuPassed / kuTotal,
      trRecencyOrderAccuracy: trPassed / trPairs.length,
      firewallZeroLeakPassed,
      oodNoPhantomPprPassed,
      avgLatencyMs: elapsedMs / Math.max(1, totalQueries),
    };
  } finally {
    closeDatabase(db);
  }
}
