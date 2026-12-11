import type { LorebookDto, LorebookEntryDto } from "@parallax/shared";
import { retrieveLorebooksBm25f } from "./bm25f-retriever.ts";
import type { EnrichedLoreIndexFile } from "./enriched-index.ts";
import {
  RERANK_MAX_DOCUMENTS,
  formatLorebookRerankDocument,
  rerankCandidates,
} from "./reranker.ts";
import type { ResolvedSlotProvider } from "../memory/embeddings.ts";

export interface RpPerturbationBenchmarkReport {
  readonly corpusSize: number;
  readonly familyCount: number;
  readonly ambigMultiCandidateRecallAt40: number;
  readonly perturbationWorstCaseIn40: number;
  readonly disambiguationRecallAt1: number;
  readonly evidenceSnippetAccuracy: number;
  readonly seamTrapFalseRecall: number;
  readonly activeHardNegativeFpr: number;
  readonly passiveNegativeFpr: number;
  readonly failures: readonly string[];
}

const BENCH_DIM = 32;
const BENCH_MODEL = "rp-perturb-embed-v1";

function unitVecFromSeed(seed: number, boostDims: readonly [number, number][] = []): Float32Array {
  const vec = new Float32Array(BENCH_DIM);
  let state = (seed * 2654435761) >>> 0;
  for (let i = 0; i < BENCH_DIM; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    vec[i] = ((state >>> 8) / 0x01000000) * 0.2 - 0.1;
  }
  for (const [dim, val] of boostDims) {
    vec[dim % BENCH_DIM] = val;
  }
  let norm = 0;
  for (let i = 0; i < BENCH_DIM; i += 1) {
    norm += vec[i]! * vec[i]!;
  }
  const scale = norm > 0 ? 1 / Math.sqrt(norm) : 1;
  for (let i = 0; i < BENCH_DIM; i += 1) {
    vec[i] = vec[i]! * scale;
  }
  return vec;
}

function makeEntry(args: {
  readonly id: string;
  readonly name: string;
  readonly keys?: readonly string[];
  readonly content: string;
}): LorebookEntryDto {
  return {
    id: args.id,
    lorebookId: "lbk_rp_perturb",
    uid: args.id,
    name: args.name,
    keys: [...(args.keys ?? [args.name])],
    secondaryKeys: [],
    content: args.content,
    enabled: true,
    constant: false,
    selective: false,
    selectiveLogic: 0,
    useRegex: false,
    caseSensitive: false,
    preventRecursion: false,
    excludeRecursion: false,
    matchWholeWords: false,
    insertionOrder: 100,
    position: "before_char",
    depth: 4,
    sticky: 0,
    createdAtMs: 1_000,
    updatedAtMs: 1_000,
  };
}

/**
 * Deterministic multi-candidate RP perturbation & long-card length-skew benchmark.
 * Exercises three synthetic character families with realistic 3k-8k char protagonist cards
 * competing against 55 short 450-char minor NPC stubs, verifying:
 * 1. Multi-candidate Recall@40 invariance across spaced/joined/+1-trait perturbations,
 * 2. Disambiguation R@1 & non-spam KWIC evidence snippets,
 * 3. Zero glue-char & multi-word seam false recalls,
 * 4. Separate active (post-rerank abstention) vs passive (zero-rerank) negative gates.
 */
export async function runRpPerturbationBenchmark(): Promise<RpPerturbationBenchmarkReport> {
  const entries: LorebookEntryDto[] = [];
  const vectors = new Map<string, Float32Array>();
  const enrichedEntries: EnrichedLoreIndexFile["entries"] = {};

  const register = (args: {
    readonly id: string;
    readonly name: string;
    readonly keys?: readonly string[];
    readonly summary: string;
    readonly content: string;
    readonly vec: Float32Array;
  }): void => {
    entries.push(
      makeEntry({
        id: args.id,
        name: args.name,
        keys: args.keys,
        content: args.content,
      }),
    );
    vectors.set(args.id, args.vec);
    enrichedEntries[args.id] = {
      entryId: args.id,
      lorebookId: "lbk_rp_perturb",
      contentHash: `h_${args.id}`,
      title: args.name,
      aliases: [...(args.keys ?? [args.name])],
      summary: args.summary,
      searchText: `${args.name}\n特征: ${args.summary}`,
      indexModel: "bench",
      updatedAtMs: 1_000,
    };
  };

  // 75 realistic background entries matching a real RP worldbook's DF profile:
  // ~45% tailed/haired minor NPC stubs (creating real Top-40 crowding on appearance queries)
  // + ~55% locations/organizations/artifacts/ordinary officials (so `的` ~ 98% DF while `头发`/`尾巴` ~ 35% DF).
  for (let i = 0; i < 42; i += 1) {
    const isMale = i % 2 === 0;
    const genderLabel = isMale ? "高挑男性" : "高挑女性";
    const hairDesc = i % 3 === 0 ? "黑色短发" : i % 3 === 1 ? "灰白头发" : "棕褐头发";
    const tailDesc =
      i % 4 === 0
        ? "毛茸茸的灰猫尾巴"
        : i % 4 === 1
          ? "蓬松的棕犬尾巴"
          : i % 4 === 2
            ? "细长的黑狐尾巴"
            : "短短的银兔尾巴";
    register({
      id: `npc_stub_${String(i).padStart(2, "0")}`,
      name: `港务杂役${String(i)}`,
      summary: `星港普通的${genderLabel}，留${hairDesc}，带${tailDesc}。`,
      content: [
        `基本信息：性别：${isMale ? "男" : "女"}，身高：${isMale ? "184cm" : "172cm"}，${genderLabel}。`,
        `外貌：留着普通的${hairDesc}，身后有一条${tailDesc}，平时穿灰色制服外套与短靴，在星港货场清点日常的物资并记录船期。`,
        `经历：第${String(i)}号值班人员，负责港区的常规巡检与仓库登记，并无特殊传奇履历。`,
      ].join("\n"),
      vec: unitVecFromSeed(100 + i, [[i % 8, 0.35]]),
    });
  }
  for (let i = 0; i < 35; i += 1) {
    register({
      id: `world_entry_${String(i).padStart(2, "0")}`,
      name: `星港条例第${String(i)}卷`,
      summary: `星港外环码头第${String(i)}区的日常航务与关税细则。`,
      content: `这是星港第${String(i)}区的公开条例与潮汐记录，详述港湾的灯塔排班、商船的停泊手续以及货栈的日常查验流程。`,
      vec: unitVecFromSeed(300 + i, [[(i % 6) + 22, 0.35]]),
    });
  }

  // Seam-trap entries for glue-char (`的尾`) and multi-word (`法学`) false-recall checks.
  register({
    id: "trap_glue_only",
    name: "旧仓木箱记录",
    summary: "旧仓库的尾端存放木箱与绳索的清单。",
    content: "值班员在旧仓库的尾端码放了二十口木箱与麻绳，记录了常规的货栈盘点。",
    vec: unitVecFromSeed(501),
  });
  register({
    id: "trap_law_only",
    name: "星港法学典籍",
    summary: "近代海事法学的原则与条约汇编。",
    content: "本书系统阐释星港近代法学的原则与商船的仲裁程序，与任何奇幻法术校舍无关。",
    vec: unitVecFromSeed(502),
  });

  // Family 1: 3 serpent-tail male characters (1 ultra-long 7.5k card whose summary omits `蛇尾`,
  // plus 2 companion cards of 4.2k and 3.0k chars).
  const longBioPadding = (topic: string, repeat: number): string =>
    `${topic}历年议会往来文书、港务条约修订与星图观测日志记录。`.repeat(repeat);

  register({
    id: "f1_protag_long",
    name: "白曜",
    keys: ["白曜", "次席", "星盘执棋者"],
    // Summary intentionally omits 蛇尾 & 黑白发 (keeping 异色瞳) to test body-recall & reranker dual packing.
    summary: "星港议会的次席，异色瞳白衣男子，善星盘布局，持无格长剑与寒玉棋盒。",
    content: [
      "基本信息：性别：男，身高：188cm，出身：星港内城。",
      "外貌：略乱的黑色及腰长发，右侧头发为白色；异色瞳（右眸灿金、左眸深灰）；生有一条修长且醒目的银色蛇尾，身形高大冷峻。",
      longBioPadding("初年旧案", 60),
      "1062年旧案：古蛇失控，老古蛇逼宫，新古蛇继位，古蛇议会封存古蛇密令，古蛇残碑沉海。",
      longBioPadding("后纪编年", 170),
    ].join("\n"),
    vec: unitVecFromSeed(1, [
      [10, 0.85],
      [11, 0.45],
      [12, 0.35],
    ]),
  });
  register({
    id: "f1_mirror_twin",
    name: "玄白",
    keys: ["玄白", "旧棋主"],
    summary: "白长发黑缕的男子，灰金蛇尾与白袍，曾与白曜对弈。",
    content: [
      "基本信息：性别：男，身高：188cm。",
      "外貌：略乱的白色长发夹杂数缕黑发，脑后悬着破碎的灰金圆环，生有一条修长灰金蛇尾，身形高大。",
      longBioPadding("对弈旧闻", 75),
    ].join("\n"),
    vec: unitVecFromSeed(2, [
      [10, 0.82],
      [11, 0.4],
    ]),
  });
  register({
    id: "f1_elder_brother",
    name: "沧岳",
    keys: ["沧岳", "北关宗师"],
    summary: "暗金角与浅黑蛇尾的北关武学宗师，镇守霜关。",
    content: [
      "基本信息：性别：男，身高：188cm。",
      "外貌：黑色、暗金与白色交织的中长发，赤红双眸，暗金色的双角，生有一条浅黑色蛇尾，身材高大沉稳。",
      longBioPadding("戍边武典", 110),
    ].join("\n"),
    vec: unitVecFromSeed(3, [
      [10, 0.78],
      [11, 0.35],
    ]),
  });

  // Family 2: 2 ocean-clan swordswomen (8.2k long protagonist + 3.2k companion)
  register({
    id: "f2_ocean_long",
    name: "汐岚",
    keys: ["汐岚", "深潮执政"],
    summary: "海裔的技术执政官，温和克制，负责深潜穹顶维护。",
    content: [
      "基本信息：性别：女，种族：海裔，身高：168cm。",
      "外貌：淡蓝色的及背长发，头顶有向内微收的墨蓝潮汐耳鳍与向左垂落的呆毛，手持修长淡紫蓝大剑，神情温柔。",
      longBioPadding("深海穹顶档案", 240),
    ].join("\n"),
    vec: unitVecFromSeed(4, [
      [14, 0.88],
      [15, 0.4],
    ]),
  });
  register({
    id: "f2_ocean_hunter",
    name: "霜鲸",
    keys: ["霜鲸", "深海猎手"],
    summary: "海裔的深海猎手，银白长发红瞳，佩重型大剑。",
    content: [
      "基本信息：性别：女，种族：海裔，身高：174cm。",
      "外貌：银白色的及膝长发，赤红双眸，身穿黑色三角帽与深色披风，背负巨型大剑，身形高挑。",
      longBioPadding("远洋讨伐记录", 85),
    ].join("\n"),
    vec: unitVecFromSeed(5, [
      [14, 0.8],
      [15, 0.35],
    ]),
  });

  // Family 3: 2 flame-wing women (6.8k long protagonist + 3.1k companion)
  register({
    id: "f3_wing_long",
    name: "炽羽",
    keys: ["炽羽", "旧城领袖"],
    summary: "翼族的旧城流亡领袖，银白长发与深灰渐变眼眸。",
    content: [
      "基本信息：性别：女，种族：翼族，身高：174cm。",
      "外貌：银白色的及肩长发，黑色双角，整条右臂自肩部断臂缺失，身后拖着细长的黑色燃焰尾羽，身形高挑。",
      longBioPadding("北境远征纪事", 200),
    ].join("\n"),
    vec: unitVecFromSeed(6, [
      [18, 0.88],
      [19, 0.4],
    ]),
  });
  register({
    id: "f3_wing_violet",
    name: "紫烬",
    keys: ["紫烬", "幽火祭司"],
    summary: "翼族的幽火祭司，白金长发配淡紫光翼与紫焰尾羽。",
    content: [
      "基本信息：性别：女，种族：翼族，身高：173cm。",
      "外貌：白金色的及膝长发，发尾淡紫，淡青色竖瞳，生有粗壮黑色长尾与紫蓝色翼状尾羽，尾尖燃着淡紫幽火，身形高挑。",
      longBioPadding("幽火仪轨纪要", 90),
    ].join("\n"),
    vec: unitVecFromSeed(7, [
      [18, 0.84],
      [19, 0.42],
    ]),
  });

  const book: LorebookDto = {
    id: "lbk_rp_perturb",
    name: "星港人物志",
    description: "synthetic RP perturbation benchmark",
    enabled: true,
    characterId: null,
    sourceKind: "manual",
    scanDepth: 8,
    tokenBudget: 4096,
    recursiveScanning: false,
    version: 1,
    entries,
    createdAtMs: 1_000,
    updatedAtMs: 1_000,
  };
  const enrichedIndex: EnrichedLoreIndexFile = {
    schemaVersion: 1,
    entries: enrichedEntries,
  };

  interface PerturbCase {
    readonly family: string;
    readonly query: string;
    readonly expectedIds: readonly string[];
    readonly queryVec: Float32Array;
  }

  const ambigCases: readonly PerturbCase[] = [
    // Family 1 perturbations (spaced / joined+1 / standalone compound)
    {
      family: "F1",
      query: "黑白 头发 蛇 尾巴 男性",
      expectedIds: ["f1_protag_long", "f1_mirror_twin", "f1_elder_brother"],
      queryVec: unitVecFromSeed(901, [[10, 0.82], [11, 0.4]]),
    },
    {
      family: "F1",
      query: "黑白 头发 蛇尾巴 男性 高挑",
      expectedIds: ["f1_protag_long", "f1_mirror_twin", "f1_elder_brother"],
      queryVec: unitVecFromSeed(902, [[10, 0.82], [11, 0.4]]),
    },
    {
      family: "F1",
      query: "蛇尾巴",
      expectedIds: ["f1_protag_long", "f1_mirror_twin", "f1_elder_brother"],
      queryVec: unitVecFromSeed(903, [[10, 0.8]]),
    },
    // Family 2 perturbations
    {
      family: "F2",
      query: "海裔 蓝发 大剑 女性",
      expectedIds: ["f2_ocean_long"],
      queryVec: unitVecFromSeed(904, [[14, 0.85], [15, 0.4]]),
    },
    {
      family: "F2",
      query: "海裔 蓝头发 重剑 高挑女性",
      expectedIds: ["f2_ocean_long", "f2_ocean_hunter"],
      queryVec: unitVecFromSeed(905, [[14, 0.85], [15, 0.4]]),
    },
    // Family 3 perturbations
    {
      family: "F3",
      query: "翼族 白发 尾羽 女性",
      expectedIds: ["f3_wing_long", "f3_wing_violet"],
      queryVec: unitVecFromSeed(906, [[18, 0.86], [19, 0.4]]),
    },
    {
      family: "F3",
      query: "翼族 白头发 燃焰尾羽 高挑女性",
      expectedIds: ["f3_wing_long", "f3_wing_violet"],
      queryVec: unitVecFromSeed(907, [[18, 0.86], [19, 0.4]]),
    },
  ];

  let ambigTotal = 0;
  let ambigHit40 = 0;
  const familyWorst = new Map<string, number>();

  for (const c of ambigCases) {
    const res = retrieveLorebooksBm25f({
      books: [book],
      enrichedIndex,
      vectorMap: vectors,
      vectorMapModel: BENCH_MODEL,
      queryText: c.query,
      queryEmbedding: { model: BENCH_MODEL, vector: c.queryVec },
      limit: RERANK_MAX_DOCUMENTS,
    });
    const top40Ids = new Set(res.hits.map((h) => h.entry.id));
    let caseHits = 0;
    for (const id of c.expectedIds) {
      ambigTotal += 1;
      if (top40Ids.has(id)) {
        ambigHit40 += 1;
        caseHits += 1;
      }
    }
    const caseRate = caseHits / c.expectedIds.length;
    const prev = familyWorst.get(c.family);
    familyWorst.set(c.family, prev === undefined ? caseRate : Math.min(prev, caseRate));
  }

  // Disambiguation + KWIC evidence checks (also ensures f1_protag_long shows 外貌, not 1062古蛇 spam)
  const disambigCases = [
    {
      query: "黑白 头发 异色瞳 银色蛇尾",
      targetId: "f1_protag_long",
      evidence: "异色瞳",
      forbiddenSnippet: "1062年旧案",
      queryVec: unitVecFromSeed(911, [[10, 0.9], [11, 0.5], [12, 0.6]]),
    },
    {
      query: "海裔 淡蓝长发 潮汐耳鳍 呆毛",
      targetId: "f2_ocean_long",
      evidence: "潮汐耳鳍",
      queryVec: unitVecFromSeed(912, [[14, 0.92], [15, 0.5]]),
    },
    {
      query: "翼族 银白长发 断臂 右臂",
      targetId: "f3_wing_long",
      evidence: "断臂",
      queryVec: unitVecFromSeed(913, [[18, 0.92], [19, 0.5]]),
    },
  ];

  let disambigR1 = 0;
  let snippetOk = 0;
  const failures: string[] = [];
  for (const d of disambigCases) {
    const res = retrieveLorebooksBm25f({
      books: [book],
      enrichedIndex,
      vectorMap: vectors,
      vectorMapModel: BENCH_MODEL,
      queryText: d.query,
      queryEmbedding: { model: BENCH_MODEL, vector: d.queryVec },
      limit: 10,
    });
    const top = res.hits[0];
    if (top?.entry.id === d.targetId) {
      disambigR1 += 1;
      const hasEv = top.kwicSnippet.includes(d.evidence);
      const hasForbidden =
        d.forbiddenSnippet !== undefined &&
        top.kwicSnippet.includes(d.forbiddenSnippet);
      if (hasEv && !hasForbidden) {
        snippetOk += 1;
      } else {
        failures.push(`disambig_snippet(${d.query}): got=${top.kwicSnippet.slice(0, 60)}`);
      }
    } else {
      failures.push(`disambig_r1(${d.query}): top=${top?.entry.id ?? "NONE"} expected=${d.targetId}`);
    }
  }

  // Also explicitly verify ambiguous spaced F1 query shows f1_protag_long's 外貌 snippet (not 1062 spam)
  const f1Spaced = retrieveLorebooksBm25f({
    books: [book],
    enrichedIndex,
    queryText: "黑白 头发 蛇 尾巴 男性",
    queryEmbedding: null,
    limit: 60,
  });
  const protagHit = f1Spaced.hits.find((h) => h.entry.id === "f1_protag_long");
  const protagKwicClean =
    protagHit !== undefined &&
    protagHit.kwicSnippet.includes("异色瞳") &&
    !protagHit.kwicSnippet.includes("1062年旧案");
  if (!protagKwicClean) {
    failures.push(`f1Spaced_kwic: got=${protagHit?.kwicSnippet.slice(0, 60) ?? "MISS"}`);
  }

  // Seam trap checks (glue-char `的尾巴` must NOT recall `trap_glue_only`; `魔法学院` must NOT recall `trap_law_only`)
  let seamTrapFalseRecall = 0;
  const glueSeamRes = retrieveLorebooksBm25f({
    books: [book],
    enrichedIndex,
    queryText: "的尾巴",
    queryEmbedding: null,
    limit: 60,
  });
  if (glueSeamRes.hits.some((h) => h.entry.id === "trap_glue_only")) {
    seamTrapFalseRecall += 1;
    failures.push("seam_trap(的尾巴): matched trap_glue_only");
  }
  const multiWordSeamRes = retrieveLorebooksBm25f({
    books: [book],
    enrichedIndex,
    queryText: "魔法学院",
    queryEmbedding: null,
    limit: 60,
  });
  if (multiWordSeamRes.hits.some((h) => h.entry.id === "trap_law_only")) {
    seamTrapFalseRecall += 1;
    failures.push("seam_trap(魔法学院): matched trap_law_only");
  }

  // Active OOD negatives (with simulated probability reranker abstention)
  const mockRerankSlot: ResolvedSlotProvider = {
    provider: {
      id: "prov_bench_rr",
      name: "Bench Rerank",
      kind: "openai-compatible",
      baseUrl: "https://api.example.com/v1",
      apiKey: "sk-bench",
      defaultModel: "bench-reranker",
      useOutboundProxy: false,
      isBuiltin: false,
    },
    modelId: "bench-reranker",
  };
  const safeLookup = async () => [{ address: "93.184.216.34", family: 4 }];
  const activeNegQueries = [
    "人工智能 神经网络 反向传播",
    "地铁早高峰延误通知",
    "冰箱牛奶过期提醒",
    "的了在是说笑",
  ];
  let activeNegFp = 0;
  for (let i = 0; i < activeNegQueries.length; i += 1) {
    const q = activeNegQueries[i]!;
    const res = retrieveLorebooksBm25f({
      books: [book],
      enrichedIndex,
      vectorMap: vectors,
      vectorMapModel: BENCH_MODEL,
      queryText: q,
      queryEmbedding: { model: BENCH_MODEL, vector: unitVecFromSeed(950 + i) },
      limit: RERANK_MAX_DOCUMENTS,
    });
    if (res.hits.length === 0) {
      continue;
    }
    const rr = await rerankCandidates({
      query: q,
      candidates: res.hits.map((h) => ({
        id: h.entry.id,
        text: formatLorebookRerankDocument({
          title: h.entry.name,
          aliases: h.entry.keys,
          summary: enrichedEntries[h.entry.id]?.summary ?? "",
          kwicSnippet: h.kwicSnippet,
          fallbackContent: h.entry.content,
        }),
      })),
      topN: 10,
      slot: mockRerankSlot,
      verifySingleCandidate: res.hits.length === 1 && !res.hits[0]!.lexicalStrong,
      lookupFn: safeLookup,
      fetchImpl: async (_url, init) => {
        const body = JSON.parse(String(init?.body)) as { documents: string[] };
        return new Response(
          JSON.stringify({
            results: body.documents.map((_d, idx) => ({
              index: idx,
              relevance_score: 0.03,
            })),
          }),
          { status: 200 },
        );
      },
    });
    if (rr.items.length > 0) {
      activeNegFp += 1;
    }
  }

  // Passive negatives (zero reranker — rerank_only must stay 100% silent on casual chat)
  const passiveNegQueries = [
    "今天早上醒来觉得睡得挺香，顺手倒了杯温水喝",
    "窗外好像有点起风了，晚上记得早点把窗户关上休息",
    "没事没事，你慢慢说别着急，我坐在这里认真听着呢",
    "刚才路过楼下便利店顺便买了一袋全麦面包和矿泉水",
  ];
  let passiveNegFp = 0;
  for (let i = 0; i < passiveNegQueries.length; i += 1) {
    const res = retrieveLorebooksBm25f({
      books: [book],
      enrichedIndex,
      vectorMap: vectors,
      vectorMapModel: BENCH_MODEL,
      queryText: passiveNegQueries[i]!,
      queryEmbedding: { model: BENCH_MODEL, vector: unitVecFromSeed(980 + i) },
      lexicalMode: "rerank_only",
      minVectorOnlyCosine: 0.55,
      limit: 5,
    });
    if (res.hits.length > 0) {
      passiveNegFp += 1;
    }
  }

  const worstFamilyRates = Array.from(familyWorst.values());
  const perturbationWorstCaseIn40 =
    worstFamilyRates.length > 0 ? Math.min(...worstFamilyRates) : 0;

  return {
    corpusSize: entries.length,
    familyCount: 3,
    ambigMultiCandidateRecallAt40: ambigTotal > 0 ? ambigHit40 / ambigTotal : 0,
    perturbationWorstCaseIn40,
    disambiguationRecallAt1: disambigR1 / disambigCases.length,
    evidenceSnippetAccuracy:
      (snippetOk + (protagKwicClean ? 1 : 0)) / (disambigCases.length + 1),
    seamTrapFalseRecall,
    activeHardNegativeFpr: activeNegFp / activeNegQueries.length,
    passiveNegativeFpr: passiveNegFp / passiveNegQueries.length,
    failures,
  };
}
