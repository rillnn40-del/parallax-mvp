import type { Api, Model } from "@earendil-works/pi-ai";
import type {
  LorebookDto,
  LorebookEntryDto,
  MessageNodeDto,
} from "@parallax/shared";
import {
  DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE,
  DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE,
  DEFAULT_CONVEX_VECTOR_ALPHA,
  DEFAULT_LORE_FUSION_STRATEGY,
  type LoreFusionStrategy,
  retrieveLorebooksBm25f,
} from "./bm25f-retriever.ts";
import { AUTO_LORE_MIN_COSINE } from "./hybrid-search.ts";
import { rerankCandidates } from "./reranker.ts";
import {
  DEFAULT_TOOL_FRESHNESS_TURNS,
  createRetrievalTransformContext,
  expandHistoryWithNativeToolExchanges,
} from "../runtime/tool-retrieval.ts";

export type EvalEmbeddingProfile = "normal_spread" | "high_baseline";
export type EvalBucket =
  | "ie_exact_alias"
  | "limit_compositional"
  | "semantic_paraphrase"
  | "passive_positive"
  | "passive_negative"
  | "hard_negative_abs";

export interface EvalQueryCase {
  readonly id: string;
  readonly bucket: EvalBucket;
  readonly query: string;
  readonly mustInclude?: readonly string[];
  /** Empty array means hard negative (abstention expected). */
  readonly expectedEntryIds: readonly string[];
  readonly lexicalMode?: "hybrid" | "rerank_only";
  /** Target entry ID whose semantic vector should align with the query. */
  readonly semanticTargetIds?: readonly string[];
  /** Optional weak distractor entry IDs with elevated cosine similarity. */
  readonly semanticDistractorIds?: readonly string[];
  /** Optional simulated reranker score map (`entryId -> relevance_score`). */
  readonly simulatedRerankScores?: Readonly<Record<string, number>>;
}

export interface RetrievalBucketMetrics {
  readonly count: number;
  readonly recallAt1: number;
  readonly recallAt5: number;
  readonly recallAt20: number;
  readonly recallAt40: number;
  readonly mrr: number;
  /** Fraction of negative queries that returned >= 1 hit (lower is better). */
  readonly falsePositiveRate: number;
}

export interface RerankAbstentionMetrics {
  readonly positiveCount: number;
  readonly positiveRecallAt5: number;
  readonly positiveMrr: number;
  /** Average distracting tail items retained on positive queries after rerank. */
  readonly avgTailNoiseOnPositives: number;
  readonly negativeCount: number;
  /** Fraction of hard-negative queries returning >= 1 item after rerank. */
  readonly negativeFalsePositiveRate: number;
}

export interface KvPrefixStabilityMetrics {
  readonly totalMeasuredTurns: number;
  readonly overallPrefixHitRate: number;
  readonly longHorizonTurns: number;
  readonly longHorizonPrefixHitRate: number;
  readonly foldEventsInLongHorizon: number;
  readonly maxUnfoldedToolTurns: number;
}

export interface RetrievalBenchmarkReport {
  readonly strategy: LoreFusionStrategy;
  readonly convexVectorAlpha: number;
  readonly activeMinZScore: number | null;
  readonly embeddingProfile: EvalEmbeddingProfile;
  readonly corpusSize: number;
  readonly queryCount: number;
  readonly buckets: Readonly<Record<EvalBucket, RetrievalBucketMetrics>>;
  readonly overallPositiveRecallAt5: number;
  readonly overallPositiveRecallAt40: number;
  readonly overallPositiveMrr: number;
  readonly overallNegativeFpr: number;
  readonly avgLatencyMs: number;
  readonly rerankWideBge: RerankAbstentionMetrics;
  readonly rerankCompressedQwen: RerankAbstentionMetrics;
  readonly kvPrefixStability: KvPrefixStabilityMetrics;
}

export interface BenchmarkRunOptions {
  readonly strategy?: LoreFusionStrategy;
  readonly convexVectorAlpha?: number;
  readonly activeMinZScore?: number | null;
  readonly passiveMinCosine?: number;
  readonly embeddingProfile?: EvalEmbeddingProfile;
}

const BENCH_VECTOR_DIM = 64;
const BENCH_EMBED_MODEL = "bench-embed-v1";

interface EntrySeed {
  readonly id: string;
  readonly name: string;
  readonly keys: readonly string[];
  readonly content: string;
}

function makeEntry(seed: EntrySeed): LorebookEntryDto {
  return {
    id: seed.id,
    lorebookId: "lbk_astral_harbor",
    uid: seed.id,
    name: seed.name,
    keys: [...seed.keys],
    secondaryKeys: [],
    content: seed.content,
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

/** Deterministic xorshift32 PRNG for reproducible benchmark vectors. */
function makeRng(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 0x100000000;
  };
}

function normalizeVector(vec: Float32Array): Float32Array {
  let normSq = 0;
  for (let i = 0; i < vec.length; i += 1) {
    normSq += vec[i]! * vec[i]!;
  }
  const norm = Math.sqrt(normSq) || 1;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i += 1) {
    out[i] = vec[i]! / norm;
  }
  return out;
}

function addWeightedUnit(
  base: Float32Array,
  target: Float32Array,
  targetWeight: number,
  noise: Float32Array,
  noiseWeight: number,
): Float32Array {
  const out = new Float32Array(base.length);
  for (let i = 0; i < base.length; i += 1) {
    out[i] =
      base[i]! + target[i]! * targetWeight + noise[i]! * noiseWeight;
  }
  return normalizeVector(out);
}

function randomUnitVector(rng: () => number, dim: number): Float32Array {
  const out = new Float32Array(dim);
  for (let i = 0; i < dim; i += 1) {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    out[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
  return normalizeVector(out);
}

const CORPUS_SEEDS: readonly EntrySeed[] = [
  {
    id: "e_qingshuang",
    name: "青霜",
    keys: ["青霜", "小青", "寒刃书记官"],
    content:
      "青霜是苍星港潮汐议会的年轻书记官，平时总是戴着半框铜镜整理海图。她在北码头钟楼出生，腰间藏着一把细长的寒铁折扇，擅长记录古老星历与潮汐密码。",
  },
  {
    id: "e_bailu",
    name: "白鹭",
    keys: ["白鹭", "鹭馆长", "旧书亭主人"],
    content:
      "白鹭经营着西市雨巷深处的旧书亭，习惯在柜台后冲泡桂花乌龙茶。她年轻时曾在星辉观测站担任抄录员，掌握着大量关于沉没商船的失落手稿。",
  },
  {
    id: "e_xuanming",
    name: "玄冥",
    keys: ["玄冥", "黑衣执事", "守夜司长"],
    content:
      "玄冥是苍星港守夜司的执事长，身披防雨黑呢大衣，左耳佩戴一枚银质罗盘耳扣。他负责巡查雾钟塔附近的禁行海域，对走私以太结晶的船队毫不留情。",
  },
  {
    id: "e_tielu",
    name: "铁炉",
    keys: ["铁炉", "老铁", "南坞锻造师"],
    content:
      "铁炉在南船坞经营着苍星港最古老的蒸汽锻坊，左手戴着隔热皮套。他为远航水手修补黄铜阀门，也会秘密打造能够抵御海雾侵蚀的铭文短剑。",
  },
  {
    id: "e_chihu",
    name: "赤狐",
    keys: ["赤狐", "红斗篷信使", "夜市情报商"],
    content:
      "赤狐活跃于东堤黑市与盐仓酒馆之间，总是披着一件褪色的红绒短披风。只要付得起三枚银锚币，她就能打听到城里任何一位贵族的秘密行程。",
  },
  {
    id: "e_chenyuan",
    name: "沉渊",
    keys: ["沉渊", "深海潜航员", "盲眼领航师"],
    content:
      "沉渊早年在深海打捞事故中失去了视力，却能凭听觉分辨海底洋流与暗礁回声。如今他隐居在灯塔礁下的木屋里，只为少数值得信赖的船长指引航道。",
  },
  {
    id: "e_observatory",
    name: "星辉观测站",
    keys: ["星辉观测站", "高台天文台", "Astral Observatory"],
    content:
      "星辉观测站建于苍星港最高的海崖之上，穹顶由十二片可开合的蓝铜镜片拼成。每逢朔月之夜，学者们会开启星轨仪校准航海星图，并封存异常天象档案。",
  },
  {
    id: "e_alice_blade",
    name: "艾莉丝之刃",
    keys: ["艾莉丝之刃", "星纹长剑", "Alice Blade"],
    content:
      "艾莉丝之刃是一柄流传百年的秘银长剑，剑脊蚀刻着细密的潮汐星纹。只有在朔月满潮且靠近以太核心时，剑身才会泛起淡金色微光并切断幻雾屏障。",
  },
  {
    id: "e_aether_core",
    name: "以太核心",
    keys: ["以太核心", "Aether Core", "潮汐动力炉"],
    content:
      "以太核心安置在苍星港地下三层的蓄能大厅中，通过抽取深海潮汐压差驱动全城的雾灯与升降机。一旦核心温度超过临界刻度，必须由三位议会执事同时转动铜钥泄压。",
  },
  {
    id: "e_fog_bell_tower",
    name: "雾钟塔",
    keys: ["雾钟塔", "北堤古钟", "鸣雾灯塔"],
    content:
      "雾钟塔矗立在北防波堤尽头，每当灰雾浓到看不清三十步外的船帆，守塔人便会敲响重达两吨的青铜雾钟。底层暗室藏着通往旧下水道的铁闸门。",
  },
  {
    id: "e_sky_corridor",
    name: "苍穹回廊",
    keys: ["苍穹回廊", "空中玻璃桥", "悬空长廊"],
    content:
      "苍穹回廊连接着潮汐议会厅与星辉观测站，全长二百米，两侧镶嵌彩绘风帆玻璃。冬季海风凛冽时回廊会发出低沉管风琴般的共鸣，是贵族密谈的常去之地。",
  },
  {
    id: "e_frost_watch",
    name: "霜纹怀表",
    keys: ["霜纹怀表", "逆走怀表", "时律信物"],
    content:
      "霜纹怀表是潮汐议会初代议长留下的银壳怀表，表盖内侧刻有双鱼星徽。它的秒针每隔七天就会短暂逆转三格，传说能在海难迷雾中指向最近的陆地。",
  },
  {
    id: "e_salt_tavern",
    name: "盐仓酒馆",
    keys: ["盐仓酒馆", "老盐屋", "码头酒吧"],
    content:
      "盐仓酒馆由废弃的石砌海盐仓库改建而成，木梁上挂满旧渔网与鲸骨灯。店里招牌是烤青鱼配生姜麦酒，水手、走私客与夜市情报商都在此交换消息。",
  },
  {
    id: "e_tide_council",
    name: "潮汐议会",
    keys: ["潮汐议会", "七席海政院", "Tide Council"],
    content:
      "潮汐议会由苍星港七大商团与航海行会共同推举产生，掌管港口关税、灯塔维护与守夜司预算。重大法案需在朔月大会上以五票以上赞成方能生效。",
  },
  {
    id: "e_silver_anchor",
    name: "银锚币",
    keys: ["银锚币", "港币", "Silver Anchor"],
    content:
      "银锚币是苍星港流通的主币，正面压印海锚与星盘，背面刻有铸造年份。一枚银锚币可抵十枚铜贝，在黑市里三枚银锚币足够买下一份罕见的航海密报。",
  },
  {
    id: "e_mist_curse",
    name: "灰雾失语症",
    keys: ["灰雾失语症", "海雾病", "静默瘴"],
    content:
      "长时间暴露在无灯区的浓灰雾中会引发灰雾失语症，患者先是听见虚幻潮声，随后逐渐忘却近期记忆与姓名。饮用苦艾海盐煎剂并远离雾区七日可缓慢恢复。",
  },
  {
    id: "e_ember_guild",
    name: "余烬商团",
    keys: ["余烬商团", "赤帆商会", "Ember Guild"],
    content:
      "余烬商团垄断了苍星港七成的煤炭与以太矿石转运，商船一律悬挂暗红三角帆。表面上他们资助孤儿院与救火队，暗地里却与黑市走私船队往来密切。",
  },
  {
    id: "e_glass_garden",
    name: "琉璃温室",
    keys: ["琉璃温室", "药草花房", "植物玻璃穹顶"],
    content:
      "琉璃温室位于城东山坡，培育着苦艾、夜光苔与海盐兰等耐盐碱药材。温室管理员是个沉默的老人，只允许持有议会医疗印章的人采摘夜光苔。",
  },
  {
    id: "e_sunken_archive",
    name: "沉船秘档",
    keys: ["沉船秘档", "灰潮号航海志", "海底封存卷"],
    content:
      "沉船秘档记录了三十年前旗舰灰潮号在北航道离奇失踪的完整货舱清单与船员证词。原始羊皮卷在火灾后一分为二，一半藏在旧书亭，一半锁在星辉观测站。",
  },
  {
    id: "e_clockwork_ferry",
    name: "齿轮渡轮",
    keys: ["齿轮渡轮", "蒸汽摆渡船", "跨湾渡船"],
    content:
      "齿轮渡轮每半小时往返于南北两座码头之间，依靠燃煤蒸汽机驱动两侧明轮。浓雾天气停航时，乘客只能绕行北堤石桥或雇佣私人的手划小艇。",
  },
  {
    id: "e_night_market",
    name: "东堤黑市",
    keys: ["东堤黑市", "无灯集市", "午夜货摊"],
    content:
      "东堤黑市只在退潮后的午夜开张，商贩们用遮光油灯做暗号交易违禁古董与走私晶体。守夜司偶尔突击清查，但摊主们总能借着下水道暗门提前撤离。",
  },
  {
    id: "e_coral_clinic",
    name: "珊瑚诊所",
    keys: ["珊瑚诊所", "码头医馆", "白帆疗养室"],
    content:
      "珊瑚诊所开在南船坞路口，专门救治被蒸汽烫伤的工匠与染上海雾病的船员。诊所柜台常备苦艾海盐煎剂和止血海藻膏，对贫苦水手只收象征性的铜贝。",
  },
  {
    id: "e_brass_compass",
    name: "星轨罗盘",
    keys: ["星轨罗盘", "三环星盘", "Astrolabe Compass"],
    content:
      "星轨罗盘是苍星港高级领航员的标配仪器，由三层可独立旋转的黄铜星环构成。它不依赖地磁，而是读取星辉与海流微震，即使在磁暴区也不会偏转。",
  },
  {
    id: "e_storm_bell_oath",
    name: "雾钟誓约",
    keys: ["雾钟誓约", "港城守则", "三响铁律"],
    content:
      "雾钟誓约是苍星港建城时立下的铁律：雾钟三响期间，一切帮派私斗必须立刻停火，所有商船开放船舱接纳避难居民，违者将被永久驱逐出港。",
  },
  // Realistic noisy RP background entries sharing common Chinese words & glue tokens
  ...Array.from({ length: 36 }, (_, idx): EntrySeed => {
    const n = idx + 1;
    const themes = [
      {
        title: `港口巡逻日志_${String(n)}`,
        alias: `码头值班记录${String(n)}`,
        body: `这是苍星港日常巡逻队在城里记录的第${String(n)}份普通值班表。夜里的海风吹过石板路，他在路口交代了换班的事项，并核对了普通货船的进出登记。`,
      },
      {
        title: `铁匠铺学徒手记_${String(n)}`,
        alias: `锻造杂谈${String(n)}`,
        body: `学徒在南区作坊里整理他打造的剑胚和普通农具，墙角堆着潮湿的木炭与铁钳。今天城里下雨了，大家都在屋檐下聊着最近的鱼价与货船消息。`,
      },
      {
        title: `市集摊贩名录_${String(n)}`,
        alias: `西街商铺${String(n)}`,
        body: `西街早市售卖咸鱼、粗麻绳、油纸伞和热腾腾的燕麦粥。住在城里的居民清晨常来这里买菜，顺便打听天气和渡轮时刻表的日常变动。`,
      },
      {
        title: `船员宿舍杂记_${String(n)}`,
        alias: `水手见闻${String(n)}`,
        body: `远航归来的普通水手在宿舍里修补帆布和绳结，桌上放着喝了一半的淡麦酒和家信。他们谈论着城里的房租、修船工钱以及下周出港的天气预报。`,
      },
    ];
    const picked = themes[idx % themes.length]!;
    return {
      id: `e_bg_${String(n).padStart(2, "0")}`,
      name: picked.title,
      keys: [picked.title, picked.alias],
      content: picked.body,
    };
  }),
];

export const BENCHMARK_QUERY_SUITE: readonly EvalQueryCase[] = [
  // Bucket 1: IE — Exact, 2-char CJK, OOV fictional names, aliases, bilingual (14)
  { id: "ie_01", bucket: "ie_exact_alias", query: "青霜", expectedEntryIds: ["e_qingshuang"] },
  { id: "ie_02", bucket: "ie_exact_alias", query: "白鹭", expectedEntryIds: ["e_bailu"] },
  { id: "ie_03", bucket: "ie_exact_alias", query: "玄冥", expectedEntryIds: ["e_xuanming"] },
  { id: "ie_04", bucket: "ie_exact_alias", query: "铁炉", expectedEntryIds: ["e_tielu"] },
  { id: "ie_05", bucket: "ie_exact_alias", query: "赤狐", expectedEntryIds: ["e_chihu"] },
  { id: "ie_06", bucket: "ie_exact_alias", query: "沉渊", expectedEntryIds: ["e_chenyuan"] },
  { id: "ie_07", bucket: "ie_exact_alias", query: "小青", expectedEntryIds: ["e_qingshuang"] },
  { id: "ie_08", bucket: "ie_exact_alias", query: "黑衣执事", expectedEntryIds: ["e_xuanming"] },
  { id: "ie_09", bucket: "ie_exact_alias", query: "红斗篷信使", expectedEntryIds: ["e_chihu"] },
  { id: "ie_10", bucket: "ie_exact_alias", query: "艾莉丝之刃", expectedEntryIds: ["e_alice_blade"] },
  { id: "ie_11", bucket: "ie_exact_alias", query: "星辉观测站", expectedEntryIds: ["e_observatory"] },
  { id: "ie_12", bucket: "ie_exact_alias", query: "Aether Core", expectedEntryIds: ["e_aether_core"] },
  { id: "ie_13", bucket: "ie_exact_alias", query: "Astrolabe Compass", expectedEntryIds: ["e_brass_compass"] },
  { id: "ie_14", bucket: "ie_exact_alias", query: "逆走怀表", expectedEntryIds: ["e_frost_watch"] },

  // Bucket 2: LIMIT — Compositional multi-condition queries + mustInclude (12)
  {
    id: "lim_01",
    bucket: "limit_compositional",
    query: "青霜 潮汐密码 北码头钟楼",
    expectedEntryIds: ["e_qingshuang"],
  },
  {
    id: "lim_02",
    bucket: "limit_compositional",
    query: "玄冥 雾钟塔 以太结晶",
    expectedEntryIds: ["e_xuanming"],
  },
  {
    id: "lim_03",
    bucket: "limit_compositional",
    query: "白鹭 桂花乌龙茶 沉没商船",
    expectedEntryIds: ["e_bailu"],
  },
  {
    id: "lim_04",
    bucket: "limit_compositional",
    query: "艾莉丝之刃 朔月 以太核心",
    expectedEntryIds: ["e_alice_blade"],
  },
  {
    id: "lim_05",
    bucket: "limit_compositional",
    query: "灰雾失语症 苦艾海盐煎剂",
    expectedEntryIds: ["e_mist_curse"],
  },
  {
    id: "lim_06",
    bucket: "limit_compositional",
    query: "沉船秘档 灰潮号 羊皮卷",
    expectedEntryIds: ["e_sunken_archive"],
  },
  {
    id: "lim_07",
    bucket: "limit_compositional",
    query: "余烬商团 暗红三角帆 煤炭",
    expectedEntryIds: ["e_ember_guild"],
  },
  {
    id: "lim_08",
    bucket: "limit_compositional",
    query: "琉璃温室 夜光苔 医疗印章",
    expectedEntryIds: ["e_glass_garden"],
  },
  {
    id: "lim_09",
    bucket: "limit_compositional",
    query: "长剑 秘银 幻雾屏障",
    mustInclude: ["秘银", "幻雾屏障"],
    expectedEntryIds: ["e_alice_blade"],
  },
  {
    id: "lim_10",
    bucket: "limit_compositional",
    query: "黑市 情报 三枚银锚币",
    mustInclude: ["银锚币", "黑市"],
    expectedEntryIds: ["e_chihu", "e_silver_anchor"],
  },
  {
    id: "lim_11",
    bucket: "limit_compositional",
    query: "苍穹回廊 管风琴 彩绘玻璃",
    expectedEntryIds: ["e_sky_corridor"],
  },
  {
    id: "lim_12",
    bucket: "limit_compositional",
    query: "雾钟三响 停火 避难居民",
    expectedEntryIds: ["e_storm_bell_oath"],
  },

  // Bucket 3: Semantic Paraphrase — Zero lexical overlap, relies on vector channel (12)
  {
    id: "sem_01",
    bucket: "semantic_paraphrase",
    query: "那个戴半边镜框喜欢翻看航海图册的年轻文书",
    expectedEntryIds: ["e_qingshuang"],
    semanticTargetIds: ["e_qingshuang"],
    semanticDistractorIds: ["e_bailu"],
  },
  {
    id: "sem_02",
    bucket: "semantic_paraphrase",
    query: "双目失明却靠耳朵听海水回声带船避礁的隐士",
    expectedEntryIds: ["e_chenyuan"],
    semanticTargetIds: ["e_chenyuan"],
    semanticDistractorIds: ["e_fog_bell_tower"],
  },
  {
    id: "sem_03",
    bucket: "semantic_paraphrase",
    query: "放在地底深处依靠海水涨落发力给全城供电的核心装置",
    expectedEntryIds: ["e_aether_core"],
    semanticTargetIds: ["e_aether_core"],
    semanticDistractorIds: ["e_clockwork_ferry"],
  },
  {
    id: "sem_04",
    bucket: "semantic_paraphrase",
    query: "秒针每隔一星期倒着走几格能指引迷航方向的银质表",
    expectedEntryIds: ["e_frost_watch"],
    semanticTargetIds: ["e_frost_watch"],
    semanticDistractorIds: ["e_brass_compass"],
  },
  {
    id: "sem_05",
    bucket: "semantic_paraphrase",
    query: "在浓重海雾待久了会幻听并逐渐忘记自己名字的怪病",
    expectedEntryIds: ["e_mist_curse"],
    semanticTargetIds: ["e_mist_curse"],
    semanticDistractorIds: ["e_coral_clinic"],
  },
  {
    id: "sem_06",
    bucket: "semantic_paraphrase",
    query: "挂满旧渔网卖烤鱼配辣姜啤酒给水手打探小道消息的店铺",
    expectedEntryIds: ["e_salt_tavern"],
    semanticTargetIds: ["e_salt_tavern"],
    semanticDistractorIds: ["e_night_market"],
  },
  {
    id: "sem_07",
    bucket: "semantic_paraphrase",
    query: "七个贸易集团联合执政投票决定港口税率的最高机构",
    expectedEntryIds: ["e_tide_council"],
    semanticTargetIds: ["e_tide_council"],
    semanticDistractorIds: ["e_ember_guild"],
  },
  {
    id: "sem_08",
    bucket: "semantic_paraphrase",
    query: "半夜潮水退去才点暗灯摆摊卖违禁古玩的秘密交易场",
    expectedEntryIds: ["e_night_market"],
    semanticTargetIds: ["e_night_market"],
    semanticDistractorIds: ["e_chihu"],
  },
  {
    id: "sem_09",
    bucket: "semantic_paraphrase",
    query: "山坡上种着发微光的奇特苔藓和草药的透明玻璃房",
    expectedEntryIds: ["e_glass_garden"],
    semanticTargetIds: ["e_glass_garden"],
    semanticDistractorIds: ["e_coral_clinic"],
  },
  {
    id: "sem_10",
    bucket: "semantic_paraphrase",
    query: "靠燃煤明轮每三十分钟横渡海湾载客的交通船",
    expectedEntryIds: ["e_clockwork_ferry"],
    semanticTargetIds: ["e_clockwork_ferry"],
    semanticDistractorIds: ["e_tielu"],
  },
  {
    id: "sem_11",
    bucket: "semantic_paraphrase",
    query: "不靠磁针改靠星光震动定方位的三层金属航海仪表",
    expectedEntryIds: ["e_brass_compass"],
    semanticTargetIds: ["e_brass_compass"],
    semanticDistractorIds: ["e_observatory"],
  },
  {
    id: "sem_12",
    bucket: "semantic_paraphrase",
    query: "悬崖顶上装有十二片蓝金属顶盖在无月夜校准星图的建筑",
    expectedEntryIds: ["e_observatory"],
    semanticTargetIds: ["e_observatory"],
    semanticDistractorIds: ["e_sky_corridor"],
  },

  // Bucket 4a: Passive auto-recall positives (`rerank_only`) (7)
  {
    id: "pas_pos_01",
    bucket: "passive_positive",
    lexicalMode: "rerank_only",
    query: "我听说地底下那台靠涨潮驱动整座城市雾灯的庞大机器快过热了",
    expectedEntryIds: ["e_aether_core"],
    semanticTargetIds: ["e_aether_core"],
  },
  {
    id: "pas_pos_02",
    bucket: "passive_positive",
    lexicalMode: "rerank_only",
    query: "他最近总说耳边听见海浪回响，连自己的名字都快想不起来了",
    expectedEntryIds: ["e_mist_curse"],
    semanticTargetIds: ["e_mist_curse"],
  },
  {
    id: "pas_pos_03",
    bucket: "passive_positive",
    lexicalMode: "rerank_only",
    query: "今晚退潮后我想悄悄溜去午夜亮暗灯的秘密摊位淘点旧货",
    expectedEntryIds: ["e_night_market"],
    semanticTargetIds: ["e_night_market"],
  },
  {
    id: "pas_pos_04",
    bucket: "passive_positive",
    lexicalMode: "rerank_only",
    query: "听说只要那位看不见的领航老人愿意出手，再险的暗礁航道都能过",
    expectedEntryIds: ["e_chenyuan"],
    semanticTargetIds: ["e_chenyuan"],
  },
  {
    id: "pas_pos_05",
    bucket: "passive_positive",
    lexicalMode: "rerank_only",
    query: "把那块指针会倒着跳的银壳老表借我看看，也许能找到回去的路",
    expectedEntryIds: ["e_frost_watch"],
    semanticTargetIds: ["e_frost_watch"],
  },
  {
    id: "pas_pos_06",
    bucket: "passive_positive",
    lexicalMode: "rerank_only",
    query: "刚才钟声连响了三次，街上所有帮派都不得不收起武器开放船舱避难",
    expectedEntryIds: ["e_storm_bell_oath"],
    semanticTargetIds: ["e_storm_bell_oath"],
  },
  {
    id: "pas_pos_07",
    bucket: "passive_positive",
    lexicalMode: "rerank_only",
    query: "我们去山坡那个种满发光苔藓的玻璃暖房找老人采点药草吧",
    expectedEntryIds: ["e_glass_garden"],
    semanticTargetIds: ["e_glass_garden"],
  },

  // Bucket 4b: Passive auto-recall negatives (`rerank_only`, pure chitchat) (7)
  {
    id: "pas_neg_01",
    bucket: "passive_negative",
    lexicalMode: "rerank_only",
    query: "你今天早上醒来睡得怎么样，要不要一起伸个懒腰活动一下",
    expectedEntryIds: [],
  },
  {
    id: "pas_neg_02",
    bucket: "passive_negative",
    lexicalMode: "rerank_only",
    query: "帮我把桌子旁边那个空杯子递过来吧，我倒点温水喝",
    expectedEntryIds: [],
  },
  {
    id: "pas_neg_03",
    bucket: "passive_negative",
    lexicalMode: "rerank_only",
    query: "刚才觉得有点犯困，闭上眼睛眯了十分钟精神好多了",
    expectedEntryIds: [],
  },
  {
    id: "pas_neg_04",
    bucket: "passive_negative",
    lexicalMode: "rerank_only",
    query: "你看天色渐渐暗下来了，今晚咱们早点洗漱休息吧",
    expectedEntryIds: [],
  },
  {
    id: "pas_neg_05",
    bucket: "passive_negative",
    lexicalMode: "rerank_only",
    query: "这支笔写起来挺顺手的，就是墨水快要用完得换一根",
    expectedEntryIds: [],
  },
  {
    id: "pas_neg_06",
    bucket: "passive_negative",
    lexicalMode: "rerank_only",
    query: "没事没事，别那么紧张，慢慢说我在这里听着呢",
    expectedEntryIds: [],
  },
  {
    id: "pas_neg_07",
    bucket: "passive_negative",
    lexicalMode: "rerank_only",
    query: "顺便问一下你平时喜欢吃甜一点的还是清淡一点的菜",
    expectedEntryIds: [],
  },

  // Bucket 5: Hard Negatives / Abstention (ABS) — glue traps + OOD queries (14)
  { id: "neg_01", bucket: "hard_negative_abs", query: "地铁早高峰延误通知", expectedEntryIds: [] },
  { id: "neg_02", bucket: "hard_negative_abs", query: "冰箱牛奶过期提醒", expectedEntryIds: [] },
  { id: "neg_03", bucket: "hard_negative_abs", query: "微波炉加热说明书", expectedEntryIds: [] },
  { id: "neg_04", bucket: "hard_negative_abs", query: "智能手机电池充电线", expectedEntryIds: [] },
  { id: "neg_05", bucket: "hard_negative_abs", query: "高速铁路二等座车票", expectedEntryIds: [] },
  { id: "neg_06", bucket: "hard_negative_abs", query: "空调遥控器制冷模式", expectedEntryIds: [] },
  { id: "neg_07", bucket: "hard_negative_abs", query: "打印机碳粉盒更换步骤", expectedEntryIds: [] },
  { id: "neg_08", bucket: "hard_negative_abs", query: "无线耳机蓝牙配对失败", expectedEntryIds: [] },
  { id: "neg_09", bucket: "hard_negative_abs", query: "的在和了与", expectedEntryIds: [] },
  { id: "neg_10", bucket: "hard_negative_abs", query: "他说的那些事", expectedEntryIds: [] },
  { id: "neg_11", bucket: "hard_negative_abs", query: "北方极地冰川科研站", expectedEntryIds: [] },
  { id: "neg_12", bucket: "hard_negative_abs", query: "火星轨道空间站补给舱", expectedEntryIds: [] },
  { id: "neg_13", bucket: "hard_negative_abs", query: "量子计算机超导芯片", expectedEntryIds: [] },
  { id: "neg_14", bucket: "hard_negative_abs", query: "新能源汽车固态电池", expectedEntryIds: [] },
];

export function buildBenchmarkLorebook(): LorebookDto {
  return {
    id: "lbk_astral_harbor",
    name: "苍星港基准设定集",
    description: "Stage 0 离线确定性检索基准语料（无外部依赖）",
    characterId: null,
    sourceKind: "manual",
    staticPrefixMode: "never",
    scanDepth: 4,
    tokenBudget: 8192,
    recursiveScanning: false,
    enabled: true,
    version: 1,
    createdAtMs: 1_000,
    updatedAtMs: 1_000,
    entries: CORPUS_SEEDS.map(makeEntry),
  };
}

interface SyntheticEmbeddingFixture {
  readonly docVectors: Map<string, Float32Array>;
  readonly queryVectors: Map<string, Float32Array>;
}

/**
 * Generates deterministic unit vectors for two realistic embedding regimes:
 * - `normal_spread`: isotropic-ish cosine background (mu ~ 0.25, sigma ~ 0.08).
 * - `high_baseline`: anisotropic compressed cosine background (mu ~ 0.57, sigma ~ 0.045),
 *   modeling real CJK dense encoders where a fixed 0.55 cutoff causes false-positive floods.
 */
function buildSyntheticEmbeddings(
  entries: readonly LorebookEntryDto[],
  queries: readonly EvalQueryCase[],
  profile: EvalEmbeddingProfile,
): SyntheticEmbeddingFixture {
  const rng = makeRng(profile === "high_baseline" ? 0x51a7_2026 : 0x1357_9bdf);
  const sharedAxis = randomUnitVector(rng, BENCH_VECTOR_DIM);
  const docVectors = new Map<string, Float32Array>();
  const docPrivateDirs = new Map<string, Float32Array>();

  const axisScale = profile === "high_baseline" ? 1.18 : 0.58;
  const docNoiseScale = profile === "high_baseline" ? 1.0 : 1.0;

  for (const entry of entries) {
    const dir = randomUnitVector(rng, BENCH_VECTOR_DIM);
    docPrivateDirs.set(entry.id, dir);
    const vec = new Float32Array(BENCH_VECTOR_DIM);
    for (let i = 0; i < BENCH_VECTOR_DIM; i += 1) {
      vec[i] = sharedAxis[i]! * axisScale + dir[i]! * docNoiseScale;
    }
    docVectors.set(entry.id, normalizeVector(vec));
  }

  const queryVectors = new Map<string, Float32Array>();
  for (const q of queries) {
    const base = new Float32Array(BENCH_VECTOR_DIM);
    for (let i = 0; i < BENCH_VECTOR_DIM; i += 1) {
      base[i] = sharedAxis[i]! * axisScale;
    }
    const noise = randomUnitVector(rng, BENCH_VECTOR_DIM);
    const targetIds = q.semanticTargetIds ?? q.expectedEntryIds;
    if (targetIds.length > 0 && q.expectedEntryIds.length > 0) {
      const targetDir = docPrivateDirs.get(targetIds[0]!);
      if (targetDir) {
        // Combine target private direction with mild distractors + noise
        const composite = new Float32Array(targetDir);
        for (const dId of q.semanticDistractorIds ?? []) {
          const dDir = docPrivateDirs.get(dId);
          if (dDir) {
            for (let i = 0; i < BENCH_VECTOR_DIM; i += 1) {
              composite[i] = composite[i]! + dDir[i]! * 0.35;
            }
          }
        }
        const targetWeight = profile === "high_baseline" ? 1.05 : 1.15;
        const noiseWeight = profile === "high_baseline" ? 0.55 : 0.72;
        queryVectors.set(
          q.id,
          addWeightedUnit(base, normalizeVector(composite), targetWeight, noise, noiseWeight),
        );
        continue;
      }
    }
    // Hard negatives & passive chitchat: only shared anisotropic drift + independent noise
    const negNoiseWeight = profile === "high_baseline" ? 0.98 : 1.0;
    queryVectors.set(
      q.id,
      addWeightedUnit(base, noise, 0, noise, negNoiseWeight),
    );
  }

  return { docVectors, queryVectors };
}

async function evaluateSimulatedReranker(
  profile: "wide_bge" | "compressed_qwen3",
): Promise<RerankAbstentionMetrics> {
  const positiveScenarios: ReadonlyArray<{
    readonly query: string;
    readonly expectedId: string;
    readonly candidates: ReadonlyArray<{ readonly id: string; readonly score: number }>;
  }> = [
    {
      query: "艾莉丝之刃 朔月",
      expectedId: "e_alice_blade",
      candidates:
        profile === "wide_bge"
          ? [
              { id: "e_bg_02", score: 0.14 },
              { id: "e_alice_blade", score: 0.93 },
              { id: "e_aether_core", score: 0.41 },
              { id: "e_bg_06", score: 0.08 },
              { id: "e_bg_10", score: 0.05 },
              { id: "e_bg_14", score: 0.03 },
            ]
          : [
              { id: "e_bg_02", score: 0.24 },
              { id: "e_alice_blade", score: 0.91 },
              { id: "e_aether_core", score: 0.52 },
              { id: "e_bg_06", score: 0.19 },
              { id: "e_bg_10", score: 0.14 },
              { id: "e_bg_14", score: 0.11 },
            ],
    },
    {
      query: "盲眼领航师 暗礁",
      expectedId: "e_chenyuan",
      candidates:
        profile === "wide_bge"
          ? [
              { id: "e_fog_bell_tower", score: 0.22 },
              { id: "e_chenyuan", score: 0.88 },
              { id: "e_bg_01", score: 0.09 },
              { id: "e_bg_05", score: 0.04 },
              { id: "e_bg_09", score: 0.02 },
            ]
          : [
              { id: "e_fog_bell_tower", score: 0.31 },
              { id: "e_chenyuan", score: 0.86 },
              { id: "e_bg_01", score: 0.21 },
              { id: "e_bg_05", score: 0.16 },
              { id: "e_bg_09", score: 0.12 },
            ],
    },
    {
      query: "苦艾海盐煎剂 失语症",
      expectedId: "e_mist_curse",
      candidates:
        profile === "wide_bge"
          ? [
              { id: "e_coral_clinic", score: 0.72 },
              { id: "e_mist_curse", score: 0.95 },
              { id: "e_glass_garden", score: 0.31 },
              { id: "e_bg_03", score: 0.06 },
              { id: "e_bg_07", score: 0.04 },
            ]
          : [
              { id: "e_coral_clinic", score: 0.78 },
              { id: "e_mist_curse", score: 0.94 },
              { id: "e_glass_garden", score: 0.39 },
              { id: "e_bg_03", score: 0.18 },
              { id: "e_bg_07", score: 0.12 },
            ],
    },
    {
      query: "黑衣执事 银质罗盘",
      expectedId: "e_xuanming",
      candidates:
        profile === "wide_bge"
          ? [
              { id: "e_brass_compass", score: 0.28 },
              { id: "e_xuanming", score: 0.90 },
              { id: "e_bg_04", score: 0.07 },
              { id: "e_bg_08", score: 0.04 },
              { id: "e_bg_12", score: 0.02 },
            ]
          : [
              { id: "e_brass_compass", score: 0.34 },
              { id: "e_xuanming", score: 0.89 },
              { id: "e_bg_04", score: 0.17 },
              { id: "e_bg_08", score: 0.13 },
              { id: "e_bg_12", score: 0.10 },
            ],
    },
  ];

  const negativeScenarios: ReadonlyArray<{
    readonly query: string;
    readonly candidates: ReadonlyArray<{ readonly id: string; readonly score: number }>;
  }> = [
    {
      query: "地铁早高峰延误通知",
      candidates:
        profile === "wide_bge"
          ? [
              { id: "e_bg_01", score: 0.06 },
              { id: "e_bg_03", score: 0.04 },
              { id: "e_clockwork_ferry", score: 0.09 },
              { id: "e_bg_05", score: 0.02 },
            ]
          : [
              { id: "e_bg_01", score: 0.08 },
              { id: "e_bg_03", score: 0.06 },
              { id: "e_clockwork_ferry", score: 0.13 },
              { id: "e_bg_05", score: 0.05 },
            ],
    },
    {
      query: "冰箱牛奶过期提醒",
      candidates:
        profile === "wide_bge"
          ? [
              { id: "e_bg_03", score: 0.05 },
              { id: "e_salt_tavern", score: 0.07 },
              { id: "e_bg_07", score: 0.03 },
            ]
          : [
              { id: "e_bg_03", score: 0.09 },
              { id: "e_salt_tavern", score: 0.11 },
              { id: "e_bg_07", score: 0.06 },
            ],
    },
    {
      query: "量子计算机超导芯片",
      candidates:
        profile === "wide_bge"
          ? [
              { id: "e_aether_core", score: 0.08 },
              { id: "e_observatory", score: 0.04 },
              { id: "e_bg_02", score: 0.02 },
            ]
          : [
              { id: "e_aether_core", score: 0.14 },
              { id: "e_observatory", score: 0.09 },
              { id: "e_bg_02", score: 0.05 },
            ],
    },
    {
      query: "无线耳机蓝牙配对失败",
      candidates:
        profile === "wide_bge"
          ? [
              { id: "e_bg_04", score: 0.03 },
              { id: "e_bg_08", score: 0.02 },
              { id: "e_brass_compass", score: 0.05 },
            ]
          : [
              { id: "e_bg_04", score: 0.07 },
              { id: "e_bg_08", score: 0.05 },
              { id: "e_brass_compass", score: 0.10 },
            ],
    },
  ];

  const fakeSlot = {
    modelId: profile === "wide_bge" ? "BAAI/bge-reranker-v2-m3" : "Qwen/Qwen3-Reranker-8B",
    provider: {
      id: "prov_bench_rerank",
      name: "Bench Rerank",
      kind: "openai-compatible" as const,
      baseUrl: "https://bench.example.com/v1",
      apiKey: "sk-bench",
      defaultModel: "bench-rerank",
      useOutboundProxy: false,
      isBuiltin: false,
    },
  };
  const safeLookup = async () => [{ address: "93.184.216.34", family: 4 }];

  let posHits = 0;
  let posMrrSum = 0;
  let tailNoiseSum = 0;
  for (const s of positiveScenarios) {
    const res = await rerankCandidates({
      query: s.query,
      candidates: s.candidates.map((c) => ({ id: c.id, text: c.id })),
      topN: 5,
      slot: fakeSlot,
      lookupFn: safeLookup,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            results: s.candidates.map((c, index) => ({
              index,
              relevance_score: c.score,
            })),
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    const idx = res.items.findIndex((item) => item.id === s.expectedId);
    if (idx >= 0) {
      posHits += 1;
      posMrrSum += 1 / (idx + 1);
    }
    const lowNoiseCount = res.items.filter((item) => item.score < 0.25).length;
    tailNoiseSum += lowNoiseCount;
  }

  let negFps = 0;
  for (const s of negativeScenarios) {
    const res = await rerankCandidates({
      query: s.query,
      candidates: s.candidates.map((c) => ({ id: c.id, text: c.id })),
      topN: 5,
      slot: fakeSlot,
      lookupFn: safeLookup,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            results: s.candidates.map((c, index) => ({
              index,
              relevance_score: c.score,
            })),
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
    });
    if (res.items.length > 0) {
      negFps += 1;
    }
  }

  return {
    positiveCount: positiveScenarios.length,
    positiveRecallAt5: posHits / positiveScenarios.length,
    positiveMrr: posMrrSum / positiveScenarios.length,
    avgTailNoiseOnPositives: tailNoiseSum / positiveScenarios.length,
    negativeCount: negativeScenarios.length,
    negativeFalsePositiveRate: negFps / negativeScenarios.length,
  };
}

/**
 * Measures consecutive-turn KV prompt prefix stability across a 24-turn multi-tool
 * conversation where every odd turn performs a `read_entry` lookup.
 */
export async function evaluateToolFoldingPrefixStability(
  totalTurns = 24,
  maxFreshnessTurns = DEFAULT_TOOL_FRESHNESS_TURNS,
): Promise<KvPrefixStabilityMetrics> {
  const model: Model<Api> = {
    id: "bench-chat",
    name: "Bench Chat",
    api: "openai-completions",
    provider: "bench",
    baseUrl: "https://bench.example.com/v1",
    reasoning: false,
    input: ["text"],
    cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: 128_000,
    maxTokens: 4096,
  };

  const ancestry: MessageNodeDto[] = [];
  const history: Array<{
    readonly role: "user" | "assistant";
    readonly content: string;
    readonly sourceNodeIds: readonly string[];
  }> = [];

  let prevSerializedMessages: string[] | null = null;
  let prevFoldedCount = 0;
  let totalMeasuredTurns = 0;
  let overallHits = 0;
  let longHorizonTurns = 0;
  let longHorizonHits = 0;
  let foldEventsInLongHorizon = 0;
  let maxUnfoldedToolTurns = 0;

  for (let turn = 1; turn <= totalTurns; turn += 1) {
    const userNodeId = `u_${String(turn)}`;
    const assistantNodeId = `a_${String(turn)}`;
    const hasTool = turn % 2 === 1;

    const userNode: MessageNodeDto = {
      id: userNodeId,
      sessionId: "sess_bench",
      parentId: ancestry.at(-1)?.id ?? null,
      role: "user",
      content: `第${String(turn)}轮对话提问关于苍星港的历史细节。`,
      siblingIndex: 0,
      siblingCount: 1,
      siblingIds: [userNodeId],
      greetingIndex: null,
      starred: false,
      metadata: {},
      episodeSummary: null,
      memoryExtractedAt: null,
      version: 1,
      createdAtMs: turn * 1000,
      updatedAtMs: turn * 1000,
    };
    const assistantNode: MessageNodeDto = {
      id: assistantNodeId,
      sessionId: "sess_bench",
      parentId: userNodeId,
      role: "assistant",
      content: `第${String(turn)}轮角色回应剧情推进。`,
      siblingIndex: 0,
      siblingCount: 1,
      siblingIds: [assistantNodeId],
      greetingIndex: null,
      starred: false,
      metadata: hasTool
        ? {
            toolExchanges: [
              {
                provider: "bench",
                api: "openai-completions",
                model: "bench-chat",
                timestamp: turn * 1000 + 100,
                toolCalls: [
                  {
                    id: `tc_${String(turn)}`,
                    name: "read_entry",
                    arguments: { kind: "lorebook", id: `e_t${String(turn)}` },
                  },
                ],
                toolResults: [
                  {
                    toolCallId: `tc_${String(turn)}`,
                    toolName: "read_entry",
                    text: `设定正文_${String(turn)}_${"详".repeat(60)}`,
                    entryIds: [`e_t${String(turn)}`],
                    timestamp: turn * 1000 + 120,
                  },
                ],
              },
            ],
          }
        : {},
      episodeSummary: null,
      memoryExtractedAt: null,
      version: 1,
      createdAtMs: turn * 1000 + 200,
      updatedAtMs: turn * 1000 + 200,
    };

    if (history.length > 0) {
      const expanded = expandHistoryWithNativeToolExchanges({
        history,
        ancestry,
        currentModel: model,
        now: 100_000,
      });
      const transform = createRetrievalTransformContext({
        mutedLoreIds: new Set(),
        toolResultMeta: expanded.toolResultMeta,
        maxFreshnessTurns,
      });
      const transformed = await transform(expanded.messages);
      const serialized = transformed.map((m) =>
        JSON.stringify({
          role: m.role,
          toolCallId: m.role === "toolResult" ? m.toolCallId : undefined,
          content: m.content,
        }),
      );

      let foldedCount = 0;
      let oldestUnfoldedTurnsAgo = 0;
      for (const m of transformed) {
        if (m.role !== "toolResult") {
          continue;
        }
        const txt = m.content
          .filter((b): b is { type: "text"; text: string } => b.type === "text")
          .map((b) => b.text)
          .join("");
        if (txt.includes("已折叠")) {
          foldedCount += 1;
        } else {
          const meta = expanded.toolResultMeta.get(m.toolCallId);
          if (meta && meta.turnsAgo > oldestUnfoldedTurnsAgo) {
            oldestUnfoldedTurnsAgo = meta.turnsAgo;
          }
        }
      }
      if (oldestUnfoldedTurnsAgo > maxUnfoldedToolTurns) {
        maxUnfoldedToolTurns = oldestUnfoldedTurnsAgo;
      }

      if (prevSerializedMessages !== null) {
        const isByteIdenticalPrefix = prevSerializedMessages.every(
          (prevMsg, idx) => serialized[idx] === prevMsg,
        );
        totalMeasuredTurns += 1;
        if (isByteIdenticalPrefix) {
          overallHits += 1;
        }
        if (turn > maxFreshnessTurns + 1) {
          longHorizonTurns += 1;
          if (isByteIdenticalPrefix) {
            longHorizonHits += 1;
          }
          if (foldedCount > prevFoldedCount) {
            foldEventsInLongHorizon += 1;
          }
        }
      }

      prevSerializedMessages = serialized;
      prevFoldedCount = foldedCount;
    }

    ancestry.push(userNode, assistantNode);
    history.push(
      { role: "user", content: userNode.content, sourceNodeIds: [userNodeId] },
      {
        role: "assistant",
        content: assistantNode.content,
        sourceNodeIds: [assistantNodeId],
      },
    );
  }

  return {
    totalMeasuredTurns,
    overallPrefixHitRate:
      totalMeasuredTurns > 0 ? overallHits / totalMeasuredTurns : 1,
    longHorizonTurns,
    longHorizonPrefixHitRate:
      longHorizonTurns > 0 ? longHorizonHits / longHorizonTurns : 1,
    foldEventsInLongHorizon,
    maxUnfoldedToolTurns,
  };
}

export async function runRetrievalBenchmark(
  options: BenchmarkRunOptions = {},
): Promise<RetrievalBenchmarkReport> {
  const strategy = options.strategy ?? DEFAULT_LORE_FUSION_STRATEGY;
  const convexVectorAlpha =
    options.convexVectorAlpha ?? DEFAULT_CONVEX_VECTOR_ALPHA;
  const activeMinZScoreOverride = options.activeMinZScore;
  const passiveMinCosine = options.passiveMinCosine ?? AUTO_LORE_MIN_COSINE;
  const embeddingProfile = options.embeddingProfile ?? "normal_spread";

  const book = buildBenchmarkLorebook();
  const fixture = buildSyntheticEmbeddings(
    book.entries,
    BENCHMARK_QUERY_SUITE,
    embeddingProfile,
  );

  interface BucketAcc {
    count: number;
    r1: number;
    r5: number;
    r20: number;
    r40: number;
    mrr: number;
    fp: number;
  }
  const makeAcc = (): BucketAcc => ({
    count: 0,
    r1: 0,
    r5: 0,
    r20: 0,
    r40: 0,
    mrr: 0,
    fp: 0,
  });
  const accByBucket: Record<EvalBucket, BucketAcc> = {
    ie_exact_alias: makeAcc(),
    limit_compositional: makeAcc(),
    semantic_paraphrase: makeAcc(),
    passive_positive: makeAcc(),
    passive_negative: makeAcc(),
    hard_negative_abs: makeAcc(),
  };

  let totalPositive = 0;
  let posR5 = 0;
  let posR40 = 0;
  let posMrr = 0;
  let totalNegative = 0;
  let negFp = 0;

  const startedAt = performance.now();
  for (const q of BENCHMARK_QUERY_SUITE) {
    const lexicalMode = q.lexicalMode ?? "hybrid";
    const qVec = fixture.queryVectors.get(q.id)!;
    const res = retrieveLorebooksBm25f({
      books: [book],
      vectorMap: fixture.docVectors,
      vectorMapModel: BENCH_EMBED_MODEL,
      queryText: q.query,
      queryEmbedding: { model: BENCH_EMBED_MODEL, vector: qVec },
      mustInclude: q.mustInclude,
      limit: 40,
      strategy,
      convexVectorAlpha,
      lexicalMode,
      minVectorOnlyCosine:
        lexicalMode === "rerank_only"
          ? passiveMinCosine
          : DEFAULT_ACTIVE_VECTOR_ONLY_MIN_COSINE,
      ...(lexicalMode === "hybrid" && activeMinZScoreOverride !== undefined
        ? { minVectorOnlyZScore: activeMinZScoreOverride }
        : {}),
    });

    const acc = accByBucket[q.bucket];
    acc.count += 1;
    const hitIds = res.hits.map((h) => h.entry.id);
    if (q.expectedEntryIds.length === 0) {
      totalNegative += 1;
      if (hitIds.length > 0) {
        acc.fp += 1;
        negFp += 1;
      }
      continue;
    }

    totalPositive += 1;
    const expectedSet = new Set(q.expectedEntryIds);
    const firstRank = hitIds.findIndex((id) => expectedSet.has(id));
    if (firstRank >= 0) {
      if (firstRank < 1) acc.r1 += 1;
      if (firstRank < 5) {
        acc.r5 += 1;
        posR5 += 1;
      }
      if (firstRank < 20) acc.r20 += 1;
      if (firstRank < 40) {
        acc.r40 += 1;
        posR40 += 1;
      }
      const rr = 1 / (firstRank + 1);
      acc.mrr += rr;
      posMrr += rr;
    }
  }
  const elapsedMs = performance.now() - startedAt;

  const finalizeBucket = (acc: BucketAcc): RetrievalBucketMetrics => ({
    count: acc.count,
    recallAt1: acc.count > 0 ? acc.r1 / acc.count : 0,
    recallAt5: acc.count > 0 ? acc.r5 / acc.count : 0,
    recallAt20: acc.count > 0 ? acc.r20 / acc.count : 0,
    recallAt40: acc.count > 0 ? acc.r40 / acc.count : 0,
    mrr: acc.count > 0 ? acc.mrr / acc.count : 0,
    falsePositiveRate: acc.count > 0 ? acc.fp / acc.count : 0,
  });

  const [rerankWideBge, rerankCompressedQwen, kvPrefixStability] =
    await Promise.all([
      evaluateSimulatedReranker("wide_bge"),
      evaluateSimulatedReranker("compressed_qwen3"),
      evaluateToolFoldingPrefixStability(),
    ]);

  return {
    strategy,
    convexVectorAlpha,
    activeMinZScore:
      activeMinZScoreOverride === undefined
        ? DEFAULT_ACTIVE_VECTOR_ONLY_MIN_Z_SCORE
        : activeMinZScoreOverride,
    embeddingProfile,
    corpusSize: book.entries.length,
    queryCount: BENCHMARK_QUERY_SUITE.length,
    buckets: {
      ie_exact_alias: finalizeBucket(accByBucket.ie_exact_alias),
      limit_compositional: finalizeBucket(accByBucket.limit_compositional),
      semantic_paraphrase: finalizeBucket(accByBucket.semantic_paraphrase),
      passive_positive: finalizeBucket(accByBucket.passive_positive),
      passive_negative: finalizeBucket(accByBucket.passive_negative),
      hard_negative_abs: finalizeBucket(accByBucket.hard_negative_abs),
    },
    overallPositiveRecallAt5: totalPositive > 0 ? posR5 / totalPositive : 0,
    overallPositiveRecallAt40: totalPositive > 0 ? posR40 / totalPositive : 0,
    overallPositiveMrr: totalPositive > 0 ? posMrr / totalPositive : 0,
    overallNegativeFpr: totalNegative > 0 ? negFp / totalNegative : 0,
    avgLatencyMs: elapsedMs / BENCHMARK_QUERY_SUITE.length,
    rerankWideBge,
    rerankCompressedQwen,
    kvPrefixStability,
  };
}
