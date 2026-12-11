import type {
  EpistemicType,
  LorebookStaticPrefixMode,
  MemoryCategory,
  ReasoningEffort,
  ToolRetrievalArm,
} from "@parallax/shared";

export const MEMORY_EPISTEMIC_LABELS: Readonly<Record<EpistemicType, string>> = {
  fact: "客观事实",
  belief: "主观认知",
  lie: "谎言 / 托词",
};

export const MEMORY_PRIVATE_FACT_LABEL = "私密事实";
export const MEMORY_EPISTEMIC_BELIEF_HINT =
  "含推断、内心想法、未证实猜测与误信";

export const MEMORY_CATEGORY_LABELS: Readonly<Record<MemoryCategory, string>> = {
  episodic: "情节记忆",
  fact: "事实",
  relationship: "人物关系",
  world_state: "世界状态",
};

export const MEMORY_EXTRACTION_SWITCH_TITLE = "自动提取长期记忆";
export const MEMORY_EXTRACTION_SWITCH_HINT =
  "默认开启，在推进下一轮后于后台整理记忆与前情摘要；关闭可避免额外辅助模型开销，便于单独测试设定检索。";

export const TOOL_RETRIEVAL_ARM_TITLE = "设定检索方式";
export const TOOL_RETRIEVAL_ARM_FOLLOW_DEFAULT_LABEL = "默认检索";
export const TOOL_RETRIEVAL_ARM_HINT =
  "默认沿用关键词规则即时注入；切换到按需方式后，普通对话不额外查档，仅在涉及隐藏设定、别名或早期事件时主动翻阅。";

export const TOOL_RETRIEVAL_ARM_SHORT_LABELS: Readonly<
  Record<ToolRetrievalArm, string>
> = {
  st_keyword: "关键词",
  catalog_read: "精简目录",
  rewritten_hybrid: "重写检索",
  catalog_plus_search: "目录组合",
};

export const TOOL_RETRIEVAL_ARM_OPTIONS: ReadonlyArray<{
  readonly value: "" | ToolRetrievalArm;
  readonly label: string;
}> = [
  { value: "", label: "跟随默认（关键词规则）" },
  { value: "st_keyword", label: "关键词规则" },
  { value: "catalog_read", label: "精简目录直读" },
  { value: "rewritten_hybrid", label: "特征重写检索" },
  { value: "catalog_plus_search", label: "目录与检索组合" },
];

export const TOOL_RETRIEVAL_ARM_PILL_OPTIONS: ReadonlyArray<{
  readonly value: ToolRetrievalArm | null;
  readonly key: string;
  readonly label: string;
}> = [
  { value: null, key: "default", label: "跟随默认" },
  { value: "st_keyword", key: "st_keyword", label: "关键词规则" },
  { value: "catalog_read", key: "catalog_read", label: "精简目录直读" },
  { value: "rewritten_hybrid", key: "rewritten_hybrid", label: "特征重写检索" },
  {
    value: "catalog_plus_search",
    key: "catalog_plus_search",
    label: "目录与检索组合",
  },
];

export function getToolRetrievalArmPillLabel(
  arm: ToolRetrievalArm | undefined,
): string {
  return arm === undefined
    ? TOOL_RETRIEVAL_ARM_FOLLOW_DEFAULT_LABEL
    : TOOL_RETRIEVAL_ARM_SHORT_LABELS[arm];
}

export const TOOL_INCLUDE_ST_KEYWORDS_TITLE = "同时保留关键词直注";
export const TOOL_INCLUDE_ST_KEYWORDS_HINT =
  "默认开启，命中关键词的世界书词条直接注入，避免已点名的在场角色额外走一轮查档；关闭可用于纯按需对照。";

export const REASONING_EFFORT_TITLE = "推理深度";
export const REASONING_EFFORT_FOLLOW_MODEL_LABEL = "跟随模型";

export const REASONING_EFFORT_LABELS: Readonly<Record<ReasoningEffort, string>> = {
  auto: "自动",
  off: "关闭",
  minimal: "极简",
  low: "低",
  medium: "中",
  high: "高",
  xhigh: "极高",
};

export const REASONING_EFFORT_SELECT_OPTIONS: ReadonlyArray<{
  readonly value: "" | ReasoningEffort;
  readonly label: string;
}> = [
  { value: "", label: "跟随默认" },
  { value: "auto", label: REASONING_EFFORT_LABELS.auto },
  { value: "off", label: REASONING_EFFORT_LABELS.off },
  { value: "minimal", label: REASONING_EFFORT_LABELS.minimal },
  { value: "low", label: REASONING_EFFORT_LABELS.low },
  { value: "medium", label: REASONING_EFFORT_LABELS.medium },
  { value: "high", label: REASONING_EFFORT_LABELS.high },
  { value: "xhigh", label: REASONING_EFFORT_LABELS.xhigh },
];

export const REASONING_EFFORT_PILL_OPTIONS: ReadonlyArray<{
  readonly value: ReasoningEffort | null;
  readonly key: string;
  readonly label: string;
}> = [
  { value: null, key: "default", label: REASONING_EFFORT_FOLLOW_MODEL_LABEL },
  { value: "off", key: "off", label: REASONING_EFFORT_LABELS.off },
  { value: "low", key: "low", label: REASONING_EFFORT_LABELS.low },
  { value: "medium", key: "medium", label: REASONING_EFFORT_LABELS.medium },
  { value: "high", key: "high", label: REASONING_EFFORT_LABELS.high },
];

export const REASONING_EFFORT_PILL_LABELS: Readonly<
  Record<ReasoningEffort, string>
> = {
  auto: "自动推理",
  off: "关闭推理",
  minimal: "极简推理",
  low: "推理·低",
  medium: "推理·中",
  high: "推理·高",
  xhigh: "极高推理",
};

export function getReasoningEffortPillLabel(
  effort: ReasoningEffort | undefined,
): string {
  return effort === undefined
    ? REASONING_EFFORT_FOLLOW_MODEL_LABEL
    : REASONING_EFFORT_PILL_LABELS[effort];
}

export const LOREBOOK_STATIC_PREFIX_TITLE = "静态前缀策略";
export const LOREBOOK_STATIC_PREFIX_HINT =
  "小体量世界书选择「自动」时会在会话开始锁定常驻以稳定前缀复用；悬疑或含反转设定可切至「仅按需触发」防提前剧透。";

export const LOREBOOK_STATIC_PREFIX_LABELS: Readonly<
  Record<LorebookStaticPrefixMode, string>
> = {
  auto: "自动",
  always: "始终常驻",
  never: "仅按需触发",
};

export const LOREBOOK_STATIC_PREFIX_OPTIONS: ReadonlyArray<{
  readonly value: LorebookStaticPrefixMode;
  readonly label: string;
  readonly testId: string;
}> = [
  {
    value: "auto",
    label: LOREBOOK_STATIC_PREFIX_LABELS.auto,
    testId: "lorebook-static-prefix-auto",
  },
  {
    value: "always",
    label: LOREBOOK_STATIC_PREFIX_LABELS.always,
    testId: "lorebook-static-prefix-always",
  },
  {
    value: "never",
    label: LOREBOOK_STATIC_PREFIX_LABELS.never,
    testId: "lorebook-static-prefix-never",
  },
];

export const LOREBOOK_REINDEX_LABEL = "重建索引";
export const LOREBOOK_REINDEX_BUSY_LABEL = "正在索引…";
export const LOREBOOK_REINDEX_BUSY_REASON = "该世界书正在更新目录摘要与检索索引，请稍候";
