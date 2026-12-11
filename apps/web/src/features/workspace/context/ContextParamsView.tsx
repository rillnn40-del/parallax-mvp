import { Collapsible } from "@base-ui/react/collapsible";
import {
  DEFAULT_CONTEXT_BUDGET_TOKENS,
  DEFAULT_MAX_TOKENS,
  MAX_THINKING_BUDGET_TOKENS,
  type LorebookDto,
  type MessageNodeDto,
  type PromptInspectorPayload,
  type PromptInspectorSection,
  type ReasoningEffort,
  type ToolRetrievalArm,
  type RetrievedTraceItem,
  type RetrievedTraceRefKind,
  type SessionSamplingParams,
  type SessionSamplingParamsPatch,
  type SessionSummaryDto,
  type ThinkingOverheadSample,
  summarizeThinkingOverhead,
} from "@parallax/shared";
import {
  keepPreviousData,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";
import {
  ArrowLeft,
  BookOpen,
  Check,
  ChevronRight,
  Copy,
  Pin,
  RefreshCw,
  RotateCcw,
  VolumeX,
  X,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  ApiHttpError,
  apiClient,
  isConflictError,
  readApiJson,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { useAppToast } from "../shared/AppToastProvider.tsx";
import { DirtySaveBar } from "../shared/DirtySaveBar.tsx";
import { CassiniArcs } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaBadge,
  OaButton,
  OaInput,
  OaSelect,
  OaSwitch,
  OaTextarea,
  SegmentedControl,
  StageHeader,
  copyTextWithFallback,
} from "../shared/Primitives.tsx";
import type { ContextSubTab } from "../navigation.ts";
import {
  MEMORY_EXTRACTION_SWITCH_HINT,
  MEMORY_EXTRACTION_SWITCH_TITLE,
  REASONING_EFFORT_LABELS,
  REASONING_EFFORT_SELECT_OPTIONS,
  TOOL_INCLUDE_ST_KEYWORDS_HINT,
  TOOL_INCLUDE_ST_KEYWORDS_TITLE,
  TOOL_RETRIEVAL_ARM_HINT,
  TOOL_RETRIEVAL_ARM_OPTIONS,
  TOOL_RETRIEVAL_ARM_TITLE,
} from "../shared/copy.ts";
import { parseNullableNumberPatch } from "../shared/numberDraft.ts";
import { useHasTabSwitched } from "../shared/useTabReveal.ts";
import {
  type DefaultThinkingPrefs,
  workspaceStorage,
} from "../shared/storage.ts";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";

export interface ContextParamsViewProps {
  readonly activeTab?: ContextSubTab;
  readonly onTabChange?: (next: ContextSubTab) => void;
  readonly sessionId: string | null;
  readonly session: SessionSummaryDto | null;
  readonly ancestry?: readonly MessageNodeDto[];
  readonly lorebooks?: readonly LorebookDto[];
  readonly busyLoreEntryIds?: ReadonlySet<string>;
  readonly lastTurnRetrievedTrace?: readonly RetrievedTraceItem[];
  readonly isStreaming: boolean;
  readonly onBackToChat: () => void;
  readonly onReloadLatest: () => Promise<unknown>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
  readonly onRemovePinnedLore?: (entryId: string) => Promise<number | null>;
  readonly onRemoveMutedLore?: (entryId: string) => Promise<number | null>;
}

const KNOWLEDGE_BUDGET_RATIO = 0.35;
const MEMORY_FLOOR_RATIO = 0.3;
const ON_DEMAND_LOOKUP_CAP_TOKENS = 1_200;
const SESSION_LORE_PREF_CAP = 24;

const LOOKUP_REF_KIND_LABELS: Readonly<Record<RetrievedTraceRefKind, string>> =
  {
    lorebook: "世界书",
    memory: "相关记忆",
    past_turn: "早期对话",
  };

const REASON_LABELS: Readonly<Record<string, string>> = {
  constant: "常驻设定",
  pinned: "本会话常驻",
  keyword: "关键词命中",
  secondary: "次级关键词",
  regex: "规则命中",
  sticky: "持续生效",
  vector: "语义召回",
  recursive: "级联触发",
  budget_exceeded: "超出配额",
  truncated_to_budget: "按配额截断",
  disabled: "已停用",
  preset_block_disabled: "预设分段已停用",
  yielded_to_history: "已让位于历史",
  partially_yielded_to_history: "部分让位于历史",
  windowed_to_budget: "已按窗口裁减",
  slid_out_of_window: "已滑出近期窗口",
};

const TIER_LABELS: Readonly<Record<PromptInspectorSection["tier"], string>> = {
  core: "核心设定",
  knowledge: "知识注入",
  history: "历史消息",
  tail: "后置指令",
};

const CONTEXT_TAB_OPTIONS = [
  { value: "params", label: "采样与检索", testId: "context-tab-params" },
  { value: "budget", label: "预算与词条", testId: "context-tab-budget" },
  { value: "preview", label: "命中与预览", testId: "context-tab-preview" },
] as const;

function formatDefaultThinkingSummary(prefs: DefaultThinkingPrefs): string {
  const parts: string[] = [];
  if (prefs.reasoningEffort !== undefined) {
    parts.push(`推理深度 ${REASONING_EFFORT_LABELS[prefs.reasoningEffort]}`);
  }
  if (prefs.thinkingBudgetTokens !== undefined) {
    parts.push(
      prefs.thinkingBudgetTokens === 0
        ? "思考预算 关闭"
        : `思考预算 ${prefs.thinkingBudgetTokens.toLocaleString("en-US")}`,
    );
  }
  return parts.length > 0 ? parts.join(" · ") : "跟随模型默认";
}

type NumericParamKey =
  | "temperature"
  | "topP"
  | "maxTokens"
  | "contextBudgetTokens"
  | "thinkingBudgetTokens"
  | "presencePenalty"
  | "frequencyPenalty";

interface NumericFieldSpec {
  readonly key: NumericParamKey;
  readonly label: string;
  readonly hint: string;
  readonly placeholder: string;
  readonly min: number;
  readonly max: number;
  readonly integer: boolean;
  readonly decimals?: number;
}

const NUMERIC_FIELD_SPECS: readonly NumericFieldSpec[] = [
  {
    key: "temperature",
    label: "采样温度",
    hint: "0 – 2，越高文风越发散",
    placeholder: "留空使用默认",
    min: 0,
    max: 2,
    integer: false,
    decimals: 2,
  },
  {
    key: "topP",
    label: "核采样（Top-P）",
    hint: "0 – 1，候选词累计概率上限",
    placeholder: "留空使用默认",
    min: 0,
    max: 1,
    integer: false,
    decimals: 2,
  },
  {
    key: "maxTokens",
    label: "最大回复 Token",
    hint: `64 – 32,768（默认 ${DEFAULT_MAX_TOKENS.toLocaleString("en-US")}，部分内置模型按自身上限；长篇或带思考模型建议 8,192 – 16,384）`,
    placeholder: `默认 ${String(DEFAULT_MAX_TOKENS)}`,
    min: 64,
    max: 32_768,
    integer: true,
  },
  {
    key: "contextBudgetTokens",
    label: "上下文预算 Token",
    hint: `1,024 – 131,072（默认 ${DEFAULT_CONTEXT_BUDGET_TOKENS.toLocaleString("en-US")}）`,
    placeholder: `默认 ${String(DEFAULT_CONTEXT_BUDGET_TOKENS)}`,
    min: 1_024,
    max: 131_072,
    integer: true,
  },
  {
    key: "thinkingBudgetTokens",
    label: "思考预算 Token",
    hint: `0 – ${MAX_THINKING_BUDGET_TOKENS.toLocaleString("en-US")}（0 为关闭；留空跟随模型默认；仅支持档位的模型会自动折算为对应推理深度）`,
    placeholder: "留空跟随模型默认",
    min: 0,
    max: MAX_THINKING_BUDGET_TOKENS,
    integer: true,
  },
  {
    key: "presencePenalty",
    label: "存在惩罚",
    hint: "-2 – 2，鼓励引入新意象与话题（长篇建议 0.15 – 0.30；Anthropic 端点自动忽略）",
    placeholder: "留空使用默认",
    min: -2,
    max: 2,
    integer: false,
    decimals: 2,
  },
  {
    key: "frequencyPenalty",
    label: "频率惩罚",
    hint: "-2 – 2，抑制重复措辞与句尾（长篇建议 0.20 – 0.35；Anthropic 端点自动忽略）",
    placeholder: "留空使用默认",
    min: -2,
    max: 2,
    integer: false,
    decimals: 2,
  },
];

function clamp01(value: number): number {
  if (!Number.isFinite(value) || value <= 0) {
    return 0;
  }
  return value >= 1 ? 1 : value;
}

function formatNumber(value: number): string {
  return value.toLocaleString("en-US");
}

function formatSectionReason(reason: string | null): string | null {
  if (!reason) {
    return null;
  }
  const trimmed = reason.trim();
  if (trimmed.length === 0) {
    return null;
  }
  return REASON_LABELS[trimmed] ?? "已调整";
}

function isMemorySection(section: PromptInspectorSection): boolean {
  return section.id.startsWith("memory-") || section.id.startsWith("mem-");
}

function formatDraftNumber(value: number | undefined): string {
  return value === undefined ? "" : String(value);
}

interface PreviewSegment {
  readonly id: "static" | "dynamic" | "tail" | "full";
  readonly title: string;
  readonly subtitle: string;
  readonly content: string;
  readonly defaultOpen?: boolean;
}

function buildPreviewSegments(
  inspector: PromptInspectorPayload,
): PreviewSegment[] {
  const hasSplit =
    inspector.staticSystemPrefix !== undefined ||
    inspector.dynamicContext !== undefined ||
    inspector.postHistoryTail !== undefined;

  if (!hasSplit) {
    return [
      {
        id: "full",
        title: "编译后系统提示词",
        subtitle: "完整只读文本",
        content: inspector.compiledSystemPrompt,
        defaultOpen: true,
      },
    ];
  }

  return [
    {
      id: "static",
      title: "静态前缀",
      subtitle: "核心主指令、角色设定、扮演人设与常驻世界书",
      content: inspector.staticSystemPrefix ?? "",
      defaultOpen: false,
    },
    {
      id: "dynamic",
      title: "动态上下文",
      subtitle: "本轮召回记忆、动态世界书与前情摘要",
      content: inspector.dynamicContext ?? "",
      defaultOpen: true,
    },
    {
      id: "tail",
      title: "后置尾部",
      subtitle: "历史后置指令、防抢戏边界与单轮导演提示",
      content: inspector.postHistoryTail ?? "",
      defaultOpen: false,
    },
  ];
}

interface ParamsBaseline {
  readonly temperature: number | undefined;
  readonly topP: number | undefined;
  readonly maxTokens: number | undefined;
  readonly contextBudgetTokens: number | undefined;
  readonly thinkingBudgetTokens: number | undefined;
  readonly presencePenalty: number | undefined;
  readonly frequencyPenalty: number | undefined;
  readonly reasoningEffort: ReasoningEffort | undefined;
  readonly toolRetrievalArm: ToolRetrievalArm | undefined;
  readonly toolIncludeStKeywords: boolean;
  readonly memoryExtractionEnabled: boolean;
  readonly antiGodmodding: boolean;
  readonly directorsNote: string;
}

function toParamsBaseline(params: SessionSamplingParams): ParamsBaseline {
  return {
    temperature: params.temperature,
    topP: params.topP,
    maxTokens: params.maxTokens,
    contextBudgetTokens: params.contextBudgetTokens,
    thinkingBudgetTokens: params.thinkingBudgetTokens,
    presencePenalty: params.presencePenalty,
    frequencyPenalty: params.frequencyPenalty,
    reasoningEffort: params.reasoningEffort,
    toolRetrievalArm: params.toolRetrievalArm,
    toolIncludeStKeywords: params.toolIncludeStKeywords !== false,
    memoryExtractionEnabled: params.memoryExtractionEnabled !== false,
    antiGodmodding: params.antiGodmodding ?? true,
    directorsNote: params.directorsNote ?? "",
  };
}

function toNumericDrafts(
  baseline: ParamsBaseline,
): Record<NumericParamKey, string> {
  return {
    temperature: formatDraftNumber(baseline.temperature),
    topP: formatDraftNumber(baseline.topP),
    maxTokens: formatDraftNumber(baseline.maxTokens),
    contextBudgetTokens: formatDraftNumber(baseline.contextBudgetTokens),
    thinkingBudgetTokens: formatDraftNumber(baseline.thinkingBudgetTokens),
    presencePenalty: formatDraftNumber(baseline.presencePenalty),
    frequencyPenalty: formatDraftNumber(baseline.frequencyPenalty),
  };
}

const GENERAL_NUMERIC_FIELD_SPECS = NUMERIC_FIELD_SPECS.filter(
  (spec) => spec.key !== "thinkingBudgetTokens",
);
const THINKING_BUDGET_FIELD_SPEC = NUMERIC_FIELD_SPECS.find(
  (spec) => spec.key === "thinkingBudgetTokens",
)!;

interface ContextParamsFormBodyProps {
  readonly initialSession: SessionSummaryDto;
  readonly ancestry?: readonly MessageNodeDto[];
  readonly latestVersion: number;
  readonly externalVersionBump?: number | null;
  readonly hasBusyLorePrefs?: boolean;
  readonly onFlushPendingLorePrefs?: () => Promise<number | null>;
  readonly isStreaming: boolean;
  readonly onReloadLatest: () => Promise<unknown>;
  readonly onRequestHardReload: () => void;
  readonly onSavedSession: () => Promise<void>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

function ContextParamsFormBody({
  initialSession,
  ancestry,
  latestVersion,
  externalVersionBump,
  hasBusyLorePrefs = false,
  onFlushPendingLorePrefs,
  isStreaming,
  onReloadLatest,
  onRequestHardReload,
  onSavedSession,
  onRegisterDirtyGuard,
}: ContextParamsFormBodyProps) {
  const toast = useAppToast();
  const [baseline, setBaseline] = useState<ParamsBaseline>(() =>
    toParamsBaseline(initialSession.samplingParams),
  );
  const [expectedVersion, setExpectedVersion] = useState<number>(
    initialSession.version,
  );
  const [numericDrafts, setNumericDrafts] = useState<
    Record<NumericParamKey, string>
  >(() => toNumericDrafts(toParamsBaseline(initialSession.samplingParams)));
  const [reasoningEffort, setReasoningEffort] = useState<"" | ReasoningEffort>(
    () => initialSession.samplingParams.reasoningEffort ?? "",
  );
  const [toolRetrievalArm, setToolRetrievalArm] = useState<"" | ToolRetrievalArm>(
    () => initialSession.samplingParams.toolRetrievalArm ?? "",
  );
  const [toolIncludeStKeywords, setToolIncludeStKeywords] = useState<boolean>(
    () => initialSession.samplingParams.toolIncludeStKeywords !== false,
  );
  const [memoryExtractionEnabled, setMemoryExtractionEnabled] = useState<boolean>(
    () => initialSession.samplingParams.memoryExtractionEnabled !== false,
  );
  const [antiGodmodding, setAntiGodmodding] = useState<boolean>(
    () => initialSession.samplingParams.antiGodmodding ?? true,
  );
  const [directorsNote, setDirectorsNote] = useState<string>(
    () => initialSession.samplingParams.directorsNote ?? "",
  );
  const [isSaving, setIsSaving] = useState(false);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);
  const [defaultThinkingPrefs, setDefaultThinkingPrefs] =
    useState<DefaultThinkingPrefs>(() =>
      workspaceStorage.readDefaultThinkingPrefs(),
    );

  const thinkingOverhead = useMemo(() => {
    if (!ancestry || ancestry.length === 0) {
      return null;
    }
    const samples: ThinkingOverheadSample[] = [];
    for (const node of ancestry) {
      if (
        node.role !== "assistant" ||
        node.metadata.finishReason === "error" ||
        node.metadata.finishReason === "aborted"
      ) {
        continue;
      }
      const visibleText = node.content.trim();
      const thinkingChars = (node.metadata.thinking ?? "").trim().length;
      samples.push({
        visibleChars: visibleText.length,
        thinkingChars,
        reasoningTokens: node.metadata.reasoningTokens,
        completionTokens: node.metadata.completionTokens,
        visibleText,
      });
    }
    return summarizeThinkingOverhead(samples);
  }, [ancestry]);

  const parsedNumeric = useMemo(() => {
    const map = {} as Record<
      NumericParamKey,
      ReturnType<typeof parseNullableNumberPatch>
    >;
    for (const spec of NUMERIC_FIELD_SPECS) {
      map[spec.key] = parseNullableNumberPatch(numericDrafts[spec.key], {
        min: spec.min,
        max: spec.max,
        integer: spec.integer,
        ...(spec.decimals !== undefined ? { decimals: spec.decimals } : {}),
      });
    }
    return map;
  }, [numericDrafts]);

  const hasInvalidNumeric = useMemo(
    () => NUMERIC_FIELD_SPECS.some((spec) => !parsedNumeric[spec.key].valid),
    [parsedNumeric],
  );

  const directorsNoteTooLong = directorsNote.length > 2000;

  const { patch, isDirty } = useMemo(() => {
    const nextPatch: {
      temperature?: number | null;
      topP?: number | null;
      maxTokens?: number | null;
      contextBudgetTokens?: number | null;
      thinkingBudgetTokens?: number | null;
      presencePenalty?: number | null;
      frequencyPenalty?: number | null;
      reasoningEffort?: ReasoningEffort | null;
      toolRetrievalArm?: ToolRetrievalArm | null;
      toolIncludeStKeywords?: boolean | null;
      memoryExtractionEnabled?: boolean;
      antiGodmodding?: boolean;
      directorsNote?: string;
    } = {};
    let dirty = false;

    for (const spec of NUMERIC_FIELD_SPECS) {
      const key = spec.key;
      const baseVal = baseline[key];
      const rawDraft = numericDrafts[key];
      const parsed = parsedNumeric[key];
      if (!parsed.valid) {
        if (rawDraft !== formatDraftNumber(baseVal)) {
          dirty = true;
        }
        continue;
      }
      if (parsed.value === null) {
        if (baseVal !== undefined) {
          nextPatch[key] = null;
          dirty = true;
        }
      } else if (parsed.value !== undefined && parsed.value !== baseVal) {
        nextPatch[key] = parsed.value;
        dirty = true;
      }
    }

    const baseReasoning = baseline.reasoningEffort ?? "";
    if (reasoningEffort !== baseReasoning) {
      nextPatch.reasoningEffort =
        reasoningEffort === "" ? null : reasoningEffort;
      dirty = true;
    }

    const baseRetrievalArm = baseline.toolRetrievalArm ?? "";
    if (toolRetrievalArm !== baseRetrievalArm) {
      nextPatch.toolRetrievalArm =
        toolRetrievalArm === "" ? null : toolRetrievalArm;
      dirty = true;
    }

    if (toolIncludeStKeywords !== baseline.toolIncludeStKeywords) {
      nextPatch.toolIncludeStKeywords = toolIncludeStKeywords;
      dirty = true;
    }

    if (memoryExtractionEnabled !== baseline.memoryExtractionEnabled) {
      nextPatch.memoryExtractionEnabled = memoryExtractionEnabled;
      dirty = true;
    }

    if (antiGodmodding !== baseline.antiGodmodding) {
      nextPatch.antiGodmodding = antiGodmodding;
      dirty = true;
    }

    if (directorsNote !== baseline.directorsNote) {
      nextPatch.directorsNote = directorsNote;
      dirty = true;
    }

    return {
      patch: nextPatch as SessionSamplingParamsPatch,
      isDirty: dirty,
    };
  }, [
    antiGodmodding,
    baseline,
    directorsNote,
    memoryExtractionEnabled,
    numericDrafts,
    parsedNumeric,
    reasoningEffort,
    toolIncludeStKeywords,
    toolRetrievalArm,
  ]);

  // Keep expectedVersion in sync when form is clean and background refetch updates the session.
  useEffect(() => {
    if (!isDirty && !conflictMessage && latestVersion !== expectedVersion) {
      setExpectedVersion(latestVersion);
    }
  }, [conflictMessage, expectedVersion, isDirty, latestVersion]);

  // Derived version incorporates user-initiated pin/mute removals on this page with zero effect lag,
  // preserving dirty sampling drafts while preventing a false self-412 on subsequent save.
  const effectiveExpectedVersion =
    !conflictMessage &&
    externalVersionBump !== null &&
    externalVersionBump !== undefined &&
    externalVersionBump > expectedVersion
      ? externalVersionBump
      : expectedVersion;

  const canSave = !hasInvalidNumeric && !directorsNoteTooLong && !hasBusyLorePrefs;
  const saveDisabledReason = hasBusyLorePrefs
    ? "正在保存词条偏好…"
    : hasInvalidNumeric || directorsNoteTooLong
      ? "请先修正无效的参数输入"
      : undefined;

  const handleDiscard = useCallback(() => {
    setNumericDrafts(toNumericDrafts(baseline));
    setReasoningEffort(baseline.reasoningEffort ?? "");
    setToolRetrievalArm(baseline.toolRetrievalArm ?? "");
    setToolIncludeStKeywords(baseline.toolIncludeStKeywords);
    setMemoryExtractionEnabled(baseline.memoryExtractionEnabled);
    setAntiGodmodding(baseline.antiGodmodding);
    setDirectorsNote(baseline.directorsNote);
    setConflictMessage(null);
  }, [baseline]);

  const isSavingRef = useRef(false);
  const handleSave = useCallback(async (): Promise<boolean> => {
    if (isSavingRef.current) {
      return false;
    }
    if (!isDirty) {
      return true;
    }
    if (hasInvalidNumeric || directorsNoteTooLong) {
      toast.error("请先修正无效的参数输入。");
      return false;
    }
    isSavingRef.current = true;
    setIsSaving(true);
    try {
      const flushedVersion = onFlushPendingLorePrefs
        ? await onFlushPendingLorePrefs()
        : null;
      const resolvedExpectedVersion =
        !conflictMessage &&
        typeof flushedVersion === "number" &&
        flushedVersion > effectiveExpectedVersion
          ? flushedVersion
          : effectiveExpectedVersion;
      const res = await apiClient.api.sessions[":id"].$patch({
        param: { id: initialSession.id },
        json: {
          samplingParams: patch,
          expectedVersion: resolvedExpectedVersion,
        },
      });
      const updated = await readApiJson<SessionSummaryDto>(res);
      const nextBaseline = toParamsBaseline(updated.samplingParams);
      setBaseline(nextBaseline);
      setNumericDrafts(toNumericDrafts(nextBaseline));
      setReasoningEffort(nextBaseline.reasoningEffort ?? "");
      setToolRetrievalArm(nextBaseline.toolRetrievalArm ?? "");
      setToolIncludeStKeywords(nextBaseline.toolIncludeStKeywords);
      setMemoryExtractionEnabled(nextBaseline.memoryExtractionEnabled);
      setAntiGodmodding(nextBaseline.antiGodmodding);
      setDirectorsNote(nextBaseline.directorsNote);
      setExpectedVersion(updated.version);
      setConflictMessage(null);
      await onSavedSession();
      toast.success("已保存当前会话采样参数");
      return true;
    } catch (err) {
      if (
        err instanceof ApiHttpError &&
        (err.status === 409 || err.code === "SESSION_STREAM_ACTIVE")
      ) {
        toast.error("当前对话正在生成回复，请等待完成后再保存参数。");
        return false;
      }
      if (isConflictError(err)) {
        setConflictMessage(
          "该会话已在别处更新，请刷新最新内容或保留本地草稿后重新保存。",
        );
        void onReloadLatest();
        return false;
      }
      toast.error(
        err instanceof Error && err.message.trim().length > 0
          ? err.message
          : "保存会话参数失败",
      );
      return false;
    } finally {
      isSavingRef.current = false;
      setIsSaving(false);
    }
  }, [
    conflictMessage,
    directorsNoteTooLong,
    effectiveExpectedVersion,
    hasInvalidNumeric,
    initialSession.id,
    isDirty,
    onFlushPendingLorePrefs,
    onReloadLatest,
    onSavedSession,
    patch,
    toast,
  ]);

  const handleSaveRef = useRef(handleSave);
  handleSaveRef.current = handleSave;
  const handleDiscardRef = useRef(handleDiscard);
  handleDiscardRef.current = handleDiscard;
  const isDirtyRef = useRef(isDirty);
  isDirtyRef.current = isDirty;

  useEffect(() => {
    onRegisterDirtyGuard({
      label: "上下文与参数",
      isDirty: () => isDirtyRef.current,
      isSaving: () => isSavingRef.current,
      save: () => handleSaveRef.current(),
      discard: () => handleDiscardRef.current(),
    });
    return () => {
      onRegisterDirtyGuard(null);
    };
  }, [onRegisterDirtyGuard]);

  const hasAnyOverride = useMemo(
    () =>
      NUMERIC_FIELD_SPECS.some(
        (spec) => numericDrafts[spec.key].trim().length > 0,
      ) ||
      reasoningEffort !== "" ||
      toolRetrievalArm !== "",
    [numericDrafts, reasoningEffort, toolRetrievalArm],
  );

  const handleClearAllOverrides = () => {
    setNumericDrafts({
      temperature: "",
      topP: "",
      maxTokens: "",
      contextBudgetTokens: "",
      thinkingBudgetTokens: "",
      presencePenalty: "",
      frequencyPenalty: "",
    });
    setReasoningEffort("");
    setToolRetrievalArm("");
    setToolIncludeStKeywords(true);
  };

  const hasSavedDefaultThinking =
    defaultThinkingPrefs.reasoningEffort !== undefined ||
    defaultThinkingPrefs.thinkingBudgetTokens !== undefined;
  const thinkingBudgetParsed = parsedNumeric.thinkingBudgetTokens;

  const handleSaveDefaultThinkingPrefs = () => {
    if (!thinkingBudgetParsed.valid) {
      toast.error("请先修正无效的思考预算后再设为默认。");
      return;
    }
    const nextPrefs: DefaultThinkingPrefs = {
      ...(reasoningEffort !== "" ? { reasoningEffort } : {}),
      ...(typeof thinkingBudgetParsed.value === "number"
        ? { thinkingBudgetTokens: thinkingBudgetParsed.value }
        : {}),
    };
    workspaceStorage.writeDefaultThinkingPrefs(nextPrefs);
    setDefaultThinkingPrefs(nextPrefs);
    if (
      nextPrefs.reasoningEffort === undefined &&
      nextPrefs.thinkingBudgetTokens === undefined
    ) {
      toast.success("已恢复新对话默认思考设置");
    } else {
      toast.success("已设为新对话默认思考设置");
    }
  };

  const handleClearDefaultThinkingPrefs = () => {
    workspaceStorage.writeDefaultThinkingPrefs({});
    setDefaultThinkingPrefs({});
    toast.success("已清除新对话默认思考设置");
  };

  const renderNumericField = (spec: NumericFieldSpec) => {
    const draft = numericDrafts[spec.key];
    const parsed = parsedNumeric[spec.key];
    const inputId = `context-param-${spec.key}`;
    const isOverridden = draft.trim().length > 0;
    const showError = !parsed.valid && draft.trim().length > 0;

    return (
      <div key={spec.key} className="space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <label
            htmlFor={inputId}
            className="text-oa-ctl font-medium text-[var(--oa-ink-2)]"
          >
            {spec.label}
          </label>
          {isOverridden ? (
            <button
              type="button"
              onClick={() => {
                setNumericDrafts((prev) => ({
                  ...prev,
                  [spec.key]: "",
                }));
              }}
              className="text-oa-micro text-[var(--oa-ink-3)] transition-colors duration-[120ms] hover:text-[var(--oa-ink-1)]"
              aria-label={`清除${spec.label}覆盖`}
            >
              恢复默认
            </button>
          ) : (
            <span className="text-oa-micro text-[var(--oa-ink-4)]">默认</span>
          )}
        </div>
        <OaInput
          id={inputId}
          data-testid={`param-input-${spec.key}`}
          type="text"
          inputMode={spec.integer ? "numeric" : "decimal"}
          value={draft}
          placeholder={spec.placeholder}
          aria-invalid={showError || undefined}
          onChange={(e) => {
            const val = e.target.value;
            setNumericDrafts((prev) => ({
              ...prev,
              [spec.key]: val,
            }));
          }}
          onBlur={() => {
            if (
              parsed.valid &&
              parsed.value !== null &&
              parsed.value !== undefined
            ) {
              const normalized = String(parsed.value);
              if (normalized !== draft) {
                setNumericDrafts((prev) => ({
                  ...prev,
                  [spec.key]: normalized,
                }));
              }
            }
          }}
          className="font-mono tabular-nums"
        />
        <p
          className={`text-oa-micro ${
            showError ? "text-[var(--oa-warn)]" : "text-[var(--oa-ink-3)]"
          }`}
        >
          {showError
            ? parsed.halfInput
              ? "请继续输入完整数字，或清空以恢复默认"
              : `请输入 ${String(spec.min)} – ${String(spec.max)} 之间的有效数字`
            : spec.hint}
        </p>
      </div>
    );
  };

  return (
    <section
      aria-labelledby="context-params-heading"
      data-testid="context-sampling-section"
      className="space-y-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <h2
              id="context-params-heading"
              className="text-oa-lead font-medium text-[var(--oa-ink-1)]"
            >
              单会话采样参数覆盖
            </h2>
            {isStreaming ? (
              <OaBadge tone="cyan">正在生成 · 结束后可保存</OaBadge>
            ) : null}
          </div>
          <p className="text-oa-meta text-[var(--oa-ink-3)]">
            仅作用于当前对话；清空任意数字或选项将清除已保存的覆盖并恢复全局默认。
          </p>
        </div>

        {hasAnyOverride ? (
          <OaButton
            variant="ghost"
            size="sm"
            onClick={handleClearAllOverrides}
            data-testid="context-clear-overrides"
          >
            <RotateCcw className="size-3.5" aria-hidden="true" />
            <span>全部恢复默认</span>
          </OaButton>
        ) : null}
      </div>

      <div className="grid grid-cols-1 gap-x-5 gap-y-4 sm:grid-cols-2 lg:grid-cols-3">
        {GENERAL_NUMERIC_FIELD_SPECS.map(renderNumericField)}
      </div>

      <div className="space-y-3 border-t border-[var(--oa-line-soft)] pt-4">
        <div className="grid grid-cols-1 gap-x-5 gap-y-4 sm:grid-cols-2">
          <div className="space-y-1.5">
            <label
              htmlFor="context-param-reasoningEffort"
              className="block text-oa-ctl font-medium text-[var(--oa-ink-2)]"
            >
              推理深度
            </label>
            <OaSelect
              id="context-param-reasoningEffort"
              testId="param-select-reasoningEffort"
              ariaLabel="推理深度"
              value={reasoningEffort}
              options={REASONING_EFFORT_SELECT_OPTIONS}
              onValueChange={(nextVal) => {
                setReasoningEffort(nextVal as "" | ReasoningEffort);
              }}
            />
            <p className="text-oa-micro text-[var(--oa-ink-3)]">
              适用于支持思考链深度的模型端点；如响应偏慢可设为「低」或「关闭」。
            </p>
          </div>

          {renderNumericField(THINKING_BUDGET_FIELD_SPEC)}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-oa-micro text-[var(--oa-ink-3)]">
          <span className="tabular-nums">
            新对话默认：{formatDefaultThinkingSummary(defaultThinkingPrefs)}
          </span>
          <div className="flex items-center gap-2">
            {hasSavedDefaultThinking ? (
              <button
                type="button"
                data-testid="clear-default-thinking-prefs"
                onClick={handleClearDefaultThinkingPrefs}
                className="text-oa-micro text-[var(--oa-ink-3)] transition-colors duration-[120ms] hover:text-[var(--oa-ink-1)]"
              >
                清除默认
              </button>
            ) : null}
            <ActionTooltip
              type="button"
              disabled={!thinkingBudgetParsed.valid}
              tooltip="保存当前推理深度与思考预算，供之后新建的对话自动继承"
              disabledReason="请先修正无效的思考预算"
              data-testid="save-default-thinking-prefs"
              onClick={handleSaveDefaultThinkingPrefs}
              className="inline-flex shrink-0 items-center rounded-[var(--oa-r-ctl)] px-2.5 py-1 text-oa-micro text-[var(--oa-ink-2)] transition-[background-color,color] duration-[120ms] ease-[var(--motion-ease-default)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-45"
            >
              <span>设为新对话默认</span>
            </ActionTooltip>
          </div>
        </div>

        {thinkingOverhead?.isSustainedHigh &&
        thinkingOverhead.ratio !== null ? (
          <div
            data-testid="thinking-overhead-hint"
            className="border-l-[1.5px] border-[var(--oa-gold-line)] bg-[var(--oa-fill-soft)] px-3.5 py-2 text-oa-meta text-[var(--oa-ink-2)]"
          >
            近期{" "}
            <span className="font-mono tabular-nums text-[var(--oa-gold)]">
              {String(thinkingOverhead.sampledTurns)}
            </span>{" "}
            轮回复的
            {thinkingOverhead.tier === "exact"
              ? "思考消耗为正文的 "
              : "思考长度约为正文的 "}
            <span className="font-mono tabular-nums text-[var(--oa-gold)]">
              {thinkingOverhead.tier === "estimated_hidden" ? "~" : ""}
              {thinkingOverhead.ratio.toFixed(1)}×
            </span>
            ，如响应偏慢，可调低推理深度或设置思考预算上限。
          </div>
        ) : null}
      </div>

      <div className="space-y-1.5">
        <label
          htmlFor="context-param-toolRetrievalArm"
          className="block text-oa-ctl font-medium text-[var(--oa-ink-2)]"
        >
          {TOOL_RETRIEVAL_ARM_TITLE}
        </label>
        <OaSelect
          id="context-param-toolRetrievalArm"
          testId="param-select-toolRetrievalArm"
          ariaLabel={TOOL_RETRIEVAL_ARM_TITLE}
          value={toolRetrievalArm}
          options={TOOL_RETRIEVAL_ARM_OPTIONS}
          onValueChange={(nextVal) => {
            setToolRetrievalArm(nextVal as "" | ToolRetrievalArm);
          }}
        />
        <p className="text-oa-micro text-[var(--oa-ink-3)]">
          {TOOL_RETRIEVAL_ARM_HINT}
        </p>
      </div>

      {toolRetrievalArm !== "" && toolRetrievalArm !== "st_keyword" ? (
        <div className="flex items-center justify-between gap-4 rounded-[var(--oa-r-panel)] bg-[var(--oa-fill-soft)] px-4 py-3">
          <div className="space-y-0.5">
            <span className="block text-oa-body font-medium text-[var(--oa-ink-1)]">
              {TOOL_INCLUDE_ST_KEYWORDS_TITLE}
            </span>
            <span className="block text-oa-meta text-[var(--oa-ink-3)]">
              {TOOL_INCLUDE_ST_KEYWORDS_HINT}
            </span>
          </div>
          <OaSwitch
            testId="param-switch-toolIncludeStKeywords"
            checked={toolIncludeStKeywords}
            onCheckedChange={setToolIncludeStKeywords}
            ariaLabel={TOOL_INCLUDE_ST_KEYWORDS_TITLE}
          />
        </div>
      ) : null}

      <div className="flex items-center justify-between gap-4 rounded-[var(--oa-r-panel)] bg-[var(--oa-fill-soft)] px-4 py-3">
        <div className="space-y-0.5">
          <span className="block text-oa-body font-medium text-[var(--oa-ink-1)]">
            {MEMORY_EXTRACTION_SWITCH_TITLE}
          </span>
          <span className="block text-oa-meta text-[var(--oa-ink-3)]">
            {MEMORY_EXTRACTION_SWITCH_HINT}
          </span>
        </div>
        <OaSwitch
          testId="param-switch-memoryExtraction"
          checked={memoryExtractionEnabled}
          onCheckedChange={setMemoryExtractionEnabled}
          ariaLabel={MEMORY_EXTRACTION_SWITCH_TITLE}
        />
      </div>

      <div className="flex items-center justify-between gap-4 rounded-[var(--oa-r-panel)] bg-[var(--oa-fill-soft)] px-4 py-3">
        <div className="space-y-0.5">
          <span className="block text-oa-body font-medium text-[var(--oa-ink-1)]">
            防抢戏边界
          </span>
          <span className="block text-oa-meta text-[var(--oa-ink-3)]">
            提醒角色不要代写你的台词、动作或内心独白。
          </span>
        </div>
        <OaSwitch
          checked={antiGodmodding}
          onCheckedChange={setAntiGodmodding}
          ariaLabel="防抢戏边界"
        />
      </div>

      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <label
            htmlFor="context-param-directorsNote"
            className="text-oa-ctl font-medium text-[var(--oa-ink-2)]"
          >
            常驻导演备注
          </label>
          <span
            className={`font-mono text-oa-micro tabular-nums ${
              directorsNoteTooLong
                ? "text-[var(--oa-danger)]"
                : "text-[var(--oa-ink-3)]"
            }`}
          >
            {String(directorsNote.length)} / 2000
          </span>
        </div>
        <OaTextarea
          id="context-param-directorsNote"
          data-testid="param-textarea-directorsNote"
          rows={3}
          maxLength={2000}
          value={directorsNote}
          onChange={(e) => {
            setDirectorsNote(e.target.value);
          }}
          placeholder="为本段对话附加长期有效的叙事基调、节奏或氛围提示（留空则不注入）…"
        />
      </div>

      <DirtySaveBar
        isDirty={isDirty}
        isSaving={isSaving}
        canSave={canSave}
        saveDisabledReason={saveDisabledReason}
        onDiscard={handleDiscard}
        onSave={async () => {
          await handleSave();
        }}
        conflictMessage={conflictMessage}
        onReloadLatest={onRequestHardReload}
        onKeepLocalDraft={() => {
          setExpectedVersion(latestVersion);
          setConflictMessage(null);
        }}
      />
    </section>
  );
}

export function ContextParamsView({
  activeTab,
  onTabChange,
  sessionId,
  session,
  ancestry,
  lorebooks,
  busyLoreEntryIds,
  lastTurnRetrievedTrace,
  isStreaming,
  onBackToChat,
  onReloadLatest,
  onRegisterDirtyGuard,
  onRemovePinnedLore,
  onRemoveMutedLore,
}: ContextParamsViewProps) {
  const queryClient = useQueryClient();
  const toast = useAppToast();
  const [internalTab, setInternalTab] = useState<ContextSubTab>("params");
  const currentTab: ContextSubTab = activeTab ?? internalTab;
  const hasTabSwitched = useHasTabSwitched(currentTab);
  const handleTabChange = (next: ContextSubTab) => {
    setInternalTab(next);
    onTabChange?.(next);
  };
  const [reloadNonce, setReloadNonce] = useState(0);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [externalVersionBump, setExternalVersionBump] = useState<{
    readonly sessionId: string;
    readonly version: number;
  } | null>(null);
  const latestBumpedVersionRef = useRef<{
    readonly sessionId: string;
    readonly version: number;
  } | null>(null);
  const pendingLoreRemovesRef = useRef<Set<Promise<number | null>>>(new Set());
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  // Ensure dirty guard clears when switching into empty state without an active session.
  useEffect(() => {
    if (!session) {
      onRegisterDirtyGuard(null);
    }
  }, [onRegisterDirtyGuard, session]);

  const inspectorQuery = useQuery<PromptInspectorPayload>({
    queryKey: queryKeys.promptInspector(sessionId, ""),
    enabled: Boolean(sessionId),
    placeholderData: keepPreviousData,
    queryFn: async () => {
      if (!sessionId) {
        throw new Error("缺少当前对话标识");
      }
      const res = await apiClient.api.sessions[":id"]["prompt-inspector"].$get({
        param: { id: sessionId },
      });
      return readApiJson<PromptInspectorPayload>(res);
    },
  });

  const inspector =
    sessionId && inspectorQuery.data?.sessionId === sessionId
      ? inspectorQuery.data
      : undefined;

  const isInitialLoading =
    Boolean(sessionId) && !inspector && inspectorQuery.isPending;
  const isError = Boolean(sessionId) && !inspector && inspectorQuery.isError;

  const breakdown = useMemo(() => {
    if (!inspector) {
      return null;
    }
    const loreSections: PromptInspectorSection[] = [];
    const memorySections: PromptInspectorSection[] = [];
    const otherSections: PromptInspectorSection[] = [];

    let coreTokens = 0;
    let tailTokens = 0;
    let historyTokens = 0;
    let loreTokens = 0;
    let memoryTokens = 0;
    let lookupSectionTokens = 0;

    for (const sec of inspector.sections) {
      if (sec.id === "reference-dossier") {
        if (sec.included) {
          lookupSectionTokens += sec.tokens;
        }
        continue;
      }
      if (sec.tier === "knowledge") {
        if (isMemorySection(sec)) {
          memorySections.push(sec);
          if (sec.included) {
            memoryTokens += sec.tokens;
          }
        } else {
          loreSections.push(sec);
          if (sec.included) {
            loreTokens += sec.tokens;
          }
        }
      } else {
        otherSections.push(sec);
        if (sec.included) {
          if (sec.tier === "core") {
            coreTokens += sec.tokens;
          } else if (sec.tier === "tail") {
            tailTokens += sec.tokens;
          } else {
            historyTokens += sec.tokens;
          }
        }
      }
    }

    const lookupTokens = inspector.dossierTokens ?? lookupSectionTokens;
    const lookupRefs = inspector.dossierRefs ?? [];
    const lookupRatio = clamp01(lookupTokens / ON_DEMAND_LOOKUP_CAP_TOKENS);

    const budget = Math.max(1, inspector.budgetTokens);
    const knowledgeCap = Math.max(
      1,
      Math.floor(budget * KNOWLEDGE_BUDGET_RATIO),
    );
    const memoryFloor = Math.floor(knowledgeCap * MEMORY_FLOOR_RATIO);
    const loreFloor = Math.max(0, knowledgeCap - memoryFloor);

    const usedRatio = clamp01(inspector.usedTokens / budget);
    const coreRatio = clamp01((coreTokens + tailTokens) / budget);
    const corePlusMemRatio = clamp01(
      (coreTokens + tailTokens + memoryTokens) / budget,
    );
    const corePlusKnowledgeRatio = clamp01(
      (coreTokens + tailTokens + memoryTokens + loreTokens) / budget,
    );

    const knowledgeMemoryRatio = clamp01(memoryTokens / knowledgeCap);
    const knowledgeCombinedRatio = clamp01(
      (memoryTokens + loreTokens) / knowledgeCap,
    );

    return {
      loreSections,
      memorySections,
      otherSections,
      coreTokens,
      tailTokens,
      historyTokens,
      loreTokens,
      memoryTokens,
      lookupTokens,
      lookupRefs,
      lookupRatio,
      knowledgeCap,
      memoryFloor,
      loreFloor,
      memorySpilled: memoryTokens > memoryFloor,
      loreSpilled: loreTokens > loreFloor,
      usedRatio,
      coreRatio,
      corePlusMemRatio,
      corePlusKnowledgeRatio,
      knowledgeMemoryRatio,
      knowledgeCombinedRatio,
      usedPct: Math.round(usedRatio * 100),
    };
  }, [inspector]);

  const pinnedLoreIds = useMemo(
    () =>
      session?.samplingParams.pinnedLoreEntryIds ??
      inspector?.pinnedLorebookIds ??
      [],
    [inspector?.pinnedLorebookIds, session?.samplingParams.pinnedLoreEntryIds],
  );

  const mutedLoreIds = useMemo(
    () =>
      session?.samplingParams.mutedLoreEntryIds ??
      inspector?.mutedLorebookIds ??
      [],
    [inspector?.mutedLorebookIds, session?.samplingParams.mutedLoreEntryIds],
  );

  const loreEntryMetaById = useMemo(() => {
    const map = new Map<
      string,
      { readonly title: string; readonly bookName?: string }
    >();
    if (lorebooks) {
      for (const book of lorebooks) {
        for (const entry of book.entries) {
          const title =
            entry.name.trim() || entry.keys[0]?.trim() || "未命名词条";
          map.set(entry.id, { title, bookName: book.name });
        }
      }
    }
    if (inspector?.dossierRefs) {
      for (const ref of inspector.dossierRefs) {
        if (ref.kind === "lorebook" && !map.has(ref.id) && ref.title.trim()) {
          map.set(ref.id, { title: ref.title.trim() });
        }
      }
    }
    if (lastTurnRetrievedTrace) {
      for (const step of lastTurnRetrievedTrace) {
        for (const ref of step.refs) {
          if (ref.kind === "lorebook" && !map.has(ref.id) && ref.title.trim()) {
            map.set(ref.id, { title: ref.title.trim() });
          }
        }
      }
    }
    return map;
  }, [inspector?.dossierRefs, lastTurnRetrievedTrace, lorebooks]);

  const lastTurnLookupRefCount = useMemo(() => {
    if (!lastTurnRetrievedTrace || lastTurnRetrievedTrace.length === 0) {
      return 0;
    }
    const seen = new Set<string>();
    for (const step of lastTurnRetrievedTrace) {
      for (const ref of step.refs) {
        seen.add(`${ref.kind}:${ref.id}`);
      }
    }
    return seen.size;
  }, [lastTurnRetrievedTrace]);

  const handleRemoveLorePref = useCallback(
    async (kind: "pin" | "mute", entryId: string) => {
      const handler = kind === "pin" ? onRemovePinnedLore : onRemoveMutedLore;
      if (!handler || !sessionId) {
        return;
      }
      const targetSessionId = sessionId;
      const pending = Promise.resolve(handler(entryId));
      pendingLoreRemovesRef.current.add(pending);
      try {
        const nextVersion = await pending;
        if (typeof nextVersion === "number") {
          const prevRef = latestBumpedVersionRef.current;
          if (
            !prevRef ||
            prevRef.sessionId !== targetSessionId ||
            prevRef.version < nextVersion
          ) {
            latestBumpedVersionRef.current = {
              sessionId: targetSessionId,
              version: nextVersion,
            };
          }
          setExternalVersionBump((prev) =>
            prev &&
            prev.sessionId === targetSessionId &&
            prev.version >= nextVersion
              ? prev
              : { sessionId: targetSessionId, version: nextVersion },
          );
        }
      } finally {
        pendingLoreRemovesRef.current.delete(pending);
      }
    },
    [onRemoveMutedLore, onRemovePinnedLore, sessionId],
  );

  const flushPendingLoreRemoves = useCallback(async (): Promise<
    number | null
  > => {
    while (pendingLoreRemovesRef.current.size > 0) {
      await Promise.allSettled(Array.from(pendingLoreRemovesRef.current));
    }
    const bumped = latestBumpedVersionRef.current;
    return sessionId && bumped && bumped.sessionId === sessionId
      ? bumped.version
      : null;
  }, [sessionId]);

  const previewSegments = useMemo(
    () => (inspector ? buildPreviewSegments(inspector) : []),
    [inspector],
  );

  const handleCopySegment = useCallback(
    async (segment: PreviewSegment) => {
      if (segment.content.length === 0) {
        toast.info(`「${segment.title}」当前为空`);
        return;
      }
      const ok = await copyTextWithFallback(segment.content);
      if (ok) {
        setCopiedId(segment.id);
        if (copyTimerRef.current !== null) {
          window.clearTimeout(copyTimerRef.current);
        }
        copyTimerRef.current = window.setTimeout(() => {
          setCopiedId(null);
        }, 1600);
        toast.success(`已复制「${segment.title}」`);
      } else {
        toast.error("复制失败，请手动选中文本复制");
      }
    },
    [toast],
  );

  const handleSavedSession = useCallback(async () => {
    if (!sessionId) {
      return;
    }
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: queryKeys.bootstrap() }),
      queryClient.invalidateQueries({
        queryKey: queryKeys.sessionDetail(sessionId),
      }),
      queryClient.invalidateQueries({
        queryKey: queryKeys.promptInspectorSession(sessionId),
      }),
    ]);
  }, [queryClient, sessionId]);

  const handleRequestHardReload = useCallback(() => {
    setExternalVersionBump(null);
    void onReloadLatest().finally(() => {
      setReloadNonce((prev) => prev + 1);
    });
    if (sessionId) {
      void inspectorQuery.refetch();
    }
  }, [inspectorQuery, onReloadLatest, sessionId]);

  return (
    <div
      data-testid="context-params-view"
      className="oa-stage-enter flex h-full min-h-0 flex-col bg-[var(--oa-canvas)]"
    >
      <StageHeader
        left={
          <>
            <OaButton
              variant="ghost"
              size="sm"
              onClick={onBackToChat}
              className="px-2"
            >
              <ArrowLeft className="size-4" aria-hidden="true" />
              <span className="hidden sm:inline">返回对话</span>
            </OaButton>
            <div className="min-w-0">
              <h1 className="truncate font-medium text-oa-title tracking-[-0.015em] text-[var(--oa-ink-1)]">
                上下文与参数
              </h1>
              {session ? (
                <p className="truncate text-oa-meta text-[var(--oa-ink-3)]">
                  {session.title}
                </p>
              ) : null}
            </div>
          </>
        }
        center={
          sessionId ? (
            <SegmentedControl
              ariaLabel="上下文与参数分区"
              value={currentTab}
              options={CONTEXT_TAB_OPTIONS}
              onChange={handleTabChange}
              compact
            />
          ) : undefined
        }
        hideRight={currentTab === "params"}
        right={
          sessionId ? (
            <OaButton
              variant="secondary"
              size="sm"
              disabled={inspectorQuery.isFetching}
              onClick={() => {
                void inspectorQuery.refetch();
              }}
              data-testid="context-refresh-preview"
            >
              <RefreshCw
                className={`size-3.5 ${
                  inspectorQuery.isFetching ? "animate-spin" : ""
                }`}
                aria-hidden="true"
              />
              <span>刷新预览</span>
            </OaButton>
          ) : null
        }
      />

      <div className="min-h-0 flex-1 overflow-y-auto px-5 pb-28 sm:px-8">
        <div className="oa-optical-col oa-col space-y-8 pt-2">
          {!sessionId ? (
            <div className="flex flex-col items-center justify-center py-20 text-center">
              <CassiniArcs className="mb-5 text-[var(--oa-ink-4)]" />
              <p className="text-oa-lead font-medium text-[var(--oa-ink-2)]">
                尚未选定对话
              </p>
              <p className="mt-1.5 max-w-sm text-oa-note text-[var(--oa-ink-3)]">
                请先在左侧选择或发起一段对话，再查看本轮上下文预算分配与单会话采样覆盖。
              </p>
              <OaButton
                variant="secondary"
                size="md"
                onClick={onBackToChat}
                className="mt-5"
              >
                返回对话
              </OaButton>
            </div>
          ) : (
            <>
              {/* Budget & Dual-Pool Allocation + Session Lore Preferences */}
              <div
                data-testid="context-tab-pane-budget"
                className={
                  currentTab === "budget"
                    ? `${hasTabSwitched ? "oa-stage-enter " : ""}space-y-8`
                    : "hidden"
                }
              >
              <section
                aria-labelledby="context-budget-heading"
                className="space-y-5"
              >
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h2
                    id="context-budget-heading"
                    className="text-oa-lead font-medium text-[var(--oa-ink-1)]"
                  >
                    上下文预算分配
                  </h2>
                  {inspector ? (
                    <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-3)]">
                      估算校准 ×{inspector.calibrationFactor.toFixed(2)}
                    </span>
                  ) : null}
                </div>

                {isInitialLoading ? (
                  <div className="space-y-3 py-2">
                    <DelayedSkeleton className="h-3 w-48" />
                    <DelayedSkeleton className="h-2.5 w-full rounded-full" />
                    <DelayedSkeleton className="h-16 w-full rounded-[var(--oa-r-panel)]" />
                  </div>
                ) : isError ? (
                  <div
                    role="alert"
                    className="flex flex-wrap items-center justify-between gap-3 rounded-[var(--oa-r-panel)] border border-[var(--oa-danger-line)] bg-[var(--oa-danger-soft)] px-4 py-3 text-oa-body text-[var(--oa-danger)]"
                  >
                    <span>
                      {inspectorQuery.error instanceof Error
                        ? inspectorQuery.error.message
                        : "无法加载上下文编译预览。"}
                    </span>
                    <OaButton
                      variant="secondary"
                      size="sm"
                      onClick={() => {
                        void inspectorQuery.refetch();
                      }}
                    >
                      重试
                    </OaButton>
                  </div>
                ) : inspector && breakdown ? (
                  <div className="space-y-5">
                    {/* Total Budget Bar */}
                    <div className="space-y-2.5">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <div className="flex flex-wrap items-baseline gap-2">
                          <span className="font-mono text-oa-title font-medium tabular-nums text-[var(--oa-ink-1)]">
                            {formatNumber(inspector.usedTokens)}
                          </span>
                          <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-3)]">
                            / {formatNumber(inspector.budgetTokens)} Token（
                            {String(breakdown.usedPct)}%）
                          </span>
                        </div>
                        <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-2)]">
                          剩余 {formatNumber(inspector.remainingTokens)} Token
                        </span>
                      </div>

                      <div
                        data-testid="total-budget-bar"
                        role="meter"
                        aria-label="总上下文预算占用"
                        aria-valuemin={0}
                        aria-valuemax={inspector.budgetTokens}
                        aria-valuenow={inspector.usedTokens}
                        className="relative h-2.5 w-full overflow-hidden rounded-full bg-[var(--oa-fill)]"
                      >
                        <div
                          data-testid="total-budget-fill"
                          className="absolute inset-0 origin-left bg-[var(--oa-ink-3)] transition-[transform] duration-[220ms] ease-[var(--motion-ease-default)]"
                          style={{
                            transform: `scaleX(${String(breakdown.usedRatio)})`,
                            transformOrigin: "left center",
                          }}
                        />
                        <div
                          className="absolute inset-0 origin-left bg-[var(--oa-gold)] transition-[transform] duration-[220ms] ease-[var(--motion-ease-default)]"
                          style={{
                            transform: `scaleX(${String(breakdown.corePlusKnowledgeRatio)})`,
                            transformOrigin: "left center",
                          }}
                        />
                        <div
                          className="absolute inset-0 origin-left bg-[var(--oa-cyan)] transition-[transform] duration-[220ms] ease-[var(--motion-ease-default)]"
                          style={{
                            transform: `scaleX(${String(breakdown.corePlusMemRatio)})`,
                            transformOrigin: "left center",
                          }}
                        />
                        <div
                          className="absolute inset-0 origin-left bg-[var(--oa-ink-2)] transition-[transform] duration-[220ms] ease-[var(--motion-ease-default)]"
                          style={{
                            transform: `scaleX(${String(breakdown.coreRatio)})`,
                            transformOrigin: "left center",
                          }}
                        />
                      </div>

                      <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-oa-meta text-[var(--oa-ink-3)]">
                        <span className="inline-flex items-center gap-1.5">
                          <span
                            aria-hidden="true"
                            className="size-2 rounded-full bg-[var(--oa-ink-2)]"
                          />
                          核心与后置{" "}
                          <span className="font-mono tabular-nums text-[var(--oa-ink-2)]">
                            {formatNumber(
                              breakdown.coreTokens + breakdown.tailTokens,
                            )}
                          </span>
                        </span>
                        <span className="inline-flex items-center gap-1.5">
                          <span
                            aria-hidden="true"
                            className="size-2 rounded-full bg-[var(--oa-cyan)]"
                          />
                          长期记忆{" "}
                          <span className="font-mono tabular-nums text-[var(--oa-ink-2)]">
                            {formatNumber(breakdown.memoryTokens)}
                          </span>
                        </span>
                        <span className="inline-flex items-center gap-1.5">
                          <span
                            aria-hidden="true"
                            className="size-2 rounded-full bg-[var(--oa-gold)]"
                          />
                          世界书{" "}
                          <span className="font-mono tabular-nums text-[var(--oa-ink-2)]">
                            {formatNumber(breakdown.loreTokens)}
                          </span>
                        </span>
                        {breakdown.lookupTokens > 0 ? (
                          <span className="inline-flex items-center gap-1.5">
                            <span
                              aria-hidden="true"
                              className="size-2 rounded-full border border-[var(--oa-cyan)] bg-transparent"
                            />
                            按需查阅{" "}
                            <span className="font-mono tabular-nums text-[var(--oa-ink-2)]">
                              {formatNumber(breakdown.lookupTokens)}
                            </span>
                          </span>
                        ) : null}
                        <span className="inline-flex items-center gap-1.5">
                          <span
                            aria-hidden="true"
                            className="size-2 rounded-full bg-[var(--oa-ink-3)]"
                          />
                          历史与摘要{" "}
                          <span className="font-mono tabular-nums text-[var(--oa-ink-2)]">
                            {formatNumber(breakdown.historyTokens)}
                          </span>
                        </span>
                      </div>

                      <p className="text-oa-meta text-[var(--oa-ink-3)] tabular-nums">
                        保留完整对话 {String(inspector.includedVerbatimTurns)} 轮
                        {inspector.droppedVerbatimTurns > 0
                          ? `（已裁减 ${String(inspector.droppedVerbatimTurns)} 轮）`
                          : ""}
                        {" · "}前情摘要{" "}
                        {String(inspector.includedEpisodeSummaries)} 段
                        {" · "}对话示例{" "}
                        {inspector.mesExampleIncluded ? "已注入" : "未注入"}
                      </p>
                    </div>

                    {/* Dual-Pool Elastic Knowledge Bar */}
                    <div className="space-y-3 rounded-[var(--oa-r-panel)] bg-[var(--oa-fill-soft)] p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="space-y-0.5">
                          <h3 className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                            知识双池弹性配额
                          </h3>
                          <p className="text-oa-meta text-[var(--oa-ink-3)]">
                            上限为总预算的 35%（记忆保底 30% · 世界书保底
                            70%，余量互相弹性借用）。
                          </p>
                        </div>
                        <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-2)]">
                          {formatNumber(
                            breakdown.memoryTokens + breakdown.loreTokens,
                          )}{" "}
                          / {formatNumber(breakdown.knowledgeCap)} Token
                        </span>
                      </div>

                      <div
                        data-testid="dual-pool-budget-bar"
                        className="relative h-2.5 w-full overflow-hidden rounded-full bg-[var(--oa-fill)]"
                      >
                        <div
                          data-testid="dual-pool-lore-fill"
                          className="absolute inset-0 origin-left bg-[var(--oa-gold)] transition-[transform] duration-[220ms] ease-[var(--motion-ease-default)]"
                          style={{
                            transform: `scaleX(${String(breakdown.knowledgeCombinedRatio)})`,
                            transformOrigin: "left center",
                          }}
                        />
                        <div
                          data-testid="dual-pool-memory-fill"
                          className="absolute inset-0 origin-left bg-[var(--oa-cyan)] transition-[transform] duration-[220ms] ease-[var(--motion-ease-default)]"
                          style={{
                            transform: `scaleX(${String(breakdown.knowledgeMemoryRatio)})`,
                            transformOrigin: "left center",
                          }}
                        />
                        {/* 30% memory / 70% lorebook guaranteed floor divider tick */}
                        <div
                          aria-hidden="true"
                          title="记忆 30% / 世界书 70% 保底分界线"
                          className="pointer-events-none absolute inset-y-0 w-px bg-[var(--oa-ink-1)] opacity-55"
                          style={{ left: "30%" }}
                        />
                      </div>

                      <div className="grid grid-cols-1 gap-x-8 gap-y-2 text-oa-meta sm:grid-cols-2">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1.5 text-[var(--oa-ink-2)]">
                            <span
                              aria-hidden="true"
                              className="size-2 rounded-full bg-[var(--oa-cyan)]"
                            />
                            长期记忆 · {String(inspector.injectedMemoryIds.length)}{" "}
                            条注入
                          </span>
                          <span className="inline-flex items-center gap-1.5 font-mono tabular-nums text-[var(--oa-ink-3)]">
                            {formatNumber(breakdown.memoryTokens)} / 保底{" "}
                            {formatNumber(breakdown.memoryFloor)}
                            {breakdown.memorySpilled ? (
                              <OaBadge tone="cyan">弹性借用</OaBadge>
                            ) : null}
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="inline-flex items-center gap-1.5 text-[var(--oa-ink-2)]">
                            <span
                              aria-hidden="true"
                              className="size-2 rounded-full bg-[var(--oa-gold)]"
                            />
                            世界书 ·{" "}
                            {String(inspector.triggeredLorebookIds.length)} 条注入
                          </span>
                          <span className="inline-flex items-center gap-1.5 font-mono tabular-nums text-[var(--oa-ink-3)]">
                            {formatNumber(breakdown.loreTokens)} / 保底{" "}
                            {formatNumber(breakdown.loreFloor)}
                            {breakdown.loreSpilled ? (
                              <OaBadge tone="gold">弹性借用</OaBadge>
                            ) : null}
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* On-demand Lookup Token Breakdown (separate from passive 35% dual-pool) */}
                    <div
                      data-testid="context-dossier-breakdown"
                      className="space-y-3 rounded-[var(--oa-r-panel)] border border-[var(--oa-line-soft)] bg-[var(--oa-fill-soft)] p-4"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="space-y-0.5">
                          <h3 className="inline-flex items-center gap-1.5 text-oa-body font-medium text-[var(--oa-ink-1)]">
                            <BookOpen
                              className="size-3.5 text-[var(--oa-cyan)]"
                              aria-hidden="true"
                            />
                            <span>按需查阅资料配额</span>
                          </h3>
                          <p className="text-oa-meta text-[var(--oa-ink-3)]">
                            「深查」模式按需翻阅的资料独立计费，单轮上限{" "}
                            {formatNumber(ON_DEMAND_LOOKUP_CAP_TOKENS)}{" "}
                            Token，不占用被动知识双池配额。
                          </p>
                        </div>
                        <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-2)]">
                          {formatNumber(breakdown.lookupTokens)} /{" "}
                          {formatNumber(ON_DEMAND_LOOKUP_CAP_TOKENS)} Token
                        </span>
                      </div>

                      <div
                        role="meter"
                        aria-label="按需查阅资料配额占用"
                        aria-valuemin={0}
                        aria-valuemax={ON_DEMAND_LOOKUP_CAP_TOKENS}
                        aria-valuenow={breakdown.lookupTokens}
                        className="relative h-2 w-full overflow-hidden rounded-full bg-[var(--oa-fill)]"
                      >
                        <div
                          className="absolute inset-0 origin-left bg-[var(--oa-cyan)] transition-[transform] duration-[220ms] ease-[var(--motion-ease-default)]"
                          style={{
                            transform: `scaleX(${String(breakdown.lookupRatio)})`,
                            transformOrigin: "left center",
                          }}
                        />
                      </div>

                      {breakdown.lookupRefs.length > 0 ? (
                        <ul className="divide-y divide-[var(--oa-line-soft)] border-t border-[var(--oa-line-soft)] pt-1">
                          {breakdown.lookupRefs.map((ref) => (
                            <li
                              key={`${ref.kind}:${ref.id}`}
                              className="flex flex-wrap items-center justify-between gap-2 py-2 text-oa-meta"
                            >
                              <div className="flex min-w-0 items-center gap-2">
                                <OaBadge
                                  tone={
                                    ref.kind === "lorebook"
                                      ? "gold"
                                      : ref.kind === "memory"
                                        ? "cyan"
                                        : "neutral"
                                  }
                                >
                                  {LOOKUP_REF_KIND_LABELS[ref.kind]}
                                </OaBadge>
                                <span className="truncate text-[var(--oa-ink-2)]">
                                  {ref.title}
                                </span>
                              </div>
                              {ref.snippet && ref.snippet.trim().length > 0 ? (
                                <span className="max-w-full truncate text-oa-micro text-[var(--oa-ink-3)] sm:max-w-[45%]">
                                  {ref.snippet}
                                </span>
                              ) : null}
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-oa-meta text-[var(--oa-ink-3)]">
                          {lastTurnLookupRefCount > 0
                            ? `当前静态预览未附带按需查阅片段；最近一次查阅实际引用了 ${String(lastTurnLookupRefCount)} 项查阅资料，可在对话气泡的「查阅记录」中查看。`
                            : "当前静态预览未注入按需查阅资料；发送新消息并在「自动」联想命中或「深查」模式下检索时会自动生成。"}
                        </p>
                      )}
                    </div>
                  </div>
                ) : null}
              </section>

              {/* Session Pinned / Muted Lorebook Preferences */}
              {session ? (
                <section
                  aria-labelledby="context-lore-prefs-heading"
                  data-testid="context-lore-prefs-section"
                  className="space-y-4 border-t border-[var(--oa-line-soft)] pt-7"
                >
                  <div className="space-y-1">
                    <h2
                      id="context-lore-prefs-heading"
                      className="text-oa-lead font-medium text-[var(--oa-ink-1)]"
                    >
                      本会话常驻与静音词条
                    </h2>
                    <p className="text-oa-meta text-[var(--oa-ink-3)]">
                      仅作用于当前对话，不改动世界书原库；可在任意回复气泡的「查阅记录」中快速切换。移除操作即时生效，不影响下方未保存的参数草稿。
                    </p>
                  </div>

                  <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                    {/* Pinned Column */}
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between">
                        <h3 className="inline-flex items-center gap-1.5 text-oa-ctl font-medium text-[var(--oa-ink-2)]">
                          <Pin
                            className="size-3.5 text-[var(--oa-gold)]"
                            aria-hidden="true"
                          />
                          <span>本会话常驻</span>
                        </h3>
                        <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-3)]">
                          {String(pinnedLoreIds.length)} /{" "}
                          {String(SESSION_LORE_PREF_CAP)}
                        </span>
                      </div>
                      {pinnedLoreIds.length === 0 ? (
                        <p className="border-t border-[var(--oa-line-soft)] py-4 text-oa-note text-[var(--oa-ink-3)]">
                          尚未固定任何常驻词条。
                        </p>
                      ) : (
                        <ul className="divide-y divide-[var(--oa-line-soft)] border-y border-[var(--oa-line-soft)]">
                          {pinnedLoreIds.map((entryId) => {
                            const meta = loreEntryMetaById.get(entryId);
                            const title = meta?.title ?? "世界书词条";
                            const isEntryBusy =
                              busyLoreEntryIds?.has(entryId) ?? false;
                            const isDisabled =
                              !onRemovePinnedLore || isStreaming || isEntryBusy;
                            const disabledReason = isStreaming
                              ? "对话生成中，请稍后再调整"
                              : isEntryBusy
                                ? "正在保存…"
                                : undefined;
                            return (
                              <li
                                key={entryId}
                                className="flex items-center justify-between gap-3 py-2.5"
                              >
                                <div className="min-w-0">
                                  <p className="truncate text-oa-body text-[var(--oa-ink-1)]">
                                    {title}
                                  </p>
                                  {meta?.bookName ? (
                                    <p className="truncate text-oa-micro text-[var(--oa-ink-3)]">
                                      {meta.bookName}
                                    </p>
                                  ) : null}
                                </div>
                                <ActionTooltip
                                  data-testid={`remove-pinned-${entryId}`}
                                  disabled={isDisabled}
                                  disabledReason={disabledReason}
                                  tooltip={`取消常驻「${title}」`}
                                  onClick={() => {
                                    void handleRemoveLorePref("pin", entryId);
                                  }}
                                  className="inline-flex shrink-0 items-center gap-1 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] px-2.5 py-1 text-oa-micro text-[var(--oa-ink-2)] transition-[border-color,color,background-color] duration-[120ms] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-45"
                                >
                                  <X className="size-3" aria-hidden="true" />
                                  <span>{isEntryBusy ? "保存中…" : "移除"}</span>
                                </ActionTooltip>
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </div>

                    {/* Muted Column */}
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between">
                        <h3 className="inline-flex items-center gap-1.5 text-oa-ctl font-medium text-[var(--oa-ink-2)]">
                          <VolumeX
                            className="size-3.5 text-[var(--oa-ink-3)]"
                            aria-hidden="true"
                          />
                          <span>本会话静音</span>
                        </h3>
                        <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-3)]">
                          {String(mutedLoreIds.length)} /{" "}
                          {String(SESSION_LORE_PREF_CAP)}
                        </span>
                      </div>
                      {mutedLoreIds.length === 0 ? (
                        <p className="border-t border-[var(--oa-line-soft)] py-4 text-oa-note text-[var(--oa-ink-3)]">
                          尚未静音任何词条。
                        </p>
                      ) : (
                        <ul className="divide-y divide-[var(--oa-line-soft)] border-y border-[var(--oa-line-soft)]">
                          {mutedLoreIds.map((entryId) => {
                            const meta = loreEntryMetaById.get(entryId);
                            const title = meta?.title ?? "世界书词条";
                            const isEntryBusy =
                              busyLoreEntryIds?.has(entryId) ?? false;
                            const isDisabled =
                              !onRemoveMutedLore || isStreaming || isEntryBusy;
                            const disabledReason = isStreaming
                              ? "对话生成中，请稍后再调整"
                              : isEntryBusy
                                ? "正在保存…"
                                : undefined;
                            return (
                              <li
                                key={entryId}
                                className="flex items-center justify-between gap-3 py-2.5"
                              >
                                <div className="min-w-0">
                                  <p className="truncate text-oa-body text-[var(--oa-ink-1)]">
                                    {title}
                                  </p>
                                  {meta?.bookName ? (
                                    <p className="truncate text-oa-micro text-[var(--oa-ink-3)]">
                                      {meta.bookName}
                                    </p>
                                  ) : null}
                                </div>
                                <ActionTooltip
                                  data-testid={`remove-muted-${entryId}`}
                                  disabled={isDisabled}
                                  disabledReason={disabledReason}
                                  tooltip={`恢复「${title}」参与检索`}
                                  onClick={() => {
                                    void handleRemoveLorePref("mute", entryId);
                                  }}
                                  className="inline-flex shrink-0 items-center gap-1 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] px-2.5 py-1 text-oa-micro text-[var(--oa-ink-2)] transition-[border-color,color,background-color] duration-[120ms] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-45"
                                >
                                  <X className="size-3" aria-hidden="true" />
                                  <span>{isEntryBusy ? "保存中…" : "移除"}</span>
                                </ActionTooltip>
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </div>
                  </div>
                </section>
              ) : null}
              </div>

              {/* Current Turn Hit Breakdown & Compiled Preview */}
              <div
                data-testid="context-tab-pane-preview"
                className={
                  currentTab === "preview"
                    ? `${hasTabSwitched ? "oa-stage-enter " : ""}space-y-8`
                    : "hidden"
                }
              >
              {inspector && breakdown ? (
                <section
                  aria-labelledby="context-hits-heading"
                  data-testid="context-hit-breakdown"
                  className="space-y-4"
                >
                  <h2
                    id="context-hits-heading"
                    className="text-oa-lead font-medium text-[var(--oa-ink-1)]"
                  >
                    本轮命中明细
                  </h2>

                  <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                    {/* Lorebook Hits */}
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between">
                        <h3 className="text-oa-ctl font-medium text-[var(--oa-ink-2)]">
                          世界书词条
                        </h3>
                        <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-3)]">
                          {String(inspector.triggeredLorebookIds.length)} /{" "}
                          {String(breakdown.loreSections.length)}
                        </span>
                      </div>
                      {breakdown.loreSections.length === 0 ? (
                        <p className="border-t border-[var(--oa-line-soft)] py-4 text-oa-note text-[var(--oa-ink-3)]">
                          本轮没有触发世界书词条。
                        </p>
                      ) : (
                        <ul className="divide-y divide-[var(--oa-line-soft)] border-y border-[var(--oa-line-soft)]">
                          {breakdown.loreSections.map((sec) => {
                            const reasonLabel = formatSectionReason(sec.reason);
                            const title = sec.label.replace(/^世界书：/, "");
                            return (
                              <li
                                key={sec.id}
                                data-testid={`lore-hit-${sec.id}`}
                                className="space-y-1 py-2.5"
                              >
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <span className="min-w-0 truncate text-oa-body font-medium text-[var(--oa-ink-1)]">
                                    {title}
                                  </span>
                                  <div className="flex shrink-0 items-center gap-1.5">
                                    {reasonLabel ? (
                                      <OaBadge
                                        tone={
                                          sec.included ? "gold" : "warn"
                                        }
                                      >
                                        {reasonLabel}
                                      </OaBadge>
                                    ) : null}
                                    <OaBadge
                                      tone={
                                        sec.truncated
                                          ? "warn"
                                          : sec.included
                                            ? "ok"
                                            : "neutral"
                                      }
                                    >
                                      {sec.truncated
                                        ? "已截断"
                                        : sec.included
                                          ? "已注入"
                                          : "未注入"}
                                    </OaBadge>
                                    <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-3)]">
                                      {formatNumber(sec.tokens)}
                                    </span>
                                  </div>
                                </div>
                                {sec.preview.trim().length > 0 ? (
                                  <p className="line-clamp-2 text-oa-meta text-[var(--oa-ink-3)]">
                                    {sec.preview}
                                  </p>
                                ) : null}
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </div>

                    {/* Memory Recalls */}
                    <div className="space-y-2.5">
                      <div className="flex items-center justify-between">
                        <h3 className="text-oa-ctl font-medium text-[var(--oa-ink-2)]">
                          召回记忆
                        </h3>
                        <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-3)]">
                          {String(inspector.injectedMemoryIds.length)} /{" "}
                          {String(breakdown.memorySections.length)}
                        </span>
                      </div>
                      {breakdown.memorySections.length === 0 ? (
                        <p className="border-t border-[var(--oa-line-soft)] py-4 text-oa-note text-[var(--oa-ink-3)]">
                          本轮没有召回长期记忆。
                        </p>
                      ) : (
                        <ul className="divide-y divide-[var(--oa-line-soft)] border-y border-[var(--oa-line-soft)]">
                          {breakdown.memorySections.map((sec) => {
                            const reasonLabel = formatSectionReason(sec.reason);
                            return (
                              <li
                                key={sec.id}
                                data-testid={`memory-hit-${sec.id}`}
                                className="space-y-1 py-2.5"
                              >
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                  <span className="min-w-0 truncate text-oa-body font-medium text-[var(--oa-ink-1)]">
                                    {sec.label}
                                  </span>
                                  <div className="flex shrink-0 items-center gap-1.5">
                                    {reasonLabel ? (
                                      <OaBadge
                                        tone={
                                          sec.included ? "cyan" : "warn"
                                        }
                                      >
                                        {reasonLabel}
                                      </OaBadge>
                                    ) : null}
                                    <OaBadge
                                      tone={
                                        sec.truncated
                                          ? "warn"
                                          : sec.included
                                            ? "ok"
                                            : "neutral"
                                      }
                                    >
                                      {sec.truncated
                                        ? "已截断"
                                        : sec.included
                                          ? "已注入"
                                          : "未注入"}
                                    </OaBadge>
                                    <span className="font-mono text-oa-meta tabular-nums text-[var(--oa-ink-3)]">
                                      {formatNumber(sec.tokens)}
                                    </span>
                                  </div>
                                </div>
                                {sec.preview.trim().length > 0 ? (
                                  <p className="line-clamp-2 text-oa-meta text-[var(--oa-ink-3)]">
                                    {sec.preview}
                                  </p>
                                ) : null}
                              </li>
                            );
                          })}
                        </ul>
                      )}
                    </div>
                  </div>

                  {breakdown.otherSections.length > 0 ? (
                    <Collapsible.Root>
                      <Collapsible.Trigger className="group inline-flex items-center gap-1.5 text-oa-meta text-[var(--oa-ink-3)] transition-colors duration-[120ms] hover:text-[var(--oa-ink-1)]">
                        <ChevronRight
                          className="size-3.5 transition-transform duration-[140ms] group-data-[panel-open]:rotate-90"
                          aria-hidden="true"
                        />
                        <span>
                          查看其他编译分段（
                          {String(breakdown.otherSections.length)} 项）
                        </span>
                      </Collapsible.Trigger>
                      <Collapsible.Panel className="mt-2.5">
                        <ul className="divide-y divide-[var(--oa-line-soft)] border-y border-[var(--oa-line-soft)]">
                          {breakdown.otherSections.map((sec) => {
                            const reasonLabel = formatSectionReason(sec.reason);
                            return (
                              <li
                                key={sec.id}
                                className="flex flex-wrap items-center justify-between gap-2 py-2 text-oa-meta"
                              >
                                <div className="flex min-w-0 items-center gap-2">
                                  <OaBadge tone="neutral">
                                    {TIER_LABELS[sec.tier]}
                                  </OaBadge>
                                  <span className="truncate text-[var(--oa-ink-2)]">
                                    {sec.label}
                                  </span>
                                </div>
                                <div className="flex shrink-0 items-center gap-2">
                                  {reasonLabel ? (
                                    <span className="text-[var(--oa-warn)]">
                                      {reasonLabel}
                                    </span>
                                  ) : null}
                                  <span className="font-mono tabular-nums text-[var(--oa-ink-3)]">
                                    {formatNumber(sec.tokens)} Token
                                  </span>
                                </div>
                              </li>
                            );
                          })}
                        </ul>
                      </Collapsible.Panel>
                    </Collapsible.Root>
                  ) : null}
                </section>
              ) : null}

              {/* Three-Segment Read-Only Safe Preview */}
              {inspector ? (
                <section
                  aria-labelledby="context-preview-heading"
                  data-testid="context-preview-section"
                  className="space-y-3 border-t border-[var(--oa-line-soft)] pt-7"
                >
                  <div className="space-y-1">
                    <h2
                      id="context-preview-heading"
                      className="text-oa-lead font-medium text-[var(--oa-ink-1)]"
                    >
                      三段式编译预览
                    </h2>
                    <p className="text-oa-meta text-[var(--oa-ink-3)]">
                      以纯文本只读方式展示当前编译结果，便于核对注入顺序与单段复制。
                    </p>
                  </div>

                  {inspector.prefixDiagnostics ? (
                    <div
                      data-testid="context-prefix-diagnostics"
                      className="space-y-2.5 rounded-[var(--oa-r-panel)] border border-[var(--oa-line-soft)] bg-[var(--oa-fill-soft)] p-3.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-oa-ctl font-medium text-[var(--oa-ink-1)]">
                          静态前缀一致性
                        </span>
                        <OaBadge
                          tone={
                            inspector.prefixDiagnostics.matched === true
                              ? "ok"
                              : inspector.prefixDiagnostics.matched === false
                                ? "warn"
                                : "neutral"
                          }
                        >
                          {inspector.prefixDiagnostics.matched === true
                            ? "与上轮一致"
                            : inspector.prefixDiagnostics.matched === false
                              ? "较上轮有变化"
                              : "仅记录 1 轮"}
                        </OaBadge>
                      </div>
                      <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-oa-micro text-[var(--oa-ink-3)]">
                        <span className="font-mono tabular-nums">
                          当前指纹：
                          {inspector.prefixDiagnostics.latest.hash.slice(0, 12)}
                        </span>
                        <span className="font-mono tabular-nums">
                          上轮指纹：
                          {inspector.prefixDiagnostics.previous
                            ? inspector.prefixDiagnostics.previous.hash.slice(
                                0,
                                12,
                              )
                            : "—"}
                        </span>
                        <span className="font-mono tabular-nums">
                          长度：
                          {formatNumber(
                            inspector.prefixDiagnostics.latest.charLength,
                          )}{" "}
                          字
                        </span>
                      </div>
                      {inspector.prefixDiagnostics.matched === false ? (
                        <div className="space-y-1.5 border-t border-[var(--oa-line-soft)] pt-2">
                          <p className="tabular-nums text-oa-micro text-[var(--oa-warn)]">
                            {inspector.prefixDiagnostics.comparisonTruncated
                              ? "差异出现在超出对比长度上限的后段内容中。"
                              : inspector.prefixDiagnostics.firstDiffOffset !==
                                  null
                                ? `首处差异位于第 ${formatNumber(inspector.prefixDiagnostics.firstDiffOffset + 1)} 个字符。`
                                : "最近两轮前缀内容不一致。"}
                          </p>
                          {inspector.prefixDiagnostics.previousExcerpt !== null ||
                          inspector.prefixDiagnostics.latestExcerpt !== null ? (
                            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                              <div className="space-y-1">
                                <span className="block text-oa-micro text-[var(--oa-ink-3)]">
                                  上轮片段
                                </span>
                                <pre className="overflow-x-auto whitespace-pre-wrap break-all rounded-[var(--oa-r-ctl)] bg-[var(--oa-field)] px-2.5 py-1.5 font-mono text-oa-micro text-[var(--oa-ink-2)]">
                                  {inspector.prefixDiagnostics.previousExcerpt ??
                                    "—"}
                                </pre>
                              </div>
                              <div className="space-y-1">
                                <span className="block text-oa-micro text-[var(--oa-ink-3)]">
                                  本轮片段
                                </span>
                                <pre className="overflow-x-auto whitespace-pre-wrap break-all rounded-[var(--oa-r-ctl)] bg-[var(--oa-field)] px-2.5 py-1.5 font-mono text-oa-micro text-[var(--oa-ink-2)]">
                                  {inspector.prefixDiagnostics.latestExcerpt ??
                                    "—"}
                                </pre>
                              </div>
                            </div>
                          ) : null}
                        </div>
                      ) : null}
                    </div>
                  ) : null}

                  <div className="divide-y divide-[var(--oa-line-soft)] border-y border-[var(--oa-line-soft)]">
                    {previewSegments.map((segment) => {
                      const isCopied = copiedId === segment.id;
                      const isEmpty = segment.content.trim().length === 0;
                      return (
                        <Collapsible.Root
                          key={segment.id}
                          defaultOpen={segment.defaultOpen}
                          data-testid={`preview-segment-${segment.id}`}
                        >
                          <div className="flex items-center justify-between gap-3 py-3">
                            <Collapsible.Trigger className="group flex min-w-0 flex-1 items-center gap-2 text-left">
                              <ChevronRight
                                className="size-4 shrink-0 text-[var(--oa-ink-3)] transition-transform duration-[140ms] group-data-[panel-open]:rotate-90 group-hover:text-[var(--oa-ink-1)]"
                                aria-hidden="true"
                              />
                              <div className="min-w-0">
                                <div className="flex items-center gap-2">
                                  <span className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                                    {segment.title}
                                  </span>
                                  <span className="font-mono text-oa-micro tabular-nums text-[var(--oa-ink-3)]">
                                    {isEmpty
                                      ? "空"
                                      : `${formatNumber(segment.content.length)} 字`}
                                  </span>
                                </div>
                                <p className="truncate text-oa-meta text-[var(--oa-ink-3)]">
                                  {segment.subtitle}
                                </p>
                              </div>
                            </Collapsible.Trigger>
                            <OaButton
                              variant="ghost"
                              size="sm"
                              disabled={isEmpty}
                              data-testid={`copy-preview-${segment.id}`}
                              onClick={() => {
                                void handleCopySegment(segment);
                              }}
                            >
                              {isCopied ? (
                                <>
                                  <Check
                                    className="size-3.5 text-[var(--oa-ok)]"
                                    aria-hidden="true"
                                  />
                                  <span>已复制</span>
                                </>
                              ) : (
                                <>
                                  <Copy
                                    className="size-3.5"
                                    aria-hidden="true"
                                  />
                                  <span>复制</span>
                                </>
                              )}
                            </OaButton>
                          </div>
                          <Collapsible.Panel className="pb-3.5 pl-6">
                            {isEmpty ? (
                              <p className="text-oa-meta text-[var(--oa-ink-4)]">
                                该分段当前无内容注入。
                              </p>
                            ) : (
                              <pre className="max-h-72 overflow-y-auto whitespace-pre-wrap break-words rounded-[var(--oa-r-card)] bg-[var(--oa-field)] p-3.5 font-mono text-oa-meta leading-relaxed text-[var(--oa-ink-2)]">
                                {segment.content}
                              </pre>
                            )}
                          </Collapsible.Panel>
                        </Collapsible.Root>
                      );
                    })}
                  </div>

                  {inspector.compiledMessages.length > 0 ? (
                    <Collapsible.Root>
                      <Collapsible.Trigger className="group inline-flex items-center gap-1.5 text-oa-meta text-[var(--oa-ink-3)] transition-colors duration-[120ms] hover:text-[var(--oa-ink-1)]">
                        <ChevronRight
                          className="size-3.5 transition-transform duration-[140ms] group-data-[panel-open]:rotate-90"
                          aria-hidden="true"
                        />
                        <span>
                          编译后对话消息（
                          {String(inspector.compiledMessages.length)} 条）
                        </span>
                      </Collapsible.Trigger>
                      <Collapsible.Panel className="mt-2.5 space-y-2">
                        {inspector.compiledMessages.map((msg, idx) => (
                          <div
                            key={`${msg.role}-${String(idx)}`}
                            className="space-y-1 rounded-[var(--oa-r-card)] bg-[var(--oa-field)] p-3"
                          >
                            <div className="flex items-center justify-between text-oa-micro text-[var(--oa-ink-3)]">
                              <span>
                                {msg.role === "user" ? "用户" : "角色"} #
                                {String(idx + 1)}
                              </span>
                              <span className="font-mono tabular-nums">
                                {formatNumber(msg.tokens)} Token
                              </span>
                            </div>
                            <pre className="max-h-40 overflow-y-auto whitespace-pre-wrap break-words font-mono text-oa-meta leading-relaxed text-[var(--oa-ink-2)]">
                              {msg.content}
                            </pre>
                          </div>
                        ))}
                      </Collapsible.Panel>
                    </Collapsible.Root>
                  ) : null}
                </section>
              ) : null}
              </div>

              {/* Per-Session Sampling Overrides (kept mounted to preserve unsaved drafts across tabs) */}
              <div
                data-testid="context-tab-pane-params"
                className={
                  currentTab === "params"
                    ? hasTabSwitched
                      ? "oa-stage-enter"
                      : undefined
                    : "hidden"
                }
              >
              {session ? (
                <ContextParamsFormBody
                  key={`${session.id}:${String(reloadNonce)}`}
                  initialSession={session}
                  ancestry={ancestry}
                  latestVersion={session.version}
                  externalVersionBump={
                    externalVersionBump?.sessionId === session.id
                      ? externalVersionBump.version
                      : null
                  }
                  hasBusyLorePrefs={(busyLoreEntryIds?.size ?? 0) > 0}
                  onFlushPendingLorePrefs={flushPendingLoreRemoves}
                  isStreaming={isStreaming}
                  onReloadLatest={onReloadLatest}
                  onRequestHardReload={handleRequestHardReload}
                  onSavedSession={handleSavedSession}
                  onRegisterDirtyGuard={onRegisterDirtyGuard}
                />
              ) : (
                <section className="space-y-3 border-t border-[var(--oa-line-soft)] pt-7">
                  <DelayedSkeleton className="h-5 w-44" />
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                    <DelayedSkeleton className="h-16 w-full rounded-[var(--oa-r-card)]" />
                    <DelayedSkeleton className="h-16 w-full rounded-[var(--oa-r-card)]" />
                    <DelayedSkeleton className="h-16 w-full rounded-[var(--oa-r-card)]" />
                  </div>
                </section>
              )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
