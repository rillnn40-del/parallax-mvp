import {
  type EffectiveArchivistSlot,
  type ModelSlot,
  type ModelSlotBindingDto,
  type ProbeProviderInput,
  type ProbeProviderResponse,
  type ProviderKind,
  type ProviderProfileDto,
  getSlotUnsupportedReason,
  isProviderKindSupportedForSlot,
} from "@parallax/shared";
import {
  Activity,
  ChevronRight,
  Info,
  Plus,
  RefreshCw,
  Search,
  Shield,
  X,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import type { ProviderSubTab } from "../navigation.ts";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { ModelCombobox } from "../shared/ModelCombobox.tsx";
import { CassiniArcs } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaBadge,
  OaButton,
  OaSelect,
  type OaSelectOption,
  SegmentedControl,
  StageHeader,
} from "../shared/Primitives.tsx";
import { useImeGuard } from "../shared/useImeGuard.ts";
import { useRestoreScroll } from "../shared/useRestoreScroll.ts";
import { useHasTabSwitched } from "../shared/useTabReveal.ts";
import { MODEL_SLOT_META, PROVIDER_KIND_LABELS } from "./useProviders.ts";

const PROVIDER_TAB_OPTIONS = [
  { value: "slots", label: "槽位绑定", testId: "providers-tab-slots" },
  { value: "endpoints", label: "端点清单", testId: "providers-tab-endpoints" },
] as const;

type ProtocolFilter = "all" | ProviderKind;

const PROTOCOL_FILTER_OPTIONS: ReadonlyArray<{
  readonly value: ProtocolFilter;
  readonly label: string;
}> = [
  { value: "all", label: "全部" },
  { value: "openai-compatible", label: PROVIDER_KIND_LABELS["openai-compatible"] },
  { value: "anthropic", label: "Anthropic" },
  { value: "google", label: "Gemini" },
  { value: "faux", label: PROVIDER_KIND_LABELS.faux },
];

function getSlotLabel(slot: ModelSlot): string {
  return MODEL_SLOT_META.find((m) => m.slot === slot)?.label ?? slot;
}

export interface ProviderOverviewViewProps {
  readonly activeTab?: ProviderSubTab;
  readonly onTabChange?: (next: ProviderSubTab) => void;
  readonly providers: readonly ProviderProfileDto[];
  readonly slots: readonly ModelSlotBindingDto[];
  readonly effectiveArchivistSlot?: EffectiveArchivistSlot | null;
  readonly outboundProxyConfigured: boolean;
  readonly probeResults: Readonly<Record<string, ProbeProviderResponse>>;
  readonly probedModels: Readonly<Record<string, readonly string[]>>;
  readonly probingKey: string | null;
  readonly isInitialLoading: boolean;
  readonly isError: boolean;
  readonly errorMessage?: string;
  readonly initialEndpointQuery?: string;
  readonly onEndpointQueryChange?: (query: string) => void;
  readonly initialProtocolFilter?: ProtocolFilter;
  readonly onProtocolFilterChange?: (filter: ProtocolFilter) => void;
  readonly initialScrollTop: number;
  readonly onScrollTopChange: (scrollTop: number, tab: ProviderSubTab) => void;
  readonly onRetry: () => void;
  readonly onCreateProvider: () => void;
  readonly onOpenProvider: (providerId: string) => void;
  readonly onBindSlot: (
    slot: ModelSlot,
    providerId: string | null,
    modelId: string,
  ) => Promise<boolean>;
  readonly onProbeProvider: (
    input: ProbeProviderInput,
    options?: { readonly cacheKey?: string; readonly label?: string },
  ) => Promise<ProbeProviderResponse | null>;
}

function formatLookupSlotFallbackBadge(
  effective: EffectiveArchivistSlot | null,
): string {
  if (!effective) {
    return "未绑定 · 暂未生效";
  }
  if (effective.sourceSlot === "memory") {
    return `未绑定 · 当前跟随「${getSlotLabel("memory")}」`;
  }
  if (effective.sourceSlot === "chat") {
    return `未绑定 · 当前跟随「${getSlotLabel("chat")}」（建议绑定轻量快模型）`;
  }
  return "未绑定 · 暂未生效";
}

export function ProviderOverviewView({
  activeTab,
  onTabChange,
  providers,
  slots,
  effectiveArchivistSlot,
  outboundProxyConfigured,
  probeResults,
  probedModels,
  probingKey,
  isInitialLoading,
  isError,
  errorMessage,
  initialEndpointQuery = "",
  onEndpointQueryChange,
  initialProtocolFilter = "all",
  onProtocolFilterChange,
  initialScrollTop,
  onScrollTopChange,
  onRetry,
  onCreateProvider,
  onOpenProvider,
  onBindSlot,
  onProbeProvider,
}: ProviderOverviewViewProps) {
  const [internalTab, setInternalTab] = useState<ProviderSubTab>("slots");
  const currentTab: ProviderSubTab = activeTab ?? internalTab;
  const handleTabChange = (next: ProviderSubTab) => {
    setInternalTab(next);
    onTabChange?.(next);
  };
  const [endpointQuery, setEndpointQuery] = useState(initialEndpointQuery);
  const [deferredQuery, setDeferredQuery] = useState(initialEndpointQuery);
  const [protocolFilter, setProtocolFilter] = useState<ProtocolFilter>(
    initialProtocolFilter,
  );
  const ime = useImeGuard();
  const [slotModelDrafts, setSlotModelDrafts] = useState<
    Readonly<Record<string, string>>
  >({});
  const [savingSlot, setSavingSlot] = useState<ModelSlot | null>(null);

  useEffect(() => {
    onEndpointQueryChange?.(deferredQuery);
  }, [deferredQuery, onEndpointQueryChange]);

  useEffect(() => {
    onProtocolFilterChange?.(protocolFilter);
  }, [onProtocolFilterChange, protocolFilter]);

  const hasTabSwitched = useHasTabSwitched(currentTab);

  const handleTabScrollTopChange = useCallback(
    (scrollTop: number) => {
      onScrollTopChange(scrollTop, currentTab);
    },
    [currentTab, onScrollTopChange],
  );

  const { scrollRef, handleScroll } = useRestoreScroll({
    scrollKey: `providers:${currentTab}`,
    initialScrollTop,
    isReady: !isInitialLoading || providers.length > 0,
    onScrollTopChange: handleTabScrollTopChange,
  });

  const slotByName = useMemo(() => {
    const map = new Map<ModelSlot, ModelSlotBindingDto>();
    for (const s of slots) {
      map.set(s.slot, s);
    }
    return map;
  }, [slots]);

  const boundProviderIdSet = useMemo(() => {
    const set = new Set<string>();
    for (const s of slots) {
      if (s.providerId) {
        set.add(s.providerId);
      }
    }
    return set;
  }, [slots]);

  const providerById = useMemo(() => {
    const map = new Map<string, ProviderProfileDto>();
    for (const p of providers) {
      map.set(p.id, p);
    }
    return map;
  }, [providers]);

  const resolvedLookupSlot = useMemo<EffectiveArchivistSlot | null>(() => {
    if (effectiveArchivistSlot !== undefined) {
      return effectiveArchivistSlot;
    }
    const directorBinding = slotByName.get("director");
    if (directorBinding?.effectiveArchivistSlot !== undefined) {
      return directorBinding.effectiveArchivistSlot;
    }
    if (directorBinding?.providerId) {
      return {
        sourceSlot: "director",
        providerId: directorBinding.providerId,
        modelId: directorBinding.modelId,
        isFallback: false,
      };
    }
    const memoryBinding = slotByName.get("memory");
    if (memoryBinding?.providerId) {
      return {
        sourceSlot: "memory",
        providerId: memoryBinding.providerId,
        modelId: memoryBinding.modelId,
        isFallback: true,
      };
    }
    const chatBinding = slotByName.get("chat");
    if (chatBinding?.providerId) {
      return {
        sourceSlot: "chat",
        providerId: chatBinding.providerId,
        modelId: chatBinding.modelId,
        isFallback: true,
      };
    }
    return null;
  }, [effectiveArchivistSlot, slotByName]);

  const sortedProviders = useMemo(
    () =>
      [...providers].sort((a, b) => {
        if (a.isBuiltin !== b.isBuiltin) {
          return a.isBuiltin ? 1 : -1;
        }
        return b.updatedAtMs - a.updatedAtMs;
      }),
    [providers],
  );

  const filteredProviders = useMemo(() => {
    const q = deferredQuery.trim().toLowerCase();
    return sortedProviders.filter((p) => {
      if (protocolFilter !== "all" && p.kind !== protocolFilter) {
        return false;
      }
      if (q.length === 0) {
        return true;
      }
      return (
        p.name.toLowerCase().includes(q) ||
        p.baseUrl.toLowerCase().includes(q) ||
        p.defaultModel.toLowerCase().includes(q)
      );
    });
  }, [deferredQuery, protocolFilter, sortedProviders]);

  const handleProviderChange = async (
    slot: ModelSlot,
    nextProviderId: string,
  ) => {
    const targetId = nextProviderId.trim().length > 0 ? nextProviderId : null;
    const provider = targetId ? providerById.get(targetId) : undefined;
    const nextModel = provider ? provider.defaultModel : "";
    setSlotModelDrafts((prev) => ({ ...prev, [slot]: nextModel }));
    setSavingSlot(slot);
    try {
      await onBindSlot(slot, targetId, nextModel);
    } finally {
      setSlotModelDrafts((prev) => {
        if (!(slot in prev)) {
          return prev;
        }
        const next = { ...prev };
        delete next[slot];
        return next;
      });
      setSavingSlot(null);
    }
  };

  const handleModelCommit = async (
    slot: ModelSlot,
    providerId: string | null,
    committedModel: string,
  ) => {
    if (!providerId) {
      return;
    }
    const current = slotByName.get(slot);
    if (
      current?.providerId === providerId &&
      current.modelId.trim() === committedModel.trim()
    ) {
      setSlotModelDrafts((prev) => {
        if (!(slot in prev)) {
          return prev;
        }
        const next = { ...prev };
        delete next[slot];
        return next;
      });
      return;
    }
    setSavingSlot(slot);
    try {
      await onBindSlot(slot, providerId, committedModel);
    } finally {
      setSlotModelDrafts((prev) => {
        if (!(slot in prev)) {
          return prev;
        }
        const next = { ...prev };
        delete next[slot];
        return next;
      });
      setSavingSlot(null);
    }
  };

  return (
    <div
      data-testid="provider-overview-view"
      className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <StageHeader
        left={
          <div className="flex min-w-0 items-center gap-2">
            <h1 className="truncate text-oa-title leading-[1.3] font-semibold tracking-[-0.01em] text-[var(--oa-ink-1)]">
              模型连接
            </h1>
            <span className="oa-tnum shrink-0 font-mono text-oa-ctl text-[var(--oa-ink-3)]">
              {String(providers.length)}
            </span>
          </div>
        }
        center={
          <SegmentedControl
            ariaLabel="模型连接分区"
            value={currentTab}
            options={PROVIDER_TAB_OPTIONS}
            onChange={handleTabChange}
            compact
          />
        }
        right={
          <OaButton
            variant="primary"
            size="sm"
            data-testid="provider-create-btn"
            onClick={onCreateProvider}
          >
            <Plus className="size-3.5" aria-hidden="true" />
            <span>新增端点</span>
          </OaButton>
        }
      />

      <div
        ref={scrollRef}
        data-testid="provider-overview-scroll"
        onScroll={handleScroll}
        className="min-h-0 flex-1 overflow-y-auto px-5 pt-2 pb-16 sm:px-8"
      >
        <div className="oa-optical-col oa-col space-y-10">
          {isInitialLoading && providers.length === 0 ? (
            <div className="space-y-3 py-4" aria-label="正在加载模型连接">
              <DelayedSkeleton className="h-16 w-full" />
              <DelayedSkeleton className="h-16 w-full" />
              <DelayedSkeleton className="h-16 w-full" />
            </div>
          ) : isError && providers.length === 0 ? (
            <div className="py-16 text-center">
              <p className="text-oa-ctl text-[var(--oa-ink-1)]">
                加载模型连接配置失败
              </p>
              {errorMessage ? (
                <p className="mt-1 text-oa-meta text-[var(--oa-ink-3)]">
                  {errorMessage}
                </p>
              ) : null}
              <div className="mt-4">
                <OaButton variant="secondary" size="sm" onClick={onRetry}>
                  重试
                </OaButton>
              </div>
            </div>
          ) : (
            <>
              {/* Upper section: Five model slot bindings */}
              {currentTab === "slots" ? (
              <section
                key="provider-tab-slots"
                aria-label="五槽位模型绑定"
                className={`${hasTabSwitched ? "oa-stage-enter " : ""}space-y-3`}
              >
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <div>
                    <h2 className="text-oa-lead font-semibold text-[var(--oa-ink-1)]">
                      功能槽位绑定
                    </h2>
                    <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                      为{MODEL_SLOT_META.map((m) => m.label).join("、")}分别指定端点及模型；支持搜索全部已探测模型。
                    </p>
                  </div>
                </div>

                <ul className="divide-y divide-[var(--oa-rule)]">
                  {MODEL_SLOT_META.map((meta) => {
                    const binding = slotByName.get(meta.slot);
                    const boundProviderId = binding?.providerId ?? null;
                    const boundProvider = boundProviderId
                      ? (providerById.get(boundProviderId) ?? null)
                      : null;
                    const compatibleProviders = sortedProviders.filter((p) =>
                      isProviderKindSupportedForSlot(p.kind, meta.slot),
                    );
                    const incompatibleProviders = sortedProviders.filter(
                      (p) => !isProviderKindSupportedForSlot(p.kind, meta.slot),
                    );
                    const firstIncompatible = incompatibleProviders[0];
                    const unsupportedSummary = firstIncompatible
                      ? (getSlotUnsupportedReason(
                          firstIncompatible.kind,
                          meta.slot,
                        ) ?? "部分协议不支持该槽位")
                      : null;
                    const allProvidersUnsupported =
                      sortedProviders.length > 0 &&
                      compatibleProviders.length === 0;

                    const modelValue =
                      slotModelDrafts[meta.slot] ?? binding?.modelId ?? "";
                    const modelOptions = boundProvider
                      ? [
                          ...(probedModels[boundProvider.id] ?? []),
                          ...(boundProvider.defaultModel
                            ? [boundProvider.defaultModel]
                            : []),
                          ...(modelValue ? [modelValue] : []),
                        ]
                      : [];
                    const isSlotBusy = savingSlot === meta.slot;
                    const isSlotProbing =
                      boundProvider !== null &&
                      probingKey === boundProvider.id;

                    const isDirectorSlot = meta.slot === "director";
                    const directorFallbackProvider =
                      isDirectorSlot && !boundProviderId && resolvedLookupSlot
                        ? (providerById.get(resolvedLookupSlot.providerId) ??
                          null)
                        : null;
                    const fallbackBadgeText = isDirectorSlot
                      ? !boundProviderId
                        ? formatLookupSlotFallbackBadge(resolvedLookupSlot)
                        : null
                      : !boundProviderId && meta.emptyFallback
                        ? meta.emptyFallback
                        : null;
                    const directorFollowsChat =
                      isDirectorSlot &&
                      !boundProviderId &&
                      resolvedLookupSlot?.sourceSlot === "chat";

                    return (
                      <li
                        key={meta.slot}
                        data-testid={`model-slot-row-${meta.slot}`}
                        className="flex flex-col gap-3 py-4 lg:flex-row lg:items-center lg:gap-4"
                      >
                        <div className="min-w-0 lg:w-[300px] lg:shrink-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                              {meta.label}
                            </span>
                            {unsupportedSummary ? (
                              <ActionTooltip
                                disabled={allProvidersUnsupported}
                                disabledReason={unsupportedSummary}
                                tooltip={unsupportedSummary}
                                aria-label={`${meta.label}协议限制说明`}
                                data-testid={`slot-unsupported-${meta.slot}`}
                                className="inline-flex items-center gap-1 rounded-full border border-[var(--oa-line-soft)] px-2 py-0.5 text-oa-micro text-[var(--oa-ink-3)] transition-colors hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-75"
                              >
                                <Info className="size-3" aria-hidden="true" />
                                <span>
                                  {allProvidersUnsupported
                                    ? "当前协议不可用"
                                    : "部分协议受限"}
                                </span>
                              </ActionTooltip>
                            ) : null}
                          </div>
                          {fallbackBadgeText && isDirectorSlot ? (
                            <p className="mt-1.5">
                              <span
                                data-testid={`slot-${meta.slot}-fallback`}
                                className={
                                  directorFollowsChat
                                    ? "inline-flex items-center rounded-[var(--oa-r-card)] border border-[var(--oa-line)] bg-[var(--oa-fill)] px-2 py-0.5 text-oa-micro leading-snug text-[var(--oa-ink-2)]"
                                    : "inline-flex items-center rounded-[var(--oa-r-card)] bg-[var(--oa-fill)] px-2 py-0.5 text-oa-micro leading-snug text-[var(--oa-ink-2)]"
                                }
                              >
                                {fallbackBadgeText}
                              </span>
                            </p>
                          ) : null}
                          <p className="mt-1 text-oa-meta text-[var(--oa-ink-3)]">
                            {meta.description}
                          </p>
                          {isDirectorSlot &&
                          !boundProviderId &&
                          resolvedLookupSlot ? (
                            <p
                              title={`实际执行：${directorFallbackProvider?.name ?? "已绑定端点"}${resolvedLookupSlot.modelId ? ` · ${resolvedLookupSlot.modelId}` : ""}`}
                              className="mt-1 truncate text-oa-micro text-[var(--oa-ink-3)]"
                            >
                              实际执行：
                              {directorFallbackProvider?.name ?? "已绑定端点"}
                              {resolvedLookupSlot.modelId
                                ? ` · ${resolvedLookupSlot.modelId}`
                                : ""}
                            </p>
                          ) : null}
                        </div>

                        <div className="grid min-w-0 flex-1 grid-cols-1 gap-2 sm:grid-cols-[minmax(0,1fr)_minmax(0,1.25fr)_auto]">
                          <OaSelect
                            testId={`slot-provider-${meta.slot}`}
                            ariaLabel={`${meta.label}绑定端点`}
                            disabled={
                              isSlotBusy ||
                              sortedProviders.length === 0 ||
                              allProvidersUnsupported
                            }
                            value={boundProviderId ?? ""}
                            placeholder={meta.emptyFallback ?? "选择端点"}
                            options={sortedProviders.map(
                              (provider): OaSelectOption => {
                                const reason = getSlotUnsupportedReason(
                                  provider.kind,
                                  meta.slot,
                                );
                                return {
                                  value: provider.id,
                                  label: provider.name,
                                  hint: reason ? "不支持" : undefined,
                                  disabled: reason !== null,
                                };
                              },
                            )}
                            footerOption={
                              meta.emptyFallback
                                ? { value: "", label: meta.emptyFallback }
                                : undefined
                            }
                            onValueChange={(nextProviderId) => {
                              void handleProviderChange(
                                meta.slot,
                                nextProviderId,
                              );
                            }}
                          />

                          <ModelCombobox
                            slotKind={meta.probeKind}
                            key={`${meta.slot}:${boundProviderId ?? "none"}`}
                            testId={`slot-model-${meta.slot}`}
                            ariaLabel={`${meta.label}模型标识`}
                            disabled={!boundProvider || isSlotBusy}
                            value={modelValue}
                            options={modelOptions}
                            placeholder={
                              boundProvider
                                ? "搜索或输入模型标识…"
                                : "选择端点后配置模型"
                            }
                            allowClear={false}
                            onChange={(nextVal) =>
                              setSlotModelDrafts((prev) => ({
                                ...prev,
                                [meta.slot]: nextVal,
                              }))
                            }
                            onCommit={(committed) => {
                              void handleModelCommit(
                                meta.slot,
                                boundProviderId,
                                committed,
                              );
                            }}
                          />

                          <ActionTooltip
                            tooltip="探测该端点并拉取可用模型列表"
                            disabled={!boundProvider || isSlotProbing}
                            disabledReason={
                              !boundProvider
                                ? "请先绑定模型端点"
                                : "正在探测端点…"
                            }
                            aria-label={`探测${meta.label}端点模型`}
                            onClick={() => {
                              if (!boundProvider) {
                                return;
                              }
                              void onProbeProvider(
                                {
                                  providerId: boundProvider.id,
                                  probeKind: meta.probeKind,
                                  modelId: modelValue.trim() || undefined,
                                },
                                {
                                  cacheKey: boundProvider.id,
                                  label: boundProvider.name,
                                },
                              );
                            }}
                            className="inline-flex h-[38px] w-[38px] shrink-0 items-center justify-center rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] text-[var(--oa-ink-3)] transition-[border-color,background-color,color] duration-[140ms] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-35"
                          >
                            <RefreshCw
                              aria-hidden="true"
                              className={`size-3.5 ${isSlotProbing ? "animate-spin" : ""}`}
                            />
                          </ActionTooltip>
                        </div>
                      </li>
                    );
                  })}
                </ul>
              </section>
              ) : (
              /* Lower section: Provider endpoints list */
              <section
                key="provider-tab-endpoints"
                aria-label="模型端点清单"
                className={`${hasTabSwitched ? "oa-stage-enter " : ""}space-y-4`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-oa-lead font-semibold text-[var(--oa-ink-1)]">
                      端点清单
                    </h2>
                    <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                      支持两阶段连通性探测（模型目录不可用时自动回退最小对话或向量探针）。
                    </p>
                  </div>
                  <span className="inline-flex items-center gap-1.5 text-oa-micro text-[var(--oa-ink-3)]">
                    <Shield className="size-3.5" aria-hidden="true" />
                    <span>
                      出站代理：{outboundProxyConfigured ? "服务端已就绪" : "未配置"}
                    </span>
                  </span>
                </div>

                {sortedProviders.length > 0 ? (
                  <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
                    <label className="relative flex min-w-0 flex-1 items-center sm:max-w-xs">
                      <Search
                        aria-hidden="true"
                        className="pointer-events-none absolute left-3 size-3.5 text-[var(--oa-ink-3)]"
                      />
                      <input
                        type="text"
                        data-testid="provider-search-input"
                        aria-label="筛选模型端点"
                        value={endpointQuery}
                        placeholder="搜索名称、地址或默认模型…"
                        onCompositionStart={ime.compositionProps.onCompositionStart}
                        onCompositionEnd={(e) => {
                          ime.compositionProps.onCompositionEnd(e);
                          setDeferredQuery(e.currentTarget.value);
                        }}
                        onChange={(e) => {
                          const next = e.target.value;
                          setEndpointQuery(next);
                          const native = e.nativeEvent as {
                            readonly isComposing?: boolean;
                          };
                          if (!native.isComposing) {
                            setDeferredQuery(next);
                          }
                        }}
                        onKeyDown={(e) => {
                          if (ime.isConfirmBlocked(e)) {
                            if (e.key === "Escape" || e.key === "Enter") {
                              e.stopPropagation();
                            }
                            return;
                          }
                          if (e.key === "Escape" && endpointQuery.length > 0) {
                            e.preventDefault();
                            setEndpointQuery("");
                            setDeferredQuery("");
                          }
                        }}
                        className="w-full rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] py-1.5 pr-7 pl-8 text-oa-ctl text-[var(--oa-ink-1)] placeholder:text-[var(--oa-ink-3)] transition-[border-color,background-color] duration-[140ms] hover:border-[var(--oa-line)] focus:border-[var(--oa-line-hover)] focus:bg-[var(--oa-field-focus)] focus:outline-none"
                      />
                      {endpointQuery.length > 0 ? (
                        <button
                          type="button"
                          aria-label="清空端点搜索"
                          onClick={() => {
                            setEndpointQuery("");
                            setDeferredQuery("");
                          }}
                          className="absolute right-1.5 inline-flex size-5 items-center justify-center rounded-full text-[var(--oa-ink-3)] hover:text-[var(--oa-ink-1)]"
                        >
                          <X className="size-3" aria-hidden="true" />
                        </button>
                      ) : null}
                    </label>
                    <div
                      role="group"
                      aria-label="按协议筛选端点"
                      className="flex flex-wrap items-center gap-1"
                    >
                      {PROTOCOL_FILTER_OPTIONS.map((opt) => {
                        const active = protocolFilter === opt.value;
                        return (
                          <button
                            key={opt.value}
                            type="button"
                            data-testid={`provider-filter-${opt.value}`}
                            aria-pressed={active}
                            onClick={() => setProtocolFilter(opt.value)}
                            className={`rounded-full px-2.5 py-1 text-oa-meta transition-[background-color,color] duration-[120ms] ${
                              active
                                ? "bg-[var(--oa-gold-soft)] font-medium text-[var(--oa-gold)]"
                                : "text-[var(--oa-ink-3)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)]"
                            }`}
                          >
                            {opt.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : null}

                {sortedProviders.length === 0 ? (
                  <div
                    data-testid="provider-list-empty"
                    className="relative flex flex-col items-center justify-center py-16 text-center"
                  >
                    <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                      <CassiniArcs />
                    </div>
                    <div className="relative z-[var(--oa-z-base)] max-w-sm">
                      <p className="text-oa-lead font-medium text-[var(--oa-ink-1)]">
                        尚未配置任何模型端点
                      </p>
                      <p className="mt-2 text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                        添加 OpenAI 兼容、Anthropic 或 Google Gemini 端点后，即可绑定主对话槽位开始演绎。
                      </p>
                      <div className="mt-5">
                        <OaButton variant="primary" onClick={onCreateProvider}>
                          <Plus className="size-3.5" aria-hidden="true" />
                          <span>新增端点</span>
                        </OaButton>
                      </div>
                    </div>
                  </div>
                ) : filteredProviders.length === 0 ? (
                  <div
                    data-testid="provider-filter-empty"
                    className="py-12 text-center text-oa-meta text-[var(--oa-ink-3)]"
                  >
                    没有匹配的模型端点。
                  </div>
                ) : (
                  <ul className="divide-y divide-[var(--oa-rule)]">
                    {filteredProviders.map((provider) => {
                      const probe = probeResults[provider.id];
                      const isProbing = probingKey === provider.id;
                      const modelCount = probedModels[provider.id]?.length ?? 0;
                      return (
                        <li
                          key={provider.id}
                          data-testid={`provider-row-${provider.id}`}
                          className="group -mx-3.5 flex flex-wrap items-center gap-3 rounded-[var(--oa-r-card)] px-3.5 py-3.5 transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill)]"
                        >
                          <button
                            type="button"
                            data-testid={`provider-open-${provider.id}`}
                            onClick={() => onOpenProvider(provider.id)}
                            className="min-w-0 flex-1 text-left focus-visible:outline-offset-4"
                          >
                            <div className="flex flex-wrap items-center gap-2">
                              {(() => {
                                const isBound = boundProviderIdSet.has(
                                  provider.id,
                                );
                                const statusTitle = probe
                                  ? probe.ok
                                    ? "探测正常"
                                    : "探测异常"
                                  : isBound
                                    ? "已绑定槽位（尚未探测）"
                                    : "尚未探测";
                                return (
                                  <span
                                    title={statusTitle}
                                    aria-hidden="true"
                                    className={`size-2 shrink-0 rounded-full ${
                                      probe
                                        ? probe.ok
                                          ? "bg-[var(--oa-ok)]"
                                          : "bg-[var(--oa-danger)]"
                                        : isBound
                                          ? "border-[1.5px] border-[var(--oa-ok)]/70 bg-transparent"
                                          : "border border-[var(--oa-line)] bg-transparent"
                                    }`}
                                  />
                                );
                              })()}
                              <span className="truncate text-oa-body font-medium text-[var(--oa-ink-1)] transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)]">
                                {provider.name}
                              </span>
                              <OaBadge tone="neutral">
                                {PROVIDER_KIND_LABELS[provider.kind]}
                              </OaBadge>
                              {provider.isBuiltin ? (
                                <OaBadge tone="gold">内置</OaBadge>
                              ) : null}
                              {provider.useOutboundProxy ? (
                                <OaBadge tone="neutral">经代理</OaBadge>
                              ) : null}
                            </div>

                            <div className="oa-tnum mt-1 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                              <span className="max-w-[280px] truncate font-mono">
                                {provider.baseUrl}
                              </span>
                              <span>
                                ·{" "}
                                {provider.hasApiKey
                                  ? `密钥 ${provider.apiKeyMask}`
                                  : "无密钥"}
                              </span>
                              {probe ? (
                                <span
                                  className={`font-mono ${
                                    probe.ok
                                      ? "text-[var(--oa-ok)]"
                                      : "text-[var(--oa-danger)]"
                                  }`}
                                >
                                  · {probe.ok ? "正常" : "异常"}{" "}
                                  {String(probe.latencyMs)} ms
                                  {modelCount > 0
                                    ? ` (${String(modelCount)} 模型)`
                                    : ""}
                                </span>
                              ) : null}
                            </div>
                          </button>

                          <div className="flex shrink-0 items-center gap-1.5">
                            <OaButton
                              variant="secondary"
                              size="sm"
                              disabled={isProbing}
                              data-testid={`provider-probe-${provider.id}`}
                              onClick={() => {
                                void onProbeProvider(
                                  {
                                    providerId: provider.id,
                                    probeKind: "auto",
                                  },
                                  {
                                    cacheKey: provider.id,
                                    label: provider.name,
                                  },
                                );
                              }}
                            >
                              <Activity
                                aria-hidden="true"
                                className={`size-3.5 ${isProbing ? "animate-pulse" : ""}`}
                              />
                              <span>{isProbing ? "探测中…" : "探测"}</span>
                            </OaButton>
                            <ChevronRight
                              aria-hidden="true"
                              className="size-4 text-[var(--oa-ink-4)]"
                            />
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </section>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
