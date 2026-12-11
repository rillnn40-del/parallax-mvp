import { Collapsible } from "@base-ui/react/collapsible";
import type {
  CreateLorebookEntryInput,
  LorebookDto,
  LorebookEntryDto,
  SelectiveLogic,
  UpdateLorebookEntryInput,
} from "@parallax/shared";
import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { ConfirmDialog } from "../shared/ConfirmDialog.tsx";
import { DirtySaveBar } from "../shared/DirtySaveBar.tsx";
import {
  DelayedSkeleton,
  OaButton,
  OaInput,
  OaSelect,
  OaSwitch,
  OaTextarea,
  StageHeader,
} from "../shared/Primitives.tsx";
import {
  parseCommaList,
  parseIntegerDraft,
  parseNullableNumberPatch,
} from "../shared/numberDraft.ts";
import type { SearchScope } from "../shared/ScopedSearchInput.tsx";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";
import {
  LORE_POSITION_OPTIONS,
  type LoreEntryMutationResult,
  SELECTIVE_LOGIC_OPTIONS,
  entryMatchesQuery,
  getLoreEntryDisplayTitle,
  sortLoreEntries,
} from "./useLorebooks.ts";

export interface LoreEntryEditViewProps {
  readonly lorebook: LorebookDto | null;
  readonly entry: LorebookEntryDto | null;
  readonly isCreate: boolean;
  readonly isMissing: boolean;
  readonly activeQuery?: string;
  readonly activeSearchScope?: SearchScope;
  readonly onBack: () => void;
  readonly onNavigateEntry: (entryId: string) => void;
  readonly onCreateEntry: (
    lorebookId: string,
    input: CreateLorebookEntryInput,
  ) => Promise<LoreEntryMutationResult>;
  readonly onUpdateEntry: (
    lorebookId: string,
    entryId: string,
    input: UpdateLorebookEntryInput,
  ) => Promise<LoreEntryMutationResult>;
  readonly onDeleteEntry: (
    lorebookId: string,
    entryId: string,
  ) => Promise<boolean>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

function stringArraysEqual(
  a: readonly string[],
  b: readonly string[],
): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

interface LoreEntryFormBodyProps {
  readonly lorebookId: string;
  readonly initialEntry: LorebookEntryDto | null;
  readonly isCreate: boolean;
  readonly onBack: () => void;
  readonly onCreateEntry: LoreEntryEditViewProps["onCreateEntry"];
  readonly onUpdateEntry: LoreEntryEditViewProps["onUpdateEntry"];
  readonly onRequestDelete: () => void;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

function LoreEntryFormBody({
  lorebookId,
  initialEntry,
  isCreate,
  onBack,
  onCreateEntry,
  onUpdateEntry,
  onRequestDelete,
  onRegisterDirtyGuard,
}: LoreEntryFormBodyProps) {
  const baseName = initialEntry?.name ?? "";
  const baseKeys = useMemo(() => initialEntry?.keys ?? [], [initialEntry]);
  const baseKeysText = baseKeys.join(", ");
  const baseSecondaryKeys = useMemo(
    () => initialEntry?.secondaryKeys ?? [],
    [initialEntry],
  );
  const baseSecondaryKeysText = baseSecondaryKeys.join(", ");
  const baseContent = initialEntry?.content ?? "";
  const baseEnabled = initialEntry?.enabled ?? true;
  const baseConstant = initialEntry?.constant ?? false;
  const baseSelective = initialEntry?.selective ?? false;
  const baseSelectiveLogic: SelectiveLogic = initialEntry?.selectiveLogic ?? 0;
  const baseUseRegex = initialEntry?.useRegex ?? false;
  const baseCaseSensitive = initialEntry?.caseSensitive ?? false;
  const baseMatchWholeWords = initialEntry?.matchWholeWords ?? false;
  const basePreventRecursion = initialEntry?.preventRecursion ?? false;
  const baseExcludeRecursion = initialEntry?.excludeRecursion ?? false;
  const baseInsertionOrder = initialEntry?.insertionOrder ?? 100;
  const basePosition = initialEntry?.position ?? "before_char";
  const baseDepth = initialEntry?.depth ?? null;
  const baseSticky = initialEntry?.sticky ?? 0;

  const [name, setName] = useState(baseName);
  const [keysText, setKeysText] = useState(baseKeysText);
  const [secondaryKeysText, setSecondaryKeysText] = useState(
    baseSecondaryKeysText,
  );
  const [content, setContent] = useState(baseContent);
  const [enabled, setEnabled] = useState(baseEnabled);
  const [constant, setConstant] = useState(baseConstant);
  const [selective, setSelective] = useState(baseSelective);
  const [selectiveLogic, setSelectiveLogic] =
    useState<SelectiveLogic>(baseSelectiveLogic);
  const [useRegex, setUseRegex] = useState(baseUseRegex);
  const [caseSensitive, setCaseSensitive] = useState(baseCaseSensitive);
  const [matchWholeWords, setMatchWholeWords] = useState(baseMatchWholeWords);
  const [preventRecursion, setPreventRecursion] = useState(basePreventRecursion);
  const [excludeRecursion, setExcludeRecursion] = useState(baseExcludeRecursion);
  const [orderDraft, setOrderDraft] = useState(String(baseInsertionOrder));
  const [position, setPosition] = useState(basePosition);
  const [depthDraft, setDepthDraft] = useState(
    baseDepth !== null ? String(baseDepth) : "",
  );
  const [stickyDraft, setStickyDraft] = useState(String(baseSticky));
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [isSaving, setIsSaving] = useState(false);

  const parsedKeys = useMemo(() => parseCommaList(keysText), [keysText]);
  const parsedSecondaryKeys = useMemo(
    () => parseCommaList(secondaryKeysText),
    [secondaryKeysText],
  );
  const parsedOrder = parseIntegerDraft(
    orderDraft,
    -9999,
    9999,
    baseInsertionOrder,
  );
  const parsedSticky = parseIntegerDraft(stickyDraft, 0, 100, baseSticky);
  const parsedDepth = parseNullableNumberPatch(depthDraft, {
    min: 0,
    max: 999,
    integer: true,
  });

  const isDirty = useMemo(() => {
    if (isCreate) {
      return (
        name.trim().length > 0 ||
        parsedKeys.length > 0 ||
        content.length > 0 ||
        constant ||
        !enabled
      );
    }
    return (
      name !== baseName ||
      !stringArraysEqual(parsedKeys, baseKeys) ||
      !stringArraysEqual(parsedSecondaryKeys, baseSecondaryKeys) ||
      content !== baseContent ||
      enabled !== baseEnabled ||
      constant !== baseConstant ||
      selective !== baseSelective ||
      selectiveLogic !== baseSelectiveLogic ||
      useRegex !== baseUseRegex ||
      caseSensitive !== baseCaseSensitive ||
      matchWholeWords !== baseMatchWholeWords ||
      preventRecursion !== basePreventRecursion ||
      excludeRecursion !== baseExcludeRecursion ||
      (parsedOrder.valid && parsedOrder.value !== baseInsertionOrder) ||
      position !== basePosition ||
      (parsedDepth.valid && parsedDepth.value !== baseDepth) ||
      (parsedSticky.valid && parsedSticky.value !== baseSticky)
    );
  }, [
    baseCaseSensitive,
    baseConstant,
    baseContent,
    baseDepth,
    baseEnabled,
    baseExcludeRecursion,
    baseInsertionOrder,
    baseKeys,
    baseMatchWholeWords,
    baseName,
    basePosition,
    basePreventRecursion,
    baseSecondaryKeys,
    baseSelective,
    baseSelectiveLogic,
    baseSticky,
    baseUseRegex,
    caseSensitive,
    constant,
    content,
    enabled,
    excludeRecursion,
    isCreate,
    matchWholeWords,
    name,
    parsedDepth.valid,
    parsedDepth.value,
    parsedKeys,
    parsedOrder.valid,
    parsedOrder.value,
    parsedSecondaryKeys,
    parsedSticky.valid,
    parsedSticky.value,
    position,
    preventRecursion,
    selective,
    selectiveLogic,
    useRegex,
  ]);

  const canSave =
    content.trim().length > 0 &&
    parsedOrder.valid &&
    parsedSticky.valid &&
    parsedDepth.valid &&
    !isSaving;

  const advancedSummary = useMemo(() => {
    const tags: string[] = [];
    if (selective) {
      tags.push("次关键词");
    }
    if (useRegex) {
      tags.push("正则");
    }
    if (caseSensitive) {
      tags.push("区分大小写");
    }
    if (matchWholeWords) {
      tags.push("全词");
    }
    if (preventRecursion || excludeRecursion) {
      tags.push("递归隔离");
    }
    if (parsedSticky.value > 0) {
      tags.push(`粘滞 ${String(parsedSticky.value)} 轮`);
    }
    if (position !== "before_char") {
      const label =
        LORE_POSITION_OPTIONS.find((p) => p.value === position)?.label ??
        position;
      tags.push(label);
    }
    if (parsedDepth.valid && parsedDepth.value !== null) {
      tags.push(`深度 ${String(parsedDepth.value)}`);
    }
    return tags;
  }, [
    caseSensitive,
    excludeRecursion,
    matchWholeWords,
    parsedDepth.valid,
    parsedDepth.value,
    parsedSticky.value,
    position,
    preventRecursion,
    selective,
    useRegex,
  ]);

  const handleDiscard = useCallback(() => {
    setName(baseName);
    setKeysText(baseKeysText);
    setSecondaryKeysText(baseSecondaryKeysText);
    setContent(baseContent);
    setEnabled(baseEnabled);
    setConstant(baseConstant);
    setSelective(baseSelective);
    setSelectiveLogic(baseSelectiveLogic);
    setUseRegex(baseUseRegex);
    setCaseSensitive(baseCaseSensitive);
    setMatchWholeWords(baseMatchWholeWords);
    setPreventRecursion(basePreventRecursion);
    setExcludeRecursion(baseExcludeRecursion);
    setOrderDraft(String(baseInsertionOrder));
    setPosition(basePosition);
    setDepthDraft(baseDepth !== null ? String(baseDepth) : "");
    setStickyDraft(String(baseSticky));
  }, [
    baseCaseSensitive,
    baseConstant,
    baseContent,
    baseDepth,
    baseEnabled,
    baseExcludeRecursion,
    baseInsertionOrder,
    baseKeysText,
    baseMatchWholeWords,
    baseName,
    basePosition,
    basePreventRecursion,
    baseSecondaryKeysText,
    baseSelective,
    baseSelectiveLogic,
    baseSticky,
    baseUseRegex,
  ]);

  const isSavingRef = useRef(false);
  const handleSave = useCallback(
    async (options?: { readonly navigateBack?: boolean }): Promise<boolean> => {
      if (isSavingRef.current) {
        return false;
      }
      if (
        content.trim().length === 0 ||
        !parsedOrder.valid ||
        !parsedSticky.valid ||
        !parsedDepth.valid
      ) {
        return false;
      }
      isSavingRef.current = true;
      setIsSaving(true);
      try {
        if (isCreate || !initialEntry) {
          const res = await onCreateEntry(lorebookId, {
            name,
            keys: parsedKeys,
            secondaryKeys: parsedSecondaryKeys,
            content,
            enabled,
            constant,
            selective,
            selectiveLogic,
            useRegex,
            caseSensitive,
            matchWholeWords,
            preventRecursion,
            excludeRecursion,
            insertionOrder: parsedOrder.value,
            position,
            depth: parsedDepth.value ?? null,
            sticky: parsedSticky.value,
          });
          if (!res.ok) {
            return false;
          }
          if (options?.navigateBack !== false) {
            onRegisterDirtyGuard(null);
            onBack();
          }
          return true;
        }

        const patch: UpdateLorebookEntryInput = {
          ...(name !== baseName ? { name } : {}),
          ...(!stringArraysEqual(parsedKeys, baseKeys)
            ? { keys: parsedKeys }
            : {}),
          ...(!stringArraysEqual(parsedSecondaryKeys, baseSecondaryKeys)
            ? { secondaryKeys: parsedSecondaryKeys }
            : {}),
          ...(content !== baseContent ? { content } : {}),
          ...(enabled !== baseEnabled ? { enabled } : {}),
          ...(constant !== baseConstant ? { constant } : {}),
          ...(selective !== baseSelective ? { selective } : {}),
          ...(selectiveLogic !== baseSelectiveLogic ? { selectiveLogic } : {}),
          ...(useRegex !== baseUseRegex ? { useRegex } : {}),
          ...(caseSensitive !== baseCaseSensitive ? { caseSensitive } : {}),
          ...(matchWholeWords !== baseMatchWholeWords
            ? { matchWholeWords }
            : {}),
          ...(preventRecursion !== basePreventRecursion
            ? { preventRecursion }
            : {}),
          ...(excludeRecursion !== baseExcludeRecursion
            ? { excludeRecursion }
            : {}),
          ...(parsedOrder.value !== baseInsertionOrder
            ? { insertionOrder: parsedOrder.value }
            : {}),
          ...(position !== basePosition ? { position } : {}),
          ...(parsedDepth.value !== baseDepth
            ? { depth: parsedDepth.value ?? null }
            : {}),
          ...(parsedSticky.value !== baseSticky
            ? { sticky: parsedSticky.value }
            : {}),
        };
        if (Object.keys(patch).length === 0) {
          return true;
        }
        const res = await onUpdateEntry(lorebookId, initialEntry.id, patch);
        if (!res.ok) {
          return false;
        }
        return true;
      } finally {
        isSavingRef.current = false;
        setIsSaving(false);
      }
    },
    [
      baseCaseSensitive,
      baseConstant,
      baseContent,
      baseDepth,
      baseEnabled,
      baseExcludeRecursion,
      baseInsertionOrder,
      baseKeys,
      baseMatchWholeWords,
      baseName,
      basePosition,
      basePreventRecursion,
      baseSecondaryKeys,
      baseSelective,
      baseSelectiveLogic,
      baseSticky,
      baseUseRegex,
      caseSensitive,
      constant,
      content,
      enabled,
      excludeRecursion,
      initialEntry,
      isCreate,
      lorebookId,
      matchWholeWords,
      name,
      onBack,
      onCreateEntry,
      onRegisterDirtyGuard,
      onUpdateEntry,
      parsedDepth.valid,
      parsedDepth.value,
      parsedKeys,
      parsedOrder.valid,
      parsedOrder.value,
      parsedSecondaryKeys,
      parsedSticky.valid,
      parsedSticky.value,
      position,
      preventRecursion,
      selective,
      selectiveLogic,
      useRegex,
    ],
  );

  const isDirtyRef = useRef(isDirty);
  const saveRef = useRef(handleSave);
  const discardRef = useRef(handleDiscard);
  isDirtyRef.current = isDirty;
  saveRef.current = handleSave;
  discardRef.current = handleDiscard;

  useEffect(() => {
    const labelTitle = initialEntry
      ? getLoreEntryDisplayTitle(initialEntry)
      : "新建词条";
    onRegisterDirtyGuard({
      label: isCreate ? "新建词条" : `词条「${labelTitle}」`,
      isDirty: () => isDirtyRef.current,
      isSaving: () => isSavingRef.current,
      save: (opts) =>
        saveRef.current({
          navigateBack: isCreate && opts?.leaveAfter !== true,
        }),
      discard: () => discardRef.current(),
    });
    return () => {
      onRegisterDirtyGuard(null);
    };
  }, [initialEntry, isCreate, onRegisterDirtyGuard]);

  return (
    <>
      <div className="min-h-0 flex-1 overflow-y-auto px-5 pt-4 pb-28 sm:px-8">
        <div className="oa-optical-col oa-col space-y-6">
          {/* Quick core toggles */}
          <div className="flex flex-wrap items-center gap-x-8 gap-y-3">
            <div className="flex items-center gap-3">
              <OaSwitch
                id="lore-entry-enabled"
                testId="lore-entry-edit-enabled"
                checked={enabled}
                onCheckedChange={setEnabled}
              />
              <label
                htmlFor="lore-entry-enabled"
                className="text-oa-body text-[var(--oa-ink-1)]"
              >
                启用此词条
              </label>
            </div>
            <div className="flex items-center gap-3">
              <OaSwitch
                id="lore-entry-constant"
                testId="lore-entry-edit-constant"
                checked={constant}
                onCheckedChange={setConstant}
              />
              <label
                htmlFor="lore-entry-constant"
                className="text-oa-body text-[var(--oa-ink-1)]"
              >
                常驻生效（无需关键词）
              </label>
            </div>
          </div>

          {/* Core field: title */}
          <div>
            <label
              htmlFor="lore-entry-name"
              className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
            >
              词条标题 / 备注
            </label>
            <OaInput
              id="lore-entry-name"
              data-testid="lore-entry-edit-name"
              type="text"
              maxLength={200}
              value={name}
              placeholder="例如：旧城钟楼书店"
              onChange={(e) => setName(e.target.value)}
            />
          </div>

          {/* Core field: primary keys */}
          <div className={constant ? "opacity-55" : ""}>
            <div className="mb-1.5 flex items-center justify-between gap-2 text-oa-meta text-[var(--oa-ink-3)]">
              <label htmlFor="lore-entry-keys">
                主关键词（中英文逗号分隔，支持 {"{{char}}"} / {"{{user}}"}）
              </label>
              <span className="oa-tnum font-mono">
                {String(parsedKeys.length)} 个
              </span>
            </div>
            <OaInput
              id="lore-entry-keys"
              data-testid="lore-entry-edit-keys"
              type="text"
              value={keysText}
              placeholder={
                constant
                  ? "已开启常驻生效，关键词暂不参与触发"
                  : "例如：钟楼, 旧书店, 巷口"
              }
              onChange={(e) => setKeysText(e.target.value)}
            />
          </div>

          {/* Core field: content */}
          <div>
            <div className="mb-1.5 flex items-center justify-between text-oa-meta text-[var(--oa-ink-3)]">
              <label htmlFor="lore-entry-content">注入正文 *</label>
              <span className="oa-tnum font-mono">
                {String(content.length)} 字
              </span>
            </div>
            <OaTextarea
              id="lore-entry-content"
              data-testid="lore-entry-edit-content"
              rows={8}
              value={content}
              placeholder="命中触发条件后注入给模型的设定内容…"
              onChange={(e) => setContent(e.target.value)}
            />
          </div>

          <hr className="border-[var(--oa-rule)]" />

          {/* Default-collapsed advanced trigger rules */}
          <Collapsible.Root
            open={advancedOpen}
            onOpenChange={setAdvancedOpen}
          >
            <Collapsible.Trigger
              data-testid="lore-advanced-toggle"
              className="flex w-full items-center justify-between gap-3 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-4 py-3 text-left transition-[border-color,background-color] duration-[140ms] hover:border-[var(--oa-line)] hover:bg-[var(--oa-fill-soft)]"
            >
              <div className="flex min-w-0 flex-wrap items-center gap-2">
                <SlidersHorizontal
                  className="size-4 shrink-0 text-[var(--oa-ink-3)]"
                  aria-hidden="true"
                />
                <span className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                  高级触发规则
                </span>
                {!advancedOpen && advancedSummary.length > 0 ? (
                  <span className="truncate text-oa-meta text-[var(--oa-gold)]">
                    · {advancedSummary.join(" / ")}
                  </span>
                ) : !advancedOpen ? (
                  <span className="text-oa-meta text-[var(--oa-ink-3)]">
                    · 默认规则（优先级 #{String(parsedOrder.value)}）
                  </span>
                ) : null}
              </div>
              <ChevronRight
                aria-hidden="true"
                className={`size-4 shrink-0 text-[var(--oa-ink-3)] transition-transform duration-[140ms] ${
                  advancedOpen ? "rotate-90" : "rotate-0"
                }`}
              />
            </Collapsible.Trigger>

            <Collapsible.Panel
              data-testid="lore-advanced-panel"
              className="oa-collapsible-panel mt-4 space-y-5 border-l-2 border-[var(--oa-line)] py-1 pl-4"
            >
              {/* Secondary keys + selective logic */}
              <div className="space-y-3">
                <div className="flex items-center gap-3">
                  <OaSwitch
                    id="lore-entry-selective"
                    checked={selective}
                    onCheckedChange={setSelective}
                  />
                  <label
                    htmlFor="lore-entry-selective"
                    className="text-oa-ctl text-[var(--oa-ink-1)]"
                  >
                    启用次关键词联合判定
                  </label>
                </div>

                {selective ? (
                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="lore-selective-logic"
                        className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                      >
                        选择逻辑
                      </label>
                      <OaSelect
                        id="lore-selective-logic"
                        ariaLabel="选择逻辑"
                        value={String(selectiveLogic)}
                        options={SELECTIVE_LOGIC_OPTIONS.map((opt) => ({
                          value: String(opt.value),
                          label: opt.label,
                        }))}
                        onValueChange={(nextVal) => {
                          const num = Number(nextVal);
                          if (num === 0 || num === 1 || num === 2 || num === 3) {
                            setSelectiveLogic(num);
                          }
                        }}
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="lore-secondary-keys"
                        className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                      >
                        次关键词（逗号分隔）
                      </label>
                      <OaInput
                        id="lore-secondary-keys"
                        type="text"
                        value={secondaryKeysText}
                        placeholder="例如：雨夜, 灯塔"
                        onChange={(e) => setSecondaryKeysText(e.target.value)}
                      />
                    </div>
                  </div>
                ) : null}
              </div>

              {/* Matching & recursion switches */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="flex items-center gap-3">
                  <OaSwitch
                    id="lore-entry-regex"
                    checked={useRegex}
                    onCheckedChange={setUseRegex}
                  />
                  <label
                    htmlFor="lore-entry-regex"
                    className="text-oa-ctl text-[var(--oa-ink-2)]"
                  >
                    正则表达式匹配
                  </label>
                </div>
                <div className="flex items-center gap-3">
                  <OaSwitch
                    id="lore-entry-case"
                    checked={caseSensitive}
                    onCheckedChange={setCaseSensitive}
                  />
                  <label
                    htmlFor="lore-entry-case"
                    className="text-oa-ctl text-[var(--oa-ink-2)]"
                  >
                    区分英文大小写
                  </label>
                </div>
                <div className="flex items-center gap-3">
                  <OaSwitch
                    id="lore-entry-whole-words"
                    checked={matchWholeWords}
                    onCheckedChange={setMatchWholeWords}
                  />
                  <label
                    htmlFor="lore-entry-whole-words"
                    className="text-oa-ctl text-[var(--oa-ink-2)]"
                  >
                    英文全词匹配
                  </label>
                </div>
                <div className="flex items-center gap-3">
                  <OaSwitch
                    id="lore-entry-prevent-rec"
                    checked={preventRecursion}
                    onCheckedChange={setPreventRecursion}
                  />
                  <label
                    htmlFor="lore-entry-prevent-rec"
                    className="text-oa-ctl text-[var(--oa-ink-2)]"
                  >
                    禁止触发其他词条
                  </label>
                </div>
                <div className="flex items-center gap-3">
                  <OaSwitch
                    id="lore-entry-exclude-rec"
                    checked={excludeRecursion}
                    onCheckedChange={setExcludeRecursion}
                  />
                  <label
                    htmlFor="lore-entry-exclude-rec"
                    className="text-oa-ctl text-[var(--oa-ink-2)]"
                  >
                    不可被递归触发
                  </label>
                </div>
              </div>

              {/* Numeric timing & placement (numberDraft safe) */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="lore-entry-sticky"
                    className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                  >
                    粘滞保留轮数（0 – 100）
                  </label>
                  <OaInput
                    id="lore-entry-sticky"
                    data-testid="lore-entry-edit-sticky"
                    type="text"
                    inputMode="numeric"
                    value={stickyDraft}
                    onChange={(e) => setStickyDraft(e.target.value)}
                    onBlur={() => {
                      const res = parseIntegerDraft(
                        stickyDraft,
                        0,
                        100,
                        baseSticky,
                      );
                      setStickyDraft(String(res.value));
                    }}
                    className="oa-tnum font-mono"
                  />
                </div>
                <div>
                  <label
                    htmlFor="lore-entry-order"
                    className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                  >
                    排序优先级（越小越靠前）
                  </label>
                  <OaInput
                    id="lore-entry-order"
                    type="text"
                    inputMode="numeric"
                    value={orderDraft}
                    onChange={(e) => setOrderDraft(e.target.value)}
                    onBlur={() => {
                      const res = parseIntegerDraft(
                        orderDraft,
                        -9999,
                        9999,
                        baseInsertionOrder,
                      );
                      setOrderDraft(String(res.value));
                    }}
                    className="oa-tnum font-mono"
                  />
                </div>
                <div>
                  <label
                    htmlFor="lore-entry-position"
                    className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                  >
                    注入位置
                  </label>
                  <OaSelect
                    id="lore-entry-position"
                    ariaLabel="注入位置"
                    value={position}
                    options={LORE_POSITION_OPTIONS}
                    onValueChange={setPosition}
                  />
                </div>
                <div>
                  <label
                    htmlFor="lore-entry-depth"
                    className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                  >
                    插入深度（0 – 999，留空使用默认）
                  </label>
                  <OaInput
                    id="lore-entry-depth"
                    type="text"
                    inputMode="numeric"
                    value={depthDraft}
                    placeholder="默认"
                    onChange={(e) => setDepthDraft(e.target.value)}
                    onBlur={() => {
                      const res = parseNullableNumberPatch(depthDraft, {
                        min: 0,
                        max: 999,
                        integer: true,
                      });
                      if (res.valid) {
                        setDepthDraft(
                          res.value === null || res.value === undefined
                            ? ""
                            : String(res.value),
                        );
                      } else {
                        setDepthDraft(
                          baseDepth !== null ? String(baseDepth) : "",
                        );
                      }
                    }}
                    className="oa-tnum font-mono"
                  />
                </div>
              </div>
            </Collapsible.Panel>
          </Collapsible.Root>

          {!isCreate && initialEntry ? (
            <>
              <hr className="border-[var(--oa-rule)]" />
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-oa-body text-[var(--oa-danger)]">
                    删除词条
                  </div>
                  <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                    永久移除此词条，无法撤销。
                  </p>
                </div>
                <OaButton
                  variant="danger"
                  size="sm"
                  data-testid="lore-entry-delete-btn"
                  onClick={onRequestDelete}
                >
                  <Trash2 className="size-3.5" aria-hidden="true" />
                  <span>删除词条</span>
                </OaButton>
              </div>
            </>
          ) : null}
        </div>
      </div>

      <DirtySaveBar
        isDirty={isDirty}
        isSaving={isSaving}
        canSave={canSave}
        saveLabel={isCreate ? "新增词条" : "保存改动"}
        onDiscard={handleDiscard}
        onSave={() => {
          void handleSave({ navigateBack: isCreate });
        }}
      />
    </>
  );
}

export function LoreEntryEditView({
  lorebook,
  entry,
  isCreate,
  isMissing,
  activeQuery = "",
  activeSearchScope = "all",
  onBack,
  onNavigateEntry,
  onCreateEntry,
  onUpdateEntry,
  onDeleteEntry,
  onRegisterDirtyGuard,
}: LoreEntryEditViewProps) {
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleteBusy, setDeleteBusy] = useState(false);

  const sequenceEntries = useMemo(() => {
    if (!lorebook) {
      return [];
    }
    const sorted = sortLoreEntries(lorebook.entries);
    const normalized = activeQuery.trim().toLowerCase();
    if (!normalized) {
      return sorted;
    }
    const filtered = sorted.filter((item) =>
      entryMatchesQuery(item, normalized, activeSearchScope),
    );
    if (entry && !filtered.some((item) => item.id === entry.id)) {
      return sorted;
    }
    return filtered;
  }, [activeQuery, activeSearchScope, entry, lorebook]);

  const currentIndex =
    !isCreate && entry
      ? sequenceEntries.findIndex((item) => item.id === entry.id)
      : -1;
  const prevEntry =
    currentIndex > 0 ? (sequenceEntries[currentIndex - 1] ?? null) : null;
  const nextEntry =
    currentIndex >= 0 && currentIndex < sequenceEntries.length - 1
      ? (sequenceEntries[currentIndex + 1] ?? null)
      : null;

  const formKey = isCreate
    ? `new:${lorebook?.id ?? "none"}`
    : `${lorebook?.id ?? "none"}:${entry?.id ?? "none"}`;

  return (
    <div
      data-testid="lore-entry-edit-view"
      className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <StageHeader
        left={
          <div className="flex min-w-0 items-center gap-1.5 text-oa-body">
            <button
              type="button"
              data-testid="lore-entry-back-btn"
              onClick={onBack}
              className="inline-flex max-w-[180px] shrink-0 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2 py-1 text-[var(--oa-ink-2)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)] sm:max-w-[240px]"
            >
              <ArrowLeft className="size-4 shrink-0" aria-hidden="true" />
              <span className="truncate">{lorebook?.name ?? "世界书"}</span>
            </button>
            <span className="text-[var(--oa-ink-4)]" aria-hidden="true">
              /
            </span>
            <h1 className="truncate font-semibold text-[var(--oa-ink-1)]">
              {isCreate
                ? "新增词条"
                : entry
                  ? getLoreEntryDisplayTitle(entry)
                  : "词条详情"}
            </h1>
          </div>
        }
        right={
          !isCreate && entry && currentIndex >= 0 ? (
            <div className="flex shrink-0 items-center gap-1">
              <ActionTooltip
                tooltip="上一条词条"
                disabled={!prevEntry}
                disabledReason="已是第一条词条"
                data-testid="lore-prev-entry-btn"
                onClick={() => {
                  if (prevEntry) {
                    onNavigateEntry(prevEntry.id);
                  }
                }}
                className="inline-flex h-8 items-center gap-1 rounded-[var(--oa-r-ctl)] border border-[var(--oa-line-soft)] px-2.5 text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,border-color,color] duration-[140ms] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ChevronLeft className="size-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">上一条</span>
              </ActionTooltip>
              <span className="oa-tnum hidden px-1.5 font-mono text-oa-micro text-[var(--oa-ink-3)] md:inline">
                {String(currentIndex + 1)} / {String(sequenceEntries.length)}
              </span>
              <ActionTooltip
                tooltip="下一条词条"
                disabled={!nextEntry}
                disabledReason="已是最后一条词条"
                data-testid="lore-next-entry-btn"
                onClick={() => {
                  if (nextEntry) {
                    onNavigateEntry(nextEntry.id);
                  }
                }}
                className="inline-flex h-8 items-center gap-1 rounded-[var(--oa-r-ctl)] border border-[var(--oa-line-soft)] px-2.5 text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,border-color,color] duration-[140ms] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <span className="hidden sm:inline">下一条</span>
                <ChevronRight className="size-3.5" aria-hidden="true" />
              </ActionTooltip>
            </div>
          ) : null
        }
      />

      {isMissing ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center">
          <p className="text-oa-body text-[var(--oa-ink-1)]">
            未找到该词条，可能已被删除
          </p>
          <OaButton variant="secondary" size="sm" onClick={onBack}>
            返回词条清单
          </OaButton>
        </div>
      ) : !lorebook || (!isCreate && !entry) ? (
        <div className="min-h-0 flex-1 overflow-y-auto px-5 pt-6 sm:px-8">
          <div className="oa-optical-col oa-col space-y-4">
            <DelayedSkeleton className="h-10 w-64 rounded-[var(--oa-r-card)]" />
            <DelayedSkeleton className="h-32 w-full rounded-[var(--oa-r-panel)]" />
          </div>
        </div>
      ) : (
        <LoreEntryFormBody
          key={formKey}
          lorebookId={lorebook.id}
          initialEntry={isCreate ? null : entry}
          isCreate={isCreate}
          onBack={onBack}
          onCreateEntry={onCreateEntry}
          onUpdateEntry={onUpdateEntry}
          onRequestDelete={() => setDeleteOpen(true)}
          onRegisterDirtyGuard={onRegisterDirtyGuard}
        />
      )}

      <ConfirmDialog
        open={deleteOpen}
        onOpenChange={(open) => {
          if (!open && !deleteBusy) {
            setDeleteOpen(false);
          }
        }}
        title="删除此词条？"
        description={
          entry
            ? `将永久移除词条「${getLoreEntryDisplayTitle(entry)}」，无法撤销。`
            : ""
        }
        confirmLabel="确认删除"
        cancelLabel="取消"
        tone="danger"
        busy={deleteBusy}
        testId="delete-lore-entry-dialog"
        onConfirm={async () => {
          if (!lorebook || !entry) {
            return;
          }
          setDeleteBusy(true);
          const ok = await onDeleteEntry(lorebook.id, entry.id);
          setDeleteBusy(false);
          if (ok) {
            setDeleteOpen(false);
            onRegisterDirtyGuard(null);
            onBack();
          }
        }}
      />
    </div>
  );
}
