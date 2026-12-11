import { Collapsible } from "@base-ui/react/collapsible";
import type {
  CreatePromptPresetInput,
  PromptPresetDto,
  ReplacePromptBlocksInput,
  UpdatePromptPresetInput,
} from "@parallax/shared";
import {
  ArrowDown,
  ArrowUp,
  ChevronRight,
  Copy,
  GripVertical,
  Lock,
  Plus,
  Settings2,
  Trash2,
} from "lucide-react";
import {
  type DragEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { PresetSubTab } from "../navigation.ts";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { DirtySaveBar } from "../shared/DirtySaveBar.tsx";
import { EditStageScaffold } from "../shared/EditStageScaffold.tsx";
import {
  DelayedSkeleton,
  OaBadge,
  OaButton,
  OaInput,
  OaSelect,
  OaSwitch,
  OaTextarea,
  SegmentedControl,
} from "../shared/Primitives.tsx";
import { formatInteger, formatTokenCount } from "../shared/format.ts";
import { useDirtySaveGuard } from "../shared/useDirtySaveGuard.ts";
import { useHasTabSwitched } from "../shared/useTabReveal.ts";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";
import {
  BLOCK_ROLE_LABELS,
  CORE_ANCHOR_DESCRIPTIONS,
  type EditablePromptBlock,
  PRESET_MACRO_CHIPS,
  type PresetMutationResult,
  classifyBlockZone,
  estimatePromptTokens,
  groupBlocksForPreview,
  isCoreAnchorBlock,
  makeUniqueBlockIdentifier,
  normalizeBlocksForPayload,
  reorderBlockList,
  toEditableBlocks,
} from "./usePresets.ts";

export interface PresetEditViewProps {
  readonly preset: PromptPresetDto | null;
  readonly isCreate: boolean;
  readonly isMissing: boolean;
  readonly totalPresetCount: number;
  readonly activeTab: PresetSubTab;
  readonly onTabChange: (tab: PresetSubTab) => void;
  readonly onBack: () => void;
  readonly onCreatePreset: (
    input: CreatePromptPresetInput,
  ) => Promise<PresetMutationResult>;
  readonly onUpdateMeta: (
    id: string,
    input: UpdatePromptPresetInput,
    options?: { readonly silentSuccess?: boolean },
  ) => Promise<PresetMutationResult>;
  readonly onSaveBlocks: (
    id: string,
    input: ReplacePromptBlocksInput,
    options?: { readonly silentSuccess?: boolean },
  ) => Promise<PresetMutationResult>;
  readonly onDeletePreset: (id: string, name?: string) => Promise<boolean>;
  readonly onCreatedNavigate: (createdId: string) => void;
  readonly onReloadLatest: () => Promise<unknown>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

const SUB_TAB_OPTIONS = [
  { value: "blocks" as const, label: "编排", testId: "preset-tab-blocks" },
  { value: "preview" as const, label: "编译预览", testId: "preset-tab-preview" },
] as const;

const ZONE_BADGE_LABELS: Readonly<Record<string, string>> = {
  static: "静态前缀",
  dynamic: "动态上下文",
  history: "历史消息",
  tail: "后置指令",
};

function blocksMatch(
  a: readonly EditablePromptBlock[],
  b: readonly EditablePromptBlock[],
): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    const left = a[i];
    const right = b[i];
    if (!left || !right) {
      return false;
    }
    if (
      left.identifier !== right.identifier ||
      left.name !== right.name ||
      left.role !== right.role ||
      left.content !== right.content ||
      left.enabled !== right.enabled
    ) {
      return false;
    }
  }
  return true;
}

interface PresetEditFormBodyProps {
  readonly initialPreset: PromptPresetDto | null;
  readonly isCreate: boolean;
  readonly isLastPreset: boolean;
  readonly activeTab: PresetSubTab;
  readonly latestVersion: number;
  readonly addBlockTrigger: number;
  readonly onCreatePreset: PresetEditViewProps["onCreatePreset"];
  readonly onUpdateMeta: PresetEditViewProps["onUpdateMeta"];
  readonly onSaveBlocks: PresetEditViewProps["onSaveBlocks"];
  readonly onCreatedNavigate: PresetEditViewProps["onCreatedNavigate"];
  readonly onRequestDelete: () => void;
  readonly onReloadLatestQuiet: () => Promise<unknown>;
  readonly onTriggerReload: () => Promise<void>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

function PresetEditFormBody({
  initialPreset,
  isCreate,
  isLastPreset,
  activeTab,
  latestVersion,
  addBlockTrigger,
  onCreatePreset,
  onUpdateMeta,
  onSaveBlocks,
  onCreatedNavigate,
  onRequestDelete,
  onReloadLatestQuiet,
  onTriggerReload,
  onRegisterDirtyGuard,
}: PresetEditFormBodyProps) {
  const baseName = initialPreset?.name ?? "";
  const baseIsDefault = initialPreset?.isDefault ?? false;
  const baseAntiGodmodding = initialPreset?.antiGodmoddingDefault ?? true;
  const baseBlocks = useMemo(
    () => (initialPreset ? toEditableBlocks(initialPreset.blocks) : []),
    [initialPreset],
  );

  const [name, setName] = useState(baseName);
  const [isDefault, setIsDefault] = useState(baseIsDefault);
  const [antiGodmodding, setAntiGodmodding] = useState(baseAntiGodmodding);
  const [blocks, setBlocks] = useState<EditablePromptBlock[]>(() => [
    ...baseBlocks,
  ]);
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [expectedVersion, setExpectedVersion] = useState<number>(
    initialPreset?.version ?? 1,
  );
  const [isSaving, setIsSaving] = useState(false);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);

  // Drag-and-drop visual indicator state
  const [draggingIndex, setDraggingIndex] = useState<number | null>(null);
  const [dropIndicator, setDropIndicator] = useState<{
    readonly index: number;
    readonly position: "before" | "after";
  } | null>(null);

  const editorTextareaRefs = useRef<Map<string, HTMLTextAreaElement>>(
    new Map(),
  );
  const prevAddTriggerRef = useRef(addBlockTrigger);

  const blocksRef = useRef(blocks);
  blocksRef.current = blocks;

  // Handle top-bar `+ 新增段落` action (avoid nested setState inside updater under StrictMode)
  useEffect(() => {
    if (addBlockTrigger === prevAddTriggerRef.current || isCreate) {
      return;
    }
    prevAddTriggerRef.current = addBlockTrigger;
    const current = blocksRef.current;
    if (current.length >= 64) {
      return;
    }
    const identifier = makeUniqueBlockIdentifier(current, "custom_prompt");
    const localKey = `new-${identifier}-${String(Date.now())}`;
    const newBlock: EditablePromptBlock = {
      localKey,
      identifier,
      name: "自定义指令段落",
      role: "system",
      content: "",
      enabled: true,
      sortOrder: (current.length + 1) * 10,
    };
    const historyIdx = current.findIndex((b) => b.identifier === "chat_history");
    const next = [...current];
    if (historyIdx >= 0) {
      next.splice(historyIdx, 0, newBlock);
    } else {
      next.push(newBlock);
    }
    setBlocks(next.map((item, idx) => ({ ...item, sortOrder: (idx + 1) * 10 })));
    setExpandedKey(localKey);
  }, [addBlockTrigger, isCreate]);

  const metaDirty = useMemo(() => {
    if (isCreate) {
      return name.trim().length > 0;
    }
    return (
      name.trim() !== baseName.trim() ||
      isDefault !== baseIsDefault ||
      antiGodmodding !== baseAntiGodmodding
    );
  }, [
    antiGodmodding,
    baseAntiGodmodding,
    baseIsDefault,
    baseName,
    isCreate,
    isDefault,
    name,
  ]);

  const blocksDirty = useMemo(
    () => (!isCreate ? !blocksMatch(blocks, baseBlocks) : false),
    [baseBlocks, blocks, isCreate],
  );

  const isDirty = metaDirty || blocksDirty;

  useEffect(() => {
    if (!isCreate && !isDirty && !conflictMessage) {
      setExpectedVersion(latestVersion);
    }
  }, [conflictMessage, isCreate, isDirty, latestVersion]);

  const hasTabSwitched = useHasTabSwitched(activeTab);

  const canSave =
    name.trim().length > 0 &&
    (isCreate ||
      (blocks.length >= 1 && blocks.every((b) => b.name.trim().length > 0))) &&
    !isSaving;

  const handleDiscard = useCallback(() => {
    setName(baseName);
    setIsDefault(baseIsDefault);
    setAntiGodmodding(baseAntiGodmodding);
    setBlocks([...baseBlocks]);
    setConflictMessage(null);
  }, [baseAntiGodmodding, baseBlocks, baseIsDefault, baseName]);

  const isSavingRef = useRef(false);
  const handleSave = useCallback(
    async (options?: {
      readonly navigateOnCreate?: boolean;
    }): Promise<boolean> => {
      if (isSavingRef.current) {
        return false;
      }
      const trimmedName = name.trim();
      if (trimmedName.length === 0) {
        return false;
      }
      isSavingRef.current = true;
      setIsSaving(true);
      setConflictMessage(null);
      try {
        if (isCreate || !initialPreset) {
          const res = await onCreatePreset({
            name: trimmedName,
            isDefault,
            antiGodmoddingDefault: antiGodmodding,
          });
          if (!res.ok) {
            return false;
          }
          if (options?.navigateOnCreate !== false) {
            onRegisterDirtyGuard(null);
            onCreatedNavigate(res.preset.id);
          }
          return true;
        }

        let currentVersion = expectedVersion;

        if (metaDirty) {
          const patch: UpdatePromptPresetInput = {
            expectedVersion: currentVersion,
            ...(trimmedName !== baseName.trim() ? { name: trimmedName } : {}),
            ...(isDefault !== baseIsDefault ? { isDefault } : {}),
            ...(antiGodmodding !== baseAntiGodmodding
              ? { antiGodmoddingDefault: antiGodmodding }
              : {}),
          };
          const metaRes = await onUpdateMeta(initialPreset.id, patch, {
            silentSuccess: blocksDirty,
          });
          if (!metaRes.ok) {
            if (metaRes.isConflict) {
              setConflictMessage(metaRes.message);
              void onReloadLatestQuiet();
            }
            return false;
          }
          currentVersion = metaRes.preset.version;
          setExpectedVersion(currentVersion);
        }

        if (blocksDirty) {
          const blockRes = await onSaveBlocks(initialPreset.id, {
            blocks: normalizeBlocksForPayload(blocks),
            expectedVersion: currentVersion,
          });
          if (!blockRes.ok) {
            if (blockRes.isConflict) {
              setConflictMessage(blockRes.message);
              void onReloadLatestQuiet();
            }
            return false;
          }
          setExpectedVersion(blockRes.preset.version);
        }

        return true;
      } finally {
        isSavingRef.current = false;
        setIsSaving(false);
      }
    },
    [
      antiGodmodding,
      baseAntiGodmodding,
      baseIsDefault,
      baseName,
      blocks,
      blocksDirty,
      expectedVersion,
      initialPreset,
      isCreate,
      isDefault,
      metaDirty,
      name,
      onCreatePreset,
      onCreatedNavigate,
      onRegisterDirtyGuard,
      onReloadLatestQuiet,
      onSaveBlocks,
      onUpdateMeta,
    ],
  );

  useDirtySaveGuard({
    label: isCreate ? "新建提示词预设" : `预设「${baseName || "未命名"}」`,
    isDirty,
    isSavingRef,
    onSave: (opts) =>
      handleSave({ navigateOnCreate: opts?.leaveAfter !== true }),
    onDiscard: handleDiscard,
    onRegisterDirtyGuard,
  });

  const updateBlock = (
    localKey: string,
    patch: Partial<EditablePromptBlock>,
  ) => {
    setBlocks((prev) =>
      prev.map((item) =>
        item.localKey === localKey ? { ...item, ...patch } : item,
      ),
    );
  };

  const duplicateBlock = (index: number) => {
    const source = blocks[index];
    if (!source || blocks.length >= 64) {
      return;
    }
    const identifier = makeUniqueBlockIdentifier(blocks, source.identifier);
    const localKey = `dup-${identifier}-${String(Date.now())}`;
    const copy: EditablePromptBlock = {
      localKey,
      identifier,
      name: `${source.name}（副本）`.slice(0, 120),
      role: source.role,
      content: source.content,
      enabled: source.enabled,
      sortOrder: source.sortOrder + 1,
    };
    const next = [...blocks];
    next.splice(index + 1, 0, copy);
    setBlocks(next.map((item, idx) => ({ ...item, sortOrder: (idx + 1) * 10 })));
    setExpandedKey(localKey);
  };

  const deleteBlock = (index: number) => {
    const target = blocks[index];
    if (!target || isCoreAnchorBlock(target.identifier) || blocks.length <= 1) {
      return;
    }
    const next = blocks.filter((_, i) => i !== index);
    setBlocks(next.map((item, idx) => ({ ...item, sortOrder: (idx + 1) * 10 })));
    if (expandedKey === target.localKey) {
      setExpandedKey(null);
    }
  };

  const insertMacro = (localKey: string, snippet: string) => {
    const textarea = editorTextareaRefs.current.get(localKey);
    const block = blocks.find((b) => b.localKey === localKey);
    if (!block) {
      return;
    }
    const start = textarea?.selectionStart ?? block.content.length;
    const end = textarea?.selectionEnd ?? block.content.length;
    const nextValue =
      block.content.slice(0, start) + snippet + block.content.slice(end);
    updateBlock(localKey, { content: nextValue });
    window.requestAnimationFrame(() => {
      const target = editorTextareaRefs.current.get(localKey);
      if (target) {
        const pos = start + snippet.length;
        target.focus();
        target.setSelectionRange(pos, pos);
      }
    });
  };

  const handleDragStart = (
    event: DragEvent<HTMLLIElement>,
    index: number,
  ) => {
    setDraggingIndex(index);
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", String(index));
  };

  const handleDragOver = (event: DragEvent<HTMLLIElement>, index: number) => {
    if (draggingIndex === null) {
      return;
    }
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    const rect = event.currentTarget.getBoundingClientRect();
    const midY = rect.top + rect.height / 2;
    const position: "before" | "after" =
      event.clientY < midY ? "before" : "after";
    setDropIndicator({ index, position });
  };

  const handleDrop = (event: DragEvent<HTMLLIElement>, targetIndex: number) => {
    if (draggingIndex === null) {
      return;
    }
    event.preventDefault();
    const rawFrom = draggingIndex;
    const pos = dropIndicator?.position ?? "before";
    setDraggingIndex(null);
    setDropIndicator(null);
    if (!Number.isInteger(rawFrom) || rawFrom < 0) {
      return;
    }
    let destination = pos === "after" ? targetIndex + 1 : targetIndex;
    if (rawFrom < destination) {
      destination -= 1;
    }
    const clamped = Math.max(0, Math.min(blocks.length - 1, destination));
    setBlocks((prev) => reorderBlockList(prev, rawFrom, clamped));
  };

  const handleDragEnd = () => {
    setDraggingIndex(null);
    setDropIndicator(null);
  };

  const previewGroups = useMemo(() => groupBlocksForPreview(blocks), [blocks]);
  const disabledBlockCount = useMemo(
    () => blocks.filter((b) => !b.enabled).length,
    [blocks],
  );
  const totalEstimatedTokens = useMemo(
    () => previewGroups.reduce((acc, g) => acc + g.estimatedTokens, 0),
    [previewGroups],
  );

  const metaFields = (
    <div className="space-y-4">
      <div>
        <label
          htmlFor="preset-name-input"
          className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
        >
          预设名称 *
        </label>
        <OaInput
          id="preset-name-input"
          data-testid="preset-edit-name"
          type="text"
          maxLength={120}
          value={name}
          placeholder="例如：克制文学叙事预设"
          onChange={(e) => setName(e.target.value)}
        />
      </div>

      <div className="flex flex-wrap items-center gap-x-8 gap-y-3">
        <div className="flex items-center gap-3">
          <OaSwitch
            id="preset-default-switch"
            checked={isDefault}
            disabled={!isCreate && baseIsDefault && isLastPreset}
            onCheckedChange={setIsDefault}
          />
          <label
            htmlFor="preset-default-switch"
            className="text-oa-ctl text-[var(--oa-ink-2)]"
          >
            设为当前启用预设
          </label>
        </div>

        <div className="flex items-center gap-3">
          <OaSwitch
            id="preset-anti-gm-switch"
            checked={antiGodmodding}
            onCheckedChange={setAntiGodmodding}
          />
          <label
            htmlFor="preset-anti-gm-switch"
            className="text-oa-ctl text-[var(--oa-ink-2)]"
          >
            默认开启防抢戏守卫（不替玩家决定行动与台词）
          </label>
        </div>
      </div>

      {!isCreate && initialPreset ? (
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--oa-rule)] pt-4">
          <span className="text-oa-meta text-[var(--oa-ink-3)]">
            系统至少保留 1 套可用预设。
          </span>
          <ActionTooltip
            disabled={isLastPreset}
            disabledReason="至少需保留 1 套提示词预设"
            tooltip="永久删除此预设"
            data-testid="preset-edit-delete-btn"
            onClick={onRequestDelete}
            className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full border border-[var(--oa-danger-line)] bg-[var(--oa-danger-soft)] px-3 text-oa-meta font-medium text-[var(--oa-danger)] transition-colors duration-[140ms] hover:bg-[rgba(219,134,140,0.18)] disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Trash2 className="size-3.5" aria-hidden="true" />
            <span>删除预设</span>
          </ActionTooltip>
        </div>
      ) : null}
    </div>
  );

  return (
    <>
      <div className="min-h-0 flex-1 overflow-y-auto px-5 pt-3 pb-28 sm:px-8">
        <div className="oa-optical-col oa-col">
          {isCreate ? (
            <div className="space-y-4 pt-2">
              {metaFields}
              <p className="text-oa-meta text-[var(--oa-ink-3)]">
                创建后将自动生成 5 个核心锚点段落，随后可在编排视图中自由增删与拖拽排序。
              </p>
            </div>
          ) : activeTab === "blocks" ? (
            <div
              key="preset-blocks-pane"
              className={hasTabSwitched ? "oa-stage-enter" : undefined}
            >
              <Collapsible.Root
                open={settingsOpen}
                onOpenChange={setSettingsOpen}
                className="mb-4"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <Collapsible.Trigger
                    data-testid="preset-settings-toggle"
                    className="inline-flex items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2 py-1 text-oa-meta text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
                  >
                    <Settings2 className="size-3.5" aria-hidden="true" />
                    <span>预设属性</span>
                    {metaDirty ? (
                      <span
                        aria-label="预设属性有未保存改动"
                        className="size-1.5 rounded-full bg-[var(--oa-gold)]"
                      />
                    ) : null}
                    <ChevronRight
                      aria-hidden="true"
                      className={`size-3.5 transition-transform duration-[140ms] ${
                        settingsOpen ? "rotate-90" : "rotate-0"
                      }`}
                    />
                  </Collapsible.Trigger>
                  <span className="oa-tnum font-mono text-oa-micro text-[var(--oa-ink-3)]">
                    支持拖拽或 ↑ / ↓ 排序 · 静态指令约{" "}
                    {formatTokenCount(totalEstimatedTokens)}
                  </span>
                </div>
                <Collapsible.Panel className="oa-collapsible-panel mt-3 border-l-2 border-[var(--oa-line)] py-1 pl-4">
                  {metaFields}
                </Collapsible.Panel>
              </Collapsible.Root>

              <ul
                aria-label="提示词段落编排列表"
                data-testid="preset-block-list"
                className="divide-y divide-[var(--oa-rule)]"
              >
                {blocks.map((block, index) => {
                  const isAnchor = isCoreAnchorBlock(block.identifier);
                  const isExpanded = expandedKey === block.localKey;
                  const zone = classifyBlockZone(blocks, index);
                  const tokens = estimatePromptTokens(block.content);
                  const showBeforeLine =
                    dropIndicator?.index === index &&
                    dropIndicator.position === "before" &&
                    draggingIndex !== index;
                  const showAfterLine =
                    dropIndicator?.index === index &&
                    dropIndicator.position === "after" &&
                    draggingIndex !== index;

                  return (
                    <li
                      key={block.localKey}
                      data-testid={`preset-block-item-${block.identifier}`}
                      draggable={!isExpanded}
                      onDragStart={(e) => handleDragStart(e, index)}
                      onDragOver={(e) => handleDragOver(e, index)}
                      onDrop={(e) => handleDrop(e, index)}
                      onDragEnd={handleDragEnd}
                      className={`relative transition-opacity duration-[140ms] ${
                        draggingIndex === index ? "opacity-40" : ""
                      }`}
                    >
                      {showBeforeLine ? (
                        <div
                          aria-hidden="true"
                          data-testid="preset-drop-line"
                          className="pointer-events-none absolute inset-x-0 -top-px z-10 h-[2px] rounded-full bg-[var(--oa-gold)]"
                        />
                      ) : null}

                      <div
                        className={`group -mx-3.5 flex items-center gap-2 rounded-[var(--oa-r-card)] px-3.5 py-2.5 transition-[background-color,opacity] duration-[140ms] hover:bg-[var(--oa-fill)] ${
                          block.enabled ? "" : "opacity-55"
                        }`}
                      >
                        <span
                          aria-hidden="true"
                          title={
                            isExpanded
                              ? "收起编辑区后可拖拽排序"
                              : "按住拖拽排序"
                          }
                          className={`inline-flex size-6 shrink-0 items-center justify-center text-[var(--oa-ink-4)] ${
                            isExpanded
                              ? "opacity-35"
                              : "cursor-grab group-hover:text-[var(--oa-ink-2)] active:cursor-grabbing"
                          }`}
                        >
                          <GripVertical className="size-4" />
                        </span>

                        <button
                          type="button"
                          aria-expanded={isExpanded}
                          data-testid={`preset-block-expand-${block.identifier}`}
                          onClick={() =>
                            setExpandedKey(isExpanded ? null : block.localKey)
                          }
                          className="flex min-w-0 flex-1 items-center gap-2 text-left focus-visible:outline-offset-4"
                        >
                          <ChevronRight
                            aria-hidden="true"
                            className={`size-3.5 shrink-0 text-[var(--oa-ink-3)] transition-transform duration-[140ms] ${
                              isExpanded ? "rotate-90 text-[var(--oa-gold)]" : ""
                            }`}
                          />
                          <span className="truncate text-oa-body font-medium text-[var(--oa-ink-1)]">
                            {block.name}
                          </span>
                          {isAnchor ? (
                            <OaBadge tone="gold">
                              <Lock className="size-2.5" aria-hidden="true" />
                              <span>核心锚点</span>
                            </OaBadge>
                          ) : (
                            <OaBadge tone="neutral">
                              {BLOCK_ROLE_LABELS[block.role]}
                            </OaBadge>
                          )}
                          <span className="hidden text-oa-micro text-[var(--oa-ink-3)] sm:inline">
                            {ZONE_BADGE_LABELS[zone]}
                          </span>
                          <span className="oa-tnum ml-auto hidden font-mono text-oa-micro text-[var(--oa-ink-3)] md:inline">
                            {block.content.trim().length > 0
                              ? `~${formatTokenCount(tokens)}`
                              : isAnchor
                                ? "自动注入"
                                : "空段落"}
                          </span>
                        </button>

                        {/* Accessible keyboard reorder buttons ↑ / ↓ */}
                        <div className="flex shrink-0 items-center gap-0.5">
                          <ActionTooltip
                            tooltip="上移一段"
                            disabled={index === 0}
                            disabledReason="已在最顶部"
                            aria-label={`上移段落「${block.name}」`}
                            data-testid={`preset-block-up-${block.identifier}`}
                            onClick={() =>
                              setBlocks((prev) =>
                                reorderBlockList(prev, index, index - 1),
                              )
                            }
                            className="inline-flex size-7 items-center justify-center rounded-[var(--oa-r-in)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[120ms] hover:bg-[var(--oa-fill-strong)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-30"
                          >
                            <ArrowUp className="size-3.5" aria-hidden="true" />
                          </ActionTooltip>
                          <ActionTooltip
                            tooltip="下移一段"
                            disabled={index === blocks.length - 1}
                            disabledReason="已在最底部"
                            aria-label={`下移段落「${block.name}」`}
                            data-testid={`preset-block-down-${block.identifier}`}
                            onClick={() =>
                              setBlocks((prev) =>
                                reorderBlockList(prev, index, index + 1),
                              )
                            }
                            className="inline-flex size-7 items-center justify-center rounded-[var(--oa-r-in)] text-[var(--oa-ink-3)] transition-[background-color,color] duration-[120ms] hover:bg-[var(--oa-fill-strong)] hover:text-[var(--oa-ink-1)] disabled:cursor-not-allowed disabled:opacity-30"
                          >
                            <ArrowDown className="size-3.5" aria-hidden="true" />
                          </ActionTooltip>
                        </div>

                        <OaSwitch
                          testId={`preset-block-toggle-${block.identifier}`}
                          ariaLabel={`启停段落「${block.name}」`}
                          checked={block.enabled}
                          onCheckedChange={(checked) =>
                            updateBlock(block.localKey, { enabled: checked })
                          }
                        />
                      </div>

                      {/* In-place gold left-line editor */}
                      {isExpanded ? (
                        <div
                          data-testid={`preset-block-editor-${block.identifier}`}
                          className="mt-1 mb-4 ml-5 space-y-4 border-l-2 border-[var(--oa-gold)] py-2 pl-4"
                        >
                          {isAnchor &&
                          CORE_ANCHOR_DESCRIPTIONS[block.identifier] ? (
                            <p className="text-oa-meta text-[var(--oa-ink-3)]">
                              {CORE_ANCHOR_DESCRIPTIONS[block.identifier]}
                            </p>
                          ) : null}

                          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                            <div className="sm:col-span-2">
                              <label
                                htmlFor={`block-name-${block.localKey}`}
                                className="mb-1 block text-oa-meta text-[var(--oa-ink-3)]"
                              >
                                段落标题 *
                              </label>
                              <OaInput
                                id={`block-name-${block.localKey}`}
                                type="text"
                                maxLength={120}
                                value={block.name}
                                onChange={(e) =>
                                  updateBlock(block.localKey, {
                                    name: e.target.value,
                                  })
                                }
                              />
                            </div>
                            <div>
                              <label
                                htmlFor={`block-role-${block.localKey}`}
                                className="mb-1 block text-oa-meta text-[var(--oa-ink-3)]"
                              >
                                消息角色
                              </label>
                              <OaSelect
                                id={`block-role-${block.localKey}`}
                                ariaLabel="消息角色"
                                value={block.role}
                                options={[
                                  { value: "system", label: "系统" },
                                  { value: "user", label: "用户" },
                                  { value: "assistant", label: "助手" },
                                ]}
                                onValueChange={(val) => {
                                  if (
                                    val === "system" ||
                                    val === "user" ||
                                    val === "assistant"
                                  ) {
                                    updateBlock(block.localKey, { role: val });
                                  }
                                }}
                              />
                            </div>
                          </div>

                          <div>
                            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-oa-meta text-[var(--oa-ink-3)]">
                              <label htmlFor={`block-content-${block.localKey}`}>
                                {isAnchor && block.identifier !== "main_system"
                                  ? "补充指令正文（留空则仅注入系统动态内容）"
                                  : "指令正文"}
                              </label>
                              <span className="oa-tnum font-mono text-oa-micro">
                                {formatInteger(block.content.length)} 字 · 约{" "}
                                {formatTokenCount(tokens)}
                              </span>
                            </div>
                            <OaTextarea
                              id={`block-content-${block.localKey}`}
                              ref={(el) => {
                                if (el) {
                                  editorTextareaRefs.current.set(
                                    block.localKey,
                                    el,
                                  );
                                } else {
                                  editorTextareaRefs.current.delete(
                                    block.localKey,
                                  );
                                }
                              }}
                              rows={5}
                              value={block.content}
                              placeholder="输入要注入给模型的叙事规则、文风要求或宏占位符…"
                              onChange={(e) =>
                                updateBlock(block.localKey, {
                                  content: e.target.value,
                                })
                              }
                            />
                            <div className="mt-2 flex flex-wrap items-center gap-1.5">
                              <span className="text-oa-micro text-[var(--oa-ink-3)]">
                                插入占位符：
                              </span>
                              {PRESET_MACRO_CHIPS.map((chip) => (
                                <button
                                  key={chip.snippet}
                                  type="button"
                                  onClick={() =>
                                    insertMacro(block.localKey, chip.snippet)
                                  }
                                  className="inline-flex h-7 items-center gap-1 rounded-full border border-[var(--oa-line-soft)] px-2.5 font-mono text-oa-micro text-[var(--oa-ink-2)] transition-[border-color,color] duration-[120ms] hover:border-[var(--oa-gold-line)] hover:text-[var(--oa-gold)]"
                                >
                                  <span>{chip.label}</span>
                                  <span className="opacity-65">
                                    {chip.snippet}
                                  </span>
                                </button>
                              ))}
                            </div>
                          </div>

                          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                            <span className="font-mono text-oa-micro text-[var(--oa-ink-3)]">
                              区段：{ZONE_BADGE_LABELS[zone]}
                            </span>
                            <div className="flex items-center gap-2">
                              <OaButton
                                variant="ghost"
                                size="sm"
                                disabled={blocks.length >= 64}
                                onClick={() => duplicateBlock(index)}
                              >
                                <Copy className="size-3.5" aria-hidden="true" />
                                <span>复制段落</span>
                              </OaButton>
                              <ActionTooltip
                                disabled={isAnchor || blocks.length <= 1}
                                disabledReason={
                                  isAnchor
                                    ? "核心锚点段落不可删除，可关闭右侧开关暂不注入"
                                    : "至少需保留 1 个段落"
                                }
                                tooltip="删除此自定义段落"
                                data-testid={`preset-block-delete-${block.identifier}`}
                                onClick={() => deleteBlock(index)}
                                className="inline-flex h-8 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-3 text-oa-meta text-[var(--oa-danger)] transition-colors duration-[120ms] hover:bg-[var(--oa-danger-soft)] disabled:cursor-not-allowed disabled:opacity-35 aria-disabled:cursor-not-allowed aria-disabled:opacity-35 aria-disabled:hover:bg-transparent"
                              >
                                <Trash2
                                  className="size-3.5"
                                  aria-hidden="true"
                                />
                                <span>删除</span>
                              </ActionTooltip>
                            </div>
                          </div>
                        </div>
                      ) : null}

                      {showAfterLine ? (
                        <div
                          aria-hidden="true"
                          data-testid="preset-drop-line"
                          className="pointer-events-none absolute inset-x-0 -bottom-px z-10 h-[2px] rounded-full bg-[var(--oa-gold)]"
                        />
                      ) : null}
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : (
            <div
              key="preset-preview-pane"
              data-testid="preset-preview-pane"
              className={`${hasTabSwitched ? "oa-stage-enter " : ""}space-y-6 pt-1`}
            >
              <div className="oa-tnum flex flex-wrap items-center gap-x-4 gap-y-1 text-oa-meta text-[var(--oa-ink-3)]">
                <span>
                  启用段落：
                  <span className="text-[var(--oa-ink-1)]">
                    {String(blocks.length - disabledBlockCount)} /{" "}
                    {String(blocks.length)}
                  </span>
                </span>
                <span>
                  静态指令估算：
                  <span className="font-mono text-[var(--oa-ink-1)]">
                    ~{formatTokenCount(totalEstimatedTokens)}
                  </span>
                </span>
                {disabledBlockCount > 0 ? (
                  <span>已隐藏 {String(disabledBlockCount)} 个停用段落</span>
                ) : null}
              </div>

              {previewGroups.map((group) => (
                <section
                  key={group.zone}
                  data-testid={`preset-preview-group-${group.zone}`}
                  aria-label={group.title}
                  className="space-y-2.5"
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[var(--oa-rule)] pb-2">
                    <div className="flex flex-wrap items-baseline gap-2">
                      <h2 className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                        {group.title}
                      </h2>
                      <span className="text-oa-meta text-[var(--oa-ink-3)]">
                        {group.subtitle}
                      </span>
                    </div>
                    <span className="oa-tnum font-mono text-oa-micro text-[var(--oa-ink-3)]">
                      {String(group.blocks.length)} 段 · ~
                      {formatTokenCount(group.estimatedTokens)}
                    </span>
                  </div>

                  {group.blocks.length === 0 ? (
                    <p className="py-2 text-oa-meta text-[var(--oa-ink-3)]">
                      此区段当前无启用段落。
                    </p>
                  ) : (
                    <div className="space-y-2.5">
                      {group.blocks.map((block) => {
                        const isAnchor = isCoreAnchorBlock(block.identifier);
                        return (
                          <div
                            key={block.localKey}
                            className="border-l-2 border-[var(--oa-line)] py-1 pl-3.5"
                          >
                            <div className="flex flex-wrap items-center gap-2 text-oa-meta">
                              <span className="font-medium text-[var(--oa-ink-1)]">
                                {block.name}
                              </span>
                              <OaBadge tone={isAnchor ? "gold" : "neutral"}>
                                {isAnchor
                                  ? "核心锚点"
                                  : BLOCK_ROLE_LABELS[block.role]}
                              </OaBadge>
                              <span className="oa-tnum ml-auto font-mono text-oa-micro text-[var(--oa-ink-3)]">
                                {block.content.trim().length > 0
                                  ? `~${formatTokenCount(estimatePromptTokens(block.content))}`
                                  : "运行时动态填充"}
                              </span>
                            </div>
                            {block.content.trim().length > 0 ? (
                              <pre className="mt-1.5 overflow-x-auto font-mono text-oa-meta leading-relaxed whitespace-pre-wrap break-words text-[var(--oa-ink-2)]">
                                {block.content}
                              </pre>
                            ) : (
                              <p className="mt-1 text-oa-meta text-[var(--oa-ink-3)]">
                                {CORE_ANCHOR_DESCRIPTIONS[block.identifier] ??
                                  "（空正文段落）"}
                              </p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </section>
              ))}
            </div>
          )}
        </div>
      </div>

      <DirtySaveBar
        isDirty={isDirty}
        isSaving={isSaving}
        canSave={canSave}
        saveLabel={isCreate ? "创建预设" : "保存改动"}
        onDiscard={handleDiscard}
        onSave={() => {
          void handleSave({ navigateOnCreate: true });
        }}
        conflictMessage={conflictMessage}
        onReloadLatest={() => {
          void onTriggerReload();
        }}
        onKeepLocalDraft={() => {
          setExpectedVersion(latestVersion);
          setConflictMessage(null);
        }}
      />
    </>
  );
}

export function PresetEditView({
  preset,
  isCreate,
  isMissing,
  totalPresetCount,
  activeTab,
  onTabChange,
  onBack,
  onCreatePreset,
  onUpdateMeta,
  onSaveBlocks,
  onDeletePreset,
  onCreatedNavigate,
  onReloadLatest,
  onRegisterDirtyGuard,
}: PresetEditViewProps) {
  const [reloadNonce, setReloadNonce] = useState(0);
  const [addBlockTrigger, setAddBlockTrigger] = useState(0);
  const [deleteOpen, setDeleteOpen] = useState(false);

  const formKey = isCreate
    ? `new:${String(reloadNonce)}`
    : `${preset?.id ?? "none"}:${String(reloadNonce)}`;

  return (
    /* Constant 980px three-slot fixed header for 0px shift between [编排 | 编译预览] */
    <EditStageScaffold
      testId="preset-edit-view"
      backTestId="preset-edit-back-btn"
      backLabel="提示词预设"
      backLabelClassName="hidden sm:inline"
      title={isCreate ? "新建预设" : (preset?.name ?? "预设编排")}
      headerCenter={
        !isCreate ? (
          <SegmentedControl
            value={activeTab}
            options={SUB_TAB_OPTIONS}
            onChange={onTabChange}
            ariaLabel="预设编辑子视图"
            compact
          />
        ) : undefined
      }
      hideHeaderRight={!isCreate && activeTab !== "blocks"}
      headerRight={
        !isCreate && preset ? (
          <div data-testid="preset-header-actions">
            <OaButton
              variant="primary"
              size="sm"
              data-testid="preset-add-block-btn"
              onClick={() => setAddBlockTrigger((n) => n + 1)}
            >
              <Plus className="size-3.5" aria-hidden="true" />
              <span>新增段落</span>
            </OaButton>
          </div>
        ) : null
      }
      isMissing={!isCreate && isMissing}
      missingMessage="未找到该提示词预设，可能已被删除"
      missingBackLabel="返回预设列表"
      isLoading={!isCreate && !preset}
      loadingSkeleton={
        <>
          <DelayedSkeleton className="h-10 w-64 rounded-[var(--oa-r-card)]" />
          <DelayedSkeleton className="h-32 w-full rounded-[var(--oa-r-panel)]" />
        </>
      }
      onBack={onBack}
      onRegisterDirtyGuard={onRegisterDirtyGuard}
      deleteDialog={{
        open: deleteOpen,
        onOpenChange: setDeleteOpen,
        title: preset ? `删除预设「${preset.name}」？` : "删除预设？",
        description: "将永久移除该套预设及其全部段落，无法撤销。",
        testId: "delete-preset-dialog",
        canConfirm: Boolean(preset),
        onConfirm: () =>
          preset ? onDeletePreset(preset.id, preset.name) : Promise.resolve(false),
      }}
    >
      <PresetEditFormBody
        key={formKey}
        initialPreset={isCreate ? null : preset}
        isCreate={isCreate}
        isLastPreset={totalPresetCount <= 1}
        activeTab={activeTab}
        latestVersion={preset?.version ?? 1}
        addBlockTrigger={addBlockTrigger}
        onCreatePreset={onCreatePreset}
        onUpdateMeta={onUpdateMeta}
        onSaveBlocks={onSaveBlocks}
        onCreatedNavigate={onCreatedNavigate}
        onRequestDelete={() => setDeleteOpen(true)}
        onReloadLatestQuiet={onReloadLatest}
        onTriggerReload={async () => {
          await onReloadLatest();
          setReloadNonce((n) => n + 1);
        }}
        onRegisterDirtyGuard={onRegisterDirtyGuard}
      />
    </EditStageScaffold>
  );
}
