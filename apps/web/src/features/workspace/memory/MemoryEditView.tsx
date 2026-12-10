import type {
  CreateMemoryInput,
  EpistemicType,
  MemoryCategory,
  MemoryHolder,
  MemoryItemDto,
  UpdateMemoryInput,
} from "@parallax/shared";
import { ArrowUpRight, Trash2 } from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { DirtySaveBar } from "../shared/DirtySaveBar.tsx";
import { EditStageScaffold } from "../shared/EditStageScaffold.tsx";
import {
  MEMORY_EPISTEMIC_BELIEF_HINT,
  MEMORY_EPISTEMIC_LABELS,
} from "../shared/copy.ts";
import { EclipseGlyph } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaButton,
  OaInput,
  OaSwitch,
  OaTextarea,
} from "../shared/Primitives.tsx";
import { parseFiniteNumberDraft } from "../shared/numberDraft.ts";
import { useDirtySaveGuard } from "../shared/useDirtySaveGuard.ts";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";
import {
  MEMORY_CATEGORY_OPTIONS,
  type MemoryMutationResult,
} from "./useMemoryStage.ts";

export interface MemoryEditViewProps {
  /** Existing memory item to edit, or `null` when creating a new memory. */
  readonly memory: MemoryItemDto | null;
  readonly isCreate: boolean;
  readonly isMissing: boolean;
  readonly onBack: () => void;
  readonly onCreate: (
    input: CreateMemoryInput,
  ) => Promise<MemoryMutationResult>;
  readonly onUpdate: (
    memoryId: string,
    input: UpdateMemoryInput,
  ) => Promise<MemoryMutationResult>;
  readonly onDelete: (memoryId: string) => Promise<boolean>;
  readonly onReloadLatest: () => Promise<unknown>;
  readonly onJumpToSourceNode: (nodeId: string) => void;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

type HolderPreset = "both" | "char" | "user";

const HOLDER_OPTIONS: ReadonlyArray<{
  readonly value: HolderPreset;
  readonly label: string;
  readonly hint: string;
  readonly holders: readonly MemoryHolder[];
}> = [
  {
    value: "both",
    label: "双方知晓",
    hint: "你与角色都掌握这条记忆",
    holders: ["*"],
  },
  {
    value: "char",
    label: "仅角色知晓",
    hint: "角色内心认定的线索或偏见",
    holders: ["char"],
  },
  {
    value: "user",
    label: "仅你知晓",
    hint: "默认对角色严格保密",
    holders: ["user"],
  },
];

const EPISTEMIC_OPTIONS: ReadonlyArray<{
  readonly value: EpistemicType;
  readonly label: string;
  readonly glyph: "fact" | "belief" | "lie";
}> = [
  { value: "fact", label: MEMORY_EPISTEMIC_LABELS.fact, glyph: "fact" },
  { value: "belief", label: MEMORY_EPISTEMIC_LABELS.belief, glyph: "belief" },
  { value: "lie", label: MEMORY_EPISTEMIC_LABELS.lie, glyph: "lie" },
];

function holdersToPreset(holders: readonly MemoryHolder[] | undefined): HolderPreset {
  if (!holders || holders.length === 0 || holders.includes("*")) {
    return "both";
  }
  if (holders.length === 1 && holders[0] === "char") {
    return "char";
  }
  if (holders.length === 1 && holders[0] === "user") {
    return "user";
  }
  return "both";
}

function presetToHolders(preset: HolderPreset): MemoryHolder[] {
  const matched = HOLDER_OPTIONS.find((o) => o.value === preset);
  return matched ? [...matched.holders] : ["*"];
}

function summarizeTitle(content: string): string {
  const single = content.replace(/\s+/g, " ").trim();
  if (single.length === 0) {
    return "未命名记忆";
  }
  return single.length > 22 ? `${single.slice(0, 22)}…` : single;
}

interface MemoryEditFormBodyProps {
  readonly initialMemory: MemoryItemDto | null;
  readonly latestVersion: number;
  readonly isCreate: boolean;
  readonly onSaved: (
    saved: MemoryItemDto,
    options: { readonly navigateBack: boolean },
  ) => void;
  readonly onCreate: (
    input: CreateMemoryInput,
  ) => Promise<MemoryMutationResult>;
  readonly onUpdate: (
    memoryId: string,
    input: UpdateMemoryInput,
  ) => Promise<MemoryMutationResult>;
  readonly onRequestDelete: () => void;
  readonly onRefreshLatestQuietly: () => void;
  readonly onTriggerReload: () => Promise<void>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

function MemoryEditFormBody({
  initialMemory,
  latestVersion,
  isCreate,
  onSaved,
  onCreate,
  onUpdate,
  onRequestDelete,
  onRefreshLatestQuietly,
  onTriggerReload,
  onRegisterDirtyGuard,
}: MemoryEditFormBodyProps) {
  const toBaseline = (item: MemoryItemDto | null) => ({
    content: item?.content ?? "",
    category: (item?.category ?? "fact") as MemoryCategory,
    salience: item?.salience ?? 0.7,
    isGlobal: item?.isGlobal ?? false,
    epistemicType: (item?.epistemicType ?? "fact") as EpistemicType,
    holder: holdersToPreset(item?.holders),
    isLoopCarryover: item?.isLoopCarryover ?? false,
  });
  const [baseline, setBaseline] = useState(() => toBaseline(initialMemory));
  const initialContent = baseline.content;
  const initialCategory = baseline.category;
  const initialSalience = baseline.salience;
  const initialGlobal = baseline.isGlobal;
  const initialEpistemic = baseline.epistemicType;
  const initialHolder = baseline.holder;
  const initialLoop = baseline.isLoopCarryover;

  const [content, setContent] = useState(initialContent);
  const [category, setCategory] = useState<MemoryCategory>(initialCategory);
  const [salienceDraft, setSalienceDraft] = useState(() =>
    initialSalience.toFixed(2),
  );
  const [isGlobal, setIsGlobal] = useState(initialGlobal);
  const [epistemicType, setEpistemicType] =
    useState<EpistemicType>(initialEpistemic);
  const [holderPreset, setHolderPreset] = useState<HolderPreset>(initialHolder);
  const [isLoopCarryover, setIsLoopCarryover] = useState(initialLoop);
  const [isSaving, setIsSaving] = useState(false);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);
  const [expectedVersion, setExpectedVersion] = useState<number>(
    initialMemory?.version ?? 1,
  );

  const parsedSalience = useMemo(
    () =>
      parseFiniteNumberDraft(salienceDraft, initialSalience, {
        min: 0,
        max: 1,
        decimals: 2,
      }),
    [initialSalience, salienceDraft],
  );

  const isDirty = useMemo(() => {
    if (isCreate) {
      return (
        content.trim().length > 0 ||
        category !== "fact" ||
        Math.abs(parsedSalience.value - 0.7) > 0.001 ||
        isGlobal ||
        epistemicType !== "fact" ||
        holderPreset !== "both" ||
        isLoopCarryover
      );
    }
    return (
      content !== initialContent ||
      category !== initialCategory ||
      !parsedSalience.valid ||
      Math.abs(parsedSalience.value - initialSalience) > 0.001 ||
      isGlobal !== initialGlobal ||
      epistemicType !== initialEpistemic ||
      holderPreset !== initialHolder ||
      isLoopCarryover !== initialLoop
    );
  }, [
    category,
    content,
    epistemicType,
    holderPreset,
    initialCategory,
    initialContent,
    initialEpistemic,
    initialGlobal,
    initialHolder,
    initialLoop,
    initialSalience,
    isCreate,
    isGlobal,
    isLoopCarryover,
    parsedSalience.valid,
    parsedSalience.value,
  ]);

  const canSave = !isSaving && content.trim().length > 0 && parsedSalience.valid;
  const detachedGlobalLocked = Boolean(
    initialMemory?.isGlobal && initialMemory.sessionId === null,
  );

  // Keep baseline, fields, and expectedVersion synchronized together when the form is clean
  // so advancing expectedVersion can never submit stale mounted values over a newer revision.
  useEffect(() => {
    if (
      !isCreate &&
      !isDirty &&
      !conflictMessage &&
      initialMemory &&
      latestVersion !== expectedVersion
    ) {
      const next = {
        content: initialMemory.content,
        category: initialMemory.category,
        salience: initialMemory.salience,
        isGlobal: initialMemory.isGlobal,
        epistemicType: initialMemory.epistemicType,
        holder: holdersToPreset(initialMemory.holders),
        isLoopCarryover: initialMemory.isLoopCarryover,
      };
      setBaseline(next);
      setContent(next.content);
      setCategory(next.category);
      setSalienceDraft(next.salience.toFixed(2));
      setIsGlobal(next.isGlobal);
      setEpistemicType(next.epistemicType);
      setHolderPreset(next.holder);
      setIsLoopCarryover(next.isLoopCarryover);
      setExpectedVersion(latestVersion);
    }
  }, [conflictMessage, expectedVersion, initialMemory, isCreate, isDirty, latestVersion]);

  const handleDiscard = useCallback(() => {
    setContent(initialContent);
    setCategory(initialCategory);
    setSalienceDraft(initialSalience.toFixed(2));
    setIsGlobal(initialGlobal);
    setEpistemicType(initialEpistemic);
    setHolderPreset(initialHolder);
    setIsLoopCarryover(initialLoop);
    setExpectedVersion(latestVersion);
    setConflictMessage(null);
  }, [
    initialCategory,
    initialContent,
    initialEpistemic,
    initialGlobal,
    initialHolder,
    initialLoop,
    initialSalience,
    latestVersion,
  ]);

  const isSavingRef = useRef(false);
  const handleSave = useCallback(
    async (options?: { readonly navigateBack?: boolean }): Promise<boolean> => {
      if (isSavingRef.current) {
        return false;
      }
      const trimmed = content.trim();
      if (trimmed.length === 0) {
        return false;
      }
      const sal = parseFiniteNumberDraft(salienceDraft, initialSalience, {
        min: 0,
        max: 1,
        decimals: 2,
      });
      if (!sal.valid) {
        return false;
      }
      setSalienceDraft(sal.value.toFixed(2));
      isSavingRef.current = true;
      setIsSaving(true);
      setConflictMessage(null);

      let result: MemoryMutationResult;
      try {
        if (isCreate || !initialMemory) {
          result = await onCreate({
            content: trimmed,
            category,
            salience: sal.value,
            isGlobal,
            epistemicType,
            holders: presetToHolders(holderPreset),
            isLoopCarryover,
          });
        } else {
          result = await onUpdate(initialMemory.id, {
            content: trimmed,
            category,
            salience: sal.value,
            isGlobal,
            epistemicType,
            holders: presetToHolders(holderPreset),
            isLoopCarryover,
            expectedVersion,
          });
        }
      } finally {
        isSavingRef.current = false;
        setIsSaving(false);
      }
      if (!result.ok) {
        if (result.isConflict) {
          setConflictMessage(result.message);
          // Fetch fresh server version quietly without wiping local dirty draft.
          onRefreshLatestQuietly();
        }
        return false;
      }
      onSaved(result.item, { navigateBack: options?.navigateBack !== false });
      return true;
    },
    [
      category,
      content,
      epistemicType,
      expectedVersion,
      holderPreset,
      initialMemory,
      initialSalience,
      isCreate,
      isGlobal,
      isLoopCarryover,
      onCreate,
      onRefreshLatestQuietly,
      onSaved,
      onUpdate,
      salienceDraft,
    ],
  );

  useDirtySaveGuard({
    isDirty,
    isSavingRef,
    onSave: () => handleSave({ navigateBack: false }),
    onDiscard: handleDiscard,
    label: isCreate ? "新增记忆" : summarizeTitle(initialContent),
    onRegisterDirtyGuard,
  });

  return (
    <>
      <div className="min-h-0 flex-1 overflow-y-auto px-5 pt-4 pb-28 sm:px-8">
        <div className="oa-optical-col oa-col space-y-6">
          {/* Content */}
          <div>
            <div className="mb-2 flex items-center justify-between text-oa-meta">
              <label
                htmlFor="memory-content-input"
                className="text-[var(--oa-ink-3)]"
              >
                记忆内容
              </label>
              <span className="oa-tnum font-mono text-[var(--oa-ink-3)]">
                {String(content.length)} / 2000
              </span>
            </div>
            <OaTextarea
              id="memory-content-input"
              data-testid="memory-edit-content"
              rows={4}
              maxLength={2000}
              value={content}
              placeholder="用简明的一两句话记录事实、误信、秘密或关系变化…"
              onChange={(e) => setContent(e.target.value)}
            />
          </div>

          {/* Category */}
          <div>
            <div className="mb-2 text-oa-meta text-[var(--oa-ink-3)]">记忆分类</div>
            <div className="flex flex-wrap gap-2">
              {MEMORY_CATEGORY_OPTIONS.map((opt) => {
                const selected = category === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => setCategory(opt.value)}
                    className={`rounded-full border px-3.5 py-1.5 text-oa-ctl transition-[background-color,border-color,color] duration-[140ms] ${
                      selected
                        ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                        : "border-[var(--oa-line)] text-[var(--oa-ink-2)] hover:border-[var(--oa-line-hover)] hover:text-[var(--oa-ink-1)]"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Salience slider + numberDraft input */}
          <div>
            <label
              htmlFor="memory-salience-input"
              className="mb-2 block text-oa-meta text-[var(--oa-ink-3)]"
            >
              显著度权重（0.00 – 1.00）
            </label>
            <div className="flex items-center gap-4">
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                aria-label="显著度滑条"
                value={parsedSalience.value}
                onChange={(e) =>
                  setSalienceDraft(Number(e.target.value).toFixed(2))
                }
                className="h-1.5 flex-1 cursor-pointer accent-[var(--oa-gold)]"
              />
              <OaInput
                id="memory-salience-input"
                data-testid="memory-edit-salience"
                type="text"
                inputMode="decimal"
                value={salienceDraft}
                onChange={(e) => setSalienceDraft(e.target.value)}
                onBlur={() => {
                  const res = parseFiniteNumberDraft(
                    salienceDraft,
                    initialSalience,
                    { min: 0, max: 1, decimals: 2 },
                  );
                  setSalienceDraft(res.value.toFixed(2));
                }}
                className="oa-tnum w-24 text-center font-mono"
              />
            </div>
          </div>

          <hr className="border-[var(--oa-rule)]" />

          {/* Cognitive status */}
          <div>
            <div className="mb-2 text-oa-meta text-[var(--oa-ink-3)]">认知状态</div>
            <div className="flex flex-wrap gap-2">
              {EPISTEMIC_OPTIONS.map((opt) => {
                const selected = epistemicType === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    data-testid={`memory-type-${opt.value}`}
                    aria-pressed={selected}
                    onClick={() => setEpistemicType(opt.value)}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-oa-ctl transition-[background-color,border-color,color] duration-[140ms] ${
                      selected
                        ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                        : "border-[var(--oa-line)] text-[var(--oa-ink-2)] hover:border-[var(--oa-line-hover)] hover:text-[var(--oa-ink-1)]"
                    }`}
                  >
                    <EclipseGlyph phase={opt.glyph} />
                    <span>{opt.label}</span>
                  </button>
                );
              })}
            </div>
            <p className="mt-1.5 text-oa-micro text-[var(--oa-ink-3)]">
              {MEMORY_EPISTEMIC_LABELS.belief}：{MEMORY_EPISTEMIC_BELIEF_HINT}。
            </p>
          </div>

          {/* Holders */}
          <div>
            <div className="mb-2 text-oa-meta text-[var(--oa-ink-3)]">知晓范围</div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
              {HOLDER_OPTIONS.map((opt) => {
                const selected = holderPreset === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    data-testid={`memory-holder-${opt.value}`}
                    aria-pressed={selected}
                    onClick={() => setHolderPreset(opt.value)}
                    className={`rounded-[var(--oa-r-card)] border px-3.5 py-2.5 text-left transition-[background-color,border-color] duration-[140ms] ${
                      selected
                        ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)]"
                        : "border-[var(--oa-line-soft)] bg-[var(--oa-field)] hover:border-[var(--oa-line)]"
                    }`}
                  >
                    <div
                      className={`text-oa-ctl font-medium ${
                        selected
                          ? "text-[var(--oa-gold)]"
                          : "text-[var(--oa-ink-1)]"
                      }`}
                    >
                      {opt.label}
                    </div>
                    <div className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                      {opt.hint}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Toggles: isGlobal & isLoopCarryover */}
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-4">
              <div className="min-w-0">
                <label
                  htmlFor="memory-global-switch"
                  className="block text-oa-body text-[var(--oa-ink-1)]"
                >
                  全局角色设定
                </label>
                <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                  {detachedGlobalLocked
                    ? "原会话已删除，该全局记忆无法切回单会话范围。"
                    : "开启后对该角色的所有对话与分支同时生效。"}
                </p>
              </div>
              <OaSwitch
                id="memory-global-switch"
                testId="memory-edit-global"
                checked={isGlobal}
                disabled={detachedGlobalLocked}
                onCheckedChange={setIsGlobal}
              />
            </div>

            <div className="flex items-center justify-between gap-4">
              <div className="min-w-0">
                <label
                  htmlFor="memory-loop-switch"
                  className="block text-oa-body text-[var(--oa-ink-1)]"
                >
                  跨轮回保留
                </label>
                <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                  开启轮回分支后继续携带该记忆（对角色默认隔离）。
                </p>
              </div>
              <OaSwitch
                id="memory-loop-switch"
                testId="memory-edit-loop"
                checked={isLoopCarryover}
                onCheckedChange={setIsLoopCarryover}
              />
            </div>
          </div>

          {/* Danger zone (edit only) */}
          {!isCreate && initialMemory ? (
            <>
              <hr className="border-[var(--oa-rule)]" />
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-oa-body text-[var(--oa-danger)]">
                    删除记忆
                  </div>
                  <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                    永久移除该条记录及其图谱关联，无法撤销。
                  </p>
                </div>
                <OaButton
                  variant="danger"
                  size="sm"
                  data-testid="memory-delete-btn"
                  onClick={onRequestDelete}
                >
                  <Trash2 className="size-3.5" aria-hidden="true" />
                  <span>删除记忆</span>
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
        onDiscard={handleDiscard}
        onSave={() => {
          void handleSave({ navigateBack: true });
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

export function MemoryEditView({
  memory,
  isCreate,
  isMissing,
  onBack,
  onCreate,
  onUpdate,
  onDelete,
  onReloadLatest,
  onJumpToSourceNode,
  onRegisterDirtyGuard,
}: MemoryEditViewProps) {
  const [reloadNonce, setReloadNonce] = useState(0);
  const [deleteOpen, setDeleteOpen] = useState(false);

  // Pin form key to entity ID + manual reloadNonce so background polling never wipes a dirty draft.
  const formKey = isCreate
    ? `new:${String(reloadNonce)}`
    : `${memory?.id ?? "none"}:${String(reloadNonce)}`;

  return (
    <EditStageScaffold
      testId="memory-edit-view"
      backTestId="memory-edit-back-btn"
      backLabel="记忆与星图"
      title={
        isCreate ? "新增记忆" : memory ? summarizeTitle(memory.content) : "记忆详情"
      }
      headerRight={
        !isCreate && memory?.sourceNodeId ? (
          <OaButton
            variant="secondary"
            size="sm"
            onClick={() => {
              if (memory.sourceNodeId) {
                onJumpToSourceNode(memory.sourceNodeId);
              }
            }}
          >
            <span>定位至原对话</span>
            <ArrowUpRight className="size-3.5" aria-hidden="true" />
          </OaButton>
        ) : null
      }
      isMissing={!isCreate && isMissing}
      missingMessage="未找到该条记忆，可能已被删除或属于其他分支"
      missingBackLabel="返回记忆账本"
      isLoading={!isCreate && !memory}
      loadingSkeleton={
        <>
          <DelayedSkeleton className="h-28 w-full rounded-[var(--oa-r-panel)]" />
          <DelayedSkeleton className="h-10 w-64 rounded-[var(--oa-r-card)]" />
        </>
      }
      onBack={onBack}
      onRegisterDirtyGuard={onRegisterDirtyGuard}
      deleteDialog={{
        open: deleteOpen,
        onOpenChange: setDeleteOpen,
        title: "确认删除这条记忆？",
        description: memory
          ? `将永久移除「${summarizeTitle(memory.content)}」及其三维星图关联，无法撤销。`
          : "",
        testId: "delete-memory-dialog",
        canConfirm: Boolean(memory),
        onConfirm: () => (memory ? onDelete(memory.id) : Promise.resolve(false)),
      }}
    >
      <MemoryEditFormBody
        key={formKey}
        initialMemory={isCreate ? null : memory}
        latestVersion={memory?.version ?? 1}
        isCreate={isCreate}
        onCreate={onCreate}
        onUpdate={onUpdate}
        onSaved={(_saved, { navigateBack }) => {
          if (navigateBack) {
            onRegisterDirtyGuard(null);
            onBack();
          } else {
            setReloadNonce((n) => n + 1);
          }
        }}
        onRequestDelete={() => setDeleteOpen(true)}
        onRefreshLatestQuietly={() => {
          void onReloadLatest();
        }}
        onTriggerReload={async () => {
          await onReloadLatest();
          setReloadNonce((n) => n + 1);
        }}
        onRegisterDirtyGuard={onRegisterDirtyGuard}
      />
    </EditStageScaffold>
  );
}
