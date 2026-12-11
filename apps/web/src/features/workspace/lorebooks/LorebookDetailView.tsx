import { Collapsible } from "@base-ui/react/collapsible";
import type {
  CharacterDto,
  CreateLorebookInput,
  LorebookDto,
  LorebookEntryDto,
  LorebookIndexJobStatus,
  LorebookStaticPrefixMode,
  UpdateLorebookInput,
} from "@parallax/shared";
import {
  ArrowLeft,
  ChevronRight,
  Download,
  Plus,
  RefreshCw,
  Settings2,
  Trash2,
} from "lucide-react";
import {
  type ReactNode,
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
  type ActiveFilterChip,
  ActiveFilterStrip,
  FilterPopover,
  FilterPopoverGroup,
} from "../shared/FilterPopover.tsx";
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
} from "../shared/Primitives.tsx";
import {
  LOREBOOK_REINDEX_BUSY_LABEL,
  LOREBOOK_REINDEX_BUSY_REASON,
  LOREBOOK_REINDEX_LABEL,
  LOREBOOK_STATIC_PREFIX_HINT,
  LOREBOOK_STATIC_PREFIX_LABELS,
  LOREBOOK_STATIC_PREFIX_OPTIONS,
  LOREBOOK_STATIC_PREFIX_TITLE,
} from "../shared/copy.ts";
import {
  ScopedSearchInput,
  type SearchScope,
  formatScopedEmptySearchText,
} from "../shared/ScopedSearchInput.tsx";
import { formatTokenCount } from "../shared/format.ts";
import { parseIntegerDraft } from "../shared/numberDraft.ts";
import { useImeDebouncedSearch } from "../shared/useImeGuard.ts";
import { useRestoreScroll } from "../shared/useRestoreScroll.ts";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";
import { LorebookIndexProgressBar } from "./LorebookIndexProgressBar.tsx";
import {
  LOREBOOK_COMPACT_THRESHOLD,
  LOREBOOK_PAGE_SIZE,
  LORE_ENABLED_FILTER_OPTIONS,
  type LoreEnabledFilter,
  type LoreEntryStatusFilter,
  type LorebookMutationResult,
  entryMatchesQuery,
  entryMatchesStatus,
  formatLoreEntryPreview,
  getLoreEntryDisplayTitle,
  matchesEnabledFilter,
  sortLoreEntries,
} from "./useLorebooks.ts";

export interface LorebookDetailViewProps {
  readonly lorebook: LorebookDto | null;
  readonly isCreate: boolean;
  readonly isMissing: boolean;
  readonly defaultCharacterId?: string | null;
  readonly characters: readonly CharacterDto[];
  readonly initialQuery: string;
  readonly onQueryChange: (query: string) => void;
  readonly initialSearchScope?: SearchScope;
  readonly onSearchScopeChange?: (scope: SearchScope) => void;
  readonly initialStatusFilter?: LoreEntryStatusFilter;
  readonly onStatusFilterChange?: (filter: LoreEntryStatusFilter) => void;
  readonly initialEnabledFilter?: LoreEnabledFilter;
  readonly onEnabledFilterChange?: (filter: LoreEnabledFilter) => void;
  readonly indexingJob?: LorebookIndexJobStatus | null;
  readonly initialCompactOverride?: boolean | null;
  readonly onCompactOverrideChange?: (compact: boolean | null) => void;
  readonly initialVisibleCount?: number;
  readonly onVisibleCountChange?: (count: number) => void;
  readonly initialScrollTop?: number;
  readonly onScrollTopChange?: (scrollTop: number) => void;
  readonly onBack: () => void;
  readonly onCreateLorebook: (
    input: CreateLorebookInput,
  ) => Promise<LorebookMutationResult>;
  readonly onUpdateLorebook: (
    id: string,
    input: UpdateLorebookInput,
  ) => Promise<LorebookMutationResult>;
  readonly onDeleteLorebook: (id: string, name?: string) => Promise<boolean>;
  readonly onExportLorebook: (id: string, name: string) => Promise<boolean>;
  readonly onReindexLorebook: (id: string, name: string) => Promise<boolean>;
  readonly isReindexing?: boolean;
  readonly onToggleEntryEnabled: (
    lorebookId: string,
    entry: LorebookEntryDto,
    nextEnabled: boolean,
  ) => Promise<boolean>;
  readonly onCreateEntry: (
    lorebookId: string,
    activeQuery: string,
    activeScope?: SearchScope,
  ) => void;
  readonly onOpenEntry: (
    lorebookId: string,
    entryId: string,
    activeQuery: string,
    activeScope?: SearchScope,
  ) => void;
  readonly onCreatedNavigate: (createdId: string) => void;
  readonly onReloadLatest: () => Promise<unknown>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

const ENTRY_SEARCH_PLACEHOLDERS: Readonly<Record<SearchScope, string>> = {
  all: "筛选词条标题、关键词或注入正文…",
  title: "仅筛选词条标题…",
  content: "仅筛选词条正文或关键词…",
};

const ENTRY_STATUS_OPTIONS: ReadonlyArray<{
  readonly value: LoreEntryStatusFilter;
  readonly label: string;
}> = [
  { value: "all", label: "全部" },
  { value: "constant", label: "常驻" },
  { value: "keyword", label: "关键词" },
  { value: "sticky", label: "粘滞" },
];

const DENSITY_OPTIONS = [
  { value: "comfortable" as const, label: "舒适", testId: "lore-density-comfortable" },
  { value: "compact" as const, label: "紧凑", testId: "lore-density-compact" },
] as const;

interface LorebookMetaFormBodyProps {
  readonly initialLorebook: LorebookDto | null;
  readonly isCreate: boolean;
  readonly metaSummary?: ReactNode;
  readonly defaultCharacterId: string | null;
  readonly characters: readonly CharacterDto[];
  readonly latestVersion: number;
  readonly settingsOpen: boolean;
  readonly onSettingsOpenChange: (open: boolean) => void;
  readonly onCreateLorebook: LorebookDetailViewProps["onCreateLorebook"];
  readonly onUpdateLorebook: LorebookDetailViewProps["onUpdateLorebook"];
  readonly onCreatedNavigate: LorebookDetailViewProps["onCreatedNavigate"];
  readonly onRequestDelete: () => void;
  readonly onReloadLatestQuiet: () => Promise<unknown>;
  readonly onTriggerReload: () => Promise<void>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

function LorebookMetaFormBody({
  initialLorebook,
  isCreate,
  metaSummary,
  defaultCharacterId,
  characters,
  latestVersion,
  settingsOpen,
  onSettingsOpenChange,
  onCreateLorebook,
  onUpdateLorebook,
  onCreatedNavigate,
  onRequestDelete,
  onReloadLatestQuiet,
  onTriggerReload,
  onRegisterDirtyGuard,
}: LorebookMetaFormBodyProps) {
  const baseName = initialLorebook?.name ?? "";
  const baseDescription = initialLorebook?.description ?? "";
  const baseCharacterId = isCreate
    ? defaultCharacterId
    : (initialLorebook?.characterId ?? null);
  const baseScanDepth = initialLorebook?.scanDepth ?? 8;
  const baseTokenBudget = initialLorebook?.tokenBudget ?? 1024;
  const baseRecursive = initialLorebook?.recursiveScanning ?? true;
  const baseEnabled = initialLorebook?.enabled ?? true;
  const baseStaticPrefixMode: LorebookStaticPrefixMode =
    initialLorebook?.staticPrefixMode ?? "auto";

  const [name, setName] = useState(baseName);
  const [description, setDescription] = useState(baseDescription);
  const [characterId, setCharacterId] = useState<string | null>(baseCharacterId);
  const [scanDepthDraft, setScanDepthDraft] = useState(String(baseScanDepth));
  const [tokenBudgetDraft, setTokenBudgetDraft] = useState(
    String(baseTokenBudget),
  );
  const [recursiveScanning, setRecursiveScanning] = useState(baseRecursive);
  const [enabled, setEnabled] = useState(baseEnabled);
  const [staticPrefixMode, setStaticPrefixMode] =
    useState<LorebookStaticPrefixMode>(baseStaticPrefixMode);
  const [expectedVersion, setExpectedVersion] = useState<number>(
    initialLorebook?.version ?? 1,
  );
  const [isSaving, setIsSaving] = useState(false);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);

  const parsedScanDepth = parseIntegerDraft(
    scanDepthDraft,
    1,
    100,
    baseScanDepth,
  );
  const parsedTokenBudget = parseIntegerDraft(
    tokenBudgetDraft,
    64,
    32_768,
    baseTokenBudget,
  );

  const isDirty = useMemo(() => {
    if (isCreate) {
      return name.trim().length > 0 || description.length > 0;
    }
    return (
      name.trim() !== baseName.trim() ||
      description !== baseDescription ||
      characterId !== baseCharacterId ||
      (parsedScanDepth.valid && parsedScanDepth.value !== baseScanDepth) ||
      (parsedTokenBudget.valid &&
        parsedTokenBudget.value !== baseTokenBudget) ||
      recursiveScanning !== baseRecursive ||
      enabled !== baseEnabled ||
      staticPrefixMode !== baseStaticPrefixMode
    );
  }, [
    baseCharacterId,
    baseDescription,
    baseEnabled,
    baseName,
    baseRecursive,
    baseScanDepth,
    baseStaticPrefixMode,
    baseTokenBudget,
    characterId,
    description,
    enabled,
    isCreate,
    name,
    parsedScanDepth.valid,
    parsedScanDepth.value,
    parsedTokenBudget.valid,
    parsedTokenBudget.value,
    recursiveScanning,
    staticPrefixMode,
  ]);

  useEffect(() => {
    if (!isCreate && !isDirty && !conflictMessage) {
      setExpectedVersion(latestVersion);
    }
  }, [conflictMessage, isCreate, isDirty, latestVersion]);

  const canSave =
    name.trim().length > 0 &&
    parsedScanDepth.valid &&
    parsedTokenBudget.valid &&
    !isSaving;

  const handleDiscard = useCallback(() => {
    setName(baseName);
    setDescription(baseDescription);
    setCharacterId(baseCharacterId);
    setScanDepthDraft(String(baseScanDepth));
    setTokenBudgetDraft(String(baseTokenBudget));
    setRecursiveScanning(baseRecursive);
    setEnabled(baseEnabled);
    setStaticPrefixMode(baseStaticPrefixMode);
    setConflictMessage(null);
  }, [
    baseCharacterId,
    baseDescription,
    baseEnabled,
    baseName,
    baseRecursive,
    baseScanDepth,
    baseStaticPrefixMode,
    baseTokenBudget,
  ]);

  const isSavingRef = useRef(false);
  const handleSave = useCallback(
    async (options?: {
      readonly navigateOnCreate?: boolean;
    }): Promise<boolean> => {
      if (isSavingRef.current) {
        return false;
      }
      const trimmedName = name.trim();
      if (
        trimmedName.length === 0 ||
        !parsedScanDepth.valid ||
        !parsedTokenBudget.valid
      ) {
        return false;
      }
      isSavingRef.current = true;
      setIsSaving(true);
      setConflictMessage(null);
      try {
        if (isCreate || !initialLorebook) {
          const res = await onCreateLorebook({
            name: trimmedName,
            description,
            characterId,
            scanDepth: parsedScanDepth.value,
            tokenBudget: parsedTokenBudget.value,
            recursiveScanning,
            enabled,
            staticPrefixMode,
          });
          if (!res.ok) {
            return false;
          }
          if (options?.navigateOnCreate !== false) {
            onRegisterDirtyGuard(null);
            onCreatedNavigate(res.lorebook.id);
          }
          return true;
        }

        const patch: UpdateLorebookInput = {
          expectedVersion,
          ...(trimmedName !== baseName.trim() ? { name: trimmedName } : {}),
          ...(description !== baseDescription ? { description } : {}),
          ...(characterId !== baseCharacterId ? { characterId } : {}),
          ...(parsedScanDepth.value !== baseScanDepth
            ? { scanDepth: parsedScanDepth.value }
            : {}),
          ...(parsedTokenBudget.value !== baseTokenBudget
            ? { tokenBudget: parsedTokenBudget.value }
            : {}),
          ...(recursiveScanning !== baseRecursive ? { recursiveScanning } : {}),
          ...(enabled !== baseEnabled ? { enabled } : {}),
          ...(staticPrefixMode !== baseStaticPrefixMode
            ? { staticPrefixMode }
            : {}),
        };
        const hasFieldChange = Object.keys(patch).some(
          (k) => k !== "expectedVersion",
        );
        if (!hasFieldChange) {
          return true;
        }
        const res = await onUpdateLorebook(initialLorebook.id, patch);
        if (!res.ok) {
          if (res.isConflict) {
            setConflictMessage(res.message);
            void onReloadLatestQuiet();
          }
          return false;
        }
        setExpectedVersion(res.lorebook.version);
        return true;
      } finally {
        isSavingRef.current = false;
        setIsSaving(false);
      }
    },
    [
      baseCharacterId,
      baseDescription,
      baseEnabled,
      baseName,
      baseRecursive,
      baseScanDepth,
      baseStaticPrefixMode,
      baseTokenBudget,
      characterId,
      description,
      enabled,
      expectedVersion,
      initialLorebook,
      isCreate,
      name,
      onCreateLorebook,
      onCreatedNavigate,
      onRegisterDirtyGuard,
      onReloadLatestQuiet,
      onUpdateLorebook,
      parsedScanDepth.valid,
      parsedScanDepth.value,
      parsedTokenBudget.valid,
      parsedTokenBudget.value,
      recursiveScanning,
      staticPrefixMode,
    ],
  );

  const isDirtyRef = useRef(isDirty);
  const saveRef = useRef(handleSave);
  const discardRef = useRef(handleDiscard);
  isDirtyRef.current = isDirty;
  saveRef.current = handleSave;
  discardRef.current = handleDiscard;

  useEffect(() => {
    onRegisterDirtyGuard({
      label: isCreate ? "新建世界书" : `世界书「${baseName || "未命名"}」设置`,
      isDirty: () => isDirtyRef.current,
      isSaving: () => isSavingRef.current,
      save: (opts) =>
        saveRef.current({ navigateOnCreate: opts?.leaveAfter !== true }),
      discard: () => discardRef.current(),
    });
    return () => {
      onRegisterDirtyGuard(null);
    };
  }, [baseName, isCreate, onRegisterDirtyGuard]);

  const formFields = (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <label
            htmlFor="lorebook-name-input"
            className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
          >
            世界书名称 *
          </label>
          <OaInput
            id="lorebook-name-input"
            data-testid="lorebook-meta-name"
            type="text"
            maxLength={120}
            value={name}
            placeholder="例如：旧城风物志"
            onChange={(e) => setName(e.target.value)}
          />
        </div>

        <div>
          <label
            htmlFor="lorebook-char-select"
            className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
          >
            作用范围
          </label>
          <OaSelect
            id="lorebook-char-select"
            testId="lorebook-meta-character"
            ariaLabel="作用范围"
            value={characterId ?? ""}
            options={[
              { value: "", label: "全局生效（所有角色）" },
              ...characters.map((ch) => ({
                value: ch.id,
                label: `仅绑定角色：${ch.name}`,
              })),
            ]}
            onValueChange={(nextVal) =>
              setCharacterId(nextVal.length > 0 ? nextVal : null)
            }
          />
        </div>
      </div>

      <div>
        <label
          htmlFor="lorebook-desc-input"
          className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
        >
          简介备注
        </label>
        <OaTextarea
          id="lorebook-desc-input"
          rows={2}
          value={description}
          placeholder="记录本书收录的世界观范围或使用说明…"
          onChange={(e) => setDescription(e.target.value)}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div>
          <label
            htmlFor="lorebook-scan-depth"
            className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
          >
            默认扫描深度（1 – 100 轮）
          </label>
          <OaInput
            id="lorebook-scan-depth"
            type="text"
            inputMode="numeric"
            value={scanDepthDraft}
            onChange={(e) => setScanDepthDraft(e.target.value)}
            onBlur={() => {
              const res = parseIntegerDraft(
                scanDepthDraft,
                1,
                100,
                baseScanDepth,
              );
              setScanDepthDraft(String(res.value));
            }}
            className="oa-tnum font-mono"
          />
        </div>
        <div>
          <label
            htmlFor="lorebook-token-budget"
            className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
          >
            单书 Token 预算（64 – 32,768）
          </label>
          <OaInput
            id="lorebook-token-budget"
            type="text"
            inputMode="numeric"
            value={tokenBudgetDraft}
            onChange={(e) => setTokenBudgetDraft(e.target.value)}
            onBlur={() => {
              const res = parseIntegerDraft(
                tokenBudgetDraft,
                64,
                32_768,
                baseTokenBudget,
              );
              setTokenBudgetDraft(String(res.value));
            }}
            className="oa-tnum font-mono"
          />
        </div>
      </div>

      <div className="space-y-1.5">
        <div className="text-oa-meta text-[var(--oa-ink-3)]">
          {LOREBOOK_STATIC_PREFIX_TITLE}
        </div>
        <SegmentedControl
          value={staticPrefixMode}
          options={LOREBOOK_STATIC_PREFIX_OPTIONS}
          onChange={setStaticPrefixMode}
          ariaLabel={LOREBOOK_STATIC_PREFIX_TITLE}
        />
        <p className="text-oa-micro leading-relaxed text-[var(--oa-ink-3)]">
          {LOREBOOK_STATIC_PREFIX_HINT}
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-x-8 gap-y-3 pt-1">
        <div className="flex items-center gap-3">
          <OaSwitch
            id="lorebook-recursive-switch"
            checked={recursiveScanning}
            onCheckedChange={setRecursiveScanning}
          />
          <label
            htmlFor="lorebook-recursive-switch"
            className="text-oa-ctl text-[var(--oa-ink-2)]"
          >
            允许词条一跳递归触发
          </label>
        </div>
        <div className="flex items-center gap-3">
          <OaSwitch
            id="lorebook-enabled-switch"
            checked={enabled}
            onCheckedChange={setEnabled}
          />
          <label
            htmlFor="lorebook-enabled-switch"
            className="text-oa-ctl text-[var(--oa-ink-2)]"
          >
            启用此世界书
          </label>
        </div>
      </div>

      {!isCreate && initialLorebook ? (
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--oa-rule)] pt-4">
          <span className="text-oa-meta text-[var(--oa-ink-3)]">
            删除世界书将同步移除其下全部 {String(initialLorebook.entries.length)}{" "}
            条词条。
          </span>
          <OaButton
            variant="danger"
            size="sm"
            data-testid="lorebook-delete-btn"
            onClick={onRequestDelete}
          >
            <Trash2 className="size-3.5" aria-hidden="true" />
            <span>删除世界书</span>
          </OaButton>
        </div>
      ) : null}
    </div>
  );

  return (
    <>
      {isCreate ? (
        formFields
      ) : (
        <Collapsible.Root
          open={settingsOpen}
          onOpenChange={onSettingsOpenChange}
          className="mb-3.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5">
            {metaSummary ? (
              <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-oa-meta text-[var(--oa-ink-3)]">
                {metaSummary}
              </div>
            ) : (
              <span />
            )}
            <Collapsible.Trigger
              data-testid="lorebook-settings-toggle"
              className="-mr-2 inline-flex shrink-0 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2 py-1 text-oa-meta text-[var(--oa-ink-3)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
            >
              <Settings2 className="size-3.5" aria-hidden="true" />
              <span>书本设置</span>
              {isDirty ? (
                <span
                  aria-label="书本设置有未保存改动"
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
          </div>
          <Collapsible.Panel className="oa-collapsible-panel mt-3 border-l-2 border-[var(--oa-line)] py-1 pl-4">
            {formFields}
          </Collapsible.Panel>
        </Collapsible.Root>
      )}

      <DirtySaveBar
        isDirty={isDirty}
        isSaving={isSaving}
        canSave={canSave}
        saveLabel={isCreate ? "创建世界书" : "保存设置"}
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

export function LorebookDetailView({
  lorebook,
  isCreate,
  isMissing,
  defaultCharacterId = null,
  characters,
  initialQuery,
  onQueryChange,
  initialSearchScope = "all",
  onSearchScopeChange,
  initialStatusFilter = "all",
  onStatusFilterChange,
  initialEnabledFilter = "all",
  onEnabledFilterChange,
  indexingJob = null,
  initialCompactOverride = null,
  onCompactOverrideChange,
  initialVisibleCount = LOREBOOK_PAGE_SIZE,
  onVisibleCountChange,
  initialScrollTop = 0,
  onScrollTopChange,
  onBack,
  onCreateLorebook,
  onUpdateLorebook,
  onDeleteLorebook,
  onExportLorebook,
  onReindexLorebook,
  isReindexing = false,
  onToggleEntryEnabled,
  onCreateEntry,
  onOpenEntry,
  onCreatedNavigate,
  onReloadLatest,
  onRegisterDirtyGuard,
}: LorebookDetailViewProps) {
  const [searchScope, setSearchScope] =
    useState<SearchScope>(initialSearchScope);
  const [statusFilter, setStatusFilter] =
    useState<LoreEntryStatusFilter>(initialStatusFilter);
  const [enabledFilter, setEnabledFilter] =
    useState<LoreEnabledFilter>(initialEnabledFilter);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleteBusy, setDeleteBusy] = useState(false);
  const [compactOverride, setCompactOverride] = useState<boolean | null>(
    initialCompactOverride,
  );
  const [visibleCount, setVisibleCount] = useState<number>(initialVisibleCount);

  const search = useImeDebouncedSearch(initialQuery, 140);

  useEffect(() => {
    onQueryChange(search.debouncedValue);
  }, [onQueryChange, search.debouncedValue]);

  useEffect(() => {
    onSearchScopeChange?.(searchScope);
  }, [onSearchScopeChange, searchScope]);

  useEffect(() => {
    onStatusFilterChange?.(statusFilter);
  }, [onStatusFilterChange, statusFilter]);

  useEffect(() => {
    onEnabledFilterChange?.(enabledFilter);
  }, [enabledFilter, onEnabledFilterChange]);

  useEffect(() => {
    onCompactOverrideChange?.(compactOverride);
  }, [compactOverride, onCompactOverrideChange]);

  useEffect(() => {
    onVisibleCountChange?.(visibleCount);
  }, [onVisibleCountChange, visibleCount]);

  // Sync external URL `?q=` reset when navigating between books without remounting.
  const prevBookIdRef = useRef<string | null>(lorebook?.id ?? null);
  const trimmedQuery = search.debouncedValue.trim();
  const normalizedQuery = trimmedQuery.toLowerCase();
  const filterKey = `${normalizedQuery}\0${searchScope}\0${statusFilter}\0${enabledFilter}`;
  const prevFilterKeyRef = useRef(filterKey);

  useEffect(() => {
    const nextId = lorebook?.id ?? null;
    if (prevBookIdRef.current !== nextId) {
      prevBookIdRef.current = nextId;
      search.setImmediate(initialQuery);
      setSearchScope(initialSearchScope);
      setStatusFilter(initialStatusFilter);
      setEnabledFilter(initialEnabledFilter);
      setCompactOverride(initialCompactOverride);
      setVisibleCount(initialVisibleCount);
      prevFilterKeyRef.current = `${initialQuery.trim().toLowerCase()}\0${initialSearchScope}\0${initialStatusFilter}\0${initialEnabledFilter}`;
    }
  }, [
    initialCompactOverride,
    initialEnabledFilter,
    initialQuery,
    initialSearchScope,
    initialStatusFilter,
    initialVisibleCount,
    lorebook?.id,
    search,
  ]);

  const { scrollRef, handleScroll } = useRestoreScroll({
    scrollKey: isCreate ? "lorebook-detail:new" : `lorebook-detail:${lorebook?.id ?? "pending"}`,
    initialScrollTop: isCreate ? 0 : initialScrollTop,
    isReady: isCreate || lorebook !== null,
    onScrollTopChange: isCreate ? undefined : onScrollTopChange,
  });

  const orderedEntries = useMemo(
    () => (lorebook ? sortLoreEntries(lorebook.entries) : []),
    [lorebook],
  );

  const counts = useMemo(() => {
    let constant = 0;
    let keyword = 0;
    let sticky = 0;
    for (const entry of orderedEntries) {
      if (entry.constant) {
        constant += 1;
      } else {
        keyword += 1;
      }
      if (entry.sticky > 0) {
        sticky += 1;
      }
    }
    return {
      all: orderedEntries.length,
      constant,
      keyword,
      sticky,
    };
  }, [orderedEntries]);

  // Reset pagination only when search term, search scope, or status filter actively changes (never on mount restore).
  useEffect(() => {
    if (prevFilterKeyRef.current !== filterKey) {
      prevFilterKeyRef.current = filterKey;
      setVisibleCount(LOREBOOK_PAGE_SIZE);
    }
  }, [filterKey]);

  const statusMatchedEntries = useMemo(
    () =>
      orderedEntries.filter((entry) => entryMatchesStatus(entry, statusFilter)),
    [orderedEntries, statusFilter],
  );

  const enabledCounts = useMemo(() => {
    let enabled = 0;
    let disabled = 0;
    for (const entry of statusMatchedEntries) {
      if (entry.enabled) {
        enabled += 1;
      } else {
        disabled += 1;
      }
    }
    return {
      all: statusMatchedEntries.length,
      enabled,
      disabled,
    };
  }, [statusMatchedEntries]);

  const filteredEntries = useMemo(
    () =>
      statusMatchedEntries.filter(
        (entry) =>
          matchesEnabledFilter(entry.enabled, enabledFilter) &&
          entryMatchesQuery(entry, normalizedQuery, searchScope),
      ),
    [enabledFilter, normalizedQuery, searchScope, statusMatchedEntries],
  );

  const isCompact =
    compactOverride ?? orderedEntries.length > LOREBOOK_COMPACT_THRESHOLD;

  const visibleEntries = useMemo(
    () => filteredEntries.slice(0, visibleCount),
    [filteredEntries, visibleCount],
  );
  const remainingCount = Math.max(0, filteredEntries.length - visibleEntries.length);

  const boundCharName = useMemo(() => {
    if (!lorebook?.characterId) {
      return null;
    }
    return (
      characters.find((c) => c.id === lorebook.characterId)?.name ?? "未知角色"
    );
  }, [characters, lorebook?.characterId]);

  const activeFilterChips = useMemo<ActiveFilterChip[]>(() => {
    const chips: ActiveFilterChip[] = [];
    if (enabledFilter !== "all") {
      const label =
        LORE_ENABLED_FILTER_OPTIONS.find((o) => o.value === enabledFilter)
          ?.label ?? enabledFilter;
      chips.push({
        key: "enabled",
        label,
        testId: "lore-entry-chip-enabled",
        onRemove: () => setEnabledFilter("all"),
      });
    }
    if (statusFilter !== "all") {
      const label =
        ENTRY_STATUS_OPTIONS.find((o) => o.value === statusFilter)?.label ??
        statusFilter;
      chips.push({
        key: "status",
        label,
        testId: "lore-entry-chip-status",
        onRemove: () => setStatusFilter("all"),
      });
    }
    return chips;
  }, [enabledFilter, statusFilter]);

  const resetAttributeFilters = useCallback(() => {
    setStatusFilter("all");
    setEnabledFilter("all");
  }, []);

  const formKey = isCreate
    ? `new:${defaultCharacterId ?? "global"}:${String(reloadNonce)}`
    : `${lorebook?.id ?? "none"}:${String(reloadNonce)}`;

  return (
    <div
      data-testid="lorebook-detail-view"
      className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <StageHeader
        left={
          <div className="flex min-w-0 items-center gap-1.5 text-oa-body">
            <button
              type="button"
              data-testid="lorebook-detail-back-btn"
              onClick={onBack}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2 py-1 text-[var(--oa-ink-2)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
            >
              <ArrowLeft className="size-4" aria-hidden="true" />
              <span>世界书</span>
            </button>
            <span className="text-[var(--oa-ink-4)]" aria-hidden="true">
              /
            </span>
            <h1 className="truncate font-semibold text-[var(--oa-ink-1)]">
              {isCreate ? "新建世界书" : (lorebook?.name ?? "世界书详情")}
            </h1>
            {!isCreate && lorebook ? (
              <span className="oa-tnum hidden shrink-0 font-mono text-oa-meta text-[var(--oa-ink-3)] sm:inline">
                {String(lorebook.entries.length)}
              </span>
            ) : null}
          </div>
        }
        right={
          !isCreate && lorebook ? (
            <div className="flex shrink-0 items-center gap-2">
              <ActionTooltip
                data-testid="lorebook-reindex-btn"
                aria-label={
                  isReindexing ? LOREBOOK_REINDEX_BUSY_LABEL : LOREBOOK_REINDEX_LABEL
                }
                disabled={isReindexing}
                disabledReason={LOREBOOK_REINDEX_BUSY_REASON}
                tooltip="增量更新本书词条的目录摘要、别名与检索向量"
                side="bottom"
                onClick={() => {
                  void onReindexLorebook(lorebook.id, lorebook.name);
                }}
                className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full border border-[var(--oa-line)] bg-transparent px-3 text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,color,border-color,transform] duration-[120ms] ease-[var(--motion-ease-default)] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)] active:scale-[0.97] aria-disabled:cursor-not-allowed aria-disabled:opacity-45 aria-disabled:active:scale-100"
              >
                <RefreshCw
                  className={`size-3.5 ${isReindexing ? "animate-spin" : ""}`}
                  aria-hidden="true"
                />
                <span className="hidden md:inline">
                  {isReindexing
                    ? LOREBOOK_REINDEX_BUSY_LABEL
                    : LOREBOOK_REINDEX_LABEL}
                </span>
              </ActionTooltip>
              <OaButton
                variant="secondary"
                size="sm"
                onClick={() => {
                  void onExportLorebook(lorebook.id, lorebook.name);
                }}
              >
                <Download className="size-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">导出 JSON</span>
              </OaButton>
              <OaButton
                variant="primary"
                size="sm"
                data-testid="lore-create-entry-btn"
                onClick={() => onCreateEntry(lorebook.id, trimmedQuery, searchScope)}
              >
                <Plus className="size-3.5" aria-hidden="true" />
                <span>新增词条</span>
              </OaButton>
            </div>
          ) : null
        }
      />

      {!isCreate && isMissing ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-3 px-6 text-center">
          <p className="text-oa-body text-[var(--oa-ink-1)]">
            未找到该世界书，可能已被删除
          </p>
          <OaButton variant="secondary" size="sm" onClick={onBack}>
            返回世界书库
          </OaButton>
        </div>
      ) : !isCreate && !lorebook ? (
        <div className="min-h-0 flex-1 overflow-y-auto px-5 pt-6 sm:px-8">
          <div className="oa-optical-col oa-col space-y-4">
            <DelayedSkeleton className="h-10 w-72 rounded-[var(--oa-r-card)]" />
            <DelayedSkeleton className="h-24 w-full rounded-[var(--oa-r-panel)]" />
          </div>
        </div>
      ) : (
        <div
          ref={scrollRef}
          data-testid="lorebook-detail-scroll"
          onScroll={handleScroll}
          className="min-h-0 flex-1 overflow-y-auto px-5 pt-3 pb-28 sm:px-8"
        >
          <div className="oa-optical-col oa-col">
            <LorebookMetaFormBody
              key={formKey}
              initialLorebook={isCreate ? null : lorebook}
              isCreate={isCreate}
              metaSummary={
                !isCreate && lorebook ? (
                  <>
                    <span className="inline-flex items-center gap-1.5 text-[var(--oa-ink-2)]">
                      {!boundCharName ? (
                        <span
                          aria-hidden="true"
                          className="size-[5px] shrink-0 rounded-full bg-[var(--oa-gold-dim)]"
                        />
                      ) : null}
                      <span>
                        {boundCharName ? `绑定 · ${boundCharName}` : "全局生效"}
                      </span>
                    </span>
                    <span className="oa-tnum">
                      · 扫描深度 {String(lorebook.scanDepth)} 轮 · 预算{" "}
                      {formatTokenCount(lorebook.tokenBudget)}
                    </span>
                    {!lorebook.enabled ? (
                      <OaBadge tone="warn">已停用</OaBadge>
                    ) : null}
                    {lorebook.staticPrefixMode &&
                    lorebook.staticPrefixMode !== "auto" ? (
                      <OaBadge
                        tone={
                          lorebook.staticPrefixMode === "always"
                            ? "gold"
                            : "neutral"
                        }
                      >
                        {LOREBOOK_STATIC_PREFIX_LABELS[lorebook.staticPrefixMode]}
                      </OaBadge>
                    ) : null}
                  </>
                ) : undefined
              }
              defaultCharacterId={defaultCharacterId}
              characters={characters}
              latestVersion={lorebook?.version ?? 1}
              settingsOpen={settingsOpen}
              onSettingsOpenChange={setSettingsOpen}
              onCreateLorebook={onCreateLorebook}
              onUpdateLorebook={onUpdateLorebook}
              onCreatedNavigate={onCreatedNavigate}
              onRequestDelete={() => setDeleteOpen(true)}
              onReloadLatestQuiet={onReloadLatest}
              onTriggerReload={async () => {
                await onReloadLatest();
                setReloadNonce((n) => n + 1);
              }}
              onRegisterDirtyGuard={onRegisterDirtyGuard}
            />

            {!isCreate && lorebook && indexingJob ? (
              <LorebookIndexProgressBar
                job={indexingJob}
                variant="banner"
                testId="lorebook-detail-progress"
              />
            ) : null}

            {!isCreate && lorebook ? (
              <>
                {/* Unified single-row search & anchored filter popover */}
                <div className="mb-5 space-y-2.5">
                  <div className="flex flex-wrap items-stretch gap-2 sm:flex-nowrap">
                    <ScopedSearchInput
                      value={search.inputValue}
                      onValueChange={search.setInputValue}
                      onClear={() => search.setImmediate("")}
                      scope={searchScope}
                      onScopeChange={setSearchScope}
                      ime={search.ime}
                      ariaLabel="筛选词条"
                      clearAriaLabel="清空词条筛选"
                      scopeAriaLabel="词条搜索范围"
                      placeholder={ENTRY_SEARCH_PLACEHOLDERS[searchScope]}
                      inputTestId="lorebook-entry-search"
                      scopeTestIdPrefix="lore-entry-search-scope"
                    />
                    <FilterPopover
                      activeCount={activeFilterChips.length}
                      onReset={resetAttributeFilters}
                      ariaLabel="筛选词条"
                      triggerTestId="lore-entry-filter-btn"
                      popupTestId="lore-entry-filter-popover"
                      resetTestId="lore-entry-filter-reset"
                      footer={
                        orderedEntries.length > 0 ? (
                          <div className="flex items-center justify-between gap-3">
                            <span className="text-oa-micro text-[var(--oa-ink-3)]">
                              显示密度
                            </span>
                            <SegmentedControl
                              value={isCompact ? "compact" : "comfortable"}
                              options={DENSITY_OPTIONS}
                              onChange={(next) =>
                                setCompactOverride(next === "compact")
                              }
                              ariaLabel="词条列表显示密度"
                              compact
                            />
                          </div>
                        ) : undefined
                      }
                    >
                      <FilterPopoverGroup
                        label="启用状态"
                        value={enabledFilter}
                        defaultValue="all"
                        onChange={setEnabledFilter}
                        options={LORE_ENABLED_FILTER_OPTIONS.map((opt) => ({
                          value: opt.value,
                          label: opt.label,
                          count: enabledCounts[opt.value],
                          testId: `lore-entry-enabled-${opt.value}`,
                        }))}
                      />
                      <FilterPopoverGroup
                        label="触发方式"
                        value={statusFilter}
                        defaultValue="all"
                        onChange={setStatusFilter}
                        options={ENTRY_STATUS_OPTIONS.map((opt) => ({
                          value: opt.value,
                          label: opt.label,
                          count: counts[opt.value],
                          testId: `lore-status-${opt.value}`,
                        }))}
                      />
                    </FilterPopover>
                  </div>

                  <ActiveFilterStrip
                    chips={activeFilterChips}
                    summary={`匹配 ${String(filteredEntries.length)} / ${String(orderedEntries.length)} 条`}
                    onClear={resetAttributeFilters}
                    clearTestId="lore-entry-filter-clear"
                  />
                </div>

                {orderedEntries.length === 0 ? (
                  <div
                    data-testid="lore-entries-empty"
                    className="relative flex flex-col items-center justify-center py-16 text-center"
                  >
                    <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                      <CassiniArcs />
                    </div>
                    <div className="relative z-[var(--oa-z-base)] max-w-sm">
                      <p className="text-oa-lead font-medium text-[var(--oa-ink-1)]">
                        这本书还没有词条
                      </p>
                      <p className="mt-2 text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                        新增常驻设定或关键词触发词条，让模型在合适时机记住世界细节。
                      </p>
                      <div className="mt-5">
                        <OaButton
                          variant="primary"
                          onClick={() =>
                            onCreateEntry(lorebook.id, trimmedQuery, searchScope)
                          }
                        >
                          <Plus className="size-3.5" aria-hidden="true" />
                          <span>新增词条</span>
                        </OaButton>
                      </div>
                    </div>
                  </div>
                ) : filteredEntries.length === 0 ? (
                  <div className="py-16 text-center">
                    <p className="text-oa-ctl text-[var(--oa-ink-2)]">
                      {formatScopedEmptySearchText("词条", trimmedQuery, searchScope)}
                    </p>
                    <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                      {trimmedQuery.length > 0 && searchScope !== "all" ? (
                        <OaButton
                          variant="secondary"
                          size="sm"
                          onClick={() => setSearchScope("all")}
                        >
                          改搜全部
                        </OaButton>
                      ) : null}
                      <OaButton
                        variant="secondary"
                        size="sm"
                        onClick={() => {
                          setStatusFilter("all");
                          setEnabledFilter("all");
                          search.setImmediate("");
                        }}
                      >
                        清空筛选
                      </OaButton>
                    </div>
                  </div>
                ) : (
                  <>
                    <ul
                      aria-label="词条清单"
                      data-testid="lore-entry-list"
                      data-compact={isCompact ? "true" : "false"}
                      className="divide-y divide-[var(--oa-rule)]"
                    >
                      {(() => {
                        const orderFreq = new Map<number, number>();
                        for (const item of lorebook.entries) {
                          orderFreq.set(
                            item.insertionOrder,
                            (orderFreq.get(item.insertionOrder) ?? 0) + 1,
                          );
                        }
                        let dominantOrder = 20;
                        let maxFreq = 0;
                        for (const [ord, freq] of orderFreq.entries()) {
                          if (freq > maxFreq) {
                            maxFreq = freq;
                            dominantOrder = ord;
                          }
                        }
                        const hasVariedOrders = orderFreq.size > 1;
                        return visibleEntries.map((entry) => {
                        const title = getLoreEntryDisplayTitle(entry);
                        const preview = formatLoreEntryPreview(entry.content);
                        const shownKeys = entry.keys.slice(0, 3);
                        const extraKeys = Math.max(
                          0,
                          entry.keys.length - shownKeys.length,
                        );
                        const showOrder =
                          hasVariedOrders &&
                          entry.insertionOrder !== dominantOrder;
                        return (
                          <li
                            key={entry.id}
                            data-testid={`lore-entry-row-${entry.id}`}
                            className={`group -mx-3.5 flex items-center gap-3 rounded-[var(--oa-r-card)] px-3.5 transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill)] ${
                              isCompact ? "py-2" : "py-3"
                            }`}
                          >
                            <button
                              type="button"
                              data-testid={`lore-entry-open-${entry.id}`}
                              onClick={() =>
                                onOpenEntry(
                                  lorebook.id,
                                  entry.id,
                                  trimmedQuery,
                                  searchScope,
                                )
                              }
                              className="min-w-0 flex-1 text-left focus-visible:outline-offset-4"
                            >
                              <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                                <span
                                  className={`truncate text-oa-body font-medium transition-colors duration-[140ms] group-hover:text-[var(--oa-gold)] ${
                                    entry.enabled
                                      ? "text-[var(--oa-ink-1)]"
                                      : "text-[var(--oa-ink-3)]"
                                  }`}
                                >
                                  {title}
                                </span>
                                {!entry.enabled ? (
                                  <span className="shrink-0 rounded-[var(--oa-r-in)] bg-[var(--oa-fill-soft)] px-1.5 py-0.5 text-oa-micro text-[var(--oa-ink-3)]">
                                    已停用
                                  </span>
                                ) : null}
                                {entry.constant ? (
                                  <span className="shrink-0 rounded-[var(--oa-r-in)] bg-[var(--oa-gold-soft)] px-1.5 py-0.5 text-oa-micro text-[var(--oa-gold)]">
                                    常驻
                                  </span>
                                ) : null}
                                {entry.sticky > 0 ? (
                                  <span className="oa-tnum shrink-0 rounded-[var(--oa-r-in)] bg-[var(--oa-cyan-soft)] px-1.5 py-0.5 text-oa-micro text-[var(--oa-cyan)]">
                                    粘滞 {String(entry.sticky)}
                                  </span>
                                ) : null}
                                {shownKeys.map((keyText, keyIdx) => (
                                  <span
                                    key={`${keyText}-${String(keyIdx)}`}
                                    className="max-w-[140px] truncate rounded-[var(--oa-r-in)] bg-[var(--oa-fill-soft)] px-1.5 py-0.5 font-mono text-oa-micro text-[var(--oa-ink-3)]"
                                  >
                                    {keyText}
                                  </span>
                                ))}
                                {extraKeys > 0 ? (
                                  <span className="oa-tnum font-mono text-oa-micro text-[var(--oa-ink-3)]">
                                    +{String(extraKeys)}
                                  </span>
                                ) : null}
                                {showOrder ? (
                                  <span className="oa-tnum ml-auto hidden font-mono text-oa-micro text-[var(--oa-ink-3)] sm:inline">
                                    #{String(entry.insertionOrder)}
                                  </span>
                                ) : null}
                              </div>
                              {!isCompact && preview.length > 0 ? (
                                <p className="mt-1 line-clamp-2 text-oa-meta leading-relaxed text-[var(--oa-ink-3)]">
                                  {preview}
                                </p>
                              ) : isCompact && preview.length > 0 ? (
                                <p className="mt-0.5 line-clamp-1 text-oa-meta text-[var(--oa-ink-3)]">
                                  {preview}
                                </p>
                              ) : null}
                            </button>

                            <OaSwitch
                              testId={`lore-entry-toggle-${entry.id}`}
                              ariaLabel={`启停词条「${title}」`}
                              checked={entry.enabled}
                              onCheckedChange={(checked) => {
                                void onToggleEntryEnabled(
                                  lorebook.id,
                                  entry,
                                  checked,
                                );
                              }}
                            />
                          </li>
                        );
                      });
                      })()}
                    </ul>

                    {remainingCount > 0 ? (
                      <div className="mt-6 flex justify-center">
                        <OaButton
                          variant="secondary"
                          size="sm"
                          data-testid="lore-load-more-btn"
                          onClick={() =>
                            setVisibleCount((prev) => prev + LOREBOOK_PAGE_SIZE)
                          }
                        >
                          <span className="oa-tnum">
                            加载更多（剩余 {String(remainingCount)} 条）
                          </span>
                        </OaButton>
                      </div>
                    ) : null}
                  </>
                )}
              </>
            ) : null}
          </div>
        </div>
      )}

      <ConfirmDialog
        open={deleteOpen}
        onOpenChange={(open) => {
          if (!open && !deleteBusy) {
            setDeleteOpen(false);
          }
        }}
        title={lorebook ? `删除世界书「${lorebook.name}」？` : "删除此世界书？"}
        description={
          lorebook
            ? `将永久移除该世界书及其下全部 ${String(lorebook.entries.length)} 条词条，无法撤销。`
            : ""
        }
        confirmLabel="确认删除"
        cancelLabel="取消"
        tone="danger"
        busy={deleteBusy}
        testId="delete-lorebook-dialog"
        onConfirm={async () => {
          if (!lorebook) {
            return;
          }
          setDeleteBusy(true);
          const ok = await onDeleteLorebook(lorebook.id, lorebook.name);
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
