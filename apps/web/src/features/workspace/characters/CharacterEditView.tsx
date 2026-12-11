import { Menu } from "@base-ui/react/menu";
import type {
  CharacterDto,
  CreateCharacterInput,
  LorebookDto,
  UpdateCharacterInput,
} from "@parallax/shared";
import {
  ArrowUpRight,
  BookOpen,
  Download,
  MessageSquarePlus,
  Plus,
  Trash2,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { DirtySaveBar } from "../shared/DirtySaveBar.tsx";
import { EditStageScaffold } from "../shared/EditStageScaffold.tsx";
import { KeplerMark } from "../shared/Motifs.tsx";
import {
  DelayedSkeleton,
  OaBadge,
  OaButton,
  OaInput,
  OaTextarea,
} from "../shared/Primitives.tsx";
import { parseCommaList } from "../shared/numberDraft.ts";
import { useDirtySaveGuard } from "../shared/useDirtySaveGuard.ts";
import { useRestoreScroll } from "../shared/useRestoreScroll.ts";
import { useHasTabSwitched } from "../shared/useTabReveal.ts";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";
import type { CharacterMutationResult } from "./useCharacters.ts";

type CharacterEditTab = "basic" | "greetings" | "advanced" | "lorebooks";

export interface CharacterEditViewProps {
  readonly character: CharacterDto | null;
  readonly isCreate: boolean;
  readonly isMissing: boolean;
  readonly boundLorebooks: readonly LorebookDto[];
  readonly sessionCount: number;
  readonly initialTab?: CharacterEditTab;
  readonly onTabChange?: (tab: CharacterEditTab) => void;
  readonly initialScrollTop?: number;
  readonly onScrollTopChange?: (scrollTop: number) => void;
  readonly onBack: () => void;
  readonly onCreate: (
    input: CreateCharacterInput,
  ) => Promise<CharacterMutationResult>;
  readonly onUpdate: (
    id: string,
    input: UpdateCharacterInput,
  ) => Promise<CharacterMutationResult>;
  readonly onDelete: (id: string, name?: string) => Promise<boolean>;
  readonly onExport: (
    id: string,
    format: "json" | "png",
    name: string,
  ) => Promise<boolean>;
  readonly onStartChat: (character: CharacterDto) => Promise<void>;
  readonly onOpenLorebook: (lorebookId: string) => void;
  readonly onCreateLorebookForChar: (characterId: string) => void;
  readonly onCreatedNavigate: (createdId: string) => void;
  readonly onReloadLatest: () => Promise<unknown>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

const SOURCE_KIND_LABELS: Readonly<Record<LorebookDto["sourceKind"], string>> =
  {
    manual: "手动创建",
    embedded: "角色卡内置",
    imported: "外部导入",
  };

function arraysEqual(a: readonly string[], b: readonly string[]): boolean {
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

interface CharacterEditFormBodyProps {
  readonly initialCharacter: CharacterDto | null;
  readonly isCreate: boolean;
  readonly activeTab: CharacterEditTab;
  readonly boundLorebooks: readonly LorebookDto[];
  readonly latestVersion: number;
  readonly initialScrollTop: number;
  readonly onScrollTopChange?: (scrollTop: number) => void;
  readonly onTabChange: (tab: CharacterEditTab) => void;
  readonly onCreate: CharacterEditViewProps["onCreate"];
  readonly onUpdate: CharacterEditViewProps["onUpdate"];
  readonly onCreatedNavigate: CharacterEditViewProps["onCreatedNavigate"];
  readonly onOpenLorebook: CharacterEditViewProps["onOpenLorebook"];
  readonly onCreateLorebookForChar: CharacterEditViewProps["onCreateLorebookForChar"];
  readonly onRequestDelete: () => void;
  readonly onReloadLatestQuiet: () => Promise<unknown>;
  readonly onTriggerReload: () => Promise<void>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
  readonly onGreetingCountChange: (count: number) => void;
}

function CharacterEditFormBody({
  initialCharacter,
  isCreate,
  activeTab,
  boundLorebooks,
  latestVersion,
  initialScrollTop,
  onScrollTopChange,
  onTabChange,
  onCreate,
  onUpdate,
  onCreatedNavigate,
  onOpenLorebook,
  onCreateLorebookForChar,
  onRequestDelete,
  onReloadLatestQuiet,
  onTriggerReload,
  onRegisterDirtyGuard,
  onGreetingCountChange,
}: CharacterEditFormBodyProps) {
  const baseName = initialCharacter?.name ?? "";
  const baseDescription = initialCharacter?.description ?? "";
  const basePersonality = initialCharacter?.personality ?? "";
  const baseScenario = initialCharacter?.scenario ?? "";
  const baseFirstMes = initialCharacter?.firstMes ?? "";
  const baseAlternateGreetings = useMemo(
    () => initialCharacter?.alternateGreetings ?? [],
    [initialCharacter],
  );
  const baseMesExample = initialCharacter?.mesExample ?? "";
  const baseCreatorNotes = initialCharacter?.creatorNotes ?? "";
  const baseSystemPrompt = initialCharacter?.systemPrompt ?? "";
  const basePostHistory = initialCharacter?.postHistoryInstructions ?? "";
  const baseTags = useMemo(
    () => initialCharacter?.tags ?? [],
    [initialCharacter],
  );
  const baseTagsText = baseTags.join(", ");
  const baseCreator = initialCharacter?.creator ?? "";
  const baseCharVersion = initialCharacter?.characterVersion ?? "";

  const [name, setName] = useState(baseName);
  const [description, setDescription] = useState(baseDescription);
  const [personality, setPersonality] = useState(basePersonality);
  const [scenario, setScenario] = useState(baseScenario);
  const [firstMes, setFirstMes] = useState(baseFirstMes);
  const [alternateGreetings, setAlternateGreetings] = useState<string[]>(() => [
    ...baseAlternateGreetings,
  ]);
  const [mesExample, setMesExample] = useState(baseMesExample);
  const [creatorNotes, setCreatorNotes] = useState(baseCreatorNotes);
  const [systemPrompt, setSystemPrompt] = useState(baseSystemPrompt);
  const [postHistoryInstructions, setPostHistoryInstructions] =
    useState(basePostHistory);
  const [tagsText, setTagsText] = useState(baseTagsText);
  const [creator, setCreator] = useState(baseCreator);
  const [characterVersion, setCharacterVersion] = useState(baseCharVersion);
  const [expectedVersion, setExpectedVersion] = useState<number>(
    initialCharacter?.version ?? 1,
  );
  const [isSaving, setIsSaving] = useState(false);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);
  const [imgFailed, setImgFailed] = useState(false);

  const parsedTags = useMemo(() => parseCommaList(tagsText), [tagsText]);

  const totalGreetingSlots =
    (firstMes.trim().length > 0 ? 1 : 0) +
    alternateGreetings.filter((g) => g.trim().length > 0).length;

  useEffect(() => {
    onGreetingCountChange(totalGreetingSlots);
  }, [onGreetingCountChange, totalGreetingSlots]);

  const isDirty = useMemo(() => {
    if (isCreate) {
      return (
        name.trim().length > 0 ||
        description.length > 0 ||
        personality.length > 0 ||
        scenario.length > 0 ||
        firstMes.length > 0 ||
        alternateGreetings.some((g) => g.length > 0) ||
        systemPrompt.length > 0 ||
        postHistoryInstructions.length > 0 ||
        mesExample.length > 0 ||
        creatorNotes.length > 0 ||
        parsedTags.length > 0 ||
        creator.length > 0 ||
        characterVersion.length > 0
      );
    }
    return (
      name.trim() !== baseName.trim() ||
      description !== baseDescription ||
      personality !== basePersonality ||
      scenario !== baseScenario ||
      firstMes !== baseFirstMes ||
      !arraysEqual(alternateGreetings, baseAlternateGreetings) ||
      mesExample !== baseMesExample ||
      creatorNotes !== baseCreatorNotes ||
      systemPrompt !== baseSystemPrompt ||
      postHistoryInstructions !== basePostHistory ||
      !arraysEqual(parsedTags, baseTags) ||
      creator !== baseCreator ||
      characterVersion !== baseCharVersion
    );
  }, [
    alternateGreetings,
    baseAlternateGreetings,
    baseCharVersion,
    baseCreator,
    baseCreatorNotes,
    baseDescription,
    baseFirstMes,
    baseMesExample,
    baseName,
    basePersonality,
    basePostHistory,
    baseScenario,
    baseSystemPrompt,
    baseTags,
    characterVersion,
    creator,
    creatorNotes,
    description,
    firstMes,
    isCreate,
    mesExample,
    name,
    parsedTags,
    personality,
    postHistoryInstructions,
    scenario,
    systemPrompt,
  ]);

  // Keep expectedVersion synchronized while pristine after silent refetches.
  useEffect(() => {
    if (!isCreate && !isDirty && !conflictMessage) {
      setExpectedVersion(latestVersion);
    }
  }, [conflictMessage, isCreate, isDirty, latestVersion]);

  const canSave = name.trim().length > 0 && !isSaving;

  const handleDiscard = useCallback(() => {
    setName(baseName);
    setDescription(baseDescription);
    setPersonality(basePersonality);
    setScenario(baseScenario);
    setFirstMes(baseFirstMes);
    setAlternateGreetings([...baseAlternateGreetings]);
    setMesExample(baseMesExample);
    setCreatorNotes(baseCreatorNotes);
    setSystemPrompt(baseSystemPrompt);
    setPostHistoryInstructions(basePostHistory);
    setTagsText(baseTagsText);
    setCreator(baseCreator);
    setCharacterVersion(baseCharVersion);
    setConflictMessage(null);
  }, [
    baseAlternateGreetings,
    baseCharVersion,
    baseCreator,
    baseCreatorNotes,
    baseDescription,
    baseFirstMes,
    baseMesExample,
    baseName,
    basePersonality,
    basePostHistory,
    baseScenario,
    baseSystemPrompt,
    baseTagsText,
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
      if (trimmedName.length === 0) {
        onTabChange("basic");
        return false;
      }
      isSavingRef.current = true;
      setIsSaving(true);
      setConflictMessage(null);
      try {
        if (isCreate || !initialCharacter) {
          const result = await onCreate({
            name: trimmedName,
            description,
            personality,
            scenario,
            firstMes,
            alternateGreetings,
            mesExample,
            creatorNotes,
            systemPrompt,
            postHistoryInstructions,
            tags: parsedTags,
            creator,
            characterVersion,
          });
          if (!result.ok) {
            return false;
          }
          if (options?.navigateOnCreate !== false) {
            onCreatedNavigate(result.character.id);
          }
          return true;
        }

        const patch: UpdateCharacterInput = {
          expectedVersion,
          ...(trimmedName !== baseName.trim() ? { name: trimmedName } : {}),
          ...(description !== baseDescription ? { description } : {}),
          ...(personality !== basePersonality ? { personality } : {}),
          ...(scenario !== baseScenario ? { scenario } : {}),
          ...(firstMes !== baseFirstMes ? { firstMes } : {}),
          ...(!arraysEqual(alternateGreetings, baseAlternateGreetings)
            ? { alternateGreetings }
            : {}),
          ...(mesExample !== baseMesExample ? { mesExample } : {}),
          ...(creatorNotes !== baseCreatorNotes ? { creatorNotes } : {}),
          ...(systemPrompt !== baseSystemPrompt ? { systemPrompt } : {}),
          ...(postHistoryInstructions !== basePostHistory
            ? { postHistoryInstructions }
            : {}),
          ...(!arraysEqual(parsedTags, baseTags) ? { tags: parsedTags } : {}),
          ...(creator !== baseCreator ? { creator } : {}),
          ...(characterVersion !== baseCharVersion ? { characterVersion } : {}),
        };

        const hasFieldChange = Object.keys(patch).some(
          (k) => k !== "expectedVersion",
        );
        if (!hasFieldChange) {
          return true;
        }

        const result = await onUpdate(initialCharacter.id, patch);
        if (!result.ok) {
          if (result.isConflict) {
            setConflictMessage(result.message);
            void onReloadLatestQuiet();
          }
          return false;
        }
        setExpectedVersion(result.character.version);
        return true;
      } finally {
        isSavingRef.current = false;
        setIsSaving(false);
      }
    },
    [
      alternateGreetings,
      baseAlternateGreetings,
      baseCharVersion,
      baseCreator,
      baseCreatorNotes,
      baseDescription,
      baseFirstMes,
      baseMesExample,
      baseName,
      basePersonality,
      basePostHistory,
      baseScenario,
      baseSystemPrompt,
      baseTags,
      characterVersion,
      creator,
      creatorNotes,
      description,
      expectedVersion,
      firstMes,
      initialCharacter,
      isCreate,
      mesExample,
      name,
      onCreate,
      onCreatedNavigate,
      onReloadLatestQuiet,
      onTabChange,
      onUpdate,
      parsedTags,
      personality,
      postHistoryInstructions,
      scenario,
      systemPrompt,
    ],
  );

  useDirtySaveGuard({
    label: isCreate ? "新建角色" : `角色「${baseName || "未命名"}」`,
    isDirty,
    isSavingRef,
    onSave: (opts) =>
      handleSave({ navigateOnCreate: opts?.leaveAfter !== true }),
    onDiscard: handleDiscard,
    onRegisterDirtyGuard,
  });

  const hasTabSwitched = useHasTabSwitched(activeTab);

  const showAvatar = Boolean(
    initialCharacter?.hasAvatar && initialCharacter.avatarUrl && !imgFailed,
  );

  const { scrollRef, handleScroll } = useRestoreScroll({
    scrollKey: isCreate
      ? "character-edit:new"
      : `character-edit:${initialCharacter?.id ?? "none"}`,
    initialScrollTop: isCreate ? 0 : initialScrollTop,
    isReady: isCreate || initialCharacter !== null,
    onScrollTopChange: isCreate ? undefined : onScrollTopChange,
  });

  return (
    <>
      <div
        ref={scrollRef}
        data-testid="character-edit-scroll"
        onScroll={handleScroll}
        className="min-h-0 flex-1 overflow-y-auto px-5 pt-4 pb-28 sm:px-8"
      >
        <div className="oa-optical-col oa-col space-y-6">
          {activeTab === "basic" ? (
            <div
              key="char-tab-basic"
              className={`${hasTabSwitched ? "oa-stage-enter " : ""}space-y-6`}
            >
              {/* Identity + optional 3:4 portrait preview */}
              <div className="flex flex-col gap-6 sm:flex-row sm:items-start">
                <div className="w-28 shrink-0 sm:w-32">
                  <div className="aspect-[3/4] overflow-hidden rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)]">
                    {showAvatar && initialCharacter?.avatarUrl ? (
                      <img
                        src={initialCharacter.avatarUrl}
                        alt={name || initialCharacter.name}
                        onError={() => setImgFailed(true)}
                        className="size-full object-cover"
                      />
                    ) : (
                      <div
                        aria-hidden="true"
                        className="flex size-full flex-col items-center justify-center gap-2 text-[var(--oa-ink-3)]"
                      >
                        <KeplerMark className="size-7 text-[var(--oa-gold-dim)] opacity-55" />
                        <span className="font-serif text-[26px] leading-none text-[var(--oa-ink-2)]">
                          {(name.trim() || "角").slice(0, 1)}
                        </span>
                      </div>
                    )}
                  </div>
                  <p className="mt-2 text-oa-micro leading-snug text-[var(--oa-ink-3)]">
                    {showAvatar
                      ? "来自 PNG 角色卡立绘"
                      : "可在画廊拖入 PNG 角色卡以携带立绘"}
                  </p>
                </div>

                <div className="min-w-0 flex-1 space-y-4">
                  <div>
                    <label
                      htmlFor="char-name-input"
                      className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                    >
                      角色名称 *
                    </label>
                    <OaInput
                      id="char-name-input"
                      data-testid="char-edit-name"
                      type="text"
                      maxLength={120}
                      value={name}
                      placeholder="例如：苏澄"
                      onChange={(e) => setName(e.target.value)}
                    />
                  </div>

                  <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="char-creator-input"
                        className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                      >
                        创作者
                      </label>
                      <OaInput
                        id="char-creator-input"
                        type="text"
                        value={creator}
                        placeholder="选填"
                        onChange={(e) => setCreator(e.target.value)}
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="char-version-input"
                        className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                      >
                        卡片版本
                      </label>
                      <OaInput
                        id="char-version-input"
                        type="text"
                        value={characterVersion}
                        placeholder="例如：1.0"
                        onChange={(e) => setCharacterVersion(e.target.value)}
                      />
                    </div>
                  </div>

                  <div>
                    <label
                      htmlFor="char-tags-input"
                      className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                    >
                      标签（使用逗号分隔）
                    </label>
                    <OaInput
                      id="char-tags-input"
                      type="text"
                      value={tagsText}
                      placeholder="例如：都市, 日常, 悬疑"
                      onChange={(e) => setTagsText(e.target.value)}
                    />
                  </div>
                </div>
              </div>

              <div>
                <label
                  htmlFor="char-desc-input"
                  className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                >
                  角色设定与简介
                </label>
                <OaTextarea
                  id="char-desc-input"
                  data-testid="char-edit-description"
                  rows={6}
                  value={description}
                  placeholder="外貌、背景故事、身份与习惯；支持 {{char}} 与 {{user}} 占位符…"
                  onChange={(e) => setDescription(e.target.value)}
                />
              </div>

              <div>
                <label
                  htmlFor="char-personality-input"
                  className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                >
                  性格摘要
                </label>
                <OaTextarea
                  id="char-personality-input"
                  rows={3}
                  value={personality}
                  placeholder="核心性格特质、说话风格与行事倾向…"
                  onChange={(e) => setPersonality(e.target.value)}
                />
              </div>

              <div>
                <label
                  htmlFor="char-scenario-input"
                  className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                >
                  初始场景
                </label>
                <OaTextarea
                  id="char-scenario-input"
                  rows={3}
                  value={scenario}
                  placeholder="故事开始时的时间、地点与双方关系…"
                  onChange={(e) => setScenario(e.target.value)}
                />
              </div>
            </div>
          ) : activeTab === "greetings" ? (
            <div
              key="char-tab-greetings"
              className={`${hasTabSwitched ? "oa-stage-enter " : ""}space-y-6`}
            >
              <div>
                <div className="mb-1.5 flex items-center justify-between text-oa-meta text-[var(--oa-ink-3)]">
                  <label htmlFor="char-first-mes-input">
                    主开场白（开场白 1）
                  </label>
                  <span className="oa-tnum font-mono">
                    {String(firstMes.length)} 字
                  </span>
                </div>
                <OaTextarea
                  id="char-first-mes-input"
                  data-testid="char-edit-first-mes"
                  rows={6}
                  value={firstMes}
                  placeholder="角色发起对话时的第一段叙述与台词（支持 {{char}} / {{user}}）…"
                  onChange={(e) => setFirstMes(e.target.value)}
                />
              </div>

              <hr className="border-[var(--oa-rule)]" />

              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                      备选开场白（{String(alternateGreetings.length)}）
                    </h2>
                    <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                      保留空槽位索引，避免已有对话的开场白编号发生偏移。
                    </p>
                  </div>
                  <OaButton
                    variant="secondary"
                    size="sm"
                    data-testid="char-add-greeting-btn"
                    disabled={alternateGreetings.length >= 50}
                    onClick={() =>
                      setAlternateGreetings((prev) => [...prev, ""])
                    }
                  >
                    <Plus className="size-3.5" aria-hidden="true" />
                    <span>添加备选开场白</span>
                  </OaButton>
                </div>

                {alternateGreetings.length === 0 ? (
                  <p className="py-6 text-center text-oa-meta text-[var(--oa-ink-3)]">
                    暂无备选开场白，可点击右上角添加不同剧情切入点。
                  </p>
                ) : (
                  <div className="space-y-4">
                    {alternateGreetings.map((text, index) => (
                      <div
                        key={`greeting-slot-${String(index)}`}
                        className="space-y-1.5"
                      >
                        <div className="flex items-center justify-between gap-2 text-oa-meta">
                          <label
                            htmlFor={`char-alt-greeting-${String(index)}`}
                            className="oa-tnum text-[var(--oa-ink-3)]"
                          >
                            备选开场白 #{String(index + 2)}
                          </label>
                          <button
                            type="button"
                            onClick={() =>
                              setAlternateGreetings((prev) =>
                                prev.filter((_, i) => i !== index),
                              )
                            }
                            className="inline-flex items-center gap-1 rounded-[var(--oa-r-in)] px-2 py-0.5 text-oa-micro text-[var(--oa-ink-3)] transition-colors duration-[140ms] hover:bg-[var(--oa-danger-soft)] hover:text-[var(--oa-danger)]"
                          >
                            <Trash2 className="size-3" aria-hidden="true" />
                            <span>移除槽位</span>
                          </button>
                        </div>
                        <OaTextarea
                          id={`char-alt-greeting-${String(index)}`}
                          rows={4}
                          value={text}
                          placeholder={`输入开场白 #${String(index + 2)}…`}
                          onChange={(e) => {
                            const nextVal = e.target.value;
                            setAlternateGreetings((prev) =>
                              prev.map((item, i) =>
                                i === index ? nextVal : item,
                              ),
                            );
                          }}
                        />
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ) : activeTab === "advanced" ? (
            <div
              key="char-tab-advanced"
              className={`${hasTabSwitched ? "oa-stage-enter " : ""}space-y-5`}
            >
              <div>
                <label
                  htmlFor="char-sys-prompt-input"
                  className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                >
                  角色专属系统指令
                </label>
                <OaTextarea
                  id="char-sys-prompt-input"
                  rows={5}
                  value={systemPrompt}
                  placeholder="可选。覆盖或补充默认演绎指令…"
                  onChange={(e) => setSystemPrompt(e.target.value)}
                />
              </div>

              <div>
                <label
                  htmlFor="char-post-history-input"
                  className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                >
                  历史后置指令
                </label>
                <OaTextarea
                  id="char-post-history-input"
                  rows={4}
                  value={postHistoryInstructions}
                  placeholder="紧贴在最近一轮对话之后的提醒与文风锚定…"
                  onChange={(e) => setPostHistoryInstructions(e.target.value)}
                />
              </div>

              <div>
                <label
                  htmlFor="char-mes-example-input"
                  className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                >
                  对话示例
                </label>
                <OaTextarea
                  id="char-mes-example-input"
                  rows={6}
                  value={mesExample}
                  placeholder="<START>\n{{user}}: ...\n{{char}}: ..."
                  onChange={(e) => setMesExample(e.target.value)}
                />
              </div>

              <div>
                <label
                  htmlFor="char-notes-input"
                  className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
                >
                  作者备注（仅展示，不注入提示词）
                </label>
                <OaTextarea
                  id="char-notes-input"
                  rows={3}
                  value={creatorNotes}
                  placeholder="记录推荐模型、使用说明或版本变更…"
                  onChange={(e) => setCreatorNotes(e.target.value)}
                />
              </div>
            </div>
          ) : (
            <div
              key="char-tab-lorebooks"
              className={`${hasTabSwitched ? "oa-stage-enter " : ""}space-y-4`}
            >
              {isCreate || !initialCharacter ? (
                <p className="py-10 text-center text-oa-ctl text-[var(--oa-ink-3)]">
                  请先保存新建角色，之后即可为其绑定或创建专属世界书。
                </p>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h2 className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                        已绑定世界书（{String(boundLorebooks.length)}）
                      </h2>
                      <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                        导出角色卡时会自动同步已修改的绑定词条。
                      </p>
                    </div>
                    <OaButton
                      variant="secondary"
                      size="sm"
                      onClick={() =>
                        onCreateLorebookForChar(initialCharacter.id)
                      }
                    >
                      <Plus className="size-3.5" aria-hidden="true" />
                      <span>新建绑定世界书</span>
                    </OaButton>
                  </div>

                  {boundLorebooks.length === 0 ? (
                    <div className="rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-5 py-8 text-center">
                      <BookOpen
                        className="mx-auto size-5 text-[var(--oa-ink-4)]"
                        aria-hidden="true"
                      />
                      <p className="mt-2 text-oa-ctl text-[var(--oa-ink-2)]">
                        该角色暂未绑定专属世界书
                      </p>
                      <p className="mt-1 text-oa-meta text-[var(--oa-ink-3)]">
                        全局生效的世界书仍会在对话中自动参与检索。
                      </p>
                    </div>
                  ) : (
                    <ul className="divide-y divide-[var(--oa-rule)]">
                      {boundLorebooks.map((lb) => (
                        <li key={lb.id}>
                          <button
                            type="button"
                            onClick={() => onOpenLorebook(lb.id)}
                            className="group -mx-3.5 flex w-[calc(100%+1.75rem)] items-center justify-between gap-3 rounded-[var(--oa-r-card)] px-3.5 py-3 text-left transition-[background-color] duration-[140ms] hover:bg-[var(--oa-fill)]"
                          >
                            <div className="min-w-0 flex-1">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="truncate text-oa-body font-medium text-[var(--oa-ink-1)] group-hover:text-[var(--oa-gold)]">
                                  {lb.name}
                                </span>
                                <OaBadge tone="neutral">
                                  {SOURCE_KIND_LABELS[lb.sourceKind]}
                                </OaBadge>
                                {!lb.enabled ? (
                                  <OaBadge tone="warn">已停用</OaBadge>
                                ) : null}
                              </div>
                              <p className="oa-tnum mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                                {String(lb.entries.length)} 条词条 · 预算{" "}
                                {String(lb.tokenBudget)} Token
                              </p>
                            </div>
                            <ArrowUpRight
                              className="size-4 shrink-0 text-[var(--oa-ink-4)] group-hover:text-[var(--oa-gold)]"
                              aria-hidden="true"
                            />
                          </button>
                        </li>
                      ))}
                    </ul>
                  )}
                </>
              )}
            </div>
          )}

          {/* Danger zone (edit mode only) */}
          {!isCreate && initialCharacter ? (
            <>
              <hr className="border-[var(--oa-rule)]" />
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-oa-body text-[var(--oa-danger)]">
                    删除角色卡
                  </div>
                  <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                    永久移除该角色及其关联对话记录与记忆，无法撤销。
                  </p>
                </div>
                <OaButton
                  variant="danger"
                  size="sm"
                  data-testid="char-delete-btn"
                  onClick={onRequestDelete}
                >
                  <Trash2 className="size-3.5" aria-hidden="true" />
                  <span>删除角色</span>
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
        saveLabel={isCreate ? "创建角色" : "保存改动"}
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

export function CharacterEditView({
  character,
  isCreate,
  isMissing,
  boundLorebooks,
  sessionCount,
  initialTab = "basic",
  onTabChange,
  initialScrollTop = 0,
  onScrollTopChange,
  onBack,
  onCreate,
  onUpdate,
  onDelete,
  onExport,
  onStartChat,
  onOpenLorebook,
  onCreateLorebookForChar,
  onCreatedNavigate,
  onReloadLatest,
  onRegisterDirtyGuard,
}: CharacterEditViewProps) {
  const [activeTab, setActiveTab] = useState<CharacterEditTab>(initialTab);

  useEffect(() => {
    if (!isCreate) {
      onTabChange?.(activeTab);
    }
  }, [activeTab, isCreate, onTabChange]);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [startingChat, setStartingChat] = useState(false);
  const [greetingCount, setGreetingCount] = useState(() =>
    character
      ? (character.firstMes.trim().length > 0 ? 1 : 0) +
        character.alternateGreetings.filter((g) => g.trim().length > 0).length
      : 0,
  );

  const formKey = isCreate
    ? `new:${String(reloadNonce)}`
    : `${character?.id ?? "none"}:${String(reloadNonce)}`;

  const tabs: ReadonlyArray<{
    readonly id: CharacterEditTab;
    readonly label: string;
  }> = [
    { id: "basic", label: "基础设定" },
    { id: "greetings", label: `开场白 (${String(greetingCount)})` },
    { id: "advanced", label: "高级指令" },
    {
      id: "lorebooks",
      label: isCreate
        ? "绑定世界书"
        : `绑定世界书 (${String(boundLorebooks.length)})`,
    },
  ];

  return (
    <EditStageScaffold
      testId="character-edit-view"
      backTestId="char-edit-back-btn"
      backLabel="角色卡"
      title={isCreate ? "新建角色" : (character?.name ?? "角色详情")}
      headerRight={
        !isCreate && character ? (
          <div className="flex shrink-0 items-center gap-2">
            <Menu.Root>
              <Menu.Trigger
                data-testid="char-export-menu-btn"
                className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full border border-[var(--oa-line)] px-3 text-oa-meta text-[var(--oa-ink-2)] transition-[background-color,border-color,color] duration-[140ms] hover:border-[var(--oa-line-hover)] hover:bg-[var(--oa-fill-soft)] hover:text-[var(--oa-ink-1)]"
              >
                <Download className="size-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">导出</span>
              </Menu.Trigger>
              <Menu.Portal>
                <Menu.Positioner
                  side="bottom"
                  align="end"
                  sideOffset={4}
                  className="z-[var(--oa-z-popover)]"
                >
                  <Menu.Popup className="oa-menu-popup min-w-[164px] rounded-[var(--oa-r-panel)] border border-[var(--oa-line)] bg-[var(--oa-lift)] p-1.5 text-oa-ctl text-[var(--oa-ink-2)] shadow-[var(--oa-shadow-float)] focus:outline-none focus-visible:outline-none">
                    <Menu.Item
                      onClick={() => {
                        void onExport(character.id, "png", character.name);
                      }}
                      className="flex cursor-pointer items-center gap-2 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
                    >
                      <Download className="size-3.5" aria-hidden="true" />
                      <span>导出 PNG 卡片</span>
                    </Menu.Item>
                    <Menu.Item
                      onClick={() => {
                        void onExport(character.id, "json", character.name);
                      }}
                      className="flex cursor-pointer items-center gap-2 rounded-[10px] px-2.5 py-1.5 outline-none data-[highlighted]:bg-[var(--oa-fill)] data-[highlighted]:text-[var(--oa-ink-1)]"
                    >
                      <Download className="size-3.5" aria-hidden="true" />
                      <span>导出 JSON 数据</span>
                    </Menu.Item>
                  </Menu.Popup>
                </Menu.Positioner>
              </Menu.Portal>
            </Menu.Root>

            <OaButton
              variant="primary"
              size="sm"
              data-testid="char-start-chat-btn"
              disabled={startingChat}
              onClick={async () => {
                setStartingChat(true);
                try {
                  await onStartChat(character);
                } finally {
                  setStartingChat(false);
                }
              }}
            >
              <MessageSquarePlus className="size-3.5" aria-hidden="true" />
              <span>{startingChat ? "开启中…" : "发起对话"}</span>
            </OaButton>
          </div>
        ) : null
      }
      isMissing={!isCreate && isMissing}
      missingMessage="未找到该角色卡，可能已被删除"
      missingBackLabel="返回角色卡画廊"
      isLoading={!isCreate && !character}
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
        title: character ? `删除角色「${character.name}」？` : "删除此角色？",
        description:
          sessionCount > 0
            ? `该角色下共有 ${String(sessionCount)} 个对话记录，删除后将永久移除角色设定、相关对话及记忆，无法撤销。`
            : "将永久移除该角色设定及其内置世界书，无法撤销。",
        testId: "delete-character-dialog",
        canConfirm: Boolean(character),
        onConfirm: () =>
          character
            ? onDelete(character.id, character.name)
            : Promise.resolve(false),
      }}
    >
      {/* Lightweight horizontal sub-tab strip */}
      <div className="shrink-0 border-b border-[var(--oa-rule)] px-5 sm:px-8">
        <div
          role="tablist"
          aria-label="角色卡编辑分区"
          className="oa-optical-col oa-col flex items-center gap-5 overflow-x-auto"
        >
          {tabs.map((tab) => {
            const selected = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                role="tab"
                data-testid={`char-tab-${tab.id}`}
                aria-selected={selected}
                onClick={() => setActiveTab(tab.id)}
                className={`relative shrink-0 py-2.5 text-oa-ctl whitespace-nowrap transition-colors duration-[140ms] ${
                  selected
                    ? "font-medium text-[var(--oa-ink-1)]"
                    : "text-[var(--oa-ink-3)] hover:text-[var(--oa-ink-1)]"
                }`}
              >
                <span>{tab.label}</span>
                {selected ? (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 bottom-0 h-[1.5px] rounded-full bg-[var(--oa-gold)]"
                  />
                ) : null}
              </button>
            );
          })}
        </div>
      </div>

      <CharacterEditFormBody
        key={formKey}
        initialCharacter={isCreate ? null : character}
        isCreate={isCreate}
        activeTab={activeTab}
        boundLorebooks={boundLorebooks}
        latestVersion={character?.version ?? 1}
        initialScrollTop={initialScrollTop}
        onScrollTopChange={onScrollTopChange}
        onTabChange={setActiveTab}
        onCreate={onCreate}
        onUpdate={onUpdate}
        onCreatedNavigate={onCreatedNavigate}
        onOpenLorebook={onOpenLorebook}
        onCreateLorebookForChar={onCreateLorebookForChar}
        onRequestDelete={() => setDeleteOpen(true)}
        onReloadLatestQuiet={onReloadLatest}
        onTriggerReload={async () => {
          await onReloadLatest();
          setReloadNonce((n) => n + 1);
        }}
        onRegisterDirtyGuard={onRegisterDirtyGuard}
        onGreetingCountChange={setGreetingCount}
      />
    </EditStageScaffold>
  );
}
