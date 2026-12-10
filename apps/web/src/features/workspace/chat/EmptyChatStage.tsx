import {
  type CharacterDto,
  type UserPersonaDto,
  expandNameMacros,
} from "@parallax/shared";
import { ArrowLeft, ArrowRight, Check, Cpu, Search, Users, X } from "lucide-react";
import { useMemo, useState } from "react";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { CassiniArcs } from "../shared/Motifs.tsx";
import { OaButton, OaInput, OaSelect, StageHeader } from "../shared/Primitives.tsx";
import { useImeGuard } from "../shared/useImeGuard.ts";

export interface EmptyChatStageProps {
  readonly mode: "cold-start" | "new-chat";
  readonly characters: readonly CharacterDto[];
  readonly personas: readonly UserPersonaDto[];
  readonly hasConnectedProvider: boolean;
  readonly preselectedCharacterId?: string;
  readonly onCreateSession: (args: {
    readonly characterId: string;
    readonly personaId?: string | null;
    readonly title?: string;
    readonly greetingIndex: number;
  }) => Promise<void>;
  readonly onOpenProviders: () => void;
  readonly onOpenCharacters: () => void;
  readonly onCancelNewChat?: () => void;
}

export function EmptyChatStage({
  mode,
  characters,
  personas,
  hasConnectedProvider,
  preselectedCharacterId,
  onCreateSession,
  onOpenProviders,
  onOpenCharacters,
  onCancelNewChat,
}: EmptyChatStageProps) {
  const defaultPersona = useMemo(
    () => personas.find((p) => p.isDefault) ?? personas[0] ?? null,
    [personas],
  );

  const [selectedCharId, setSelectedCharId] = useState<string>(
    () => preselectedCharacterId ?? characters[0]?.id ?? "",
  );
  const [selectedPersonaId, setSelectedPersonaId] = useState<string>("");
  const [customTitle, setCustomTitle] = useState<string>("");
  const [charQuery, setCharQuery] = useState<string>("");
  const [deferredCharQuery, setDeferredCharQuery] = useState<string>("");
  const charSearchIme = useImeGuard();
  const [greetingIndex, setGreetingIndex] = useState(0);
  const [creating, setCreating] = useState(false);

  const visibleCharacters = useMemo(() => {
    const q = deferredCharQuery.trim().toLowerCase();
    if (characters.length <= 6 || q.length === 0) {
      return characters;
    }
    return characters.filter(
      (ch) =>
        ch.name.toLowerCase().includes(q) ||
        ch.description.toLowerCase().includes(q),
    );
  }, [characters, deferredCharQuery]);

  const effectiveChar = useMemo(() => {
    const matched = characters.find((c) => c.id === selectedCharId);
    return matched ?? characters[0] ?? null;
  }, [characters, selectedCharId]);

  const activePersonaName = useMemo(() => {
    if (selectedPersonaId) {
      return (
        personas.find((p) => p.id === selectedPersonaId)?.name ??
        defaultPersona?.name ??
        "你"
      );
    }
    return defaultPersona?.name ?? "你";
  }, [defaultPersona?.name, personas, selectedPersonaId]);

  const greetings = useMemo(() => {
    if (!effectiveChar) {
      return [];
    }
    return [effectiveChar.firstMes, ...effectiveChar.alternateGreetings]
      .map((text, idx) => ({ index: idx, text }))
      .filter((item) => item.text.trim().length > 0);
  }, [effectiveChar]);

  const activeGreeting =
    greetings.find((g) => g.index === greetingIndex) ?? greetings[0] ?? null;

  const showColdStart =
    mode === "cold-start" || characters.length === 0;

  if (showColdStart) {
    const hasChars = characters.length > 0;
    return (
      <div
        data-testid="cold-start-stage"
        className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
      >
        <StageHeader
          left={
            <>
              <span className="text-oa-ctl text-[var(--oa-ink-3)]">
                开始使用
              </span>
            </>
          }
        />

        <div className="relative flex flex-1 flex-col items-center justify-center overflow-y-auto px-6 pb-16">
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <CassiniArcs />
          </div>

          <div className="relative z-[var(--oa-z-base)] w-full max-w-lg text-center">
            <h1 className="text-[24px] font-medium text-[var(--oa-ink-1)]">
              校准观测仪，开启第一条世界线
            </h1>
            <p className="mt-2.5 text-oa-body leading-relaxed text-[var(--oa-ink-3)]">
              完成以下两步准备后，即可进入沉浸式分支演绎。
            </p>

            <div className="mt-8 space-y-3 text-left">
              <button
                type="button"
                data-testid="cold-start-providers-btn"
                onClick={onOpenProviders}
                className="flex w-full items-center gap-3.5 rounded-[var(--oa-r-card)] border border-[var(--oa-line)] bg-[var(--oa-fill-soft)] px-4 py-3.5 text-left transition-[background-color,border-color] duration-[140ms] hover:border-[var(--oa-gold-line)] hover:bg-[var(--oa-fill)]"
              >
                <span
                  className={`inline-flex size-8 shrink-0 items-center justify-center rounded-full text-oa-micro font-medium ${
                    hasConnectedProvider
                      ? "bg-[var(--oa-ok-soft)] text-[var(--oa-ok)]"
                      : "bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                  }`}
                >
                  {hasConnectedProvider ? (
                    <Check className="size-4" aria-hidden="true" />
                  ) : (
                    "1"
                  )}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 text-oa-body font-medium text-[var(--oa-ink-1)]">
                    <Cpu className="size-4 text-[var(--oa-ink-3)]" aria-hidden="true" />
                    <span>连接模型端点</span>
                  </div>
                  <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                    {hasConnectedProvider
                      ? "已配置可用模型连接"
                      : "配置云端或本地推理地址并绑定主对话槽位"}
                  </p>
                </div>
                <ArrowRight
                  className="size-4 shrink-0 text-[var(--oa-ink-3)]"
                  aria-hidden="true"
                />
              </button>

              <button
                type="button"
                data-testid="cold-start-characters-btn"
                onClick={onOpenCharacters}
                className="flex w-full items-center gap-3.5 rounded-[var(--oa-r-card)] border border-[var(--oa-line)] bg-[var(--oa-fill-soft)] px-4 py-3.5 text-left transition-[background-color,border-color] duration-[140ms] hover:border-[var(--oa-gold-line)] hover:bg-[var(--oa-fill)]"
              >
                <span
                  className={`inline-flex size-8 shrink-0 items-center justify-center rounded-full text-oa-micro font-medium ${
                    hasChars
                      ? "bg-[var(--oa-ok-soft)] text-[var(--oa-ok)]"
                      : "bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                  }`}
                >
                  {hasChars ? (
                    <Check className="size-4" aria-hidden="true" />
                  ) : (
                    "2"
                  )}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 text-oa-body font-medium text-[var(--oa-ink-1)]">
                    <Users className="size-4 text-[var(--oa-ink-3)]" aria-hidden="true" />
                    <span>导入或新建角色卡</span>
                  </div>
                  <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                    {hasChars
                      ? `已有 ${String(characters.length)} 位角色卡`
                      : "支持拖入 PNG / JSON 角色卡或从零撰写设定"}
                  </p>
                </div>
                <ArrowRight
                  className="size-4 shrink-0 text-[var(--oa-ink-3)]"
                  aria-hidden="true"
                />
              </button>
            </div>

            <div className="mt-6 flex justify-center">
              <ActionTooltip
                disabled
                disabledReason={
                  !hasConnectedProvider
                    ? "请先连接模型端点"
                    : "请先导入或新建角色卡"
                }
                data-testid="cold-start-disabled-send"
                className="inline-flex h-9 items-center rounded-full bg-[var(--oa-btn-bg)] px-5 text-oa-ctl font-medium text-[var(--oa-btn-fg)] opacity-35"
              >
                开始对话
              </ActionTooltip>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div
      data-testid="new-chat-stage"
      className="oa-stage-enter flex min-h-0 flex-1 flex-col overflow-hidden"
    >
      <StageHeader
        left={
          <>
            {onCancelNewChat ? (
              <button
                type="button"
                onClick={onCancelNewChat}
                className="inline-flex items-center gap-1.5 rounded-[var(--oa-r-ctl)] px-2 py-1 text-oa-ctl text-[var(--oa-ink-2)] transition-[background-color,color] duration-[140ms] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
              >
                <ArrowLeft className="size-4" aria-hidden="true" />
                <span>返回对话</span>
              </button>
            ) : (
              <span className="text-oa-title font-medium tracking-[-0.01em] text-[var(--oa-ink-1)]">
                新建对话
              </span>
            )}
          </>
        }
      />

      <div className="relative min-h-0 flex-1 overflow-y-auto px-5 pt-6 pb-16 sm:px-8">
        <div className="pointer-events-none absolute inset-x-0 top-10 flex justify-center opacity-70">
          <CassiniArcs />
        </div>

        <div className="oa-optical-col oa-col relative z-[var(--oa-z-base)]">
          <div className="mb-8">
            <h1 className="text-[22px] font-medium text-[var(--oa-ink-1)]">
              开启新的世界线
            </h1>
            <p className="mt-1.5 text-oa-ctl text-[var(--oa-ink-3)]">
              选择一位角色与开场白直接进入阅读与演绎
              {defaultPersona ? "（优先沿用该角色上次人设）" : ""}。
            </p>
          </div>

          {!hasConnectedProvider ? (
            <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-[var(--oa-r-card)] border border-[var(--oa-warn-line)] bg-[var(--oa-warn-soft)] px-4 py-2.5 text-oa-meta text-[var(--oa-warn)]">
              <span>尚未绑定模型端点，创建对话后需先连接端点才能发送消息。</span>
              <OaButton variant="secondary" size="sm" onClick={onOpenProviders}>
                去配置模型
              </OaButton>
            </div>
          ) : null}

          <section aria-label="选择角色" className="mb-8">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-oa-meta text-[var(--oa-ink-3)]">选择角色</h2>
              {characters.length > 6 ? (
                <label className="relative flex w-full items-center sm:w-56">
                  <Search
                    aria-hidden="true"
                    className="pointer-events-none absolute left-2.5 size-3.5 text-[var(--oa-ink-3)]"
                  />
                  <input
                    type="text"
                    data-testid="new-chat-char-search"
                    aria-label="搜索角色"
                    value={charQuery}
                    placeholder="搜索角色名或简述…"
                    onCompositionStart={
                      charSearchIme.compositionProps.onCompositionStart
                    }
                    onCompositionEnd={(e) => {
                      charSearchIme.compositionProps.onCompositionEnd(e);
                      setDeferredCharQuery(e.currentTarget.value);
                    }}
                    onChange={(e) => {
                      const next = e.target.value;
                      setCharQuery(next);
                      const native = e.nativeEvent as {
                        readonly isComposing?: boolean;
                      };
                      if (!native.isComposing) {
                        setDeferredCharQuery(next);
                      }
                    }}
                    onKeyDown={(e) => {
                      if (charSearchIme.isConfirmBlocked(e)) {
                        if (e.key === "Escape" || e.key === "Enter") {
                          e.stopPropagation();
                        }
                        return;
                      }
                      if (e.key === "Escape" && charQuery.length > 0) {
                        e.preventDefault();
                        setCharQuery("");
                        setDeferredCharQuery("");
                      }
                    }}
                    className="w-full rounded-[var(--oa-r-ctl)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] py-1 pr-6 pl-7 text-oa-meta text-[var(--oa-ink-1)] placeholder:text-[var(--oa-ink-3)] focus:border-[var(--oa-line-hover)] focus:outline-none"
                  />
                  {charQuery.length > 0 ? (
                    <button
                      type="button"
                      aria-label="清空角色搜索"
                      onClick={() => {
                        setCharQuery("");
                        setDeferredCharQuery("");
                      }}
                      className="absolute right-1.5 inline-flex size-4 items-center justify-center text-[var(--oa-ink-3)] hover:text-[var(--oa-ink-1)]"
                    >
                      <X className="size-3" aria-hidden="true" />
                    </button>
                  ) : null}
                </label>
              ) : null}
            </div>
            {visibleCharacters.length === 0 ? (
              <p className="py-6 text-center text-oa-meta text-[var(--oa-ink-3)]">
                没有匹配的角色。
              </p>
            ) : (
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {visibleCharacters.map((ch) => {
                const selected = ch.id === effectiveChar?.id;
                return (
                  <button
                    key={ch.id}
                    type="button"
                    data-testid={`new-chat-char-${ch.id}`}
                    aria-pressed={selected}
                    onClick={() => {
                      setSelectedCharId(ch.id);
                      setGreetingIndex(0);
                    }}
                    className={`flex items-center gap-3 rounded-[var(--oa-r-card)] border px-3.5 py-3 text-left transition-[background-color,border-color] duration-[140ms] ${
                      selected
                        ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)]"
                        : "border-[var(--oa-line-soft)] bg-[var(--oa-field)] hover:border-[var(--oa-line)] hover:bg-[var(--oa-fill)]"
                    }`}
                  >
                    {ch.avatarUrl ? (
                      <img
                        src={ch.avatarUrl}
                        alt=""
                        aria-hidden="true"
                        className="size-10 shrink-0 rounded-full object-cover"
                      />
                    ) : (
                      <span
                        aria-hidden="true"
                        className={`inline-flex size-10 shrink-0 items-center justify-center rounded-full text-oa-body font-medium ${
                          selected
                            ? "bg-[rgba(214,184,138,0.2)] text-[var(--oa-gold)]"
                            : "bg-[var(--oa-fill)] text-[var(--oa-ink-1)]"
                        }`}
                      >
                        {ch.name.slice(0, 1)}
                      </span>
                    )}
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-oa-body font-medium text-[var(--oa-ink-1)]">
                        {ch.name}
                      </div>
                      <div className="mt-0.5 truncate text-oa-meta text-[var(--oa-ink-3)]">
                        {ch.description.trim() || "暂无简述"}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
            )}
          </section>

          <section
            aria-label="可选对话设置"
            className="mb-8 grid grid-cols-1 gap-4 sm:grid-cols-2"
          >
            <div className="space-y-1.5">
              <label
                htmlFor="new-chat-title-input"
                className="block text-oa-meta text-[var(--oa-ink-3)]"
              >
                对话标题（可选）
              </label>
              <OaInput
                id="new-chat-title-input"
                data-testid="new-chat-title-input"
                value={customTitle}
                maxLength={120}
                placeholder="留空则沿用角色名"
                onChange={(e) => setCustomTitle(e.target.value)}
              />
            </div>
            {personas.length > 0 ? (
              <div className="space-y-1.5">
                <label
                  htmlFor="new-chat-persona-select"
                  className="block text-oa-meta text-[var(--oa-ink-3)]"
                >
                  扮演人设
                </label>
                <OaSelect
                  id="new-chat-persona-select"
                  testId="new-chat-persona-select"
                  ariaLabel="选择扮演人设"
                  value={selectedPersonaId}
                  options={[
                    { value: "", label: "沿用上次人设（默认）" },
                    ...personas.map((p) => ({
                      value: p.id,
                      label: p.isDefault ? `${p.name}（默认）` : p.name,
                    })),
                  ]}
                  onValueChange={setSelectedPersonaId}
                />
              </div>
            ) : null}
          </section>

          {effectiveChar && greetings.length > 0 ? (
            <section aria-label="选择开场白" className="mb-8">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-oa-meta text-[var(--oa-ink-3)]">
                  开场白（{String(greetings.length)}）
                </h2>
              </div>
              {greetings.length > 1 ? (
                <div className="mb-3 flex flex-wrap gap-1.5">
                  {greetings.map((g, i) => (
                    <button
                      key={g.index}
                      type="button"
                      aria-pressed={activeGreeting?.index === g.index}
                      onClick={() => setGreetingIndex(g.index)}
                      className={`rounded-full border px-3 py-1 text-oa-meta transition-colors duration-[140ms] ${
                        activeGreeting?.index === g.index
                          ? "border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-[var(--oa-gold)]"
                          : "border-[var(--oa-line)] text-[var(--oa-ink-2)] hover:border-[var(--oa-line-hover)] hover:text-[var(--oa-ink-1)]"
                      }`}
                    >
                      开场白 {String(i + 1)}
                    </button>
                  ))}
                </div>
              ) : null}
              {activeGreeting ? (
                <div className="max-h-48 overflow-y-auto border-l-2 border-[var(--oa-gold-line)] py-1 pl-4 font-serif text-oa-lead leading-[1.85] whitespace-pre-wrap text-[var(--oa-ink-2)]">
                  {expandNameMacros(
                    activeGreeting.text,
                    effectiveChar.name,
                    activePersonaName,
                  )}
                </div>
              ) : null}
            </section>
          ) : null}

          <div className="flex items-center gap-3">
            <OaButton
              variant="primary"
              data-testid="start-new-chat-btn"
              disabled={!effectiveChar || creating}
              onClick={async () => {
                if (!effectiveChar) {
                  return;
                }
                setCreating(true);
                await onCreateSession({
                  characterId: effectiveChar.id,
                  ...(selectedPersonaId
                    ? { personaId: selectedPersonaId }
                    : {}),
                  ...(customTitle.trim().length > 0
                    ? { title: customTitle.trim() }
                    : {}),
                  greetingIndex: activeGreeting?.index ?? 0,
                });
                setCreating(false);
              }}
            >
              <span>{creating ? "正在开启…" : "开始对话"}</span>
              <ArrowRight className="size-3.5" aria-hidden="true" />
            </OaButton>
          </div>
        </div>
      </div>
    </div>
  );
}
