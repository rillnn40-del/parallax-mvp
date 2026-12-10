import type {
  CreatePersonaInput,
  UpdatePersonaInput,
  UserPersonaDto,
} from "@parallax/shared";
import { Check, Trash2, UserCheck } from "lucide-react";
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
  OaBadge,
  OaButton,
  OaInput,
  OaSwitch,
  OaTextarea,
} from "../shared/Primitives.tsx";
import { useDirtySaveGuard } from "../shared/useDirtySaveGuard.ts";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";
import type { PersonaMutationResult } from "./usePersonas.ts";

export interface PersonaEditViewProps {
  readonly persona: UserPersonaDto | null;
  readonly isCreate: boolean;
  readonly pickMode?: boolean;
  readonly isMissing: boolean;
  readonly activeSessionId: string | null;
  readonly activeSessionTitle: string | null;
  readonly isBoundToActiveSession: boolean;
  readonly onBack: () => void;
  readonly onReturnToChat?: () => void;
  readonly onCreate: (
    input: CreatePersonaInput,
  ) => Promise<PersonaMutationResult>;
  readonly onUpdate: (
    id: string,
    input: UpdatePersonaInput,
  ) => Promise<PersonaMutationResult>;
  readonly onDelete: (id: string, name?: string) => Promise<boolean>;
  readonly onBindToActiveSession: (
    personaId: string,
    personaName: string,
  ) => Promise<boolean>;
  readonly onReloadLatest: () => Promise<unknown>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

interface PersonaEditFormBodyProps {
  readonly initialPersona: UserPersonaDto | null;
  readonly isCreate: boolean;
  readonly createAndBind?: boolean;
  readonly latestVersion: number;
  readonly onBack: () => void;
  readonly onReturnToChat?: () => void;
  readonly onBindToActiveSession?: PersonaEditViewProps["onBindToActiveSession"];
  readonly onCreate: PersonaEditViewProps["onCreate"];
  readonly onUpdate: PersonaEditViewProps["onUpdate"];
  readonly onRequestDelete: () => void;
  readonly onReloadLatestQuiet: () => Promise<unknown>;
  readonly onTriggerReload: () => Promise<void>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

function PersonaEditFormBody({
  initialPersona,
  isCreate,
  createAndBind = false,
  latestVersion,
  onBack,
  onReturnToChat,
  onBindToActiveSession,
  onCreate,
  onUpdate,
  onRequestDelete,
  onReloadLatestQuiet,
  onTriggerReload,
  onRegisterDirtyGuard,
}: PersonaEditFormBodyProps) {
  const baseName = initialPersona?.name ?? "";
  const baseDescription = initialPersona?.description ?? "";
  const baseIsDefault = initialPersona?.isDefault ?? false;

  const [name, setName] = useState(baseName);
  const [description, setDescription] = useState(baseDescription);
  const [isDefault, setIsDefault] = useState(baseIsDefault);
  const [expectedVersion, setExpectedVersion] = useState<number>(
    initialPersona?.version ?? 1,
  );
  const [isSaving, setIsSaving] = useState(false);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);

  const isDirty = useMemo(() => {
    if (isCreate) {
      return name.trim().length > 0 || description.length > 0 || isDefault;
    }
    return (
      name.trim() !== baseName.trim() ||
      description !== baseDescription ||
      isDefault !== baseIsDefault
    );
  }, [
    baseDescription,
    baseIsDefault,
    baseName,
    description,
    isCreate,
    isDefault,
    name,
  ]);

  useEffect(() => {
    if (!isCreate && !isDirty && !conflictMessage) {
      setExpectedVersion(latestVersion);
    }
  }, [conflictMessage, isCreate, isDirty, latestVersion]);

  const canSave = name.trim().length > 0 && !isSaving;

  const handleDiscard = useCallback(() => {
    setName(baseName);
    setDescription(baseDescription);
    setIsDefault(baseIsDefault);
    setConflictMessage(null);
  }, [baseDescription, baseIsDefault, baseName]);

  const isSavingRef = useRef(false);
  const handleSave = useCallback(
    async (options?: { readonly navigateBack?: boolean }): Promise<boolean> => {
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
        if (isCreate || !initialPersona) {
          const res = await onCreate({
            name: trimmedName,
            description,
            isDefault,
          });
          if (!res.ok) {
            return false;
          }
          if (
            options?.navigateBack !== false &&
            createAndBind &&
            onBindToActiveSession
          ) {
            const bound = await onBindToActiveSession(
              res.persona.id,
              res.persona.name,
            );
            onRegisterDirtyGuard(null);
            if (bound && onReturnToChat) {
              onReturnToChat();
            } else {
              onBack();
            }
            return true;
          }
          if (options?.navigateBack !== false) {
            onRegisterDirtyGuard(null);
            onBack();
          }
          return true;
        }

        const patch: UpdatePersonaInput = {
          expectedVersion,
          ...(trimmedName !== baseName.trim() ? { name: trimmedName } : {}),
          ...(description !== baseDescription ? { description } : {}),
          ...(isDefault !== baseIsDefault ? { isDefault } : {}),
        };
        const hasFieldChange = Object.keys(patch).some(
          (k) => k !== "expectedVersion",
        );
        if (!hasFieldChange) {
          return true;
        }
        const res = await onUpdate(initialPersona.id, patch);
        if (!res.ok) {
          if (res.isConflict) {
            setConflictMessage(res.message);
            void onReloadLatestQuiet();
          }
          return false;
        }
        setExpectedVersion(res.persona.version);
        if (options?.navigateBack) {
          onRegisterDirtyGuard(null);
          onBack();
        }
        return true;
      } finally {
        isSavingRef.current = false;
        setIsSaving(false);
      }
    },
    [
      baseDescription,
      baseIsDefault,
      baseName,
      createAndBind,
      description,
      expectedVersion,
      initialPersona,
      isCreate,
      isDefault,
      name,
      onBack,
      onBindToActiveSession,
      onReturnToChat,
      onCreate,
      onRegisterDirtyGuard,
      onReloadLatestQuiet,
      onUpdate,
    ],
  );

  useDirtySaveGuard({
    label: isCreate ? "新建扮演人设" : `人设「${baseName || "未命名"}」`,
    isDirty,
    isSavingRef,
    onSave: (opts) =>
      handleSave({
        navigateBack: isCreate && opts?.leaveAfter !== true,
      }),
    onDiscard: handleDiscard,
    onRegisterDirtyGuard,
  });

  return (
    <>
      <div className="min-h-0 flex-1 overflow-y-auto px-5 pt-4 pb-28 sm:px-8">
        <div className="oa-optical-col oa-col space-y-6">
          {/* Monogram emblem + name */}
          <div className="flex items-center gap-4">
            <span
              aria-hidden="true"
              className="inline-flex size-14 shrink-0 items-center justify-center rounded-full border border-[var(--oa-gold-line)] bg-[var(--oa-gold-soft)] text-oa-title font-medium text-[var(--oa-gold)]"
            >
              {(name.trim() || "我").slice(0, 1)}
            </span>
            <div className="min-w-0 flex-1">
              <label
                htmlFor="persona-name-input"
                className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
              >
                人设名称 *
              </label>
              <OaInput
                id="persona-name-input"
                data-testid="persona-edit-name"
                type="text"
                maxLength={80}
                value={name}
                placeholder="例如：旅人"
                onChange={(e) => setName(e.target.value)}
              />
            </div>
          </div>

          {/* Description */}
          <div>
            <div className="mb-1.5 flex items-center justify-between text-oa-meta text-[var(--oa-ink-3)]">
              <label htmlFor="persona-desc-input">身份简介</label>
              <span className="oa-tnum font-mono">
                {String(description.length)} / 16000
              </span>
            </div>
            <OaTextarea
              id="persona-desc-input"
              data-testid="persona-edit-description"
              rows={6}
              maxLength={16_000}
              value={description}
              placeholder="描述你在世界中的身份、外貌特征、性格或与角色的关系，对话中会自动替换 {{user}}…"
              onChange={(e) => setDescription(e.target.value)}
            />
          </div>

          {/* Global default switch */}
          <div className="flex items-center justify-between gap-4">
            <div className="min-w-0">
              <label
                htmlFor="persona-default-switch"
                className="block text-oa-body text-[var(--oa-ink-1)]"
              >
                设为全局默认人设
              </label>
              <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                新建对话或未指定会话人设时，自动使用该身份。
              </p>
            </div>
            <OaSwitch
              id="persona-default-switch"
              testId="persona-edit-default"
              checked={isDefault}
              onCheckedChange={setIsDefault}
            />
          </div>

          {!isCreate && initialPersona ? (
            <>
              <hr className="border-[var(--oa-rule)]" />
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-oa-body text-[var(--oa-danger)]">
                    删除人设
                  </div>
                  <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                    删除后，原绑定此人设的对话将自动回退至默认身份，不会影响聊天记录。
                  </p>
                </div>
                <OaButton
                  variant="danger"
                  size="sm"
                  data-testid="persona-delete-btn"
                  onClick={onRequestDelete}
                >
                  <Trash2 className="size-3.5" aria-hidden="true" />
                  <span>删除人设</span>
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
        saveLabel={
          isCreate
            ? createAndBind
              ? "创建并用于当前对话"
              : "创建人设"
            : "保存改动"
        }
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

export function PersonaEditView({
  persona,
  isCreate,
  pickMode = false,
  isMissing,
  activeSessionId,
  activeSessionTitle,
  isBoundToActiveSession,
  onBack,
  onReturnToChat,
  onCreate,
  onUpdate,
  onDelete,
  onBindToActiveSession,
  onReloadLatest,
  onRegisterDirtyGuard,
}: PersonaEditViewProps) {
  const [reloadNonce, setReloadNonce] = useState(0);
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [bindingBusy, setBindingBusy] = useState(false);

  const formKey = isCreate
    ? `new:${String(reloadNonce)}`
    : `${persona?.id ?? "none"}:${String(reloadNonce)}`;

  return (
    <EditStageScaffold
      testId="persona-edit-view"
      backTestId="persona-edit-back-btn"
      backLabel="扮演人设"
      title={isCreate ? "新建人设" : (persona?.name ?? "人设详情")}
      headerRight={
        !isCreate && persona && activeSessionId ? (
          isBoundToActiveSession ? (
            <OaBadge tone="gold">
              <Check className="size-3" aria-hidden="true" />
              <span>当前会话使用中</span>
            </OaBadge>
          ) : (
            <OaButton
              variant="secondary"
              size="sm"
              data-testid="persona-bind-session-btn"
              disabled={bindingBusy}
              title={
                activeSessionTitle
                  ? `绑定至「${activeSessionTitle}」`
                  : "绑定至当前会话"
              }
              onClick={async () => {
                setBindingBusy(true);
                try {
                  await onBindToActiveSession(persona.id, persona.name);
                } finally {
                  setBindingBusy(false);
                }
              }}
            >
              <UserCheck className="size-3.5" aria-hidden="true" />
              <span>{bindingBusy ? "绑定中…" : "绑定至当前会话"}</span>
            </OaButton>
          )
        ) : null
      }
      isMissing={!isCreate && isMissing}
      missingMessage="未找到该扮演人设，可能已被删除"
      missingBackLabel="返回扮演人设列表"
      isLoading={!isCreate && !persona}
      onBack={onBack}
      onRegisterDirtyGuard={onRegisterDirtyGuard}
      deleteDialog={{
        open: deleteOpen,
        onOpenChange: setDeleteOpen,
        title: persona ? `删除人设「${persona.name}」？` : "删除此人设？",
        description:
          "删除后无法撤销；已使用该人设的对话将自动回退为默认扮演身份。",
        testId: "delete-persona-dialog",
        canConfirm: Boolean(persona),
        onConfirm: () =>
          persona ? onDelete(persona.id, persona.name) : Promise.resolve(false),
      }}
    >
      <PersonaEditFormBody
        key={formKey}
        initialPersona={isCreate ? null : persona}
        isCreate={isCreate}
        createAndBind={isCreate && pickMode && Boolean(activeSessionId)}
        latestVersion={persona?.version ?? 1}
        onBack={onBack}
        onReturnToChat={onReturnToChat}
        onBindToActiveSession={onBindToActiveSession}
        onCreate={onCreate}
        onUpdate={onUpdate}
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
