import type {
  CreateProviderInput,
  ProbeKind,
  ProbeProviderInput,
  ProbeProviderResponse,
  ProviderKind,
  ProviderProfileDto,
  UpdateProviderInput,
} from "@parallax/shared";
import {
  Activity,
  CheckCircle2,
  Eye,
  EyeOff,
  Trash2,
  XCircle,
} from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { ActionTooltip } from "../shared/ActionTooltip.tsx";
import { DirtySaveBar } from "../shared/DirtySaveBar.tsx";
import { EditStageScaffold } from "../shared/EditStageScaffold.tsx";
import { ModelCombobox } from "../shared/ModelCombobox.tsx";
import {
  OaButton,
  OaInput,
  OaSelect,
  OaSwitch,
  SegmentedControl,
} from "../shared/Primitives.tsx";
import { useDirtySaveGuard } from "../shared/useDirtySaveGuard.ts";
import type { DirtyGuardHandler } from "../shell/WorkspaceShell.tsx";
import {
  PROBE_KIND_OPTIONS,
  PROVIDER_KIND_OPTIONS,
  type ProviderMutationResult,
} from "./useProviders.ts";

export interface ProviderEditViewProps {
  readonly provider: ProviderProfileDto | null;
  readonly isCreate: boolean;
  readonly isMissing: boolean;
  readonly outboundProxyConfigured: boolean;
  readonly cachedModels: readonly string[];
  readonly lastProbeResult: ProbeProviderResponse | null;
  readonly isProbing: boolean;
  readonly onBack: () => void;
  readonly onCreate: (
    input: CreateProviderInput,
  ) => Promise<ProviderMutationResult>;
  readonly onUpdate: (
    id: string,
    input: UpdateProviderInput,
  ) => Promise<ProviderMutationResult>;
  readonly onDelete: (id: string, name?: string) => Promise<boolean>;
  readonly onProbe: (
    input: ProbeProviderInput,
    options?: { readonly cacheKey?: string; readonly label?: string },
  ) => Promise<ProbeProviderResponse | null>;
  readonly onReloadLatest: () => Promise<unknown>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

interface ProviderEditFormBodyProps {
  readonly initialProvider: ProviderProfileDto | null;
  readonly isCreate: boolean;
  readonly outboundProxyConfigured: boolean;
  readonly cachedModels: readonly string[];
  readonly lastProbeResult: ProbeProviderResponse | null;
  readonly isProbing: boolean;
  readonly latestVersion: number;
  readonly onBack: () => void;
  readonly onCreate: ProviderEditViewProps["onCreate"];
  readonly onUpdate: ProviderEditViewProps["onUpdate"];
  readonly onProbe: ProviderEditViewProps["onProbe"];
  readonly onRequestDelete: () => void;
  readonly onReloadLatestQuiet: () => Promise<unknown>;
  readonly onTriggerReload: () => Promise<void>;
  readonly onRegisterDirtyGuard: (handler: DirtyGuardHandler | null) => void;
}

function ProviderEditFormBody({
  initialProvider,
  isCreate,
  outboundProxyConfigured,
  cachedModels,
  lastProbeResult,
  isProbing,
  latestVersion,
  onBack,
  onCreate,
  onUpdate,
  onProbe,
  onRequestDelete,
  onReloadLatestQuiet,
  onTriggerReload,
  onRegisterDirtyGuard,
}: ProviderEditFormBodyProps) {
  const baseName = initialProvider?.name ?? "";
  const baseKind: ProviderKind = initialProvider?.kind ?? "openai-compatible";
  const baseUrlDefault =
    initialProvider?.baseUrl ??
    PROVIDER_KIND_OPTIONS[0]?.defaultBaseUrl ??
    "https://api.openai.com/v1";
  const baseDefaultModel = initialProvider?.defaultModel ?? "";
  const baseUseProxy = initialProvider?.useOutboundProxy ?? false;
  const isBuiltin = initialProvider?.isBuiltin ?? false;

  const [name, setName] = useState(baseName);
  const [kind, setKind] = useState<ProviderKind>(baseKind);
  const [baseUrl, setBaseUrl] = useState(baseUrlDefault);
  const [apiKey, setApiKey] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [defaultModel, setDefaultModel] = useState(baseDefaultModel);
  const [useOutboundProxy, setUseOutboundProxy] = useState(baseUseProxy);
  const [probeKind, setProbeKind] = useState<ProbeKind>("auto");
  const [localProbe, setLocalProbe] = useState<ProbeProviderResponse | null>(
    lastProbeResult,
  );
  const [expectedVersion, setExpectedVersion] = useState<number>(
    initialProvider?.version ?? 1,
  );
  const [isSaving, setIsSaving] = useState(false);
  const [conflictMessage, setConflictMessage] = useState<string | null>(null);

  const isDirty = useMemo(() => {
    if (isCreate) {
      return (
        name.trim().length > 0 ||
        apiKey.length > 0 ||
        defaultModel.trim().length > 0 ||
        useOutboundProxy
      );
    }
    return (
      name.trim() !== baseName.trim() ||
      kind !== baseKind ||
      baseUrl.trim() !== baseUrlDefault.trim() ||
      apiKey.length > 0 ||
      defaultModel.trim() !== baseDefaultModel.trim() ||
      useOutboundProxy !== baseUseProxy
    );
  }, [
    apiKey.length,
    baseDefaultModel,
    baseKind,
    baseName,
    baseUrl,
    baseUrlDefault,
    baseUseProxy,
    defaultModel,
    isCreate,
    kind,
    name,
    useOutboundProxy,
  ]);

  useEffect(() => {
    if (!isCreate && !isDirty && !conflictMessage) {
      setExpectedVersion(latestVersion);
    }
  }, [conflictMessage, isCreate, isDirty, latestVersion]);

  const canSave =
    name.trim().length > 0 && baseUrl.trim().length > 0 && !isSaving;

  const discoveredModels = useMemo(
    () => [
      ...(localProbe?.models ?? []),
      ...cachedModels,
      ...(defaultModel.trim() ? [defaultModel.trim()] : []),
    ],
    [cachedModels, defaultModel, localProbe?.models],
  );

  const handleDiscard = useCallback(() => {
    setName(baseName);
    setKind(baseKind);
    setBaseUrl(baseUrlDefault);
    setApiKey("");
    setDefaultModel(baseDefaultModel);
    setUseOutboundProxy(baseUseProxy);
    setConflictMessage(null);
  }, [
    baseDefaultModel,
    baseKind,
    baseName,
    baseUrlDefault,
    baseUseProxy,
  ]);

  const isSavingRef = useRef(false);
  const handleSave = useCallback(
    async (options?: { readonly navigateBack?: boolean }): Promise<boolean> => {
      if (isSavingRef.current) {
        return false;
      }
      const trimmedName = name.trim();
      const trimmedUrl = baseUrl.trim();
      if (trimmedName.length === 0 || trimmedUrl.length === 0) {
        return false;
      }
      isSavingRef.current = true;
      setIsSaving(true);
      setConflictMessage(null);
      try {
        if (isCreate || !initialProvider) {
          const res = await onCreate({
            name: trimmedName,
            kind,
            baseUrl: trimmedUrl,
            apiKey,
            defaultModel: defaultModel.trim(),
            useOutboundProxy,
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

        const patch: UpdateProviderInput = {
          expectedVersion,
          ...(trimmedName !== baseName.trim() ? { name: trimmedName } : {}),
          ...(kind !== baseKind ? { kind } : {}),
          ...(trimmedUrl !== baseUrlDefault.trim()
            ? { baseUrl: trimmedUrl }
            : {}),
          ...(apiKey.length > 0 ? { apiKey } : {}),
          ...(defaultModel.trim() !== baseDefaultModel.trim()
            ? { defaultModel: defaultModel.trim() }
            : {}),
          ...(useOutboundProxy !== baseUseProxy ? { useOutboundProxy } : {}),
        };
        const hasFieldChange = Object.keys(patch).some(
          (k) => k !== "expectedVersion",
        );
        if (!hasFieldChange) {
          return true;
        }
        const res = await onUpdate(initialProvider.id, patch);
        if (!res.ok) {
          if (res.isConflict) {
            setConflictMessage(res.message);
            void onReloadLatestQuiet();
          }
          return false;
        }
        setApiKey("");
        setExpectedVersion(res.provider.version);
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
      apiKey,
      baseDefaultModel,
      baseKind,
      baseName,
      baseUrl,
      baseUrlDefault,
      baseUseProxy,
      defaultModel,
      expectedVersion,
      initialProvider,
      isCreate,
      kind,
      name,
      onBack,
      onCreate,
      onRegisterDirtyGuard,
      onReloadLatestQuiet,
      onUpdate,
      useOutboundProxy,
    ],
  );

  useDirtySaveGuard({
    label: isCreate ? "新增模型端点" : `端点「${baseName || "未命名"}」`,
    isDirty,
    isSavingRef,
    onSave: (opts) =>
      handleSave({
        navigateBack: isCreate && opts?.leaveAfter !== true,
      }),
    onDiscard: handleDiscard,
    onRegisterDirtyGuard,
  });

  const handleRunProbe = async () => {
    const trimmedUrl = baseUrl.trim();
    if (!trimmedUrl) {
      return;
    }
    const payload: ProbeProviderInput = {
      ...(initialProvider ? { providerId: initialProvider.id } : {}),
      kind,
      baseUrl: trimmedUrl,
      ...(apiKey.length > 0 ? { apiKey } : {}),
      ...(defaultModel.trim() ? { modelId: defaultModel.trim() } : {}),
      probeKind,
      useOutboundProxy,
    };
    const result = await onProbe(payload, {
      cacheKey: initialProvider?.id,
      label: name.trim() || undefined,
    });
    if (result) {
      setLocalProbe(result);
    }
  };

  const activeProbe = localProbe ?? lastProbeResult;

  return (
    <>
      <div className="min-h-0 flex-1 overflow-y-auto px-5 pt-4 pb-28 sm:px-8">
        <form
          onSubmit={(e) => e.preventDefault()}
          className="oa-optical-col oa-col space-y-6"
        >
          {/* Hidden username anchor suppresses browser password-form accessibility warnings */}
          <input
            type="text"
            autoComplete="username"
            className="sr-only"
            tabIndex={-1}
            aria-hidden="true"
            value={name}
            readOnly
          />

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label
                htmlFor="provider-name-input"
                className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
              >
                端点名称 *
              </label>
              <OaInput
                id="provider-name-input"
                data-testid="provider-edit-name"
                type="text"
                maxLength={80}
                value={name}
                placeholder="例如：DeepSeek 官方"
                onChange={(e) => setName(e.target.value)}
              />
            </div>

            <div>
              <label
                htmlFor="provider-kind-select"
                className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
              >
                协议类型
              </label>
              <OaSelect
                id="provider-kind-select"
                testId="provider-edit-kind"
                ariaLabel="协议类型"
                disabled={isBuiltin}
                value={kind}
                options={PROVIDER_KIND_OPTIONS}
                onValueChange={(nextVal) => {
                  const nextKind = nextVal as ProviderKind;
                  const prevDefault = PROVIDER_KIND_OPTIONS.find(
                    (opt) => opt.value === kind,
                  )?.defaultBaseUrl;
                  const nextDefault = PROVIDER_KIND_OPTIONS.find(
                    (opt) => opt.value === nextKind,
                  )?.defaultBaseUrl;
                  setKind(nextKind);
                  if (
                    isCreate &&
                    nextDefault &&
                    (baseUrl.trim() === "" || baseUrl.trim() === prevDefault)
                  ) {
                    setBaseUrl(nextDefault);
                  }
                }}
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="provider-url-input"
              className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
            >
              接口地址（Base URL）*
            </label>
            <OaInput
              id="provider-url-input"
              data-testid="provider-edit-url"
              type="url"
              maxLength={512}
              spellCheck={false}
              disabled={isBuiltin}
              value={baseUrl}
              placeholder="https://api.example.com/v1"
              onChange={(e) => setBaseUrl(e.target.value)}
              className="font-mono"
            />
          </div>

          <div>
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-oa-meta text-[var(--oa-ink-3)]">
              <label htmlFor="provider-key-input">API 密钥</label>
              {!isCreate && initialProvider?.hasApiKey ? (
                <span className="font-mono text-oa-micro">
                  已保存：{initialProvider.apiKeyMask}（留空保持不变）
                </span>
              ) : null}
            </div>
            <div className="flex items-center rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] transition-[border-color,background-color] duration-[140ms] hover:border-[var(--oa-line)] focus-within:border-[var(--oa-line-hover)] focus-within:bg-[var(--oa-field-focus)]">
              <input
                id="provider-key-input"
                data-testid="provider-edit-key"
                type={showKey ? "text" : "password"}
                autoComplete="new-password"
                spellCheck={false}
                maxLength={4096}
                disabled={isBuiltin}
                value={apiKey}
                placeholder={
                  !isCreate && initialProvider?.hasApiKey
                    ? "输入新密钥以替换…"
                    : "输入密钥（本地接口可留空）"
                }
                onChange={(e) => setApiKey(e.target.value)}
                className="min-w-0 flex-1 bg-transparent px-3.5 py-2 font-mono text-oa-body text-[var(--oa-ink-1)] placeholder:font-sans placeholder:text-[var(--oa-ink-3)] focus:outline-none focus-visible:outline-none disabled:opacity-45"
              />
              <button
                type="button"
                aria-label={showKey ? "隐藏密钥" : "显示密钥"}
                onClick={() => setShowKey((prev) => !prev)}
                className="mr-1.5 inline-flex size-8 shrink-0 items-center justify-center rounded-[var(--oa-r-in)] text-[var(--oa-ink-3)] hover:bg-[var(--oa-fill)] hover:text-[var(--oa-ink-1)]"
              >
                {showKey ? (
                  <EyeOff className="size-4" aria-hidden="true" />
                ) : (
                  <Eye className="size-4" aria-hidden="true" />
                )}
              </button>
            </div>
          </div>

          <div>
            <label
              htmlFor="provider-default-model"
              className="mb-1.5 block text-oa-meta text-[var(--oa-ink-3)]"
            >
              默认模型标识
            </label>
            <ModelCombobox
              id="provider-default-model"
              testId="provider-edit-model"
              ariaLabel="默认模型标识"
              value={defaultModel}
              options={discoveredModels}
              allowClear
              placeholder="点击下方探测拉取模型，或直接输入模型名…"
              onChange={setDefaultModel}
            />
          </div>

          {/* Strictly boolean outbound proxy switch — never exposes plaintext proxy credentials */}
          <div className="flex items-center justify-between gap-4">
            <div className="min-w-0">
              <label
                htmlFor="provider-proxy-switch"
                className="block text-oa-body text-[var(--oa-ink-1)]"
              >
                通过服务端出站代理访问
              </label>
              <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                {outboundProxyConfigured
                  ? "仅切换是否经由服务端环境变量配置的代理转发，不在前端暴露代理地址或凭据。"
                  : "服务端暂未检测到出站代理配置；开启后将在配置就绪时自动生效。"}
              </p>
            </div>
            <OaSwitch
              id="provider-proxy-switch"
              testId="provider-edit-proxy"
              checked={useOutboundProxy}
              disabled={isBuiltin}
              onCheckedChange={setUseOutboundProxy}
            />
          </div>

          <hr className="border-[var(--oa-rule)]" />

          {/* Two-stage connectivity probe */}
          <section aria-label="连通性探测" className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-oa-body font-medium text-[var(--oa-ink-1)]">
                  两阶段连通性探测
                </h2>
                <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                  优先拉取模型目录；若上游返回 404/405/501，自动使用当前模型名执行最小探针。
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <SegmentedControl
                  value={probeKind}
                  options={PROBE_KIND_OPTIONS}
                  onChange={setProbeKind}
                  ariaLabel="探测模式"
                  compact
                />
                <OaButton
                  variant="secondary"
                  size="sm"
                  disabled={isProbing || baseUrl.trim().length === 0}
                  data-testid="provider-edit-probe-btn"
                  onClick={() => {
                    void handleRunProbe();
                  }}
                >
                  <Activity
                    aria-hidden="true"
                    className={`size-3.5 ${isProbing ? "animate-pulse" : ""}`}
                  />
                  <span>{isProbing ? "探测中…" : "测试连通性"}</span>
                </OaButton>
              </div>
            </div>

            {activeProbe ? (
              <div
                data-testid="provider-probe-result"
                role="status"
                className={`rounded-[var(--oa-r-card)] border px-4 py-3 text-oa-meta ${
                  activeProbe.ok
                    ? "border-[var(--oa-line)] bg-[var(--oa-ok-soft)] text-[var(--oa-ok)]"
                    : "border-[var(--oa-danger-line)] bg-[var(--oa-danger-soft)] text-[var(--oa-danger)]"
                }`}
              >
                <div className="flex flex-wrap items-center gap-2 font-medium">
                  {activeProbe.ok ? (
                    <CheckCircle2 className="size-4 shrink-0" aria-hidden="true" />
                  ) : (
                    <XCircle className="size-4 shrink-0" aria-hidden="true" />
                  )}
                  <span>{activeProbe.ok ? "连通正常" : "探测失败"}</span>
                  <span className="oa-tnum font-mono">
                    {String(activeProbe.latencyMs)} ms
                  </span>
                  {activeProbe.statusCode !== null ? (
                    <span className="oa-tnum font-mono opacity-80">
                      HTTP {String(activeProbe.statusCode)}
                    </span>
                  ) : null}
                  {activeProbe.models.length > 0 ? (
                    <span className="oa-tnum opacity-90">
                      · 发现 {String(activeProbe.models.length)} 个可用模型
                    </span>
                  ) : null}
                </div>
                {activeProbe.detail ? (
                  <p className="mt-1 leading-relaxed text-[var(--oa-ink-2)]">
                    {activeProbe.detail}
                  </p>
                ) : null}
              </div>
            ) : null}
          </section>

          {!isCreate && initialProvider ? (
            <>
              <hr className="border-[var(--oa-rule)]" />
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-oa-body text-[var(--oa-danger)]">
                    删除端点
                  </div>
                  <p className="mt-0.5 text-oa-meta text-[var(--oa-ink-3)]">
                    删除后，引用该端点的功能槽位将自动解绑并清空。
                  </p>
                </div>
                <ActionTooltip
                  disabled={isBuiltin}
                  disabledReason="内置模拟端点不可删除"
                  tooltip="删除此模型端点"
                  data-testid="provider-delete-btn"
                  onClick={onRequestDelete}
                  className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-full border border-[var(--oa-danger-line)] bg-[var(--oa-danger-soft)] px-3 text-oa-meta font-medium text-[var(--oa-danger)] transition-colors duration-[140ms] hover:bg-[rgba(219,134,140,0.18)] disabled:cursor-not-allowed disabled:opacity-40"
                >
                  <Trash2 className="size-3.5" aria-hidden="true" />
                  <span>删除端点</span>
                </ActionTooltip>
              </div>
            </>
          ) : null}
        </form>
      </div>

      <DirtySaveBar
        isDirty={isDirty}
        isSaving={isSaving}
        canSave={canSave}
        saveLabel={isCreate ? "添加端点" : "保存改动"}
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

export function ProviderEditView({
  provider,
  isCreate,
  isMissing,
  outboundProxyConfigured,
  cachedModels,
  lastProbeResult,
  isProbing,
  onBack,
  onCreate,
  onUpdate,
  onDelete,
  onProbe,
  onReloadLatest,
  onRegisterDirtyGuard,
}: ProviderEditViewProps) {
  const [reloadNonce, setReloadNonce] = useState(0);
  const [deleteOpen, setDeleteOpen] = useState(false);

  const formKey = isCreate
    ? `new:${String(reloadNonce)}`
    : `${provider?.id ?? "none"}:${String(reloadNonce)}`;

  return (
    <EditStageScaffold
      testId="provider-edit-view"
      backTestId="provider-edit-back-btn"
      backLabel="模型连接"
      title={isCreate ? "新增端点" : (provider?.name ?? "端点配置")}
      isMissing={!isCreate && isMissing}
      missingMessage="未找到该模型端点，可能已被删除"
      missingBackLabel="返回模型连接"
      isLoading={!isCreate && !provider}
      onBack={onBack}
      onRegisterDirtyGuard={onRegisterDirtyGuard}
      deleteDialog={{
        open: deleteOpen,
        onOpenChange: setDeleteOpen,
        title: provider ? `删除端点「${provider.name}」？` : "删除此端点？",
        description:
          "将永久移除该端点配置及本地加密密钥，已绑定的模型槽位将自动清空，无法撤销。",
        testId: "delete-provider-dialog",
        canConfirm: Boolean(provider),
        onConfirm: () =>
          provider
            ? onDelete(provider.id, provider.name)
            : Promise.resolve(false),
      }}
    >
      <ProviderEditFormBody
        key={formKey}
        initialProvider={isCreate ? null : provider}
        isCreate={isCreate}
        outboundProxyConfigured={outboundProxyConfigured}
        cachedModels={cachedModels}
        lastProbeResult={lastProbeResult}
        isProbing={isProbing}
        latestVersion={provider?.version ?? 1}
        onBack={onBack}
        onCreate={onCreate}
        onUpdate={onUpdate}
        onProbe={onProbe}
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
