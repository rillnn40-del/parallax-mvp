import type {
  CreatePersonaInput,
  SessionSummaryDto,
  UpdatePersonaInput,
  UserPersonaDto,
} from "@parallax/shared";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback } from "react";
import {
  ApiHttpError,
  apiClient,
  assertApiOk,
  isConflictError,
  readApiJson,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { useAppToast } from "../shared/AppToastProvider.tsx";

export type PersonaMutationResult =
  | { readonly ok: true; readonly persona: UserPersonaDto }
  | {
      readonly ok: false;
      readonly message: string;
      readonly isConflict: boolean;
    };

function classifyPersonaError(
  err: unknown,
  fallback: string,
): { readonly message: string; readonly isConflict: boolean } {
  if (isConflictError(err)) {
    return {
      message: "该扮演人设已在别处更新，请刷新最新内容或保留本地草稿。",
      isConflict: true,
    };
  }
  return {
    message:
      err instanceof Error && err.message.trim().length > 0
        ? err.message
        : fallback,
    isConflict: false,
  };
}

export function usePersonas() {
  const queryClient = useQueryClient();
  const toast = useAppToast();

  const createPersona = useCallback(
    async (input: CreatePersonaInput): Promise<PersonaMutationResult> => {
      try {
        const res = await apiClient.api.personas.$post({ json: input });
        const created = await readApiJson<UserPersonaDto>(res);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        toast.success(`已创建人设「${created.name}」`);
        return { ok: true, persona: created };
      } catch (err) {
        const classified = classifyPersonaError(err, "创建扮演人设失败");
        toast.error(classified.message);
        return { ok: false, ...classified };
      }
    },
    [queryClient, toast],
  );

  const updatePersona = useCallback(
    async (
      id: string,
      input: UpdatePersonaInput,
      options?: { readonly silentSuccess?: boolean },
    ): Promise<PersonaMutationResult> => {
      try {
        const res = await apiClient.api.personas[":id"].$patch({
          param: { id },
          json: input,
        });
        const updated = await readApiJson<UserPersonaDto>(res);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        if (!options?.silentSuccess) {
          toast.success(`已保存人设「${updated.name}」`);
        }
        return { ok: true, persona: updated };
      } catch (err) {
        const classified = classifyPersonaError(err, "保存扮演人设失败");
        if (!classified.isConflict) {
          toast.error(classified.message);
        }
        return { ok: false, ...classified };
      }
    },
    [queryClient, toast],
  );

  const deletePersona = useCallback(
    async (id: string, name?: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.personas[":id"].$delete({
          param: { id },
        });
        await assertApiOk(res);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        toast.success(name ? `已删除人设「${name}」` : "已删除扮演人设");
        return true;
      } catch (err) {
        const classified = classifyPersonaError(err, "删除扮演人设失败");
        toast.error(classified.message);
        return false;
      }
    },
    [queryClient, toast],
  );

  const bindPersonaToSession = useCallback(
    async (
      sessionId: string,
      personaId: string | null,
      personaName: string | null,
      expectedVersion?: number,
    ): Promise<boolean> => {
      try {
        const res = await apiClient.api.sessions[":id"].$patch({
          param: { id: sessionId },
          json: {
            personaId,
            ...(expectedVersion !== undefined ? { expectedVersion } : {}),
          },
        });
        await readApiJson<SessionSummaryDto>(res);
        await Promise.all([
          queryClient.invalidateQueries({ queryKey: queryKeys.bootstrap() }),
          queryClient.invalidateQueries({
            queryKey: queryKeys.sessionDetail(sessionId),
          }),
          queryClient.invalidateQueries({
            queryKey: queryKeys.promptInspectorSession(sessionId),
          }),
        ]);
        toast.success(
          personaName
            ? `已切换当前对话扮演为「${personaName}」`
            : "已恢复使用默认扮演人设",
        );
        return true;
      } catch (err) {
        if (
          err instanceof ApiHttpError &&
          (err.status === 409 || err.code === "SESSION_STREAM_ACTIVE")
        ) {
          toast.error("当前会话正在生成中，请先停止后再切换扮演人设。");
          return false;
        }
        if (isConflictError(err)) {
          await queryClient.invalidateQueries({
            queryKey: queryKeys.sessionDetail(sessionId),
          });
          toast.error("会话状态已更新，请重试切换扮演人设。");
          return false;
        }
        toast.error(
          err instanceof Error && err.message.trim().length > 0
            ? err.message
            : "切换扮演人设失败",
        );
        return false;
      }
    },
    [queryClient, toast],
  );

  return {
    createPersona,
    updatePersona,
    deletePersona,
    bindPersonaToSession,
  } as const;
}
