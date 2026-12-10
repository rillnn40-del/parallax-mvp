import type {
  CharacterDto,
  CreateCharacterInput,
  UpdateCharacterInput,
} from "@parallax/shared";
import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useState } from "react";
import {
  ApiHttpError,
  apiClient,
  assertApiOk,
  downloadCharacterCardExport,
  isConflictError,
  readApiJson,
  uploadCharacterCardFile,
} from "../../../lib/api.ts";
import { queryKeys } from "../../../lib/queryKeys.ts";
import { useAppToast } from "../shared/AppToastProvider.tsx";
import { triggerBlobDownload } from "../shared/Primitives.tsx";

export const MAX_CHARACTER_CARD_BYTES = 20 * 1024 * 1024;

const VALID_CHAR_EXT_RE = /\.(png|json)$/i;
const VALID_CHAR_MIME_SET = new Set([
  "image/png",
  "application/json",
  "text/json",
]);

export function validateCharacterCardFile(file: File): string | null {
  const name = file.name.trim();
  const type = file.type.toLowerCase().trim();
  const hasValidExt = name.length > 0 && VALID_CHAR_EXT_RE.test(name);
  const hasValidMime = type.length > 0 && VALID_CHAR_MIME_SET.has(type);

  if (!hasValidExt && !hasValidMime) {
    return "仅支持导入 PNG 或 JSON 格式的角色卡文件。";
  }
  if (file.size <= 0) {
    return "所选文件为空，请选择有效的角色卡文件。";
  }
  if (file.size > MAX_CHARACTER_CARD_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    return `角色卡文件过大（${sizeMb} MB），上限为 20 MB。`;
  }
  return null;
}

export type CharacterMutationResult =
  | { readonly ok: true; readonly character: CharacterDto }
  | {
      readonly ok: false;
      readonly message: string;
      readonly isConflict: boolean;
      readonly isStreamLocked: boolean;
    };

function classifyCharacterError(
  err: unknown,
  fallback: string,
): {
  readonly message: string;
  readonly isConflict: boolean;
  readonly isStreamLocked: boolean;
} {
  if (isConflictError(err)) {
    return {
      message: "该角色卡已在别处更新，请刷新最新内容或保留本地草稿。",
      isConflict: true,
      isStreamLocked: false,
    };
  }
  if (
    err instanceof ApiHttpError &&
    (err.status === 409 || err.code === "SESSION_STREAM_ACTIVE")
  ) {
    return {
      message: "该角色仍有正在生成的对话，请先停止生成后再操作。",
      isConflict: false,
      isStreamLocked: true,
    };
  }
  return {
    message:
      err instanceof Error && err.message.trim().length > 0
        ? err.message
        : fallback,
    isConflict: false,
    isStreamLocked: false,
  };
}

export function useCharacters() {
  const queryClient = useQueryClient();
  const toast = useAppToast();
  const [isImporting, setIsImporting] = useState(false);

  const createCharacter = useCallback(
    async (input: CreateCharacterInput): Promise<CharacterMutationResult> => {
      try {
        const res = await apiClient.api.characters.$post({ json: input });
        const created = await readApiJson<CharacterDto>(res);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        toast.success(`已创建角色「${created.name}」`);
        return { ok: true, character: created };
      } catch (err) {
        const classified = classifyCharacterError(err, "创建角色卡失败");
        toast.error(classified.message);
        return { ok: false, ...classified };
      }
    },
    [queryClient, toast],
  );

  const updateCharacter = useCallback(
    async (
      id: string,
      input: UpdateCharacterInput,
    ): Promise<CharacterMutationResult> => {
      try {
        const res = await apiClient.api.characters[":id"].$patch({
          param: { id },
          json: input,
        });
        const updated = await readApiJson<CharacterDto>(res);
        await queryClient.invalidateQueries({
          queryKey: queryKeys.bootstrap(),
        });
        toast.success(`已保存角色「${updated.name}」`);
        return { ok: true, character: updated };
      } catch (err) {
        const classified = classifyCharacterError(err, "保存角色卡失败");
        if (!classified.isConflict) {
          toast.error(classified.message);
        }
        return { ok: false, ...classified };
      }
    },
    [queryClient, toast],
  );

  const deleteCharacter = useCallback(
    async (id: string, name?: string): Promise<boolean> => {
      try {
        const res = await apiClient.api.characters[":id"].$delete({
          param: { id },
        });
        await assertApiOk(res);
        await Promise.all([
          queryClient.invalidateQueries({ queryKey: queryKeys.bootstrap() }),
          queryClient.invalidateQueries({
            queryKey: queryKeys.lorebooksRoot(),
          }),
        ]);
        toast.success(name ? `已删除角色「${name}」` : "已删除角色卡");
        return true;
      } catch (err) {
        const classified = classifyCharacterError(err, "删除角色卡失败");
        toast.error(classified.message);
        return false;
      }
    },
    [queryClient, toast],
  );

  const importCharacterFile = useCallback(
    async (file: File): Promise<CharacterMutationResult> => {
      const validationError = validateCharacterCardFile(file);
      if (validationError) {
        toast.error(validationError);
        return {
          ok: false,
          message: validationError,
          isConflict: false,
          isStreamLocked: false,
        };
      }
      setIsImporting(true);
      try {
        const imported = await uploadCharacterCardFile(file);
        await Promise.all([
          queryClient.invalidateQueries({ queryKey: queryKeys.bootstrap() }),
          queryClient.invalidateQueries({
            queryKey: queryKeys.lorebooksRoot(),
          }),
        ]);
        toast.success(`已导入角色「${imported.name}」`);
        return { ok: true, character: imported };
      } catch (err) {
        const classified = classifyCharacterError(err, "导入角色卡失败");
        toast.error(classified.message);
        return { ok: false, ...classified };
      } finally {
        setIsImporting(false);
      }
    },
    [queryClient, toast],
  );

  const exportCharacter = useCallback(
    async (
      id: string,
      format: "json" | "png",
      fallbackName: string,
    ): Promise<boolean> => {
      try {
        const { blob, filename } = await downloadCharacterCardExport(
          id,
          format,
          fallbackName,
        );
        triggerBlobDownload(blob, filename);
        toast.success(`已导出 ${filename}`);
        return true;
      } catch (err) {
        const classified = classifyCharacterError(err, "导出角色卡失败");
        toast.error(classified.message);
        return false;
      }
    },
    [toast],
  );

  return {
    isImporting,
    createCharacter,
    updateCharacter,
    deleteCharacter,
    importCharacterFile,
    exportCharacter,
  } as const;
}
