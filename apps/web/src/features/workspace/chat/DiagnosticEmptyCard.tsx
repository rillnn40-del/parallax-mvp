import { Collapsible } from "@base-ui/react/collapsible";
import type { EmptyCompletionReason } from "@parallax/shared";
import { AlertCircle, ChevronRight, RotateCcw, SlidersHorizontal } from "lucide-react";
import { useState } from "react";
import { OaButton } from "../shared/Primitives.tsx";

export interface DiagnosticEmptyCardProps {
  readonly finishReason?: string;
  readonly emptyReason?: EmptyCompletionReason;
  readonly thinking?: string;
  readonly disabled?: boolean;
  readonly onOpenContextParams: () => void;
  readonly onRetrySwipe: () => void;
}

/**
 * Surfaces reasoning-exhausted / length-capped empty assistant replies
 * with collapsible thought inspection and direct recovery actions.
 */
export function DiagnosticEmptyCard({
  finishReason,
  emptyReason,
  thinking,
  disabled = false,
  onOpenContextParams,
  onRetrySwipe,
}: DiagnosticEmptyCardProps) {
  const [traceOpen, setTraceOpen] = useState(false);
  const isLengthExhausted =
    finishReason === "length" || emptyReason === "reasoning_exhausted";
  const hasThinking = Boolean(thinking && thinking.trim().length > 0);

  return (
    <div
      role="status"
      data-testid="diagnostic-empty-card"
      className="my-2 rounded-[var(--oa-r-card)] border border-[var(--oa-warn-line)] bg-[var(--oa-warn-soft)] px-4 py-3 text-oa-ctl"
    >
      <div className="flex items-start gap-2.5">
        <AlertCircle
          className="mt-0.5 size-4 shrink-0 text-[var(--oa-warn)]"
          aria-hidden="true"
        />
        <div className="min-w-0 flex-1">
          <p className="font-medium text-[var(--oa-ink-1)]">
            {isLengthExhausted
              ? "思考过程耗尽了本轮输出上限，未能写出正文"
              : "本轮未返回可见正文"}
          </p>
          <p className="mt-1 text-oa-meta leading-relaxed text-[var(--oa-ink-2)]">
            {isLengthExhausted
              ? "可先调高最大输出上限或降低推理强度，再重新生成本轮回复。"
              : "模型返回了空白内容，可直接重掷或检查当前会话参数。"}
          </p>

          {hasThinking ? (
            <Collapsible.Root
              open={traceOpen}
              onOpenChange={setTraceOpen}
              className="mt-2.5"
            >
              <Collapsible.Trigger className="inline-flex items-center gap-1 rounded-full border border-[var(--oa-cyan-line)] bg-[var(--oa-cyan-soft)] px-2.5 py-0.5 text-oa-micro text-[var(--oa-cyan)] transition-colors duration-[140ms] hover:bg-[rgba(143,179,196,0.16)]">
                <ChevronRight
                  aria-hidden="true"
                  className={`size-3 transition-transform duration-[140ms] ${
                    traceOpen ? "rotate-90" : "rotate-0"
                  }`}
                />
                <span>{traceOpen ? "收起思考过程" : "展开思考过程"}</span>
              </Collapsible.Trigger>
              <Collapsible.Panel className="oa-collapsible-panel mt-2 max-h-64 overflow-y-auto border-l-[1.5px] border-[var(--oa-cyan-line)] py-1 pl-3.5 text-oa-ctl leading-[1.8] whitespace-pre-wrap text-[var(--oa-ink-3)]">
                {thinking}
              </Collapsible.Panel>
            </Collapsible.Root>
          ) : null}

          <div className="mt-3 flex flex-wrap items-center gap-2">
            <OaButton
              variant="secondary"
              size="sm"
              onClick={onOpenContextParams}
            >
              <SlidersHorizontal className="size-3.5" aria-hidden="true" />
              <span>打开参数调高上限</span>
            </OaButton>
            <OaButton
              variant="ghost"
              size="sm"
              disabled={disabled}
              onClick={onRetrySwipe}
            >
              <RotateCcw className="size-3.5" aria-hidden="true" />
              <span>重掷</span>
            </OaButton>
          </div>
        </div>
      </div>
    </div>
  );
}
