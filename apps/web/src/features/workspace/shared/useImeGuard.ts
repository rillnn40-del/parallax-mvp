import {
  type CompositionEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

export interface ImeKeyEventLike {
  readonly key?: string;
  readonly keyCode?: number;
  readonly isComposing?: boolean;
  readonly nativeEvent?: {
    readonly isComposing?: boolean;
    readonly keyCode?: number;
  };
}

function isSafariEngine(): boolean {
  if (typeof navigator === "undefined") {
    return false;
  }
  const ua = navigator.userAgent;
  return /Safari\//.test(ua) && !/(?:Chrome|Chromium|Edg|OPR|CriOS)\//.test(ua);
}

export function isImeConfirmBlocked(
  event: ImeKeyEventLike,
  isComposingFromRef = false,
): boolean {
  if (isComposingFromRef) {
    return true;
  }
  if (event.isComposing === true || event.nativeEvent?.isComposing === true) {
    return true;
  }
  if (event.keyCode === 229 || event.nativeEvent?.keyCode === 229) {
    return true;
  }
  return false;
}

export function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) {
    return false;
  }
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return true;
  }
  return target.isContentEditable;
}

export interface UseImeGuardOptions {
  readonly onCompositionEndValue?: (value: string) => void;
}

export function useImeGuard(options?: UseImeGuardOptions) {
  const isComposingRef = useRef(false);
  const lastCompositionEndAtRef = useRef(0);
  const onEndRef = useRef(options?.onCompositionEndValue);
  onEndRef.current = options?.onCompositionEndValue;

  const onCompositionStart = useCallback(() => {
    isComposingRef.current = true;
  }, []);

  const onCompositionEnd = useCallback(
    (event: CompositionEvent<HTMLInputElement | HTMLTextAreaElement>) => {
      isComposingRef.current = false;
      lastCompositionEndAtRef.current = performance.now();
      onEndRef.current?.(event.currentTarget.value);
    },
    [],
  );

  const isConfirmBlocked = useCallback(
    (event: KeyboardEvent<HTMLElement> | ImeKeyEventLike): boolean => {
      if (isImeConfirmBlocked(event, isComposingRef.current)) {
        return true;
      }
      // Safari dispatches the composition-confirming Enter immediately after compositionend.
      if (
        event.key === "Enter" &&
        isSafariEngine() &&
        performance.now() - lastCompositionEndAtRef.current < 24
      ) {
        return true;
      }
      return false;
    },
    [],
  );

  const isComposing = useCallback(() => isComposingRef.current, []);

  return useMemo(
    () =>
      ({
        isComposingRef,
        isComposing,
        isConfirmBlocked,
        compositionProps: {
          onCompositionStart,
          onCompositionEnd,
        },
      }) as const,
    [isComposing, isConfirmBlocked, onCompositionEnd, onCompositionStart],
  );
}

/**
 * Debounces search input strictly outside active CJK IME composition sessions.
 */
export function useImeDebouncedSearch(
  initialValue = "",
  delayMs = 150,
) {
  const [inputValue, setInputValue] = useState(initialValue);
  const [debouncedValue, setDebouncedValue] = useState(initialValue);

  const ime = useImeGuard({
    onCompositionEndValue(committed) {
      setInputValue(committed);
      setDebouncedValue(committed);
    },
  });
  const { isComposing } = ime;

  useEffect(() => {
    if (isComposing()) {
      return;
    }
    if (delayMs <= 0) {
      setDebouncedValue(inputValue);
      return;
    }
    const timer = window.setTimeout(() => {
      if (!isComposing()) {
        setDebouncedValue(inputValue);
      }
    }, delayMs);
    return () => {
      window.clearTimeout(timer);
    };
  }, [delayMs, inputValue, isComposing]);

  const setImmediate = useCallback((next: string) => {
    setInputValue(next);
    setDebouncedValue(next);
  }, []);

  return {
    inputValue,
    setInputValue,
    debouncedValue,
    setImmediate,
    ime,
  } as const;
}
