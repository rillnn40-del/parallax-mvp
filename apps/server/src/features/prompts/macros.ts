export interface MacroContext {
  readonly charName: string;
  readonly userName: string;
  readonly seed?: string;
}

const FNV_OFFSET_BASIS = 0x811c9dc5;
const FNV_PRIME = 0x01000193;

function fnv1a32(input: string): number {
  let hash = FNV_OFFSET_BASIS;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, FNV_PRIME);
  }
  return hash >>> 0;
}

/**
 * Pure, deterministic single-pass macro expansion supporting:
 * - `{{char}}`, `{{user}}`, `<char>`, and `<user>` (case-insensitive; never touches `<user_id>`, `</user>`, or attributes)
 * - `{{random:opt1,opt2,opt3}}`, `{{random::opt1::opt2::opt3}}`,
 *   `{{pick:opt1,opt2,opt3}}`, and `{{pick::opt1::opt2::opt3}}`
 *
 * Uses FNV-1a over `(ctx.seed ?? "") + ":" + occurrenceIndex + ":" + rawList`
 * so Prompt Inspector and live inference produce identical results for the same turn seed.
 * Never throws on empty or malformed macro braces.
 */
export function expandMacros(text: string, ctx: MacroContext): string {
  if (text.length === 0) {
    return "";
  }

  const seed = ctx.seed ?? "";
  let occurrenceIndex = 0;

  return text.replace(
    /\{\{(char|user)\}\}|<(char|user)>|\{\{(?:random|pick)(::|:)([^{}]*)\}\}/gi,
    (
      _match,
      braceNameToken: string | undefined,
      angleNameToken: string | undefined,
      delimiter: string | undefined,
      rawList: string | undefined,
    ) => {
      const nameToken = braceNameToken ?? angleNameToken;
      if (nameToken !== undefined) {
        return nameToken.toLowerCase() === "char" ? ctx.charName : ctx.userName;
      }

      const currentOccurrence = occurrenceIndex;
      occurrenceIndex += 1;

      const list = rawList ?? "";
      if (list.trim().length === 0) {
        return "";
      }

      const separator = delimiter === "::" ? "::" : ",";
      const options = list
        .split(separator)
        .map((option) => option.trim())
        .filter((option) => option.length > 0);

      if (options.length === 0) {
        return "";
      }

      const hash = fnv1a32(`${seed}:${String(currentOccurrence)}:${list}`);
      const selected = options[hash % options.length];
      return selected ?? "";
    },
  );
}
