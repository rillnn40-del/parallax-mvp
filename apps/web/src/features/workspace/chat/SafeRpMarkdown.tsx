import { Children, type ReactNode } from "react";
import Markdown, {
  type Components,
  defaultUrlTransform,
  type Options as MarkdownOptions,
  type UrlTransform,
} from "react-markdown";
import rehypeSanitize, { defaultSchema } from "rehype-sanitize";
import remarkGfm from "remark-gfm";

export interface SafeRpMarkdownProps {
  readonly content: string;
  readonly className?: string;
}

/**
 * Matches Chinese/ASCII dialogue quotes and full-width inner-thought parentheses
 * to render the three typographic voices without any raw HTML injection.
 */
const VOICE_SEGMENT_RE =
  /(「[^」\n]+」|『[^』\n]+』|“[^”\n]+”|"[^"\n]+"|（[^）\n]+）)/g;

const PAIRED_STRAIGHT_QUOTES_RE = /"([^"\n]+)"/g;

/**
 * Converts paired ASCII straight quotes (`"..."`) to Chinese curly quotes
 * (`“...”`) for display only without altering persisted message text.
 */
export function formatPairedStraightQuotes(text: string): string {
  if (!text.includes('"')) {
    return text;
  }
  return text.replace(PAIRED_STRAIGHT_QUOTES_RE, "“$1”");
}

const REMARK_PLUGINS: MarkdownOptions["remarkPlugins"] = [remarkGfm];

const SANITIZE_SCHEMA = {
  ...defaultSchema,
  protocols: {
    ...defaultSchema.protocols,
    src: [...(defaultSchema.protocols?.src ?? []), "data", "blob"],
  },
};

const REHYPE_PLUGINS: MarkdownOptions["rehypePlugins"] = [
  [rehypeSanitize, SANITIZE_SCHEMA],
];

const SAFE_RASTER_DATA_IMAGE_RE =
  /^data:image\/(?:png|jpe?g|gif|webp|avif|bmp|x-icon|vnd\.microsoft\.icon|ico)(?:;[^,]*)?,/i;

export function isSafeImageSrc(src: string | undefined): src is string {
  if (!src) {
    return false;
  }
  const normalized = src.replace(/[\t\r\n]/g, "").trim();
  if (normalized.length === 0) {
    return false;
  }
  if (normalized.startsWith("/")) {
    return !normalized.startsWith("//") && !normalized.startsWith("/\\");
  }
  const lower = normalized.toLowerCase();
  if (lower.startsWith("data:")) {
    return SAFE_RASTER_DATA_IMAGE_RE.test(normalized);
  }
  if (lower.startsWith("blob:")) {
    return true;
  }
  return false;
}

export function isSafeLinkHref(href: string | undefined): href is string {
  if (!href) {
    return false;
  }
  const normalized = href.replace(/[\t\r\n]/g, "").trim();
  if (normalized.length === 0) {
    return false;
  }
  if (normalized.startsWith("#")) {
    return true;
  }
  if (normalized.startsWith("/")) {
    return !normalized.startsWith("//") && !normalized.startsWith("/\\");
  }
  try {
    const parsed = new URL(normalized);
    return (
      parsed.protocol === "https:" ||
      parsed.protocol === "http:" ||
      parsed.protocol === "mailto:"
    );
  } catch {
    return false;
  }
}

const safeMarkdownUrlTransform: UrlTransform = (url, key, node) => {
  if (key === "src" && node.tagName === "img") {
    return isSafeImageSrc(url) ? url.trim() : "";
  }
  return defaultUrlTransform(url);
};

function countUnpairedQuotesInText(text: string): number {
  if (!text.includes('"')) {
    return 0;
  }
  const stripped = text
    .replace(VOICE_SEGMENT_RE, "")
    .replace(PAIRED_STRAIGHT_QUOTES_RE, "");
  let count = 0;
  for (const ch of stripped) {
    if (ch === '"') {
      count += 1;
    }
  }
  return count;
}

function renderThreeVoiceText(
  text: string,
  nextUnpairedQuote?: () => string,
): ReactNode {
  if (text.length === 0) {
    return text;
  }

  const replaceUnmatched = (slice: string): string => {
    if (!slice.includes('"')) {
      return slice;
    }
    const withPairs = formatPairedStraightQuotes(slice);
    if (!nextUnpairedQuote || !withPairs.includes('"')) {
      return withPairs;
    }
    return withPairs.replace(/"/g, () => nextUnpairedQuote());
  };

  const parts: ReactNode[] = [];
  let lastIndex = 0;
  let matchIndex = 0;

  for (const match of text.matchAll(VOICE_SEGMENT_RE)) {
    const matched = match[0];
    const start = match.index;
    if (start === undefined) {
      continue;
    }
    if (start > lastIndex) {
      parts.push(replaceUnmatched(text.slice(lastIndex, start)));
    }
    const isThought = matched.startsWith("（");
    parts.push(
      <span
        key={`v-${String(matchIndex)}-${String(start)}`}
        className={isThought ? "oa-voice-thought" : "oa-voice-dialogue"}
      >
        {formatPairedStraightQuotes(matched)}
      </span>,
    );
    lastIndex = start + matched.length;
    matchIndex += 1;
  }

  if (parts.length === 0) {
    return replaceUnmatched(text);
  }
  if (lastIndex < text.length) {
    parts.push(replaceUnmatched(text.slice(lastIndex)));
  }
  return parts;
}

function mapVoiceChildren(children: ReactNode): ReactNode {
  const list = Children.toArray(children);
  let unpairedCount = 0;
  for (const child of list) {
    if (typeof child === "string") {
      unpairedCount += countUnpairedQuotesInText(child);
    }
  }
  let openQuote = true;
  const nextUnpairedQuote =
    unpairedCount >= 2 && unpairedCount % 2 === 0
      ? () => {
          const glyph = openQuote ? "“" : "”";
          openQuote = !openQuote;
          return glyph;
        }
      : undefined;

  return Children.map(children, (child) =>
    typeof child === "string"
      ? renderThreeVoiceText(child, nextUnpairedQuote)
      : child,
  );
}

function mapInlineQuotes(children: ReactNode): ReactNode {
  return Children.map(children, (child) =>
    typeof child === "string" ? formatPairedStraightQuotes(child) : child,
  );
}

const MARKDOWN_COMPONENTS: Components = {
  p: ({ children }) => (
    <p className="oa-voice-narration my-3.5 first:mt-0 last:mb-0">
      {mapVoiceChildren(children)}
    </p>
  ),
  em: ({ children }) => (
    <em className="oa-voice-thought not-italic">{mapInlineQuotes(children)}</em>
  ),
  strong: ({ children }) => (
    <strong className="font-medium text-[var(--oa-ink-1)]">
      {mapInlineQuotes(children)}
    </strong>
  ),
  del: ({ children }) => (
    <del className="text-[var(--oa-ink-3)] line-through">{children}</del>
  ),
  blockquote: ({ children }) => (
    <blockquote className="my-3.5 border-l-2 border-[var(--oa-gold-line)] pl-3.5 text-[var(--oa-ink-2)]">
      {children}
    </blockquote>
  ),
  pre: ({ children }) => (
    <pre className="my-3.5 overflow-x-auto rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] p-3.5 font-mono text-oa-meta leading-relaxed text-[var(--oa-ink-2)] [&>code]:border-0 [&>code]:bg-transparent [&>code]:p-0 [&>code]:text-inherit">
      {children}
    </pre>
  ),
  code: ({ children }) => (
    <code className="rounded-[var(--oa-r-in)] border border-[var(--oa-line-soft)] bg-[var(--oa-field)] px-1.5 py-0.5 font-mono text-oa-ctl text-[var(--oa-ink-1)]">
      {children}
    </code>
  ),
  ul: ({ children }) => (
    <ul className="oa-voice-narration my-3 list-disc space-y-1.5 pl-5">
      {children}
    </ul>
  ),
  ol: ({ children }) => (
    <ol className="oa-voice-narration my-3 list-decimal space-y-1.5 pl-5">
      {children}
    </ol>
  ),
  li: ({ children }) => (
    <li className="leading-[1.85]">{mapVoiceChildren(children)}</li>
  ),
  h1: ({ children }) => (
    <h1 className="mt-5 mb-2 font-sans text-oa-title font-semibold text-[var(--oa-ink-1)] first:mt-0">
      {children}
    </h1>
  ),
  h2: ({ children }) => (
    <h2 className="mt-4 mb-2 font-sans text-oa-prose font-semibold text-[var(--oa-ink-1)] first:mt-0">
      {children}
    </h2>
  ),
  h3: ({ children }) => (
    <h3 className="mt-3.5 mb-1.5 font-sans text-oa-input font-medium text-[var(--oa-ink-1)] first:mt-0">
      {children}
    </h3>
  ),
  h4: ({ children }) => (
    <h4 className="mt-3 mb-1 font-sans text-oa-body font-medium text-[var(--oa-ink-2)] first:mt-0">
      {children}
    </h4>
  ),
  hr: () => <hr className="my-5 border-[var(--oa-rule)]" />,
  a: ({ href, children }) => {
    if (!isSafeLinkHref(href)) {
      return (
        <span className="text-[var(--oa-ink-3)] underline decoration-[var(--oa-line)] underline-offset-3">
          {children}
        </span>
      );
    }
    return (
      <a
        href={href}
        target="_blank"
        rel="noreferrer noopener"
        className="text-[var(--oa-ink-1)] underline decoration-[var(--oa-gold-line)] underline-offset-3 transition-colors duration-[140ms] hover:text-[var(--oa-gold)]"
      >
        {children}
      </a>
    );
  },
  img: ({ src, alt }) => {
    if (!isSafeImageSrc(src)) {
      return (
        <span className="inline-flex items-center rounded-full border border-[var(--oa-line)] px-2.5 py-0.5 font-sans text-oa-micro text-[var(--oa-ink-3)]">
          [已拦截外部图片{alt ? `：${alt}` : ""}]
        </span>
      );
    }
    return (
      <img
        src={src.trim()}
        alt={alt ?? ""}
        loading="lazy"
        className="my-3 max-h-80 rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)] object-contain"
      />
    );
  },
  table: ({ children }) => (
    <div className="my-3.5 overflow-x-auto rounded-[var(--oa-r-card)] border border-[var(--oa-line-soft)]">
      <table className="w-full border-collapse text-left font-sans text-oa-ctl">
        {children}
      </table>
    </div>
  ),
  thead: ({ children }) => (
    <thead className="border-b border-[var(--oa-rule)] bg-[var(--oa-fill-soft)] text-[var(--oa-ink-1)]">
      {children}
    </thead>
  ),
  tbody: ({ children }) => (
    <tbody className="divide-y divide-[var(--oa-rule)] text-[var(--oa-ink-2)]">
      {children}
    </tbody>
  ),
  th: ({ children }) => (
    <th className="px-3 py-2 font-medium text-[var(--oa-ink-1)]">{children}</th>
  ),
  td: ({ children }) => <td className="px-3 py-2">{children}</td>,
};

export function SafeRpMarkdown({
  content,
  className = "",
}: SafeRpMarkdownProps) {
  return (
    <div className={`break-words ${className}`}>
      <Markdown
        remarkPlugins={REMARK_PLUGINS}
        rehypePlugins={REHYPE_PLUGINS}
        urlTransform={safeMarkdownUrlTransform}
        components={MARKDOWN_COMPONENTS}
      >
        {content}
      </Markdown>
    </div>
  );
}
