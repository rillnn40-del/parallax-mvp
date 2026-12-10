import type {
  MemoryCategory,
  MemoryGraphPayload,
  MemoryProjectionMode,
} from "@parallax/shared";
import { rawRgb } from "./viewport/materials.ts";

/** Normalized `[-1, 1]^3` coordinates are scaled into world units. */
export const WORLD_SCALE = 1.55;

/** Natural Chinese HUD projection mode labels (zero algorithm jargon; MVP-13). */
export const PROJECTION_MODE_LABELS: Readonly<
  Record<MemoryProjectionMode, string>
> = {
  "semantic-pca-3d": "语义星位投影",
  "topology-3d": "关联星位投影",
};

/** Nebula hues per memory category, shared by the 3D cores and the HUD dots. */
export const CATEGORY_HEX: Readonly<Record<MemoryCategory, number>> = {
  episodic: 0xffb86b,
  fact: 0x67e8f9,
  relationship: 0xf472b6,
  world_state: 0xa78bfa,
};

const CATEGORY_COLORS: Readonly<
  Record<MemoryCategory, readonly [number, number, number]>
> = {
  episodic: rawRgb(CATEGORY_HEX.episodic),
  fact: rawRgb(CATEGORY_HEX.fact),
  relationship: rawRgb(CATEGORY_HEX.relationship),
  world_state: rawRgb(CATEGORY_HEX.world_state),
};

const EDGE_COLOR = rawRgb(0x6f7cf7);
const SUPERSEDES_EDGE_COLOR = rawRgb(0xd6b88a);

export interface MemoryGraphCountSummary {
  readonly activeCount: number;
  readonly supersededCount: number;
  readonly totalCount: number;
  readonly edgeCount: number;
  readonly summaryText: string;
}

/**
 * Resolves the set of superseded memory IDs for the displayed star map.
 * Prefers the caller's authoritative active-branch set (accurate even when a
 * phase filter removes a superseding source node/edge); otherwise infers from
 * `supersedes` edges inside `payload`.
 */
export function resolveSupersededNodeIds(
  payload: MemoryGraphPayload | null,
  explicitSupersededIds?: ReadonlySet<string>,
): ReadonlySet<string> {
  if (explicitSupersededIds !== undefined) {
    return explicitSupersededIds;
  }
  const inferred = new Set<string>();
  if (!payload) {
    return inferred;
  }
  for (const edge of payload.edges) {
    if (edge.relation === "supersedes") {
      inferred.add(edge.targetMemoryId);
    }
  }
  return inferred;
}

/**
 * Computes active vs. historical-superseded dual counts so the 3D HUD matches
 * the workspace active-memory badge cleanly (MVP-13).
 */
export function summarizeMemoryGraphCounts(
  payload: MemoryGraphPayload,
  supersededIds?: ReadonlySet<string>,
): MemoryGraphCountSummary {
  const effectiveSuperseded = resolveSupersededNodeIds(payload, supersededIds);
  let supersededCount = 0;
  for (const node of payload.nodes) {
    if (effectiveSuperseded.has(node.id)) {
      supersededCount += 1;
    }
  }
  const totalCount = payload.nodes.length;
  const activeCount = Math.max(0, totalCount - supersededCount);
  const edgeCount = payload.edges.length;
  const summaryText =
    supersededCount > 0
      ? `${String(activeCount)} 条活跃 · ${String(supersededCount)} 条历史替代 · ${String(edgeCount)} 条关联`
      : `${String(activeCount)} 条活跃 · ${String(edgeCount)} 条关联`;
  return {
    activeCount,
    supersededCount,
    totalCount,
    edgeCount,
    summaryText,
  };
}

export interface MemoryGraphGeometry {
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly positions: Float32Array;
  readonly colors: Float32Array;
  readonly sizes: Float32Array;
  readonly alphas: Float32Array;
  readonly rings: Float32Array;
  readonly edgePositions: Float32Array;
  readonly edgeColors: Float32Array;
  readonly edgeAlphas: Float32Array;
  readonly nodeEdges: readonly (readonly number[])[];
  readonly neighbors: readonly (readonly number[])[];
  readonly indexById: ReadonlyMap<string, number>;
}

/**
 * Flattens a `MemoryGraphPayload` into GPU-ready attribute arrays plus the
 * 1-hop adjacency the viewport needs for hover/selection emphasis.
 */
export function createMemoryGraphGeometry(
  payload: MemoryGraphPayload,
  supersededIds?: ReadonlySet<string>,
): MemoryGraphGeometry {
  const nodes = payload.nodes;
  const nodeCount = nodes.length;
  const effectiveSuperseded = supersededIds ?? new Set<string>();

  const positions = new Float32Array(nodeCount * 3);
  const colors = new Float32Array(nodeCount * 3);
  const sizes = new Float32Array(nodeCount);
  const alphas = new Float32Array(nodeCount);
  const rings = new Float32Array(nodeCount);
  const indexById = new Map<string, number>();

  nodes.forEach((node, index) => {
    indexById.set(node.id, index);
    const offset = index * 3;
    positions[offset] = node.position3d[0] * WORLD_SCALE;
    positions[offset + 1] = node.position3d[1] * WORLD_SCALE;
    positions[offset + 2] = node.position3d[2] * WORLD_SCALE;

    const color = CATEGORY_COLORS[node.category];
    colors[offset] = color[0];
    colors[offset + 1] = color[1];
    colors[offset + 2] = color[2];

    const isSuperseded = effectiveSuperseded.has(node.id);
    const baseSize = 0.075 + 0.19 * node.salience;
    const baseAlpha = 0.55 + 0.45 * node.salience;
    sizes[index] = isSuperseded ? baseSize * 0.85 : baseSize;
    alphas[index] = isSuperseded ? baseAlpha * 0.45 : baseAlpha;
    rings[index] = node.isGlobal ? 1 : 0;
  });

  const edgePositions: number[] = [];
  const edgeColors: number[] = [];
  const edgeAlphas: number[] = [];
  const nodeEdges: number[][] = Array.from({ length: nodeCount }, () => []);
  const neighbors: number[][] = Array.from({ length: nodeCount }, () => []);

  for (const edge of payload.edges) {
    const source = indexById.get(edge.sourceMemoryId);
    const target = indexById.get(edge.targetMemoryId);
    if (source === undefined || target === undefined || source === target) {
      continue;
    }

    const edgeIndex = edgeAlphas.length;
    const sourceOffset = source * 3;
    const targetOffset = target * 3;
    edgePositions.push(
      positions[sourceOffset] ?? 0,
      positions[sourceOffset + 1] ?? 0,
      positions[sourceOffset + 2] ?? 0,
      positions[targetOffset] ?? 0,
      positions[targetOffset + 1] ?? 0,
      positions[targetOffset + 2] ?? 0,
    );
    const isSupersedeEdge = edge.relation === "supersedes";
    const edgeColor = isSupersedeEdge ? SUPERSEDES_EDGE_COLOR : EDGE_COLOR;
    edgeColors.push(
      edgeColor[0],
      edgeColor[1],
      edgeColor[2],
      edgeColor[0],
      edgeColor[1],
      edgeColor[2],
    );
    edgeAlphas.push(
      isSupersedeEdge
        ? 0.18 + 0.22 * edge.weight
        : 0.2 + 0.34 * edge.weight,
    );

    nodeEdges[source]?.push(edgeIndex);
    nodeEdges[target]?.push(edgeIndex);
    neighbors[source]?.push(target);
    neighbors[target]?.push(source);
  }

  return {
    nodeCount,
    edgeCount: edgeAlphas.length,
    positions,
    colors,
    sizes,
    alphas,
    rings,
    edgePositions: new Float32Array(edgePositions),
    edgeColors: new Float32Array(edgeColors),
    edgeAlphas: new Float32Array(edgeAlphas),
    nodeEdges,
    neighbors,
    indexById,
  };
}

/**
 * Picks at most `maxLabels` (hard-capped at 12) node indices for LOD CJK HUD
 * capsules, always prioritizing selected and hovered nodes first, then active
 * nodes before historical superseded nodes by descending salience.
 */
export function selectLabelIndices(
  nodes: MemoryGraphPayload["nodes"],
  selectedIndex: number,
  hoverIndex: number,
  maxLabels = 12,
  supersededIds?: ReadonlySet<string>,
): number[] {
  const cap = Math.max(0, Math.min(12, maxLabels));
  const indices: number[] = [];

  if (selectedIndex >= 0 && selectedIndex < nodes.length && indices.length < cap) {
    indices.push(selectedIndex);
  }
  if (
    hoverIndex >= 0 &&
    hoverIndex < nodes.length &&
    hoverIndex !== selectedIndex &&
    indices.length < cap
  ) {
    indices.push(hoverIndex);
  }

  const ranked = nodes
    .map((node, index) => ({
      index,
      salience: node.salience,
      isSuperseded: supersededIds ? supersededIds.has(node.id) : false,
    }))
    .sort((a, b) => {
      if (a.isSuperseded !== b.isSuperseded) {
        return a.isSuperseded ? 1 : -1;
      }
      if (b.salience !== a.salience) {
        return b.salience - a.salience;
      }
      return a.index - b.index;
    });

  for (const entry of ranked) {
    if (indices.length >= cap) {
      break;
    }
    if (!indices.includes(entry.index)) {
      indices.push(entry.index);
    }
  }

  return indices;
}

export type LabelAnchorSlot = "right" | "left" | "top" | "bottom";

export interface LabelRect {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

export interface ProjectedLabelCandidate {
  readonly id: string;
  readonly index: number;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly depthZ: number;
  readonly isFocused: boolean;
  readonly preferredSlot?: LabelAnchorSlot;
}

export interface PlacedProjectedLabel {
  readonly id: string;
  readonly index: number;
  readonly visible: boolean;
  readonly x: number;
  readonly y: number;
  readonly slot: LabelAnchorSlot;
}

export interface LayoutProjectedLabelsInput {
  readonly candidates: readonly ProjectedLabelCandidate[];
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  readonly maxVisible: number;
  readonly reservedRects?: readonly LabelRect[];
  readonly gapX?: number;
  readonly gapY?: number;
  readonly edgeMargin?: number;
}

const DEFAULT_SLOTS: readonly LabelAnchorSlot[] = [
  "right",
  "left",
  "top",
  "bottom",
];
const ANCHOR_OFFSET_X = 12;
const ANCHOR_OFFSET_Y = 10;

function computeSlotRect(
  cx: number,
  cy: number,
  width: number,
  height: number,
  slot: LabelAnchorSlot,
): LabelRect {
  switch (slot) {
    case "right":
      return {
        left: cx + ANCHOR_OFFSET_X,
        top: cy - height / 2,
        width,
        height,
      };
    case "left":
      return {
        left: cx - width - ANCHOR_OFFSET_X,
        top: cy - height / 2,
        width,
        height,
      };
    case "top":
      return {
        left: cx - width / 2,
        top: cy - height - ANCHOR_OFFSET_Y,
        width,
        height,
      };
    case "bottom":
      return {
        left: cx - width / 2,
        top: cy + ANCHOR_OFFSET_Y,
        width,
        height,
      };
  }
}

function clampRectToViewport(
  rect: LabelRect,
  viewportWidth: number,
  viewportHeight: number,
  margin: number,
): LabelRect {
  const maxLeft = Math.max(margin, viewportWidth - rect.width - margin);
  const maxTop = Math.max(margin, viewportHeight - rect.height - margin);
  return {
    left: Math.max(margin, Math.min(maxLeft, rect.left)),
    top: Math.max(margin, Math.min(maxTop, rect.top)),
    width: rect.width,
    height: rect.height,
  };
}

function isRectInBounds(
  rect: LabelRect,
  viewportWidth: number,
  viewportHeight: number,
  margin: number,
): boolean {
  return (
    rect.left >= margin &&
    rect.top >= margin &&
    rect.left + rect.width <= viewportWidth - margin &&
    rect.top + rect.height <= viewportHeight - margin
  );
}

function overlapsWithPadding(
  a: LabelRect,
  b: LabelRect,
  gapX: number,
  gapY: number,
): boolean {
  return !(
    a.left + a.width + gapX <= b.left ||
    b.left + b.width + gapX <= a.left ||
    a.top + a.height + gapY <= b.top ||
    b.top + b.height + gapY <= a.top
  );
}

function computeOverlapArea(
  a: LabelRect,
  b: LabelRect,
  gapX: number,
  gapY: number,
): number {
  const ox = Math.max(
    0,
    Math.min(a.left + a.width + gapX, b.left + b.width) -
      Math.max(a.left, b.left - gapX),
  );
  const oy = Math.max(
    0,
    Math.min(a.top + a.height + gapY, b.top + b.height) -
      Math.max(a.top, b.top - gapY),
  );
  return ox * oy;
}

function orderedSlotsFor(
  preferred?: LabelAnchorSlot,
): readonly LabelAnchorSlot[] {
  if (!preferred || preferred === "right") {
    return DEFAULT_SLOTS;
  }
  return [preferred, ...DEFAULT_SLOTS.filter((slot) => slot !== preferred)];
}

/**
 * Pure 2D screen-space AABB collision avoidance for projected star-map labels
 * (MVP-14). Places focused (`hovered`/`selected`) nodes first, tries 4 anchor
 * slots (`right`, `left`, `top`, `bottom`) honoring `preferredSlot` hysteresis,
 * avoids fixed corner HUD obstacles, and hides lower-priority colliding labels.
 */
export function layoutProjectedLabels(
  input: LayoutProjectedLabelsInput,
): PlacedProjectedLabel[] {
  const {
    candidates,
    viewportWidth,
    viewportHeight,
    reservedRects = [],
    gapX = 8,
    gapY = 6,
    edgeMargin = 8,
  } = input;
  const effectiveCap = Math.max(0, Math.min(12, Math.floor(input.maxVisible)));
  if (candidates.length === 0) {
    return [];
  }

  const results: Array<PlacedProjectedLabel | undefined> = Array.from(
    { length: candidates.length },
    () => undefined,
  );
  const occupied: LabelRect[] = [...reservedRects];

  const hasCollision = (rect: LabelRect): boolean => {
    for (const box of occupied) {
      if (overlapsWithPadding(rect, box, gapX, gapY)) {
        return true;
      }
    }
    return false;
  };

  // Preserve input priority (selected/hovered -> active salience -> superseded),
  // while guaranteeing any `isFocused` candidate is always placed first.
  const processingOrder = candidates
    .map((candidate, pos) => ({ candidate, pos }))
    .sort((a, b) => {
      if (a.candidate.isFocused !== b.candidate.isFocused) {
        return a.candidate.isFocused ? -1 : 1;
      }
      return a.pos - b.pos;
    });

  let visibleCount = 0;

  for (const { candidate, pos } of processingOrder) {
    const slots = orderedSlotsFor(candidate.preferredSlot);

    if (candidate.isFocused) {
      let chosenSlot: LabelAnchorSlot = slots[0] ?? "right";
      let chosenRect: LabelRect | null = null;
      for (const slot of slots) {
        const raw = computeSlotRect(
          candidate.x,
          candidate.y,
          candidate.width,
          candidate.height,
          slot,
        );
        if (
          isRectInBounds(raw, viewportWidth, viewportHeight, edgeMargin) &&
          !hasCollision(raw)
        ) {
          chosenSlot = slot;
          chosenRect = raw;
          break;
        }
      }
      if (!chosenRect) {
        let bestOverlap = Number.POSITIVE_INFINITY;
        for (const slot of slots) {
          const clamped = clampRectToViewport(
            computeSlotRect(
              candidate.x,
              candidate.y,
              candidate.width,
              candidate.height,
              slot,
            ),
            viewportWidth,
            viewportHeight,
            edgeMargin,
          );
          let area = 0;
          for (const box of occupied) {
            area += computeOverlapArea(clamped, box, gapX, gapY);
          }
          if (area < bestOverlap) {
            bestOverlap = area;
            chosenSlot = slot;
            chosenRect = clamped;
          }
        }
      }
      const finalRect =
        chosenRect ??
        clampRectToViewport(
          computeSlotRect(
            candidate.x,
            candidate.y,
            candidate.width,
            candidate.height,
            chosenSlot,
          ),
          viewportWidth,
          viewportHeight,
          edgeMargin,
        );
      occupied.push(finalRect);
      visibleCount += 1;
      results[pos] = {
        id: candidate.id,
        index: candidate.index,
        visible: true,
        x: finalRect.left,
        y: finalRect.top,
        slot: chosenSlot,
      };
      continue;
    }

    if (visibleCount >= effectiveCap) {
      results[pos] = {
        id: candidate.id,
        index: candidate.index,
        visible: false,
        x: 0,
        y: 0,
        slot: candidate.preferredSlot ?? "right",
      };
      continue;
    }

    let placedSlot: LabelAnchorSlot | null = null;
    let placedRect: LabelRect | null = null;
    for (const slot of slots) {
      const raw = computeSlotRect(
        candidate.x,
        candidate.y,
        candidate.width,
        candidate.height,
        slot,
      );
      if (
        isRectInBounds(raw, viewportWidth, viewportHeight, edgeMargin) &&
        !hasCollision(raw)
      ) {
        placedSlot = slot;
        placedRect = raw;
        break;
      }
    }

    if (placedSlot && placedRect) {
      occupied.push(placedRect);
      visibleCount += 1;
      results[pos] = {
        id: candidate.id,
        index: candidate.index,
        visible: true,
        x: placedRect.left,
        y: placedRect.top,
        slot: placedSlot,
      };
    } else {
      results[pos] = {
        id: candidate.id,
        index: candidate.index,
        visible: false,
        x: 0,
        y: 0,
        slot: candidate.preferredSlot ?? "right",
      };
    }
  }

  return results.map(
    (item, pos) =>
      item ?? {
        id: candidates[pos]!.id,
        index: candidates[pos]!.index,
        visible: false,
        x: 0,
        y: 0,
        slot: "right" as const,
      },
  );
}
