import type {
  MemoryCategory,
  MemoryGraphNode,
  MemoryGraphPayload,
} from "@parallax/shared";
import { useFrame } from "@react-three/fiber";
import { X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { PerspectiveCamera } from "three";
import {
  CATEGORY_HEX,
  type LabelRect,
  PROJECTION_MODE_LABELS,
  resolveSupersededNodeIds,
  selectLabelIndices,
  summarizeMemoryGraphCounts,
} from "./memoryGraphGeometry.ts";
import { createMemoryDust } from "./memoryDust.ts";
import { MemoryCosmosScene } from "./MemoryCosmosScene.tsx";
import { SpatialErrorBoundary } from "./viewport/SpatialErrorBoundary.tsx";
import { usePrefersReducedMotion } from "./viewport/usePrefersReducedMotion.ts";
import { ViewportCanvas } from "./viewport/ViewportCanvas.tsx";

export interface MemoryCosmosProps {
  readonly payload: MemoryGraphPayload | null;
  readonly supersededMemoryIds?: ReadonlySet<string>;
  readonly selectedMemoryId: string | null;
  readonly onSelectMemory: (memoryId: string | null) => void;
  readonly onJumpToSourceNode: (nodeId: string) => void;
  readonly onEditMemory?: (memoryId: string) => void;
  readonly fillHeight?: boolean;
}

const CATEGORIES: readonly MemoryCategory[] = [
  "episodic",
  "fact",
  "relationship",
  "world_state",
];

const CATEGORY_LABELS: Readonly<Record<MemoryCategory, string>> = {
  episodic: "情节记忆",
  fact: "事实",
  relationship: "人物关系",
  world_state: "世界状态",
};

const EMPTY_CAMERA = {
  fov: 40,
  near: 0.1,
  far: 40,
  position: [0, 0.9, 4.2],
} as const;

const STAGE_HEIGHT_CLASS = "h-[400px]";

function toCssColor(hex: number): string {
  return `#${hex.toString(16).padStart(6, "0")}`;
}

function summarizeLabel(content: string): string {
  const collapsed = content.replace(/\s+/g, " ").trim();
  return collapsed.length > 12 ? `${collapsed.slice(0, 12)}…` : collapsed;
}

function NebulaVeil({ reducedMotion }: { readonly reducedMotion: boolean }) {
  const dust = useMemo(() => createMemoryDust(2.4), []);
  const phase = useRef(0);

  useEffect(() => () => dust.dispose(), [dust]);

  useFrame((state, delta) => {
    if (!reducedMotion) {
      phase.current += Math.min(delta, 0.1);
    }
    const camera = state.camera;
    if (!(camera instanceof PerspectiveCamera)) {
      return;
    }
    const fovRadians = (camera.fov * Math.PI) / 180;
    dust.uniforms.uScale.value =
      (state.size.height * state.viewport.dpr) /
      (2 * Math.tan(fovRadians / 2));
    dust.uniforms.uSizeMul.value = 1.9;
    dust.uniforms.uTime.value = phase.current;
  });

  return <primitive object={dust.points} />;
}

function EmptyCosmos({
  fillHeight = false,
}: {
  readonly fillHeight?: boolean;
}) {
  const reducedMotion = usePrefersReducedMotion();
  const [unavailable, setUnavailable] = useState(false);

  return (
    <div
      data-testid="memory-cosmos-empty"
      className={`relative flex flex-col items-center justify-center overflow-hidden p-6 text-center text-sm text-[var(--oa-ink-2,#aeaeb3)] ${
        fillHeight
          ? "h-full min-h-[420px] rounded-none border-0 bg-[var(--oa-canvas,#0f0f10)]"
          : "h-64 rounded-xl border border-zinc-800/80 bg-zinc-950"
      }`}
    >
      {unavailable ? null : (
        <div className="absolute inset-0">
          <SpatialErrorBoundary
            fallback={null}
            onError={() => setUnavailable(true)}
          >
            <ViewportCanvas
              camera={EMPTY_CAMERA}
              continuous={!reducedMotion}
              onContextLost={() => setUnavailable(true)}
              decorative
            >
              <NebulaVeil reducedMotion={reducedMotion} />
            </ViewportCanvas>
          </SpatialErrorBoundary>
        </div>
      )}
      <div className="relative z-10">
        <p className="text-[var(--oa-text-lead,16px)] font-medium text-zinc-200">
          尚未形成可投射的记忆星图
        </p>
        <p className="mt-1.5 text-[var(--oa-text-ctl,14px)] text-zinc-400">
          随着对话推进并确认关键回合，人物关系与事件节点将在此汇聚。
        </p>
      </div>
    </div>
  );
}

interface DetailCardProps {
  readonly node: MemoryGraphNode;
  readonly isSuperseded?: boolean;
  readonly onClose: () => void;
  readonly onJumpToSourceNode: (nodeId: string) => void;
  readonly onEditMemory?: (memoryId: string) => void;
}

function DetailCard({
  node,
  isSuperseded = false,
  onClose,
  onJumpToSourceNode,
  onEditMemory,
}: DetailCardProps) {
  const sourceNodeId = node.sourceNodeId;
  const clampedSalience = Math.min(1, Math.max(0, node.salience));
  const saliencePercent = Math.round(clampedSalience * 100);

  return (
    <div
      data-testid="memory-cosmos-detail-card"
      className="pointer-events-auto w-full max-w-sm rounded-2xl border border-[rgba(255,255,255,0.14)] bg-[#1d1d1f]/94 p-4 text-[var(--oa-text-meta,13px)] shadow-[0_12px_32px_rgba(0,0,0,0.48)]"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-[#aeaeb3]">
          <span
            className="h-2 w-2 rounded-full"
            style={{ backgroundColor: toCssColor(CATEGORY_HEX[node.category]) }}
          />
          {CATEGORY_LABELS[node.category]}
        </span>
        <div className="flex items-center gap-1.5">
          {isSuperseded ? (
            <span className="rounded-full border border-[rgba(255,255,255,0.14)] bg-[rgba(255,255,255,0.06)] px-2 py-0.5 text-[var(--oa-text-micro,12px)] text-[var(--oa-ink-3,#929299)]">
              已替代
            </span>
          ) : null}
          {node.isGlobal ? (
            <span className="rounded-full border border-[rgba(214,184,138,0.32)] bg-[rgba(214,184,138,0.11)] px-2 py-0.5 text-[var(--oa-text-micro,12px)] text-[#d6b88a]">
              全局设定
            </span>
          ) : null}
          <button
            type="button"
            data-testid="cosmos-detail-close"
            aria-label="关闭详情"
            onClick={onClose}
            className="inline-flex size-6 items-center justify-center rounded-md text-[var(--oa-ink-3,#929299)] transition-colors hover:bg-[rgba(255,255,255,0.06)] hover:text-[#e8e8ea] focus-visible:outline-[1.5px] focus-visible:outline-offset-2 focus-visible:outline-[#d6b88a]"
          >
            <X className="size-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      <p className="mt-2 line-clamp-4 text-[var(--oa-text-body,15px)] leading-relaxed text-[#e8e8ea]">
        {node.content}
      </p>

      <div className="mt-2.5 flex items-center gap-2">
        <span className="text-[var(--oa-text-meta,13px)] text-[var(--oa-ink-3,#929299)]">显著度</span>
        <span className="relative h-1 flex-1 overflow-hidden rounded-full bg-[rgba(255,255,255,0.10)]">
          <span
            className="absolute inset-0 origin-left rounded-full bg-[#d6b88a] transition-transform duration-300"
            style={{ transform: `scaleX(${String(clampedSalience)})` }}
          />
        </span>
        <span className="text-[var(--oa-text-meta,13px)] text-[#aeaeb3] tabular-nums">
          {saliencePercent}%
        </span>
      </div>

      {sourceNodeId === null ? (
        <p className="mt-2.5 text-[var(--oa-text-meta,13px)] text-[var(--oa-ink-3,#929299)]">
          该记忆没有关联的对话回合
        </p>
      ) : null}

      {sourceNodeId !== null || onEditMemory ? (
        <div className="mt-3 flex items-center gap-2">
          {sourceNodeId !== null ? (
            <button
              type="button"
              onClick={() => onJumpToSourceNode(sourceNodeId)}
              className="flex-1 rounded-full border border-[rgba(255,255,255,0.14)] bg-transparent px-3 py-1.5 text-[var(--oa-text-meta,13px)] text-[#e8e8ea] transition-colors hover:border-[rgba(214,184,138,0.32)] hover:bg-[rgba(214,184,138,0.11)] hover:text-[#d6b88a] focus-visible:outline-[1.5px] focus-visible:outline-offset-2 focus-visible:outline-[#d6b88a]"
            >
              定位至原对话
            </button>
          ) : null}
          {onEditMemory ? (
            <button
              type="button"
              onClick={() => onEditMemory(node.id)}
              className="flex-1 rounded-full border border-[rgba(255,255,255,0.14)] bg-transparent px-3 py-1.5 text-[var(--oa-text-meta,13px)] text-[#aeaeb3] transition-colors hover:border-[rgba(255,255,255,0.24)] hover:bg-[rgba(255,255,255,0.06)] hover:text-[#e8e8ea] focus-visible:outline-[1.5px] focus-visible:outline-offset-2 focus-visible:outline-[#d6b88a]"
            >
              编辑记忆
            </button>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

interface DegradedCosmosProps {
  readonly payload: MemoryGraphPayload;
  readonly supersededIds: ReadonlySet<string>;
  readonly statsSummaryText: string;
  readonly selectedMemoryId: string | null;
  readonly onSelectMemory: (memoryId: string | null) => void;
  readonly onJumpToSourceNode: (nodeId: string) => void;
  readonly onEditMemory?: (memoryId: string) => void;
  readonly fillHeight?: boolean;
}

function DegradedCosmos({
  payload,
  supersededIds,
  statsSummaryText,
  selectedMemoryId,
  onSelectMemory,
  onJumpToSourceNode,
  onEditMemory,
  fillHeight = false,
}: DegradedCosmosProps) {
  const selectedNode =
    payload.nodes.find((node) => node.id === selectedMemoryId) ?? null;

  return (
    <div
      data-testid="memory-cosmos-stage"
      data-degraded="true"
      className={`flex flex-col p-4 ${
        fillHeight
          ? "h-full min-h-[420px] rounded-none border-0 bg-[var(--oa-canvas,#0f0f10)] px-6 sm:px-8"
          : `${STAGE_HEIGHT_CLASS} rounded-xl border border-zinc-800/80 bg-zinc-950`
      }`}
    >
      <div
        className={`flex min-h-0 flex-1 flex-col ${
          fillHeight ? "oa-optical-col oa-col" : ""
        }`}
      >
        <div className="flex flex-wrap items-center justify-between gap-2 text-[var(--oa-text-meta,13px)] text-[var(--oa-ink-3,#929299)]">
          <p>三维视图暂不可用，已切换为列表视图。</p>
          <p data-testid="memory-cosmos-stats" className="tabular-nums">
            {statsSummaryText}
          </p>
        </div>
        <ul className="mt-3 flex-1 space-y-1 overflow-y-auto text-[var(--oa-text-body,15px)]">
          {payload.nodes.map((node) => {
            const isSelected = node.id === selectedMemoryId;
            const isSuperseded = supersededIds.has(node.id);
            return (
              <li key={node.id}>
                <button
                  type="button"
                  onClick={() => onSelectMemory(isSelected ? null : node.id)}
                  className={`flex w-full items-start gap-2 rounded-xl px-3 py-2 text-left transition-colors focus-visible:outline-[1.5px] focus-visible:outline-offset-2 focus-visible:outline-[#d6b88a] ${
                    isSelected
                      ? "border border-[rgba(214,184,138,0.32)] bg-[rgba(214,184,138,0.11)] text-[#d6b88a]"
                      : isSuperseded
                        ? "border border-transparent text-[var(--oa-ink-3,#929299)] hover:bg-[rgba(255,255,255,0.06)] hover:text-[#aeaeb3]"
                        : "border border-transparent text-[#aeaeb3] hover:bg-[rgba(255,255,255,0.06)] hover:text-[#e8e8ea]"
                  }`}
                >
                  <span
                    className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full"
                    style={{
                      backgroundColor: toCssColor(CATEGORY_HEX[node.category]),
                      opacity: isSuperseded ? 0.5 : 1,
                    }}
                  />
                  <span className="line-clamp-2 flex-1 text-[var(--oa-text-body,15px)] leading-relaxed">
                    {node.content}
                  </span>
                  {isSuperseded ? (
                    <span className="mt-0.5 shrink-0 rounded-full border border-[rgba(255,255,255,0.12)] px-2 py-0.5 text-[var(--oa-text-micro,12px)] text-[var(--oa-ink-3,#929299)]">
                      已替代
                    </span>
                  ) : null}
                </button>
              </li>
            );
          })}
        </ul>
        {selectedNode ? (
          <div className="mt-3">
            <DetailCard
              node={selectedNode}
              isSuperseded={supersededIds.has(selectedNode.id)}
              onClose={() => onSelectMemory(null)}
              onJumpToSourceNode={onJumpToSourceNode}
              onEditMemory={onEditMemory}
            />
          </div>
        ) : null}
      </div>
    </div>
  );
}

export default function MemoryCosmosLazy({
  payload,
  supersededMemoryIds,
  selectedMemoryId,
  onSelectMemory,
  onJumpToSourceNode,
  onEditMemory,
  fillHeight = false,
}: MemoryCosmosProps) {
  const reducedMotion = usePrefersReducedMotion();
  const [degraded, setDegraded] = useState(false);
  const [hoveredMemoryId, setHoveredMemoryId] = useState<string | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const statsCardRef = useRef<HTMLDivElement | null>(null);
  const legendCardRef = useRef<HTMLUListElement | null>(null);
  const footerHudRef = useRef<HTMLDivElement | null>(null);
  const hudObstaclesRef = useRef<readonly LabelRect[]>([]);
  const labelElements = useRef<Map<string, HTMLButtonElement>>(new Map());
  const nodes = payload?.nodes ?? [];

  const effectiveSupersededIds = useMemo(
    () => resolveSupersededNodeIds(payload, supersededMemoryIds),
    [payload, supersededMemoryIds],
  );

  const statsSummary = useMemo(
    () =>
      payload
        ? summarizeMemoryGraphCounts(payload, effectiveSupersededIds)
        : null,
    [payload, effectiveSupersededIds],
  );

  const selectedIndex = useMemo(
    () =>
      selectedMemoryId
        ? nodes.findIndex((node) => node.id === selectedMemoryId)
        : -1,
    [nodes, selectedMemoryId],
  );

  const hoverIndex = useMemo(
    () =>
      hoveredMemoryId
        ? nodes.findIndex((node) => node.id === hoveredMemoryId)
        : -1,
    [nodes, hoveredMemoryId],
  );

  const labelIndices = useMemo(
    () =>
      selectLabelIndices(
        nodes,
        selectedIndex,
        hoverIndex,
        12,
        effectiveSupersededIds,
      ),
    [nodes, selectedIndex, hoverIndex, effectiveSupersededIds],
  );

  useEffect(() => {
    const stageEl = stageRef.current;
    if (!stageEl || degraded || !payload || nodes.length === 0) {
      hudObstaclesRef.current = [];
      return;
    }
    const measureObstacles = () => {
      const stageRect = stageEl.getBoundingClientRect();
      if (stageRect.width === 0 || stageRect.height === 0) {
        hudObstaclesRef.current = [];
        return;
      }
      const rects: LabelRect[] = [];
      for (const el of [
        statsCardRef.current,
        legendCardRef.current,
        footerHudRef.current,
      ]) {
        if (!el) {
          continue;
        }
        const r = el.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) {
          rects.push({
            left: r.left - stageRect.left,
            top: r.top - stageRect.top,
            width: r.width,
            height: r.height,
          });
        }
      }
      hudObstaclesRef.current = rects;
    };
    measureObstacles();
    if (typeof ResizeObserver === "undefined") {
      return;
    }
    const observer = new ResizeObserver(measureObstacles);
    observer.observe(stageEl);
    if (statsCardRef.current) {
      observer.observe(statsCardRef.current);
    }
    if (legendCardRef.current) {
      observer.observe(legendCardRef.current);
    }
    if (footerHudRef.current) {
      observer.observe(footerHudRef.current);
    }
    return () => observer.disconnect();
  }, [degraded, payload, nodes.length, selectedMemoryId, statsSummary?.summaryText]);

  useEffect(() => {
    if (selectedMemoryId === null) {
      return;
    }
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) {
        return;
      }
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (document.querySelector('[role="dialog"], [role="alertdialog"]')) {
        return;
      }
      event.preventDefault();
      onSelectMemory(null);
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [selectedMemoryId, onSelectMemory]);

  if (!payload || !statsSummary || nodes.length === 0) {
    return <EmptyCosmos fillHeight={fillHeight} />;
  }

  if (degraded) {
    return (
      <DegradedCosmos
        payload={payload}
        supersededIds={effectiveSupersededIds}
        statsSummaryText={statsSummary.summaryText}
        selectedMemoryId={selectedMemoryId}
        onSelectMemory={onSelectMemory}
        onJumpToSourceNode={onJumpToSourceNode}
        onEditMemory={onEditMemory}
        fillHeight={fillHeight}
      />
    );
  }

  const selectedNode =
    selectedIndex >= 0 ? (nodes[selectedIndex] ?? null) : null;
  const activeId = hoveredMemoryId ?? selectedMemoryId;

  return (
    <div
      ref={stageRef}
      data-testid="memory-cosmos-stage"
      className={`relative overflow-hidden ${
        fillHeight
          ? "h-full min-h-[420px] rounded-none border-0 bg-[var(--oa-canvas,#0f0f10)]"
          : `${STAGE_HEIGHT_CLASS} rounded-xl border border-zinc-800/80 bg-zinc-950`
      }`}
    >
      <div className="absolute inset-0">
        <SpatialErrorBoundary
          fallback={null}
          onError={() => setDegraded(true)}
        >
          <MemoryCosmosScene
            payload={payload}
            supersededIds={effectiveSupersededIds}
            selectedMemoryId={selectedMemoryId}
            onSelectMemory={onSelectMemory}
            onHoverMemory={setHoveredMemoryId}
            labelIndices={labelIndices}
            labelElements={labelElements}
            hudObstaclesRef={hudObstaclesRef}
            reducedMotion={reducedMotion}
            onContextLost={() => setDegraded(true)}
          />
        </SpatialErrorBoundary>
      </div>

      <div
        aria-label="记忆节点标签"
        className="pointer-events-none absolute inset-0 z-10 overflow-hidden"
      >
        {labelIndices.map((index) => {
          const node = nodes[index];
          if (!node) {
            return null;
          }
          const isActive = node.id === activeId;
          const isSuperseded = effectiveSupersededIds.has(node.id);
          return (
            <button
              key={node.id}
              type="button"
              tabIndex={-1}
              aria-hidden="true"
              ref={(el) => {
                if (el) {
                  labelElements.current.set(node.id, el);
                } else {
                  labelElements.current.delete(node.id);
                }
              }}
              onClick={() =>
                onSelectMemory(node.id === selectedMemoryId ? null : node.id)
              }
              style={{ opacity: 0 }}
              className={`absolute top-0 left-0 max-w-[200px] truncate rounded-full border px-3 py-0.5 text-[var(--oa-text-meta,13px)] whitespace-nowrap focus-visible:outline-[1.5px] focus-visible:outline-offset-2 focus-visible:outline-[#d6b88a] ${
                isActive
                  ? "z-10 border-[rgba(214,184,138,0.68)] bg-[#0f0f10]/94 text-[#d6b88a]"
                  : isSuperseded
                    ? "border-[rgba(255,255,255,0.10)] bg-[#0f0f10]/72 text-[var(--oa-ink-3,#929299)] hover:border-[rgba(255,255,255,0.22)] hover:text-[#aeaeb3]"
                    : "border-[rgba(255,255,255,0.14)] bg-[#0f0f10]/82 text-[#aeaeb3] hover:border-[rgba(255,255,255,0.24)] hover:text-[#e8e8ea]"
              }`}
            >
              {summarizeLabel(node.content)}
            </button>
          );
        })}
      </div>

      <div className="pointer-events-none relative z-20 flex h-full flex-col justify-between p-4">
        <div className="flex items-start justify-between gap-2">
          <div
            ref={statsCardRef}
            className="rounded-xl border border-[rgba(255,255,255,0.10)] bg-[#0f0f10]/82 px-3.5 py-2.5 text-[var(--oa-text-ctl,14px)] text-[var(--oa-ink-3,#929299)]"
          >
            <p className="font-medium text-[#e8e8ea]">
              {PROJECTION_MODE_LABELS[payload.projectionMode]}
            </p>
            <p
              data-testid="memory-cosmos-stats"
              className="mt-0.5 text-[var(--oa-text-meta,13px)] tabular-nums"
            >
              {statsSummary.summaryText}
            </p>
          </div>

          <ul
            ref={legendCardRef}
            className="space-y-1 rounded-xl border border-[rgba(255,255,255,0.10)] bg-[#0f0f10]/82 px-3.5 py-2.5 text-[var(--oa-text-ctl,14px)] text-[#aeaeb3]"
          >
            {CATEGORIES.map((category) => (
              <li key={category} className="flex items-center gap-2">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: toCssColor(CATEGORY_HEX[category]) }}
                />
                {CATEGORY_LABELS[category]}
              </li>
            ))}
          </ul>
        </div>

        <div ref={footerHudRef} className="self-start">
          {selectedNode ? (
            <DetailCard
              node={selectedNode}
              isSuperseded={effectiveSupersededIds.has(selectedNode.id)}
              onClose={() => onSelectMemory(null)}
              onJumpToSourceNode={onJumpToSourceNode}
              onEditMemory={onEditMemory}
            />
          ) : (
            <p className="text-[var(--oa-text-ctl,14px)] text-[var(--oa-ink-3,#929299)]">
              拖拽旋转 · 滚轮缩放 · 点击节点查看详情
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
