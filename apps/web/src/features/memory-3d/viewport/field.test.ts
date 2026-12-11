import type { MemoryGraphPayload } from "@parallax/shared";
import { describe, expect, it } from "vitest";
import {
  createLandingNebula,
  LANDING_PARTICLE_COUNT,
} from "../../landing-3d/landingNebula.ts";
import {
  PROJECTION_MODE_LABELS,
  createMemoryGraphGeometry,
  layoutProjectedLabels,
  resolveSupersededNodeIds,
  selectLabelIndices,
  summarizeMemoryGraphCounts,
} from "../memoryGraphGeometry.ts";
import { createMemoryDust, MEMORY_DUST_COUNT } from "../memoryDust.ts";
import { createSpatialField, setFocusTargets } from "./field.ts";

const SAMPLE_MEMORY_PAYLOAD: MemoryGraphPayload = {
  sessionId: "sess-test-1",
  projectionMode: "semantic-pca-3d",
  serverNowMs: 1_700_000_000_000,
  nodes: [
    {
      id: "m-1",
      sourceNodeId: "n-1",
      category: "episodic",
      content: "在旧天文台屋顶交换了怀表",
      salience: 0.92,
      isGlobal: false,
      createdAtMs: 1_700_000_000_000,
      position3d: [-0.6, 0.2, 0.1],
    },
    {
      id: "m-2",
      sourceNodeId: "n-2",
      category: "relationship",
      content: "对旅伴的警戒心显著下降",
      salience: 0.78,
      isGlobal: false,
      createdAtMs: 1_700_000_010_000,
      position3d: [0.4, 0.5, -0.2],
    },
    {
      id: "m-3",
      sourceNodeId: null,
      category: "fact",
      content: "北塔钟楼在午夜会停止报时",
      salience: 0.65,
      isGlobal: true,
      createdAtMs: 1_700_000_020_000,
      position3d: [0.1, -0.4, 0.7],
    },
  ],
  edges: [
    {
      id: "e-1",
      sourceMemoryId: "m-1",
      targetMemoryId: "m-2",
      relation: "引发",
      weight: 0.8,
    },
    {
      id: "e-2",
      sourceMemoryId: "m-2",
      targetMemoryId: "m-3",
      relation: "关联",
      weight: 0.5,
    },
  ],
};

describe("createSpatialField & setFocusTargets", () => {
  it("matches filament per-vertex attribute counts to LineSegments vertex count (2 per edge)", () => {
    const geometry = createMemoryGraphGeometry(SAMPLE_MEMORY_PAYLOAD);
    const field = createSpatialField(geometry, 3, 12);

    try {
      const posAttr = field.filaments.geometry.getAttribute("position");
      const colorAttr = field.filaments.geometry.getAttribute("aColor");
      const alphaAttr = field.filaments.geometry.getAttribute("aAlpha");
      const focusAttr = field.filaments.geometry.getAttribute("aFocus");
      const flowAttr = field.filaments.geometry.getAttribute("aFlow");

      expect(geometry.edgeCount).toBeGreaterThan(0);
      expect(posAttr.count).toBe(geometry.edgeCount * 2);
      expect(colorAttr.count).toBe(posAttr.count);
      expect(alphaAttr.count).toBe(posAttr.count);
      expect(focusAttr.count).toBe(posAttr.count);
      expect(flowAttr.count).toBe(posAttr.count);
      expect(flowAttr.getX(0)).toBe(0);
      expect(flowAttr.getX(1)).toBe(1);
    } finally {
      field.dispose();
    }
  });

  it("preserves full base edge alpha in idle state and emphasizes 1-hop edges when focused", () => {
    const geometry = createMemoryGraphGeometry(SAMPLE_MEMORY_PAYLOAD);
    const field = createSpatialField(geometry, 3, 12);

    try {
      const posAttr = field.filaments.geometry.getAttribute("position");
      const alphaAttr = field.filaments.geometry.getAttribute("aAlpha");
      const focusAttr = field.filaments.geometry.getAttribute("aFocus");

      expect(posAttr.count).toBe(4);
      expect(alphaAttr.count).toBe(4);
      expect(focusAttr.count).toBe(4);

      setFocusTargets(field, geometry, -1);
      expect(field.edgeAlphaTarget[0]).toBeCloseTo(
        geometry.edgeAlphas[0] ?? 0,
        5,
      );
      expect(field.edgeAlphaTarget[1]).toBeCloseTo(
        geometry.edgeAlphas[0] ?? 0,
        5,
      );
      expect(field.edgeAlphaTarget[2]).toBeCloseTo(
        geometry.edgeAlphas[1] ?? 0,
        5,
      );
      expect(field.edgeAlphaTarget[3]).toBeCloseTo(
        geometry.edgeAlphas[1] ?? 0,
        5,
      );
      expect(Array.from(field.edgeFocusTarget)).toEqual([0, 0, 0, 0]);

      setFocusTargets(field, geometry, 0);
      expect(field.edgeFocusTarget[0]).toBe(1);
      expect(field.edgeFocusTarget[1]).toBe(1);
      expect(field.edgeFocusTarget[2]).toBe(0);
      expect(field.edgeFocusTarget[3]).toBe(0);
      expect(field.edgeAlphaTarget[0]).toBeCloseTo(
        Math.min(1, (geometry.edgeAlphas[0] ?? 0) * 2.1),
        5,
      );
      expect(field.edgeAlphaTarget[1]).toBeCloseTo(
        field.edgeAlphaTarget[0] ?? 0,
        5,
      );
      expect(field.edgeAlphaTarget[2]).toBeCloseTo(
        (geometry.edgeAlphas[1] ?? 0) * 0.42,
        5,
      );
      expect(field.edgeAlphaTarget[3]).toBeCloseTo(
        field.edgeAlphaTarget[2] ?? 0,
        5,
      );

      field.animate(Number.POSITIVE_INFINITY, 0);
      expect(alphaAttr.getX(0)).toBeCloseTo(field.edgeAlphaTarget[0] ?? 0, 5);
      expect(alphaAttr.getX(1)).toBeCloseTo(field.edgeAlphaTarget[1] ?? 0, 5);
      expect(focusAttr.getX(0)).toBe(1);
      expect(focusAttr.getX(1)).toBe(1);
      expect(focusAttr.getX(2)).toBe(0);
      expect(focusAttr.getX(3)).toBe(0);
    } finally {
      field.dispose();
    }
  });

  it("prioritizes selected and hovered nodes and hard-caps HUD labels to <= 12", () => {
    const manyNodes: MemoryGraphPayload["nodes"] = Array.from(
      { length: 24 },
      (_, i) => ({
        id: `m-${String(i)}`,
        sourceNodeId: `n-${String(i)}`,
        category: "episodic" as const,
        content: `记忆条目 ${String(i)}`,
        salience: i / 24,
        isGlobal: false,
        createdAtMs: 1_700_000_000_000 + i,
        position3d: [0, 0, 0] as [number, number, number],
      }),
    );

    const selected = selectLabelIndices(manyNodes, 2, 5, 20);
    expect(selected.length).toBe(12);
    expect(selected[0]).toBe(2);
    expect(selected[1]).toBe(5);
    expect(new Set(selected).size).toBe(12);
  });
});

describe("Kepler GPU particle fields", () => {
  it("builds landing layers with strictly aligned per-vertex buffers", () => {
    const field = createLandingNebula();

    try {
      const geometry = field.points.geometry;
      const position = geometry.getAttribute("position");

      expect(field.count).toBe(LANDING_PARTICLE_COUNT);
      expect(field.count).toBeGreaterThanOrEqual(50_000);
      expect(field.count).toBeLessThanOrEqual(120_000);
      expect(position.count).toBe(field.count);
      for (const name of ["aOrbit", "aShape", "aExtra", "aSeed"]) {
        expect(geometry.getAttribute(name).count).toBe(field.count);
      }
      expect(geometry.getAttribute("aTint").count).toBe(field.count);
      expect(geometry.getAttribute("aLayer").count).toBe(field.count);
      expect(geometry.getAttribute("aLayer").itemSize).toBe(2);
      expect(field.points.frustumCulled).toBe(false);
    } finally {
      field.dispose();
    }
  });

  it("keeps the seven worldline rings and the disk on pure Keplerian orbits", () => {
    const field = createLandingNebula();

    try {
      const traits = field.points.geometry.getAttribute("aLayer");

      let ringParticles = 0;
      let driftingParticles = 0;
      let nucleusParticles = 0;
      for (let i = 0; i < traits.count; i += 1) {
        const retention = traits.getX(i);
        const drift = traits.getY(i);
        expect(retention).toBeGreaterThanOrEqual(0);
        expect(retention).toBeLessThanOrEqual(1);
        expect(drift).toBeGreaterThanOrEqual(0);
        if (drift > 0) {
          driftingParticles += 1;
        }
        if (retention === 0) {
          // The nucleus star cluster fully retreats on close-up so the
          // raymarched singularity owns the centre of the frame.
          nucleusParticles += 1;
        }
        if (Math.abs(retention - 0.68) < 1e-6) {
          expect(drift).toBe(0);
          ringParticles += 1;
        }
      }

      expect(ringParticles).toBe(7 * 5_200);
      expect(nucleusParticles).toBe(12_000);
      expect(driftingParticles).toBeGreaterThan(0);
      expect(driftingParticles).toBeLessThan(field.count);
    } finally {
      field.dispose();
    }
  });

  it("restores the far-field Keplerian vitality and luminous range", () => {
    const field = createLandingNebula();

    try {
      // A 0.9 Kepler constant with mild softening keeps the far rings surging;
      // anything lower flattens the differential rotation into a near standstill.
      expect(field.uniforms.uKepler.value).toBe(0.9);
      expect(field.uniforms.uSoftening.value).toBe(0.5);
    } finally {
      field.dispose();
    }
  });

  it("reuses cached CPU particle arrays across landing nebula creations with isolated GPU handles", () => {
    const first = createLandingNebula();
    const firstPositions = first.points.geometry.getAttribute("position").array;
    first.dispose();

    const second = createLandingNebula();
    try {
      expect(second.points.geometry.getAttribute("position").array).toBe(
        firstPositions,
      );
      expect(second.points.geometry).not.toBe(first.points.geometry);
      expect(second.points.material).not.toBe(first.points.material);
      expect(second.uniforms).not.toBe(first.uniforms);
      expect(second.count).toBe(LANDING_PARTICLE_COUNT);
    } finally {
      second.dispose();
    }
  });

  it("depth-tests the landing field against the event-horizon mask only", () => {
    const landing = createLandingNebula();

    try {
      const material = landing.points.material;
      if (Array.isArray(material)) {
        throw new Error("expected a single material");
      }
      expect(material.depthTest).toBe(true);
      expect(material.depthWrite).toBe(false);
    } finally {
      landing.dispose();
    }

    const dust = createMemoryDust();

    try {
      const material = dust.points.material;
      if (Array.isArray(material)) {
        throw new Error("expected a single material");
      }
      expect(material.depthTest).toBe(false);
    } finally {
      dust.dispose();
    }
  });

  it("disables focus-plane depth of field by default", () => {
    const dust = createMemoryDust();

    try {
      expect(dust.uniforms.uFocusDepth.value).toBe(0);
      expect(dust.uniforms.uFocusSpan.value).toBeGreaterThan(0);
    } finally {
      dust.dispose();
    }
  });

  it("exposes a near-plane proximity cavity that clears the lens", () => {
    const landing = createLandingNebula();

    try {
      // Nothing may render within 1.4 units of the camera plane, yet the
      // cavity stays tight enough not to hollow out the mid-field rings.
      expect(landing.uniforms.uNearFadeStart.value).toBeGreaterThanOrEqual(1.2);
      expect(landing.uniforms.uNearFadeEnd.value).toBeGreaterThan(
        landing.uniforms.uNearFadeStart.value,
      );
      expect(landing.uniforms.uNearFadeEnd.value).toBeLessThanOrEqual(3.6);
    } finally {
      landing.dispose();
    }

    const dust = createMemoryDust();

    try {
      // The memory cosmos camera sits 2.4-4.6 from the origin, so its veil
      // must only collapse right in front of the lens.
      expect(dust.uniforms.uNearFadeStart.value).toBeGreaterThan(0);
      expect(dust.uniforms.uNearFadeEnd.value).toBeLessThanOrEqual(1.8);
    } finally {
      dust.dispose();
    }
  });

  it("keeps the memory dust veil within the 8k-20k budget and rejects gap radii", () => {
    const field = createMemoryDust();

    try {
      const geometry = field.points.geometry;
      const orbits = geometry.getAttribute("aOrbit");

      expect(field.count).toBe(MEMORY_DUST_COUNT);
      expect(field.count).toBeGreaterThanOrEqual(8_000);
      expect(field.count).toBeLessThanOrEqual(20_000);
      expect(geometry.getAttribute("position").count).toBe(field.count);
      expect(geometry.getAttribute("aLayer").count).toBe(field.count);

      for (let i = 0; i < orbits.count; i += 1) {
        const radius = orbits.getX(i);
        expect(radius).toBeGreaterThan(0);
        expect(radius > 3.62 && radius < 3.86).toBe(false);
      }
    } finally {
      field.dispose();
    }
  });

  it("exposes one inactive ripple slot per supported shock front", () => {
    const field = createMemoryDust();

    try {
      const ripples = field.uniforms.uRipples.value;
      expect(ripples).toHaveLength(3);
      expect(ripples.every((ripple) => ripple.w === -1)).toBe(true);
    } finally {
      field.dispose();
    }
  });
});

describe("MVP-13 & MVP-14 — dual memory counts, superseded priority & 2D AABB label avoidance", () => {
  it("reports active vs superseded dual counts and natural Chinese projection labels without algorithm jargon", () => {
    expect(PROJECTION_MODE_LABELS["semantic-pca-3d"]).not.toContain("主成分");
    expect(PROJECTION_MODE_LABELS["topology-3d"]).not.toContain("拓扑");

    const payloadWithSupersede: MemoryGraphPayload = {
      ...SAMPLE_MEMORY_PAYLOAD,
      edges: [
        ...SAMPLE_MEMORY_PAYLOAD.edges,
        {
          id: "e-sup",
          sourceMemoryId: "m-2",
          targetMemoryId: "m-1",
          relation: "supersedes",
          weight: 0.95,
        },
      ],
    };

    const inferredIds = resolveSupersededNodeIds(payloadWithSupersede);
    expect(inferredIds.has("m-1")).toBe(true);
    expect(inferredIds.size).toBe(1);

    const dual = summarizeMemoryGraphCounts(payloadWithSupersede, inferredIds);
    expect(dual.activeCount).toBe(2);
    expect(dual.supersededCount).toBe(1);
    expect(dual.edgeCount).toBe(3);
    expect(dual.summaryText).toBe("2 条活跃 · 1 条历史替代 · 3 条关联");

    // Explicit superseded set stays accurate even when a phase filter drops the superseding source node/edge
    const filteredOnlyTarget: MemoryGraphPayload = {
      ...SAMPLE_MEMORY_PAYLOAD,
      nodes: [SAMPLE_MEMORY_PAYLOAD.nodes[0]!, SAMPLE_MEMORY_PAYLOAD.nodes[2]!],
      edges: [],
    };
    const explicit = summarizeMemoryGraphCounts(
      filteredOnlyTarget,
      new Set(["m-1"]),
    );
    expect(explicit.activeCount).toBe(1);
    expect(explicit.supersededCount).toBe(1);
    expect(explicit.summaryText).toBe("1 条活跃 · 1 条历史替代 · 0 条关联");

    // Zero superseded omits historical clause cleanly
    const clean = summarizeMemoryGraphCounts(SAMPLE_MEMORY_PAYLOAD, new Set());
    expect(clean.summaryText).toBe("3 条活跃 · 2 条关联");
  });

  it("prioritizes active nodes over superseded nodes in label selection and dims superseded particles while keeping exact buffer counts", () => {
    const supersededIds = new Set(["m-1"]); // m-1 has highest salience (0.92)
    const order = selectLabelIndices(
      SAMPLE_MEMORY_PAYLOAD.nodes,
      -1,
      -1,
      2,
      supersededIds,
    );
    expect(order).toEqual([1, 2]); // active m-2 (0.78) & m-3 (0.65) ahead of superseded m-1 (0.92)

    // Hovered or selected superseded node still takes top priority
    const focused = selectLabelIndices(
      SAMPLE_MEMORY_PAYLOAD.nodes,
      0,
      -1,
      2,
      supersededIds,
    );
    expect(focused[0]).toBe(0);

    const activeGeom = createMemoryGraphGeometry(SAMPLE_MEMORY_PAYLOAD);
    const supGeom = createMemoryGraphGeometry(
      {
        ...SAMPLE_MEMORY_PAYLOAD,
        edges: [
          ...SAMPLE_MEMORY_PAYLOAD.edges,
          {
            id: "e-sup",
            sourceMemoryId: "m-2",
            targetMemoryId: "m-1",
            relation: "supersedes",
            weight: 0.95,
          },
        ],
      },
      supersededIds,
    );
    expect(supGeom.alphas[0]!).toBeLessThan(activeGeom.alphas[0]!);
    expect(supGeom.sizes[0]!).toBeLessThan(activeGeom.sizes[0]!);
    expect(supGeom.edgePositions.length).toBe(supGeom.edgeCount * 6);
    expect(supGeom.edgeColors.length).toBe(supGeom.edgeCount * 6);
  });

  it("resolves 2D screen-space AABB label overlaps via 4-slot placement, hides excess collisions, respects HUD obstacles & hysteresis, and always reveals focused node", () => {
    const gapX = 8;
    const gapY = 6;
    const rectsOverlap = (
      a: { left: number; top: number; width: number; height: number },
      b: { left: number; top: number; width: number; height: number },
    ) =>
      !(
        a.left + a.width + gapX <= b.left ||
        b.left + b.width + gapX <= a.left ||
        a.top + a.height + gapY <= b.top ||
        b.top + b.height + gapY <= a.top
      );

    // 1) Repro of overlapping pair in screenshot (two stars only 4px apart)
    const pair = layoutProjectedLabels({
      candidates: [
        { id: "a", index: 0, x: 520, y: 360, width: 168, height: 26, depthZ: 0.2, isFocused: false },
        { id: "b", index: 1, x: 524, y: 363, width: 168, height: 26, depthZ: 0.25, isFocused: false },
      ],
      viewportWidth: 1280,
      viewportHeight: 720,
      maxVisible: 10,
      gapX,
      gapY,
    });
    expect(pair.filter((p) => p.visible)).toHaveLength(2);
    expect(pair[0]!.slot).toBe("right");
    expect(pair[1]!.slot).not.toBe("right");
    expect(
      rectsOverlap(
        { left: pair[0]!.x, top: pair[0]!.y, width: 168, height: 26 },
        { left: pair[1]!.x, top: pair[1]!.y, width: 168, height: 26 },
      ),
    ).toBe(false);

    // 2) Extreme dense cluster (8 labels at identical coordinates): zero pairwise overlap, remainder hidden
    const dense = layoutProjectedLabels({
      candidates: Array.from({ length: 8 }, (_, i) => ({
        id: `d-${String(i)}`,
        index: i,
        x: 640,
        y: 360,
        width: 160,
        height: 26,
        depthZ: 0.1 * i,
        isFocused: false,
      })),
      viewportWidth: 1280,
      viewportHeight: 720,
      maxVisible: 10,
      gapX,
      gapY,
    });
    const visibleDense = dense.filter((p) => p.visible);
    expect(visibleDense.length).toBeGreaterThanOrEqual(2);
    expect(visibleDense.length).toBeLessThanOrEqual(4);
    for (let i = 0; i < visibleDense.length; i += 1) {
      for (let j = i + 1; j < visibleDense.length; j += 1) {
        expect(
          rectsOverlap(
            { left: visibleDense[i]!.x, top: visibleDense[i]!.y, width: 160, height: 26 },
            { left: visibleDense[j]!.x, top: visibleDense[j]!.y, width: 160, height: 26 },
          ),
        ).toBe(false);
      }
    }

    // 3) Focused label stays visible even when listed last inside a tight cluster
    const focusedDense = layoutProjectedLabels({
      candidates: [
        { id: "n0", index: 0, x: 640, y: 360, width: 160, height: 26, depthZ: 0.1, isFocused: false },
        { id: "n1", index: 1, x: 640, y: 360, width: 160, height: 26, depthZ: 0.1, isFocused: false },
        { id: "n2", index: 2, x: 640, y: 360, width: 160, height: 26, depthZ: 0.1, isFocused: false },
        { id: "n3", index: 3, x: 640, y: 360, width: 160, height: 26, depthZ: 0.1, isFocused: false },
        { id: "focus", index: 4, x: 640, y: 360, width: 160, height: 26, depthZ: 0.5, isFocused: true },
      ],
      viewportWidth: 1280,
      viewportHeight: 720,
      maxVisible: 4,
      gapX,
      gapY,
    });
    expect(focusedDense.find((p) => p.id === "focus")?.visible).toBe(true);

    // 4) Avoids fixed HUD corner obstacle (top-left stats panel)
    const hudObstacle = { left: 16, top: 16, width: 280, height: 64 };
    const nearHud = layoutProjectedLabels({
      candidates: [
        { id: "hud-adj", index: 0, x: 40, y: 40, width: 150, height: 26, depthZ: 0.2, isFocused: false },
      ],
      viewportWidth: 1280,
      viewportHeight: 720,
      maxVisible: 10,
      reservedRects: [hudObstacle],
      gapX,
      gapY,
    });
    if (nearHud[0]!.visible) {
      expect(
        rectsOverlap(
          { left: nearHud[0]!.x, top: nearHud[0]!.y, width: 150, height: 26 },
          hudObstacle,
        ),
      ).toBe(false);
    } else {
      expect(nearHud[0]!.visible).toBe(false);
    }

    // 5) Hysteresis keeps preferredSlot when unobstructed
    const sticky = layoutProjectedLabels({
      candidates: [
        {
          id: "s",
          index: 0,
          x: 640,
          y: 360,
          width: 140,
          height: 26,
          depthZ: 0.2,
          isFocused: false,
          preferredSlot: "left",
        },
      ],
      viewportWidth: 1280,
      viewportHeight: 720,
      maxVisible: 10,
    });
    expect(sticky[0]!.visible).toBe(true);
    expect(sticky[0]!.slot).toBe("left");
  });
});
