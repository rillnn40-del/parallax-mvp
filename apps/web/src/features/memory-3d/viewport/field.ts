import {
  BufferAttribute,
  BufferGeometry,
  DynamicDrawUsage,
  LineSegments,
  Points,
} from "three";
import { approachArray } from "./animation.ts";
import {
  createFilamentMaterial,
  createParticleMaterial,
  type FilamentUniforms,
  type ParticleUniforms,
} from "./materials.ts";

/** Attribute source shared by the landing constellation and the memory graph. */
export interface SpatialFieldInput {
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
}

/** 1-hop topology used to emphasise the neighbourhood of the active node. */
export interface SpatialAdjacency {
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly alphas: Float32Array;
  readonly edgeAlphas: Float32Array;
  readonly neighbors: readonly (readonly number[])[];
  readonly nodeEdges: readonly (readonly number[])[];
}

export interface SpatialField {
  readonly particles: Points;
  readonly filaments: LineSegments;
  readonly particleUniforms: ParticleUniforms;
  readonly filamentUniforms: FilamentUniforms;
  readonly nodeAlphaTarget: Float32Array;
  readonly nodeFocusTarget: Float32Array;
  readonly edgeAlphaTarget: Float32Array;
  readonly edgeFocusTarget: Float32Array;
  /** Damps the live alpha/focus channels towards their targets; returns true while still moving. */
  animate(rate: number, deltaSeconds: number): boolean;
  dispose(): void;
}

/**
 * Builds the particle cloud and filament mesh of a spatial viewport. The
 * animated alpha/focus channels stay as plain arrays so they can be damped,
 * and GPU buffers are re-uploaded only while something is still moving.
 */
export function createSpatialField(
  input: SpatialFieldInput,
  depthNear: number,
  depthFar: number,
): SpatialField {
  const { nodeCount, edgeCount } = input;

  const particleGeometry = new BufferGeometry();
  particleGeometry.setAttribute(
    "position",
    new BufferAttribute(input.positions, 3),
  );
  particleGeometry.setAttribute("aColor", new BufferAttribute(input.colors, 3));
  particleGeometry.setAttribute("aSize", new BufferAttribute(input.sizes, 1));
  particleGeometry.setAttribute("aRing", new BufferAttribute(input.rings, 1));

  const nodeAlphaArray = new Float32Array(input.alphas);
  const nodeFocusArray = new Float32Array(nodeCount);
  const nodeAlpha = new BufferAttribute(nodeAlphaArray, 1);
  nodeAlpha.setUsage(DynamicDrawUsage);
  const nodeFocus = new BufferAttribute(nodeFocusArray, 1);
  nodeFocus.setUsage(DynamicDrawUsage);
  particleGeometry.setAttribute("aAlpha", nodeAlpha);
  particleGeometry.setAttribute("aFocus", nodeFocus);

  const particleMaterial = createParticleMaterial();
  particleMaterial.uniforms.uNear.value = depthNear;
  particleMaterial.uniforms.uFar.value = depthFar;

  const filamentGeometry = new BufferGeometry();
  filamentGeometry.setAttribute(
    "position",
    new BufferAttribute(input.edgePositions, 3),
  );
  filamentGeometry.setAttribute(
    "aColor",
    new BufferAttribute(input.edgeColors, 3),
  );

  const edgeVertexCount = edgeCount * 2;
  const edgeAlphaArray = new Float32Array(edgeVertexCount);
  const edgeFlowArray = new Float32Array(edgeVertexCount);
  for (let e = 0; e < edgeCount; e += 1) {
    const base = input.edgeAlphas[e] ?? 0;
    edgeAlphaArray[e * 2] = base;
    edgeAlphaArray[e * 2 + 1] = base;
    edgeFlowArray[e * 2] = 0;
    edgeFlowArray[e * 2 + 1] = 1;
  }
  const edgeFocusArray = new Float32Array(edgeVertexCount);
  const edgeAlpha = new BufferAttribute(edgeAlphaArray, 1);
  edgeAlpha.setUsage(DynamicDrawUsage);
  const edgeFocus = new BufferAttribute(edgeFocusArray, 1);
  edgeFocus.setUsage(DynamicDrawUsage);
  filamentGeometry.setAttribute("aAlpha", edgeAlpha);
  filamentGeometry.setAttribute("aFocus", edgeFocus);
  filamentGeometry.setAttribute("aFlow", new BufferAttribute(edgeFlowArray, 1));

  const filamentMaterial = createFilamentMaterial();
  filamentMaterial.uniforms.uNear.value = depthNear;
  filamentMaterial.uniforms.uFar.value = depthFar;

  const nodeAlphaTarget = new Float32Array(input.alphas);
  const nodeFocusTarget = new Float32Array(nodeCount);
  const edgeAlphaTarget = new Float32Array(edgeAlphaArray);
  const edgeFocusTarget = new Float32Array(edgeVertexCount);

  return {
    particles: new Points(particleGeometry, particleMaterial.material),
    filaments: new LineSegments(filamentGeometry, filamentMaterial.material),
    particleUniforms: particleMaterial.uniforms,
    filamentUniforms: filamentMaterial.uniforms,
    nodeAlphaTarget,
    nodeFocusTarget,
    edgeAlphaTarget,
    edgeFocusTarget,
    animate: (rate, deltaSeconds) => {
      const nodeAlphaRes = approachArray(
        nodeAlphaArray,
        nodeAlphaTarget,
        rate,
        deltaSeconds,
      );
      const nodeFocusRes = approachArray(
        nodeFocusArray,
        nodeFocusTarget,
        rate,
        deltaSeconds,
      );
      const edgeAlphaRes = approachArray(
        edgeAlphaArray,
        edgeAlphaTarget,
        rate,
        deltaSeconds,
      );
      const edgeFocusRes = approachArray(
        edgeFocusArray,
        edgeFocusTarget,
        rate,
        deltaSeconds,
      );

      if (nodeAlphaRes.changed || nodeFocusRes.changed) {
        nodeAlpha.needsUpdate = true;
        nodeFocus.needsUpdate = true;
      }
      if (edgeAlphaRes.changed || edgeFocusRes.changed) {
        edgeAlpha.needsUpdate = true;
        edgeFocus.needsUpdate = true;
      }
      return (
        nodeAlphaRes.moving ||
        nodeFocusRes.moving ||
        edgeAlphaRes.moving ||
        edgeFocusRes.moving
      );
    },
    dispose: () => {
      particleGeometry.dispose();
      particleMaterial.material.dispose();
      filamentGeometry.dispose();
      filamentMaterial.material.dispose();
    },
  };
}

/**
 * Retargets the emphasis channels: the active node and its 1-hop neighbours
 * stay lit, everything else is softly dimmed.
 */
export function setFocusTargets(
  field: SpatialField,
  adjacency: SpatialAdjacency,
  active: number,
): void {
  const { nodeCount, edgeCount, alphas, edgeAlphas, neighbors, nodeEdges } =
    adjacency;
  const linkedNodes = active >= 0 ? (neighbors[active] ?? []) : [];

  for (let i = 0; i < nodeCount; i += 1) {
    const base = alphas[i] ?? 0;
    if (active < 0) {
      field.nodeAlphaTarget[i] = base;
      field.nodeFocusTarget[i] = 0;
      continue;
    }
    if (i === active) {
      field.nodeAlphaTarget[i] = base;
      field.nodeFocusTarget[i] = 1;
      continue;
    }
    const linked = linkedNodes.includes(i);
    field.nodeAlphaTarget[i] = linked ? base : base * 0.36;
    field.nodeFocusTarget[i] = linked ? 0.4 : 0;
  }

  const linkedEdges = active >= 0 ? (nodeEdges[active] ?? []) : [];
  for (let e = 0; e < edgeCount; e += 1) {
    const base = edgeAlphas[e] ?? 0;
    const v0 = e * 2;
    const v1 = v0 + 1;
    if (active < 0) {
      field.edgeAlphaTarget[v0] = base;
      field.edgeAlphaTarget[v1] = base;
      field.edgeFocusTarget[v0] = 0;
      field.edgeFocusTarget[v1] = 0;
      continue;
    }
    const linked = linkedEdges.includes(e);
    const targetAlpha = linked ? Math.min(1, base * 2.1) : base * 0.42;
    const targetFocus = linked ? 1 : 0;
    field.edgeAlphaTarget[v0] = targetAlpha;
    field.edgeAlphaTarget[v1] = targetAlpha;
    field.edgeFocusTarget[v0] = targetFocus;
    field.edgeFocusTarget[v1] = targetFocus;
  }
}
