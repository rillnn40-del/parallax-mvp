import { OrbitControls } from "@react-three/drei/core/OrbitControls";
import { useFrame, useThree } from "@react-three/fiber";
import type { MemoryGraphPayload } from "@parallax/shared";
import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type ComponentRef,
  type RefObject,
} from "react";
import { PerspectiveCamera, Vector3 } from "three";
import {
  type LabelAnchorSlot,
  type LabelRect,
  type ProjectedLabelCandidate,
  createMemoryGraphGeometry,
  layoutProjectedLabels,
} from "./memoryGraphGeometry.ts";
import { createMemoryDust } from "./memoryDust.ts";
import { dampFactor, smoothstep } from "./viewport/animation.ts";
import { createSpatialField, setFocusTargets } from "./viewport/field.ts";
import { pickNearestIndex } from "./viewport/pickNearest.ts";
import { Reticle } from "./viewport/Reticle.tsx";
import { ViewportCanvas } from "./viewport/ViewportCanvas.tsx";

export interface MemoryCosmosSceneProps {
  readonly payload: MemoryGraphPayload;
  readonly supersededIds?: ReadonlySet<string>;
  readonly selectedMemoryId: string | null;
  readonly onSelectMemory: (memoryId: string | null) => void;
  readonly onHoverMemory: (memoryId: string | null) => void;
  readonly labelIndices: readonly number[];
  readonly labelElements: RefObject<Map<string, HTMLButtonElement>>;
  readonly hudObstaclesRef?: RefObject<readonly LabelRect[]>;
  readonly reducedMotion: boolean;
  readonly onContextLost: () => void;
}

const CAMERA = {
  fov: 40,
  near: 0.1,
  far: 40,
  position: [0, 0.55, 4.6],
} as const;

const DEPTH_NEAR = 3;
const DEPTH_FAR = 12;
const DUST_ZOOM_NEAR = 2.4;
const DUST_ZOOM_FAR = 7.5;
const DUST_CLOSE_FULL = 1.9;
const DUST_CLOSE_START = 3.4;
const NARROW_VIEWPORT_PX = 420;
const NARROW_MAX_LABELS = 6;
const DESKTOP_MAX_LABELS = 10;
const DEFAULT_LABEL_WIDTH_PX = 128;
const DEFAULT_LABEL_HEIGHT_PX = 26;
const PICK_RADIUS_PX = 22;
const CLICK_TOLERANCE_PX = 5;
const FOCUS_RATE = 8;
const SNAP_RATE = Number.POSITIVE_INFINITY;
const FOCUS_DISTANCE_MIN = 2.4;
const FOCUS_DISTANCE_MAX = 4.2;

const OVERVIEW_TARGET = new Vector3(0, 0, 0);
const OVERVIEW_POSITION = new Vector3(
  CAMERA.position[0],
  CAMERA.position[1],
  CAMERA.position[2],
);
const scratchDirection = new Vector3();
const scratchProject = new Vector3();

interface CosmosFieldProps {
  readonly payload: MemoryGraphPayload;
  readonly supersededIds?: ReadonlySet<string>;
  readonly selectedMemoryId: string | null;
  readonly onSelectMemory: (memoryId: string | null) => void;
  readonly onHoverMemory: (memoryId: string | null) => void;
  readonly labelIndices: readonly number[];
  readonly labelElements: RefObject<Map<string, HTMLButtonElement>>;
  readonly hudObstaclesRef?: RefObject<readonly LabelRect[]>;
  readonly reducedMotion: boolean;
}

function CosmosField({
  payload,
  supersededIds,
  selectedMemoryId,
  onSelectMemory,
  onHoverMemory,
  labelIndices,
  labelElements,
  hudObstaclesRef,
  reducedMotion,
}: CosmosFieldProps) {
  const gl = useThree((state) => state.gl);
  const camera = useThree((state) => state.camera);
  const size = useThree((state) => state.size);
  const invalidate = useThree((state) => state.invalidate);
  const controlsRef = useRef<ComponentRef<typeof OrbitControls> | null>(null);
  const labelSizesRef = useRef<
    Map<string, { readonly width: number; readonly height: number }>
  >(new Map());
  const lastSlotRef = useRef<Map<string, LabelAnchorSlot>>(new Map());

  const geometry = useMemo(
    () => createMemoryGraphGeometry(payload, supersededIds),
    [payload, supersededIds],
  );
  const field = useMemo(
    () => createSpatialField(geometry, DEPTH_NEAR, DEPTH_FAR),
    [geometry],
  );
  const dust = useMemo(() => createMemoryDust(), []);
  const phase = useRef(0);

  useEffect(
    () => () => {
      field.dispose();
      dust.dispose();
    },
    [field, dust],
  );

  const [hoverIndex, setHoverIndex] = useState(-1);
  const hoverRef = useRef(-1);
  const pointerNdc = useRef({ x: 0, y: 0, inside: false });
  const focusGoal = useRef({
    active: false,
    target: new Vector3(),
    distance: 3.2,
  });
  const resetGoal = useRef({ active: false });
  const wasSelectedRef = useRef(false);

  const selectedIndex = geometry.indexById.get(selectedMemoryId ?? "") ?? -1;
  const activeIndex = hoverIndex >= 0 ? hoverIndex : selectedIndex;

  useEffect(() => {
    const hoveredNode = hoverIndex >= 0 ? payload.nodes[hoverIndex] : undefined;
    onHoverMemory(hoveredNode ? hoveredNode.id : null);
  }, [hoverIndex, payload, onHoverMemory]);

  // Batch-measure projected label capsules outside useFrame to prevent layout thrashing.
  useEffect(() => {
    const nextSizes = new Map<
      string,
      { readonly width: number; readonly height: number }
    >();
    const activeIds = new Set<string>();
    const elements = labelElements.current;
    for (const nodeIndex of labelIndices) {
      const node = payload.nodes[nodeIndex];
      if (!node) {
        continue;
      }
      activeIds.add(node.id);
      const button = elements.get(node.id);
      if (button) {
        nextSizes.set(node.id, {
          width: button.offsetWidth || DEFAULT_LABEL_WIDTH_PX,
          height: button.offsetHeight || DEFAULT_LABEL_HEIGHT_PX,
        });
      }
    }
    labelSizesRef.current = nextSizes;
    for (const id of Array.from(lastSlotRef.current.keys())) {
      if (!activeIds.has(id)) {
        lastSlotRef.current.delete(id);
      }
    }
    invalidate();
  }, [labelIndices, payload, labelElements, size.width, size.height, invalidate]);

  useEffect(() => {
    const element = gl.domElement;
    let downX = 0;
    let downY = 0;
    let tracking = false;

    const handleMove = (event: PointerEvent) => {
      const rect = element.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) {
        return;
      }
      pointerNdc.current = {
        x: ((event.clientX - rect.left) / rect.width) * 2 - 1,
        y: -(((event.clientY - rect.top) / rect.height) * 2 - 1),
        inside: true,
      };
      invalidate();
    };
    const handleLeave = () => {
      pointerNdc.current = { x: 0, y: 0, inside: false };
      invalidate();
    };
    const handleDown = (event: PointerEvent) => {
      downX = event.clientX;
      downY = event.clientY;
      tracking = true;
    };
    const handleUp = (event: PointerEvent) => {
      if (!tracking) {
        return;
      }
      tracking = false;
      if (
        Math.hypot(event.clientX - downX, event.clientY - downY) >
        CLICK_TOLERANCE_PX
      ) {
        return;
      }
      const rect = element.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) {
        return;
      }
      const picked = pickNearestIndex(
        field.particles,
        geometry.positions,
        geometry.nodeCount,
        camera,
        size.width,
        size.height,
        ((event.clientX - rect.left) / rect.width) * 2 - 1,
        -(((event.clientY - rect.top) / rect.height) * 2 - 1),
        PICK_RADIUS_PX,
      );
      const node = picked >= 0 ? payload.nodes[picked] : undefined;
      if (node) {
        onSelectMemory(node.id === selectedMemoryId ? null : node.id);
      } else if (selectedMemoryId !== null) {
        onSelectMemory(null);
      }
    };

    element.addEventListener("pointermove", handleMove);
    element.addEventListener("pointerleave", handleLeave);
    element.addEventListener("pointerdown", handleDown);
    element.addEventListener("pointerup", handleUp);
    return () => {
      element.removeEventListener("pointermove", handleMove);
      element.removeEventListener("pointerleave", handleLeave);
      element.removeEventListener("pointerdown", handleDown);
      element.removeEventListener("pointerup", handleUp);
    };
  }, [
    gl,
    camera,
    size,
    field,
    geometry,
    payload,
    selectedMemoryId,
    onSelectMemory,
    invalidate,
  ]);

  useEffect(() => {
    setFocusTargets(field, geometry, activeIndex);
    invalidate();
  }, [activeIndex, geometry, field, invalidate]);

  useEffect(() => {
    if (selectedIndex < 0) {
      focusGoal.current.active = false;
      if (wasSelectedRef.current) {
        wasSelectedRef.current = false;
        resetGoal.current.active = true;
        invalidate();
      }
      return;
    }
    wasSelectedRef.current = true;
    resetGoal.current.active = false;
    const offset = selectedIndex * 3;
    focusGoal.current.target.set(
      geometry.positions[offset] ?? 0,
      geometry.positions[offset + 1] ?? 0,
      geometry.positions[offset + 2] ?? 0,
    );
    const controls = controlsRef.current;
    const currentDistance = controls
      ? camera.position.distanceTo(controls.target)
      : 3.2;
    focusGoal.current.distance = Math.min(
      FOCUS_DISTANCE_MAX,
      Math.max(FOCUS_DISTANCE_MIN, currentDistance * 0.78),
    );
    focusGoal.current.active = true;
    invalidate();
  }, [selectedIndex, geometry, camera, invalidate]);

  useFrame((state, delta) => {
    const activeCamera = state.camera;
    if (!(activeCamera instanceof PerspectiveCamera)) {
      return;
    }

    if (!reducedMotion) {
      phase.current += Math.min(delta, 0.1);
    }

    const fovRadians = (activeCamera.fov * Math.PI) / 180;
    const pointScale =
      (state.size.height * state.viewport.dpr) /
      (2 * Math.tan(fovRadians / 2));
    field.particleUniforms.uScale.value = pointScale;
    field.particleUniforms.uTime.value = phase.current;
    field.filamentUniforms.uTime.value = phase.current;

    const cameraDistance = activeCamera.position.length();
    dust.uniforms.uScale.value = pointScale;
    dust.uniforms.uTime.value = phase.current;
    dust.uniforms.uZoom.value =
      1 - smoothstep(DUST_ZOOM_NEAR, DUST_ZOOM_FAR, cameraDistance);
    dust.uniforms.uClose.value =
      1 - smoothstep(DUST_CLOSE_FULL, DUST_CLOSE_START, cameraDistance);

    const controls = controlsRef.current;
    if (controls && focusGoal.current.active) {
      const factor = reducedMotion ? 1 : dampFactor(4.5, delta);
      controls.target.lerp(focusGoal.current.target, factor);
      scratchDirection.copy(activeCamera.position).sub(controls.target);
      const currentDistance = scratchDirection.length() || 1;
      const nextDistance =
        currentDistance +
        (focusGoal.current.distance - currentDistance) * factor;
      scratchDirection.multiplyScalar(nextDistance / currentDistance);
      activeCamera.position.copy(controls.target).add(scratchDirection);

      const settled =
        controls.target.distanceTo(focusGoal.current.target) < 0.01 &&
        Math.abs(nextDistance - focusGoal.current.distance) < 0.01;
      if (settled) {
        focusGoal.current.active = false;
      } else if (reducedMotion) {
        invalidate();
      }
    } else if (controls && resetGoal.current.active) {
      const factor = reducedMotion ? 1 : dampFactor(4.5, delta);
      controls.target.lerp(OVERVIEW_TARGET, factor);
      activeCamera.position.lerp(OVERVIEW_POSITION, factor);
      const settled =
        controls.target.distanceTo(OVERVIEW_TARGET) < 0.01 &&
        activeCamera.position.distanceTo(OVERVIEW_POSITION) < 0.01;
      if (settled) {
        controls.target.copy(OVERVIEW_TARGET);
        activeCamera.position.copy(OVERVIEW_POSITION);
        resetGoal.current.active = false;
      } else if (reducedMotion) {
        invalidate();
      }
    }

    if (pointerNdc.current.inside) {
      const picked = pickNearestIndex(
        field.particles,
        geometry.positions,
        geometry.nodeCount,
        activeCamera,
        state.size.width,
        state.size.height,
        pointerNdc.current.x,
        pointerNdc.current.y,
        PICK_RADIUS_PX,
      );
      if (picked !== hoverRef.current) {
        hoverRef.current = picked;
        setHoverIndex(picked);
      }
    } else if (hoverRef.current !== -1) {
      hoverRef.current = -1;
      setHoverIndex(-1);
    }

    if (
      field.animate(reducedMotion ? SNAP_RATE : FOCUS_RATE, delta) &&
      reducedMotion
    ) {
      invalidate();
    }

    const elements = labelElements.current;
    // Measure any newly mounted button strictly BEFORE style writes (zero layout thrashing).
    for (const nodeIndex of labelIndices) {
      const node = payload.nodes[nodeIndex];
      if (!node || labelSizesRef.current.has(node.id)) {
        continue;
      }
      const button = elements.get(node.id);
      if (button && button.offsetWidth > 0) {
        labelSizesRef.current.set(node.id, {
          width: button.offsetWidth,
          height: button.offsetHeight || DEFAULT_LABEL_HEIGHT_PX,
        });
      }
    }
    const isNarrow = state.size.width < NARROW_VIEWPORT_PX;
    const visibleBudget = isNarrow ? NARROW_MAX_LABELS : DESKTOP_MAX_LABELS;
    const candidates: ProjectedLabelCandidate[] = [];
    const buttonById = new Map<string, HTMLButtonElement>();
    const hideButton = (button: HTMLButtonElement) => {
      button.style.opacity = "0";
      button.style.pointerEvents = "none";
      button.setAttribute("aria-hidden", "true");
      button.tabIndex = -1;
    };

    for (let rank = 0; rank < labelIndices.length; rank += 1) {
      const nodeIndex = labelIndices[rank];
      if (nodeIndex === undefined) {
        continue;
      }
      const node = payload.nodes[nodeIndex];
      const button = node ? elements.get(node.id) : undefined;
      if (!node || !button) {
        continue;
      }
      buttonById.set(node.id, button);

      const offset = nodeIndex * 3;
      scratchProject
        .set(
          geometry.positions[offset] ?? 0,
          geometry.positions[offset + 1] ?? 0,
          geometry.positions[offset + 2] ?? 0,
        )
        .applyMatrix4(field.particles.matrixWorld)
        .project(activeCamera);

      const inFrustum =
        scratchProject.z >= -1 &&
        scratchProject.z <= 1 &&
        scratchProject.x >= -1.02 &&
        scratchProject.x <= 1.02 &&
        scratchProject.y >= -1.02 &&
        scratchProject.y <= 1.02;

      if (!inFrustum) {
        hideButton(button);
        lastSlotRef.current.delete(node.id);
        continue;
      }

      const rawX = (scratchProject.x * 0.5 + 0.5) * state.size.width;
      const rawY = (1 - (scratchProject.y * 0.5 + 0.5)) * state.size.height;
      const measured = labelSizesRef.current.get(node.id);
      candidates.push({
        id: node.id,
        index: nodeIndex,
        x: rawX,
        y: rawY,
        width: measured?.width ?? DEFAULT_LABEL_WIDTH_PX,
        height: measured?.height ?? DEFAULT_LABEL_HEIGHT_PX,
        depthZ: scratchProject.z,
        isFocused: nodeIndex === activeIndex,
        preferredSlot: lastSlotRef.current.get(node.id),
      });
    }

    const placedLabels = layoutProjectedLabels({
      candidates,
      viewportWidth: state.size.width,
      viewportHeight: state.size.height,
      maxVisible: visibleBudget,
      reservedRects: hudObstaclesRef?.current,
    });

    for (const placed of placedLabels) {
      const button = buttonById.get(placed.id);
      if (!button) {
        continue;
      }
      if (!placed.visible) {
        hideButton(button);
        continue;
      }
      lastSlotRef.current.set(placed.id, placed.slot);
      const isFocused = placed.index === activeIndex;
      const isSuperseded = supersededIds?.has(placed.id) === true;
      button.style.transform = `translate3d(${placed.x.toFixed(1)}px, ${placed.y.toFixed(1)}px, 0)`;
      button.style.opacity = isFocused
        ? "1"
        : activeIndex >= 0
          ? isSuperseded
            ? "0.28"
            : "0.42"
          : isSuperseded
            ? "0.56"
            : "0.86";
      button.style.pointerEvents = "auto";
      button.removeAttribute("aria-hidden");
      button.tabIndex = 0;
    }
  });

  const reticlePosition =
    activeIndex >= 0
      ? ([
          geometry.positions[activeIndex * 3] ?? 0,
          geometry.positions[activeIndex * 3 + 1] ?? 0,
          geometry.positions[activeIndex * 3 + 2] ?? 0,
        ] as const)
      : null;

  const reticleRadius =
    activeIndex >= 0
      ? 0.1 + (geometry.sizes[activeIndex] ?? 0.1) * 1.7
      : 0.2;

  return (
    <>
      <primitive object={dust.points} />
      <primitive object={field.filaments} />
      <primitive object={field.particles} />
      <Reticle
        position={reticlePosition}
        radius={reticleRadius}
        reducedMotion={reducedMotion}
      />
      <OrbitControls
        ref={controlsRef}
        makeDefault
        enableDamping
        dampingFactor={0.08}
        enablePan={false}
        minDistance={1.8}
        maxDistance={7.5}
        rotateSpeed={0.55}
        zoomSpeed={0.65}
        autoRotate={!reducedMotion && selectedIndex < 0}
        autoRotateSpeed={0.35}
        onStart={() => {
          focusGoal.current.active = false;
          resetGoal.current.active = false;
        }}
      />
    </>
  );
}

export function MemoryCosmosScene({
  payload,
  supersededIds,
  selectedMemoryId,
  onSelectMemory,
  onHoverMemory,
  labelIndices,
  labelElements,
  hudObstaclesRef,
  reducedMotion,
  onContextLost,
}: MemoryCosmosSceneProps) {
  return (
    <ViewportCanvas
      camera={CAMERA}
      continuous={!reducedMotion}
      onContextLost={onContextLost}
      ariaLabel="长期记忆三维星图"
    >
      <CosmosField
        payload={payload}
        supersededIds={supersededIds}
        selectedMemoryId={selectedMemoryId}
        onSelectMemory={onSelectMemory}
        onHoverMemory={onHoverMemory}
        labelIndices={labelIndices}
        labelElements={labelElements}
        hudObstaclesRef={hudObstaclesRef}
        reducedMotion={reducedMotion}
      />
    </ViewportCanvas>
  );
}
