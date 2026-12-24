import { Component, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { useReducedMotion } from "@/hooks/useReducedMotion";
import type {
  ProjectedCentroid,
  UniverseNeighborsResponse,
  UniverseSample,
} from "@/types/universe";

export interface CameraTargetRequest {
  position: [number, number, number];
  target: [number, number, number];
  nonce: number;
}

export interface RenderableSample {
  sample: UniverseSample;
  position: [number, number, number]; // uniformly scaled isotropic scene coords
  color: string;
  dimmed: boolean;
  isNeighbor: boolean;
  isSelected: boolean;
  isHovered: boolean;
}

interface UniverseCanvas3DProps {
  items: RenderableSample[];
  centroids: Array<ProjectedCentroid & { scenePos: [number, number, number] }>;
  showCentroids: boolean;
  showCentroidLines: boolean;
  showAxes: boolean;
  autoRotate: boolean;
  selectedGroupKey: string | null;
  getSampleGroup: (sample: UniverseSample) => string;
  neighbors: UniverseNeighborsResponse | null;
  showNeighborLines: boolean;
  selectedSampleId: string | null;
  hoveredSampleId: string | null;
  isDark: boolean;
  cameraRequest: CameraTargetRequest | null;
  onSelectSample: (sampleId: string | null) => void;
  onHoverSample: (sampleId: string | null) => void;
  onWebglLost: () => void;
}

const DEFAULT_CAMERA_POS: [number, number, number] = [3.4, 2.35, 3.75];

function SceneContent({
  items,
  centroids,
  showCentroids,
  showCentroidLines,
  showAxes,
  autoRotate,
  selectedGroupKey,
  getSampleGroup,
  neighbors,
  showNeighborLines,
  selectedSampleId,
  hoveredSampleId,
  isDark,
  cameraRequest,
  onSelectSample,
  onHoverSample,
}: Omit<UniverseCanvas3DProps, "onWebglLost">) {
  const { camera, gl, invalidate, scene } = useThree();
  const reducedMotion = useReducedMotion();
  const [tabVisible, setTabVisible] = useState(
    () => (typeof document === "undefined" ? true : !document.hidden),
  );

  const controlsRef = useRef<OrbitControls | null>(null);
  const instancedRef = useRef<THREE.InstancedMesh | null>(null);
  const animGoalRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);

  const currentColorsRef = useRef<Map<string, THREE.Color>>(new Map());
  const colorLerpActiveRef = useRef(false);

  // Reusable scratch objects (zero per-frame GC allocation)
  const dummy = useMemo(() => new THREE.Object3D(), []);
  const targetColorScratch = useMemo(() => new THREE.Color(), []);
  const bgColor = isDark ? "#16181C" : "#FAFBFD";
  const axisColor = isDark ? "#3B404A" : "#CFD5DF";
  const dimHex = isDark ? "#2A2E36" : "#DCE1E9";

  // Sync scene background cleanly with light/dark theme
  useEffect(() => {
    scene.background = new THREE.Color(bgColor);
    invalidate();
  }, [bgColor, invalidate, scene]);

  // Pause auto-rotate when browser tab is hidden
  useEffect(() => {
    const onVis = () => {
      setTabVisible(!document.hidden);
      if (!document.hidden) invalidate();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, [invalidate]);

  // Setup OrbitControls with full cleanup & immediate user-interaction override
  useEffect(() => {
    const controls = new OrbitControls(camera, gl.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.075;
    controls.enablePan = true;
    controls.enableZoom = true;
    controls.minDistance = 1.1;
    controls.maxDistance = 16.0;
    controls.autoRotateSpeed = 0.55;
    controlsRef.current = controls;

    const onStart = () => {
      animGoalRef.current = null;
    };
    const onChange = () => {
      invalidate();
    };
    controls.addEventListener("start", onStart);
    controls.addEventListener("change", onChange);

    return () => {
      controls.removeEventListener("start", onStart);
      controls.removeEventListener("change", onChange);
      controls.dispose();
      controlsRef.current = null;
    };
  }, [camera, gl.domElement, invalidate]);

  // Trigger smooth camera focus request
  useEffect(() => {
    if (!cameraRequest) return;
    const goalPos = new THREE.Vector3(...cameraRequest.position);
    const goalTarget = new THREE.Vector3(...cameraRequest.target);
    if (reducedMotion && controlsRef.current) {
      camera.position.copy(goalPos);
      controlsRef.current.target.copy(goalTarget);
      controlsRef.current.update();
      animGoalRef.current = null;
    } else {
      animGoalRef.current = { pos: goalPos, target: goalTarget };
    }
    invalidate();
  }, [camera, cameraRequest, invalidate, reducedMotion]);

  // Sync auto-rotation state
  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = Boolean(autoRotate && tabVisible && !reducedMotion);
      invalidate();
    }
  }, [autoRotate, invalidate, reducedMotion, tabVisible]);

  // Base instanced sphere geometry & material (explicitly disposed on unmount)
  const sphereGeo = useMemo(() => new THREE.SphereGeometry(1, 20, 14), []);
  const sphereMat = useMemo(
    () =>
      new THREE.MeshStandardMaterial({
        roughness: 0.30,
        metalness: 0.08,
      }),
    [],
  );
  const centroidGeo = useMemo(() => new THREE.OctahedronGeometry(0.11, 0), []);
  const haloGeo = useMemo(() => new THREE.SphereGeometry(1.55, 20, 14), []);

  useEffect(() => {
    return () => {
      sphereGeo.dispose();
      sphereMat.dispose();
      centroidGeo.dispose();
      haloGeo.dispose();
    };
  }, [centroidGeo, haloGeo, sphereGeo, sphereMat]);

  // Update transforms & trigger color lerp whenever items change
  useEffect(() => {
    const mesh = instancedRef.current;
    if (!mesh) return;
    mesh.count = items.length;

    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      const radius = item.isSelected
        ? 0.105
        : item.isHovered || item.isNeighbor
          ? 0.09
          : item.dimmed
            ? 0.048
            : 0.07;
      dummy.position.set(item.position[0], item.position[1], item.position[2]);
      dummy.scale.setScalar(radius);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);

      // Initialize color map smoothly
      const goalHex = item.dimmed && !item.isSelected && !item.isNeighbor ? dimHex : item.color;
      let curr = currentColorsRef.current.get(item.sample.sample_id);
      if (!curr) {
        curr = new THREE.Color(goalHex);
        currentColorsRef.current.set(item.sample.sample_id, curr);
      }
      mesh.setColorAt(i, curr);
    }

    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
    colorLerpActiveRef.current = true;
    invalidate();
  }, [dimHex, dummy, invalidate, items]);

  // On-demand animation step: stops cleanly once settled & autoRotate off
  useFrame((_, delta) => {
    const dt = Math.min(0.05, delta);
    let keepRendering = false;

    if (controlsRef.current) {
      if (animGoalRef.current) {
        const t = reducedMotion ? 1 : Math.min(1, dt * 6.5);
        camera.position.lerp(animGoalRef.current.pos, t);
        controlsRef.current.target.lerp(animGoalRef.current.target, t);
        if (
          camera.position.distanceTo(animGoalRef.current.pos) < 0.015 &&
          controlsRef.current.target.distanceTo(animGoalRef.current.target) < 0.015
        ) {
          camera.position.copy(animGoalRef.current.pos);
          controlsRef.current.target.copy(animGoalRef.current.target);
          animGoalRef.current = null;
        } else {
          keepRendering = true;
        }
      }
      if (controlsRef.current.autoRotate) {
        keepRendering = true;
      }
      if (controlsRef.current.update()) {
        keepRendering = true;
      }
    }

    if (colorLerpActiveRef.current && instancedRef.current) {
      const mesh = instancedRef.current;
      let maxDiff = 0;
      const lerpAlpha = reducedMotion ? 1 : Math.min(1, dt * 9.0);
      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        const goalHex = item.dimmed && !item.isSelected && !item.isNeighbor ? dimHex : item.color;
        targetColorScratch.set(goalHex);
        const curr = currentColorsRef.current.get(item.sample.sample_id);
        if (curr) {
          curr.lerp(targetColorScratch, lerpAlpha);
          const diff =
            Math.abs(curr.r - targetColorScratch.r) +
            Math.abs(curr.g - targetColorScratch.g) +
            Math.abs(curr.b - targetColorScratch.b);
          if (diff > maxDiff) maxDiff = diff;
          mesh.setColorAt(i, curr);
        }
      }
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      if (maxDiff > 0.004) {
        keepRendering = true;
      } else {
        colorLerpActiveRef.current = false;
      }
    }

    if (keepRendering) invalidate();
  });

  // Lookup map by sample_id for drawing line segments cleanly
  const itemById = useMemo(() => {
    const map = new Map<string, RenderableSample>();
    for (const item of items) map.set(item.sample.sample_id, item);
    return map;
  }, [items]);

  // Subtle nearest-neighbour line geometry (only when requested)
  const neighborLineGeo = useMemo(() => {
    if (!showNeighborLines || !neighbors || !selectedSampleId) return null;
    const origin = itemById.get(selectedSampleId);
    if (!origin) return null;
    const pts: number[] = [];
    for (const nb of neighbors.neighbors) {
      const dest = itemById.get(nb.sample_id);
      if (!dest) continue;
      pts.push(...origin.position, ...dest.position);
    }
    if (pts.length === 0) return null;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    return geo;
  }, [itemById, neighbors, selectedSampleId, showNeighborLines]);

  // Optional subtle centroid-to-sample lines (only when a group is selected)
  const centroidLineGeo = useMemo(() => {
    if (!showCentroids || !showCentroidLines || !selectedGroupKey) return null;
    const cent = centroids.find((c) => c.key === selectedGroupKey);
    if (!cent) return null;
    const pts: number[] = [];
    for (const item of items) {
      if (getSampleGroup(item.sample) === selectedGroupKey) {
        pts.push(...cent.scenePos, ...item.position);
      }
    }
    if (pts.length === 0) return null;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    return geo;
  }, [centroids, getSampleGroup, items, selectedGroupKey, showCentroidLines, showCentroids]);

  // Subtle optional coordinate axes geometry
  const axesGeo = useMemo(() => {
    if (!showAxes) return null;
    const len = 3.0;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(
        [-len, 0, 0, len, 0, 0, 0, -len, 0, 0, len, 0, 0, 0, -len, 0, 0, len],
        3,
      ),
    );
    return geo;
  }, [showAxes]);

  useEffect(() => {
    return () => {
      neighborLineGeo?.dispose();
      centroidLineGeo?.dispose();
      axesGeo?.dispose();
    };
  }, [axesGeo, centroidLineGeo, neighborLineGeo]);

  const selectedItem = selectedSampleId ? itemById.get(selectedSampleId) ?? null : null;
  const hoveredItem = hoveredSampleId ? itemById.get(hoveredSampleId) ?? null : null;

  const handlePointerMove = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    const id = e.instanceId !== undefined ? items[e.instanceId]?.sample.sample_id ?? null : null;
    if (id !== hoveredSampleId) {
      onHoverSample(id);
      gl.domElement.style.cursor = id ? "pointer" : "grab";
    }
  };

  const handleClick = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation();
    const id = e.instanceId !== undefined ? items[e.instanceId]?.sample.sample_id ?? null : null;
    onSelectSample(id);
  };

  return (
    <>
      <hemisphereLight args={[isDark ? "#E6EDFF" : "#FFFFFF", isDark ? "#282D38" : "#DCE3EE", isDark ? 1.15 : 1.08]} />
      <directionalLight position={[6, 8, 6]} intensity={isDark ? 0.95 : 0.7} color="#FFFFFF" />
      <directionalLight position={[-6, -3, -5]} intensity={isDark ? 0.45 : 0.3} color={isDark ? "#A6BEFF" : "#CBD7F0"} />

      {/* Subtle optional coordinate axes */}
      {axesGeo && (
        <lineSegments geometry={axesGeo}>
          <lineBasicMaterial color={axisColor} transparent opacity={0.7} />
        </lineSegments>
      )}

      {/* Optional nearest-neighbor connecting lines */}
      {neighborLineGeo && (
        <lineSegments geometry={neighborLineGeo}>
          <lineBasicMaterial
            color={isDark ? "#8FAEFF" : "#2859D9"}
            transparent
            opacity={0.55}
          />
        </lineSegments>
      )}

      {/* Optional centroid-to-member lines (only when a group is focused) */}
      {centroidLineGeo && (
        <lineSegments geometry={centroidLineGeo}>
          <lineBasicMaterial
            color={isDark ? "#9CA3AF" : "#626873"}
            transparent
            opacity={0.22}
          />
        </lineSegments>
      )}

      {/* Single-draw-call instanced facial sample spheres */}
      <instancedMesh
        ref={instancedRef}
        args={[sphereGeo, sphereMat, Math.max(1, items.length)]}
        onPointerMove={handlePointerMove}
        onPointerOut={() => {
          onHoverSample(null);
          gl.domElement.style.cursor = "grab";
        }}
        onClick={handleClick}
      />

      {/* Selection halo (non-color cue) */}
      {selectedItem && (
        <mesh position={selectedItem.position} geometry={haloGeo} scale={0.095}>
          <meshBasicMaterial
            color={isDark ? "#FFFFFF" : "#191B1F"}
            transparent
            opacity={0.22}
            depthWrite={false}
          />
        </mesh>
      )}

      {/* Hover halo */}
      {hoveredItem && hoveredItem.sample.sample_id !== selectedSampleId && (
        <mesh position={hoveredItem.position} geometry={haloGeo} scale={0.082}>
          <meshBasicMaterial
            color={hoveredItem.color}
            transparent
            opacity={0.28}
            depthWrite={false}
          />
        </mesh>
      )}

      {/* Optional projected centroids (octahedral markers) */}
      {showCentroids &&
        centroids.map((c) => {
          const isFocused = selectedGroupKey === c.key;
          return (
            <group key={c.key} position={c.scenePos}>
              <mesh geometry={centroidGeo} scale={isFocused ? 1.25 : 0.95}>
                <meshStandardMaterial
                  color={c.color}
                  roughness={0.28}
                  metalness={0.18}
                />
              </mesh>
              <mesh geometry={centroidGeo} scale={isFocused ? 1.5 : 1.18}>
                <meshBasicMaterial
                  color={isDark ? "#F5F6F8" : "#191B1F"}
                  wireframe
                  transparent
                  opacity={isFocused ? 0.6 : 0.3}
                />
              </mesh>
            </group>
          );
        })}
    </>
  );
}

class UniverseErrorBoundary extends Component<
  { children: ReactNode; onError: () => void },
  { hasError: boolean }
> {
  constructor(props: { children: ReactNode; onError: () => void }) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  componentDidCatch(): void {
    this.props.onError();
  }

  render() {
    if (this.state.hasError) return null;
    return this.props.children;
  }
}

export default function UniverseCanvas3D(props: UniverseCanvas3DProps) {
  const { onWebglLost, onSelectSample } = props;

  return (
    <UniverseErrorBoundary onError={onWebglLost}>
      <Canvas
        frameloop="demand"
        camera={{ position: DEFAULT_CAMERA_POS, fov: 38, near: 0.1, far: 100 }}
        dpr={[1, 1.75]}
        gl={{
          antialias: true,
          powerPreference: "default",
          alpha: false,
        }}
        onPointerMissed={() => onSelectSample(null)}
        onCreated={({ gl }) => {
          gl.domElement.style.cursor = "grab";
          gl.domElement.addEventListener(
            "webglcontextlost",
            (event) => {
              event.preventDefault();
              onWebglLost();
            },
            { passive: false },
          );
        }}
        className="h-full w-full"
      >
        <SceneContent {...props} />
      </Canvas>
    </UniverseErrorBoundary>
  );
}
