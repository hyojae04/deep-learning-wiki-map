import { memo, useEffect, useMemo, useRef } from 'react';
import * as d3 from 'd3';
import { type Wiki, type WikiNode } from '../lib/data';
import { findBest, type ViewProps } from './types';
import type { WikiLayoutMode } from './WikiGraph';

type Node3D = WikiNode & { x: number; y: number; z: number; r: number };
type Edge3D = { source: Node3D; target: Node3D; score?: number };
type Layout3D = { nodes: Node3D[]; edges: Edge3D[]; nbr: Map<string, Set<string>>; top: Set<string>; bound: number };

const baseRadius = (d: WikiNode) => (d.kind === 'concepts' ? 5.2 : 3.6) + Math.sqrt(d.degree) * 1.6;

/** 3D 피보나치 구면 과목 군집 또는 실제 384D→3D t-SNE 임베딩 배치 + 3D 반발 간격 보정 */
function computeLayout3D(wiki: Wiki, mode: WikiLayoutMode): Layout3D {
  const hasEmb3d = wiki.nodes.some(n => Array.isArray(n.embPos3d) && n.embPos3d.length === 3);
  const hasEmb2d = wiki.nodes.some(n => Array.isArray(n.embPos) && n.embPos.length === 2);
  const useEmb = mode === 'embedding' && (hasEmb3d || hasEmb2d);

  let nodes: Node3D[];
  if (useEmb) {
    nodes = wiki.nodes.map((d, idx) => {
      if (Array.isArray(d.embPos3d) && d.embPos3d.length === 3) {
        return { ...d, x: d.embPos3d[0], y: d.embPos3d[1], z: d.embPos3d[2], r: baseRadius(d) };
      }
      const x = (d.embPos?.[0] ?? 0) * 0.8;
      const y = (d.embPos?.[1] ?? 0) * 0.8;
      const z = Math.sin(idx * 1.6180339) * 320;
      return { ...d, x, y, z, r: baseRadius(d) };
    });
  } else {
    const rng = d3.randomLcg(20261201);
    const nSubj = Math.max(1, wiki.subjects.length);
    const R = 420;
    const anchor = new Map<string, [number, number, number]>();
    wiki.subjects.forEach((s, i) => {
      const phi = Math.acos(1 - (2 * (i + 0.5)) / nSubj);
      const theta = Math.PI * (1 + Math.sqrt(5)) * i;
      anchor.set(s.id, [
        R * Math.sin(phi) * Math.cos(theta),
        R * Math.cos(phi),
        R * Math.sin(phi) * Math.sin(theta),
      ]);
    });
    nodes = wiki.nodes.map(d => {
      const pts = d.subjects.map(s => anchor.get(s)).filter(Boolean) as [number, number, number][];
      let cx = 0, cy = 0, cz = 0;
      if (pts.length) {
        for (const p of pts) { cx += p[0]; cy += p[1]; cz += p[2]; }
        cx /= pts.length; cy /= pts.length; cz /= pts.length;
      }
      const spread = pts.length === 1 ? 135 : 95;
      const u = rng() * Math.PI * 2;
      const v = Math.acos(2 * rng() - 1);
      const rad = spread * Math.cbrt(rng());
      return {
        ...d,
        x: cx + rad * Math.sin(v) * Math.cos(u),
        y: cy + rad * Math.cos(v),
        z: cz + rad * Math.sin(v) * Math.sin(u),
        r: baseRadius(d),
      };
    });
  }

  // 1차 정규화: 3D 좌표 범위를 넉넉하게 확장 ([-520, 520])
  const bound = 520;
  let maxAbs = 1;
  for (const n of nodes) {
    maxAbs = Math.max(maxAbs, Math.abs(n.x), Math.abs(n.y), Math.abs(n.z));
  }
  const initScale = (bound * 0.92) / maxAbs;
  for (const n of nodes) {
    n.x *= initScale;
    n.y *= initScale;
    n.z *= initScale;
  }

  // 2차 3D 최소 간격 분리(반발력): 뭉친 노드끼리 겹치지 않도록 여유 공간 확보
  const minDist = 48;
  const minDistSq = minDist * minDist;
  for (let iter = 0; iter < 14; iter++) {
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let dz = b.z - a.z;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= minDistSq) continue;
        if (d2 < 1e-4) {
          dx = ((i * 7 + j) % 11) - 5;
          dy = ((i * 3 + j * 5) % 11) - 5;
          dz = ((i * 5 + j * 3) % 11) - 5;
        }
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1;
        const push = (minDist - dist) * 0.32;
        const ux = (dx / dist) * push;
        const uy = (dy / dist) * push;
        const uz = (dz / dist) * push;
        a.x -= ux; a.y -= uy; a.z -= uz;
        b.x += ux; b.y += uy; b.z += uz;
      }
    }
  }

  // 중심 정렬 및 최종 경계 보정
  let mx = 0, my = 0, mz = 0;
  for (const n of nodes) { mx += n.x; my += n.y; mz += n.z; }
  const invN = 1 / Math.max(1, nodes.length);
  mx *= invN; my *= invN; mz *= invN;
  let finalMax = 1;
  for (const n of nodes) {
    n.x -= mx; n.y -= my; n.z -= mz;
    finalMax = Math.max(finalMax, Math.abs(n.x), Math.abs(n.y), Math.abs(n.z));
  }
  const finalScale = bound / finalMax;
  for (const n of nodes) {
    n.x *= finalScale;
    n.y *= finalScale;
    n.z *= finalScale;
  }

  const byId = new Map(nodes.map(n => [n.id, n]));
  const rawEdges = useEmb && wiki.embEdges?.length ? wiki.embEdges : wiki.edges;
  const edges: Edge3D[] = [];
  for (const e of rawEdges) {
    const s = byId.get(e.source);
    const t = byId.get(e.target);
    if (s && t) {
      edges.push({
        source: s,
        target: t,
        score: 'score' in e && typeof e.score === 'number' ? e.score : undefined,
      });
    }
  }

  const nbr = new Map(nodes.map(n => [n.id, new Set<string>()]));
  edges.forEach(e => {
    nbr.get(e.source.id)!.add(e.target.id);
    nbr.get(e.target.id)!.add(e.source.id);
  });
  const top = new Set(
    nodes
      .filter(n => n.kind === 'concepts')
      .sort((a, b) => b.degree - a.degree)
      .slice(0, 32)
      .map(n => n.id),
  );
  return { nodes, edges, nbr, top, bound };
}

function resolvePalette(el: HTMLElement) {
  const cs = getComputedStyle(el);
  const dark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  const get = (v: string, fb: string) => cs.getPropertyValue(v).trim() || fb;
  return {
    c1: get('--color-data-categorical-blue', '#2563eb'),
    c2: get('--color-data-categorical-orange', '#ea580c'),
    c3: get('--color-data-categorical-green', '#16a34a'),
    pdf: get('--color-icon-yellow', '#eab308'),
    neutral: get('--color-data-neutral', dark ? '#94a3b8' : '#64748b'),
    text: get('--color-text-primary', dark ? '#f8fafc' : '#0f172a'),
    textMuted: get('--color-text-secondary', dark ? '#cbd5e1' : '#475569'),
    surface: get('--color-background-surface', dark ? '#0f172a' : '#ffffff'),
    edge: get('--color-border-emphasized', dark ? '#64748b' : '#94a3b8'),
    edgeStrong: get('--color-text-primary', dark ? '#f8fafc' : '#1e293b'),
    grid: get('--color-border', dark ? '#334155' : '#cbd5e1'),
    axisX: '#ef4444',
    axisY: '#22c55e',
    axisZ: '#3b82f6',
    dark,
  };
}

const WikiGraph3D = memo(function WikiGraph3D({
  wiki,
  onOpen,
  onStatus,
  subject,
  focusId,
  search,
  onSearchDone,
  layoutMode = 'embedding',
  onClearFocus,
}: ViewProps & { layoutMode?: WikiLayoutMode; onClearFocus?: () => void }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const layout = useMemo(() => computeLayout3D(wiki, layoutMode), [wiki, layoutMode]);

  const camRef = useRef({
    yaw: 0.65,
    pitch: 0.36,
    dist: 1280,
    targetYaw: null as number | null,
    targetPitch: null as number | null,
    autoSpin: true,
  });
  const hoverIdRef = useRef<string | null>(null);
  const projectedRef = useRef<{ node: Node3D; sx: number; sy: number; sr: number; rz: number }[]>([]);
  const propsRef = useRef({ subject, focusId, onOpen, onStatus, onClearFocus, wiki, layoutMode });
  propsRef.current = { subject, focusId, onOpen, onStatus, onClearFocus, wiki, layoutMode };

  const faceNode = (node: Node3D) => {
    const lenXZ = Math.hypot(node.x, node.z) || 1;
    camRef.current.targetYaw = -Math.atan2(node.x, node.z);
    camRef.current.targetPitch = Math.max(-1.2, Math.min(1.2, Math.atan2(node.y, lenXZ)));
    camRef.current.autoSpin = false;
  };

  useEffect(() => {
    if (!focusId) return;
    const hit = layout.nodes.find(n => n.id === focusId);
    if (hit) faceNode(hit);
  }, [focusId, layout]);

  useEffect(() => {
    if (!search) return;
    const hit = findBest(layout.nodes, d => d.title, search.q);
    onSearchDone(!!hit);
    if (hit) {
      faceNode(hit);
      onOpen(hit.id);
    }
  }, [search, layout, onOpen, onSearchDone]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let palette = resolvePalette(canvas);
    let rafId = 0;
    let w = 0;
    let h = 0;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      w = Math.max(1, Math.round(rect.width));
      h = Math.max(1, Math.round(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      palette = resolvePalette(canvas);
    };
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);

    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const onTheme = () => { palette = resolvePalette(canvas); };
    mq.addEventListener('change', onTheme);

    const nodeColor = (d: Node3D) => {
      if (d.source === 'pdf') return palette.pdf;
      if (d.year === '1') return palette.c1;
      if (d.year === '2') return palette.c2;
      if (d.year === 'both') return palette.c3;
      return palette.neutral;
    };

    const draw = () => {
      const cam = camRef.current;
      if (cam.targetYaw !== null && cam.targetPitch !== null) {
        const dy = cam.targetYaw - cam.yaw;
        const dp = cam.targetPitch - cam.pitch;
        cam.yaw += dy * 0.12;
        cam.pitch += dp * 0.12;
        if (Math.abs(dy) < 0.004 && Math.abs(dp) < 0.004) {
          cam.yaw = cam.targetYaw;
          cam.pitch = cam.targetPitch;
          cam.targetYaw = null;
          cam.targetPitch = null;
        }
      } else if (cam.autoSpin && !hoverIdRef.current) {
        cam.yaw += 0.0018;
      }

      ctx.clearRect(0, 0, w, h);

      const cx = w / 2;
      const cy = h / 2;
      const fov = Math.min(w, h) * 1.15;
      const cyaw = Math.cos(cam.yaw), syaw = Math.sin(cam.yaw);
      const cpitch = Math.cos(cam.pitch), spitch = Math.sin(cam.pitch);

      const project = (x: number, y: number, z: number) => {
        const x1 = x * cyaw + z * syaw;
        const z1 = -x * syaw + z * cyaw;
        const y2 = y * cpitch - z1 * spitch;
        const z2 = y * spitch + z1 * cpitch;
        const depth = cam.dist + z2;
        if (depth <= 80) return null;
        const s = fov / depth;
        return { sx: cx + x1 * s, sy: cy + y2 * s, s, rz: z2 };
      };

      const drawSeg = (a: [number, number, number], b: [number, number, number]) => {
        const pa = project(a[0], a[1], a[2]);
        const pb = project(b[0], b[1], b[2]);
        if (!pa || !pb) return;
        ctx.beginPath();
        ctx.moveTo(pa.sx, pa.sy);
        ctx.lineTo(pb.sx, pb.sy);
        ctx.stroke();
      };

      // 3D 직교 좌표평면 (XZ 바닥 격자평면 + XY / YZ 보조 경계면 + X/Y/Z 축·눈금)
      ctx.save();
      const G = layout.bound * 1.05;
      const steps = 4; // -1.0, -0.5, 0, +0.5, +1.0 (총 4칸 × 4칸 = 8×8 세그먼트)

      // 1) XZ 좌표평면 (y = 0) 반투명 바탕
      const c00 = project(-G, 0, -G);
      const c10 = project(G, 0, -G);
      const c11 = project(G, 0, G);
      const c01 = project(-G, 0, G);
      if (c00 && c10 && c11 && c01) {
        ctx.beginPath();
        ctx.moveTo(c00.sx, c00.sy);
        ctx.lineTo(c10.sx, c10.sy);
        ctx.lineTo(c11.sx, c11.sy);
        ctx.lineTo(c01.sx, c01.sy);
        ctx.closePath();
        ctx.fillStyle = palette.grid;
        ctx.globalAlpha = palette.dark ? 0.08 : 0.14;
        ctx.fill();
      }

      // 2) XZ 평면 격자선 (y = 0)
      ctx.strokeStyle = palette.grid;
      ctx.lineWidth = 1;
      for (let i = -steps; i <= steps; i++) {
        const t = (i / steps) * G;
        ctx.globalAlpha = i === 0 ? 0.45 : 0.28;
        drawSeg([t, 0, -G], [t, 0, G]);
        drawSeg([-G, 0, t], [G, 0, t]);
      }

      // 3) XY (z = 0) / YZ (x = 0) 수직 보조 격자선 (은은하게 입체 평면 표시)
      ctx.lineWidth = 0.8;
      ctx.globalAlpha = 0.14;
      for (let i = -steps; i <= steps; i++) {
        if (i === 0) continue;
        const t = (i / steps) * G;
        drawSeg([-G, t, 0], [G, t, 0]);
        drawSeg([t, -G, 0], [t, G, 0]);
        drawSeg([0, t, -G], [0, t, G]);
        drawSeg([0, -G, t], [0, G, t]);
      }

      // 4) X, Y, Z 좌표축 + 눈금 라벨
      const axes: [string, [number, number, number], [number, number, number], string][] = [
        ['X', [-G, 0, 0], [G, 0, 0], palette.axisX],
        ['Y', [0, -G, 0], [0, G, 0], palette.axisY],
        ['Z', [0, 0, -G], [0, 0, G], palette.axisZ],
      ];
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (const [label, a, b, color] of axes) {
        const pa = project(a[0], a[1], a[2]);
        const pb = project(b[0], b[1], b[2]);
        if (!pa || !pb) continue;
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(pa.sx, pa.sy);
        ctx.lineTo(pb.sx, pb.sy);
        ctx.stroke();

        // 축 이름 (+방향 끝)
        ctx.font = '700 12px sans-serif';
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.9;
        ctx.fillText(`+${label}`, pb.sx + (pb.sx - pa.sx) * 0.045, pb.sy + (pb.sy - pa.sy) * 0.045);
      }

      // 원점 및 X/Z 축 눈금 (-1, -0.5, +0.5, +1)
      ctx.font = '500 10px sans-serif';
      ctx.fillStyle = palette.textMuted;
      ctx.globalAlpha = 0.65;
      for (const frac of [-1, -0.5, 0.5, 1]) {
        const px = project(frac * G, 0, 0);
        if (px) ctx.fillText(frac > 0 ? `+${frac}` : `${frac}`, px.sx, px.sy + 11);
        const pz = project(0, 0, frac * G);
        if (pz) ctx.fillText(frac > 0 ? `+${frac}` : `${frac}`, pz.sx, pz.sy + 11);
      }
      ctx.restore();

      // 모든 노드 투영
      const projMap = new Map<string, { sx: number; sy: number; sr: number; rz: number }>();
      const projected: { node: Node3D; sx: number; sy: number; sr: number; rz: number }[] = [];
      for (const n of layout.nodes) {
        const p = project(n.x, n.y, n.z);
        if (!p) continue;
        const item = { node: n, sx: p.sx, sy: p.sy, sr: Math.max(3.2, n.r * p.s * 1.15), rz: p.rz };
        projected.push(item);
        projMap.set(n.id, item);
      }
      projected.sort((a, b) => b.rz - a.rz);
      projectedRef.current = projected;

      const { subject: subj, focusId: fId } = propsRef.current;
      const activeId = hoverIdRef.current ?? fId;
      const activeNbrs = activeId ? layout.nbr.get(activeId) : undefined;
      const isActiveNode = (n: Node3D) => {
        if (activeId) return n.id === activeId || (activeNbrs?.has(n.id) ?? false);
        if (subj) return n.subjects.includes(subj);
        return true;
      };

      // 1. 엣지 그리기
      ctx.save();
      for (const e of layout.edges) {
        const ps = projMap.get(e.source.id);
        const pt = projMap.get(e.target.id);
        if (!ps || !pt) continue;
        const isHit = activeId ? (e.source.id === activeId || e.target.id === activeId) : false;
        const isSubjHit = !activeId && subj ? (e.source.subjects.includes(subj) && e.target.subjects.includes(subj)) : false;
        const avgZ = (ps.rz + pt.rz) * 0.5;
        const depthFade = Math.max(0.32, Math.min(1, 1 - (avgZ + G) / (G * 3.1)));

        ctx.beginPath();
        ctx.moveTo(ps.sx, ps.sy);
        ctx.lineTo(pt.sx, pt.sy);
        if (isHit) {
          ctx.strokeStyle = palette.edgeStrong;
          ctx.lineWidth = 2.0;
          ctx.globalAlpha = 0.92;
        } else if (activeId) {
          ctx.strokeStyle = palette.edge;
          ctx.lineWidth = 0.8;
          ctx.globalAlpha = 0.1;
        } else if (isSubjHit) {
          ctx.strokeStyle = palette.edgeStrong;
          ctx.lineWidth = 1.4;
          ctx.globalAlpha = 0.65 * depthFade;
        } else {
          ctx.strokeStyle = palette.edge;
          ctx.lineWidth = 1.0;
          ctx.globalAlpha = (subj ? 0.12 : 0.45) * depthFade;
        }
        ctx.stroke();
      }
      ctx.restore();

      // 2. 노드 그리기 (3D 구면 입체감 + 선명한 라벨)
      ctx.save();
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (const item of projected) {
        const { node: d, sx, sy, sr, rz } = item;
        const active = isActiveNode(d);
        const depthFade = Math.max(0.48, Math.min(1, 1 - (rz + G) / (G * 3.0)));
        const col = nodeColor(d);

        ctx.globalAlpha = active ? depthFade : 0.18;
        ctx.beginPath();
        ctx.arc(sx, sy, sr, 0, Math.PI * 2);
        if (d.kind === 'concepts') {
          ctx.fillStyle = col;
          ctx.fill();
          ctx.beginPath();
          ctx.arc(sx - sr * 0.28, sy - sr * 0.28, Math.max(1.2, sr * 0.32), 0, Math.PI * 2);
          ctx.fillStyle = '#ffffff';
          ctx.globalAlpha = (active ? depthFade : 0.18) * 0.42;
          ctx.fill();

          ctx.globalAlpha = active ? depthFade : 0.18;
          ctx.beginPath();
          ctx.arc(sx, sy, sr, 0, Math.PI * 2);
          ctx.strokeStyle = d.id === activeId ? palette.text : palette.surface;
          ctx.lineWidth = d.id === activeId ? 2.4 : 1;
          ctx.stroke();
        } else {
          ctx.fillStyle = palette.surface;
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = Math.max(1.8, sr * 0.38);
          ctx.stroke();
        }

        const showLabel =
          (activeId && active) ||
          (!activeId && subj && active && d.kind === 'concepts') ||
          (!activeId && !subj && layout.top.has(d.id) && rz < 260);
        if (showLabel) {
          ctx.globalAlpha = d.id === activeId ? 1 : Math.min(0.96, depthFade);
          ctx.font = d.id === activeId ? '700 13px sans-serif' : '600 11.5px sans-serif';
          ctx.lineWidth = 3;
          ctx.strokeStyle = palette.surface;
          ctx.strokeText(d.title, sx, sy + sr + 3);
          ctx.fillStyle = palette.text;
          ctx.fillText(d.title, sx, sy + sr + 3);
        }
      }
      ctx.restore();

      rafId = window.requestAnimationFrame(draw);
    };

    rafId = window.requestAnimationFrame(draw);

    let dragging = false;
    let moved = 0;
    let lastX = 0;
    let lastY = 0;

    const hitTest = (clientX: number, clientY: number): Node3D | null => {
      const rect = canvas.getBoundingClientRect();
      const mx = clientX - rect.left;
      const my = clientY - rect.top;
      const list = projectedRef.current;
      for (let i = list.length - 1; i >= 0; i--) {
        const it = list[i];
        const hitR = Math.max(10, it.sr + 5);
        const dx = mx - it.sx;
        const dy = my - it.sy;
        if (dx * dx + dy * dy <= hitR * hitR) return it.node;
      }
      return null;
    };

    const onPointerDown = (e: PointerEvent) => {
      dragging = true;
      moved = 0;
      lastX = e.clientX;
      lastY = e.clientY;
      camRef.current.autoSpin = false;
      camRef.current.targetYaw = null;
      camRef.current.targetPitch = null;
      canvas.setPointerCapture(e.pointerId);
    };

    const onPointerMove = (e: PointerEvent) => {
      if (dragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        moved += Math.hypot(dx, dy);
        lastX = e.clientX;
        lastY = e.clientY;
        camRef.current.yaw += dx * 0.0065;
        camRef.current.pitch = Math.max(-1.45, Math.min(1.45, camRef.current.pitch + dy * 0.0065));
        return;
      }
      const hit = hitTest(e.clientX, e.clientY);
      const nextId = hit?.id ?? null;
      if (nextId !== hoverIdRef.current) {
        hoverIdRef.current = nextId;
        canvas.style.cursor = hit ? 'pointer' : 'grab';
        if (hit) {
          const { wiki: wk, layoutMode: lm } = propsRef.current;
          const nCount = layout.nbr.get(hit.id)?.size ?? 0;
          const tag = hit.source === 'pdf' ? 'PDF 요약' : hit.kind === 'concepts' ? '개념' : '강의 노트';
          propsRef.current.onStatus(
            `${hit.title} (${tag} · ${lm === 'embedding' ? `3D 임베딩 이웃 ${nCount}개` : `연결 ${hit.degree}개`} · ${hit.subjects.map(wk.subjectLabel).join(', ') || '과목 없음'})`,
          );
        } else {
          propsRef.current.onStatus(null);
        }
      }
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!dragging) return;
      dragging = false;
      canvas.releasePointerCapture(e.pointerId);
      if (moved < 5) {
        const hit = hitTest(e.clientX, e.clientY);
        if (hit) propsRef.current.onOpen(hit.id);
        else propsRef.current.onClearFocus?.();
      }
    };

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY > 0 ? 1.08 : 0.92;
      camRef.current.dist = Math.max(380, Math.min(3000, camRef.current.dist * factor));
    };

    const onPointerLeave = () => {
      if (!dragging && hoverIdRef.current) {
        hoverIdRef.current = null;
        propsRef.current.onStatus(null);
      }
    };

    canvas.style.cursor = 'grab';
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointerleave', onPointerLeave);
    canvas.addEventListener('wheel', onWheel, { passive: false });

    return () => {
      window.cancelAnimationFrame(rafId);
      ro.disconnect();
      mq.removeEventListener('change', onTheme);
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointerleave', onPointerLeave);
      canvas.removeEventListener('wheel', onWheel);
    };
  }, [layout]);

  return (
    <canvas
      ref={canvasRef}
      aria-label="3D 위키 임베딩 그래프"
      style={{ width: '100%', height: '100%', display: 'block', touchAction: 'none' }}
    />
  );
});

export default WikiGraph3D;
