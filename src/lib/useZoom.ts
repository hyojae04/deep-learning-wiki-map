import {useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type RefObject} from 'react';
import * as d3 from 'd3';

/** SVG 크기를 상태로 따라가는 훅 (WordCloud처럼 JSX 좌표에 w/h가 필요할 때만 사용) */
export function useSize(ref: RefObject<SVGSVGElement | null>) {
  const [size, setSize] = useState({w: 0, h: 0});
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const ro = new ResizeObserver(([e]) => {
      const w = Math.round(e.contentRect.width);
      const h = Math.round(e.contentRect.height);
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        setSize(prev => (prev.w === w && prev.h === h ? prev : {w, h}));
      });
    });
    ro.observe(el);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
    };
  }, [ref]);
  return size;
}

/** React 리렌더 없이 SVG 크기 변화를 ref + 콜백으로만 추적한다 (브라우저 확대/축소·패널 토글 시 불필요한 재렌더 방지) */
export function useSizeRef(
  ref: RefObject<SVGSVGElement | null>,
  onResize: (w: number, h: number) => void,
) {
  const sizeRef = useRef({w: 0, h: 0});
  const cbRef = useRef(onResize);
  cbRef.current = onResize;

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const ro = new ResizeObserver(([e]) => {
      const w = Math.round(e.contentRect.width);
      const h = Math.round(e.contentRect.height);
      if (w === sizeRef.current.w && h === sizeRef.current.h) return;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        sizeRef.current = {w, h};
        if (w > 0 && h > 0) cbRef.current(w, h);
      });
    });
    ro.observe(el);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
    };
  }, [ref]);

  return sizeRef;
}

/**
 * 휠·드래그로 확대/이동한다.
 * DOM 스타일(will-change / pointer-events)을 토글하면 GPU 컴포지터 레이어가 반복 생성·파괴되어
 * 전체 화면 깜빡임이 생기므로, 순수 ref 플래그(isZooming)로만 줌 중 hover 재렌더를 차단한다.
 */
export function useZoom(svgRef: RefObject<SVGSVGElement | null>, gRef: RefObject<SVGGElement | null>) {
  const zoom = useRef<d3.ZoomBehavior<SVGSVGElement, unknown> | null>(null);
  const isZooming = useRef(false);

  useEffect(() => {
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const svg = d3.select(svgEl);
    let endTimer = 0;

    const z = d3.zoom<SVGSVGElement, unknown>().scaleExtent([0.2, 6])
      .on('start', () => {
        window.clearTimeout(endTimer);
        isZooming.current = true;
      })
      .on('zoom', e => {
        gRef.current?.setAttribute('transform', e.transform.toString());
      })
      .on('end', () => {
        window.clearTimeout(endTimer);
        endTimer = window.setTimeout(() => {
          isZooming.current = false;
        }, 120);
      });

    svg.call(z).on('dblclick.zoom', null);
    zoom.current = z;
    return () => {
      window.clearTimeout(endTimer);
      isZooming.current = false;
      svg.on('.zoom', null);
    };
  }, [svgRef, gRef]);

  const to = useCallback((x: number, y: number, k: number, w: number, h: number, ms = 700) => {
    if (!zoom.current || !svgRef.current) return;
    d3.select(svgRef.current).transition().duration(ms)
      .call(zoom.current.transform, d3.zoomIdentity.translate(w / 2, h / 2).scale(k).translate(-x, -y));
  }, [svgRef]);

  /** 점들의 범위가 화면에 다 들어오게 맞춘다 */
  const fit = useCallback((pts: {x: number; y: number}[], w: number, h: number, pad = 60, ms = 0, maxK = 2) => {
    if (!pts.length || !w) return;
    const [x0, x1] = d3.extent(pts, p => p.x) as [number, number];
    const [y0, y1] = d3.extent(pts, p => p.y) as [number, number];
    const k = Math.min(maxK, (w - pad * 2) / Math.max(1, x1 - x0), (h - pad * 2) / Math.max(1, y1 - y0));
    to((x0 + x1) / 2, (y0 + y1) / 2, k, w, h, ms);
  }, [to]);

  return useMemo(() => ({to, fit, isZooming}), [to, fit]);
}
