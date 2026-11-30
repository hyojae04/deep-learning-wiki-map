import { useCallback, useLayoutEffect, useMemo, useRef, useState, type RefObject } from 'react';
import * as d3 from 'd3';

/** SVG 크기를 상태로 따라가는 훅 (WordCloud처럼 JSX 좌표에 w/h가 필요할 때만 사용) */
export function useSize(ref: RefObject<SVGSVGElement | null>) {
  const [size, setSize] = useState({ w: 0, h: 0 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const ro = new ResizeObserver(([e]) => {
      const w = Math.round(e.contentRect.width);
      const h = Math.round(e.contentRect.height);
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        setSize(prev => (prev.w === w && prev.h === h ? prev : { w, h }));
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

/** React 리렌더 없이 SVG 크기 변화를 ref + 콜백으로만 추적한다 */
export function useSizeRef(
  ref: RefObject<SVGSVGElement | null>,
  onResize: (w: number, h: number) => void,
) {
  const sizeRef = useRef({ w: 0, h: 0 });
  const cbRef = useRef(onResize);
  cbRef.current = onResize;

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    let raf = 0;
    const update = (w: number, h: number) => {
      if (w <= 0 || h <= 0) return;
      if (w === sizeRef.current.w && h === sizeRef.current.h) return;
      sizeRef.current = { w, h };
      cbRef.current(w, h);
    };
    const rect = el.getBoundingClientRect();
    update(Math.round(rect.width), Math.round(rect.height));

    const ro = new ResizeObserver(([e]) => {
      const w = Math.round(e.contentRect.width);
      const h = Math.round(e.contentRect.height);
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => update(w, h));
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
 * - useLayoutEffect로 초기화해 useSizeRef / useEffect보다 먼저 zoom 인스턴스가 준비되도록 보장한다.
 * - to() 호출 전 기존 D3 트랜지션을 interrupt()해 클릭 직후 스크롤과의 충돌을 막는다.
 */
export function useZoom(svgRef: RefObject<SVGSVGElement | null>, gRef: RefObject<SVGGElement | null>) {
  const zoom = useRef<d3.ZoomBehavior<SVGSVGElement, unknown> | null>(null);
  const isZooming = useRef(false);

  useLayoutEffect(() => {
    const svgEl = svgRef.current;
    if (!svgEl) return;
    const svg = d3.select(svgEl);
    let endTimer = 0;

    const z = d3.zoom<SVGSVGElement, unknown>()
      .scaleExtent([0.25, 5])
      .on('start', () => {
        window.clearTimeout(endTimer);
        isZooming.current = true;
      })
      .on('zoom', e => {
        const { x, y, k } = e.transform;
        if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(k)) {
          gRef.current?.setAttribute('transform', e.transform.toString());
        }
      })
      .on('end', () => {
        window.clearTimeout(endTimer);
        endTimer = window.setTimeout(() => {
          isZooming.current = false;
        }, 80);
      });

    svg.call(z).on('dblclick.zoom', null);
    zoom.current = z;
    return () => {
      window.clearTimeout(endTimer);
      isZooming.current = false;
      zoom.current = null;
      svg.interrupt().on('.zoom', null);
    };
  }, [svgRef, gRef]);

  const to = useCallback((x: number, y: number, k: number, w: number, h: number, ms = 350): boolean => {
    if (!zoom.current || !svgRef.current) return false;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(k) || !w || !h) return false;
    const sel = d3.select(svgRef.current).interrupt();
    const clampedK = Math.max(0.25, Math.min(5, k));
    const t = d3.zoomIdentity.translate(w / 2, h / 2).scale(clampedK).translate(-x, -y);
    if (ms > 0) sel.transition().duration(ms).call(zoom.current.transform, t);
    else sel.call(zoom.current.transform, t);
    return true;
  }, [svgRef]);

  /** 점들의 범위가 화면에 다 들어오게 맞춘다. 성공 여부를 반환한다. */
  const fit = useCallback((pts: { x: number; y: number }[], w: number, h: number, pad = 60, ms = 0, maxK = 2): boolean => {
    if (!zoom.current || !pts.length || !w || !h) return false;
    const [x0, x1] = d3.extent(pts, p => p.x) as [number, number];
    const [y0, y1] = d3.extent(pts, p => p.y) as [number, number];
    if (!Number.isFinite(x0) || !Number.isFinite(x1) || !Number.isFinite(y0) || !Number.isFinite(y1)) return false;
    const margin = Math.max(3000, (x1 - x0) * 2, (y1 - y0) * 2);
    zoom.current.translateExtent([[x0 - margin, y0 - margin], [x1 + margin, y1 + margin]]);
    const k = Math.min(maxK, (w - pad * 2) / Math.max(1, x1 - x0), (h - pad * 2) / Math.max(1, y1 - y0));
    return to((x0 + x1) / 2, (y0 + y1) / 2, k, w, h, ms);
  }, [to]);

  return useMemo(() => ({ to, fit, isZooming }), [to, fit]);
}
