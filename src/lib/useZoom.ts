import {useEffect, useLayoutEffect, useRef, useState, type RefObject} from 'react';
import * as d3 from 'd3';

/** SVG 크기를 따라가는 훅 */
export function useSize(ref: RefObject<SVGSVGElement | null>) {
  const [size, setSize] = useState({w: 0, h: 0});
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setSize({w: e.contentRect.width, h: e.contentRect.height}));
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return size;
}

/** 휠·드래그로 확대/이동하고, 화면 맞춤·특정 점 확대를 제공한다 */
export function useZoom(svgRef: RefObject<SVGSVGElement | null>, gRef: RefObject<SVGGElement | null>) {
  const zoom = useRef<d3.ZoomBehavior<SVGSVGElement, unknown> | null>(null);
  useEffect(() => {
    const svg = d3.select(svgRef.current!);
    const z = d3.zoom<SVGSVGElement, unknown>().scaleExtent([0.2, 6])
      .on('zoom', e => gRef.current?.setAttribute('transform', e.transform.toString()));
    svg.call(z).on('dblclick.zoom', null);
    zoom.current = z;
    return () => { svg.on('.zoom', null); };
  }, [svgRef, gRef]);

  const to = (x: number, y: number, k: number, w: number, h: number, ms = 700) => {
    if (!zoom.current || !svgRef.current) return;
    d3.select(svgRef.current).transition().duration(ms)
      .call(zoom.current.transform, d3.zoomIdentity.translate(w / 2, h / 2).scale(k).translate(-x, -y));
  };
  /** 점들의 범위가 화면에 다 들어오게 맞춘다 */
  const fit = (pts: {x: number; y: number}[], w: number, h: number, pad = 60, ms = 0, maxK = 2) => {
    if (!pts.length || !w) return;
    const [x0, x1] = d3.extent(pts, p => p.x) as [number, number];
    const [y0, y1] = d3.extent(pts, p => p.y) as [number, number];
    const k = Math.min(maxK, (w - pad * 2) / Math.max(1, x1 - x0), (h - pad * 2) / Math.max(1, y1 - y0));
    to((x0 + x1) / 2, (y0 + y1) / 2, k, w, h, ms);
  };
  return {to, fit};
}
