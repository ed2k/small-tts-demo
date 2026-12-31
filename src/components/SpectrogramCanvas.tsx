import { useEffect, useMemo, useRef, useState } from 'react';
import { BAND_CENTERS_HZ } from '../tts/engine';
import type { SynthesisFrame } from '../tts/types';

interface Props {
  frames: SynthesisFrame[];
  playheadFrame: number;
  selectedSpanIndex: number | null;
  onSeekFrame: (frameIndex: number) => void;
  onSelectSpan: (spanIndex: number | null) => void;
}

/**
 * Calibrated clinical spectrogram color ramp (light alabaster silence -> slate teal -> deep cobalt -> warm amber peaks).
 */
function colorForEnergy(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  if (x < 0.25) {
    const k = x / 0.25;
    return [
      Math.round(244 - k * 28),
      Math.round(247 - k * 15),
      Math.round(249 - k * 10),
    ];
  }
  if (x < 0.55) {
    const k = (x - 0.25) / 0.3;
    return [
      Math.round(216 - k * 156),
      Math.round(232 - k * 90),
      Math.round(239 - k * 65),
    ];
  }
  if (x < 0.8) {
    const k = (x - 0.55) / 0.25;
    return [
      Math.round(60 - k * 49),
      Math.round(142 - k * 32),
      Math.round(174 - k * 21),
    ];
  }
  const k = (x - 0.8) / 0.2;
  return [
    Math.round(11 + k * 204),
    Math.round(110 - k * 6),
    Math.round(153 - k * 138),
  ];
}

export function SpectrogramCanvas({
  frames,
  playheadFrame,
  selectedSpanIndex,
  onSeekFrame,
  onSelectSpan,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hover, setHover] = useState<{
    frameIdx: number;
    bandIdx: number;
    xPct: number;
    yPct: number;
  } | null>(null);

  const energyRange = useMemo(() => {
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < frames.length; i++) {
      const b = frames[i].bands;
      if (!b) continue;
      for (let j = 0; j < 40; j++) {
        const v = b[j];
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) {
      return { min: -7.5, max: -0.5 };
    }
    return { min: Math.max(-8.5, min), max: Math.min(2.5, max) };
  }, [frames]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || frames.length === 0) return;
    const width = Math.max(1, frames.length);
    const height = 40;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(width, height);
    const data = img.data;
    const span = Math.max(1e-3, energyRange.max - energyRange.min);

    for (let x = 0; x < width; x++) {
      const fr = frames[x];
      const b = fr.bands;
      const isSelected = selectedSpanIndex !== null && fr.spanIndex === selectedSpanIndex;
      for (let band = 0; band < 40; band++) {
        const y = 39 - band;
        const pIdx = (y * width + x) * 4;
        if (!b) {
          data[pIdx] = 244;
          data[pIdx + 1] = 246;
          data[pIdx + 2] = 248;
          data[pIdx + 3] = 255;
        } else {
          const norm = (b[band] - energyRange.min) / span;
          const [r, g, bl] = colorForEnergy(norm);
          data[pIdx] = isSelected ? Math.min(255, r + 18) : r;
          data[pIdx + 1] = isSelected ? Math.max(0, g - 6) : g;
          data[pIdx + 2] = isSelected ? Math.max(0, bl - 10) : bl;
          data[pIdx + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [frames, energyRange, selectedSpanIndex]);

  const handlePointerMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (frames.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const xFrac = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
    const yFrac = Math.max(0, Math.min(0.9999, (e.clientY - rect.top) / rect.height));
    const frameIdx = Math.floor(xFrac * frames.length);
    const bandIdx = 39 - Math.floor(yFrac * 40);
    setHover({
      frameIdx,
      bandIdx,
      xPct: xFrac * 100,
      yPct: yFrac * 100,
    });
  };

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (frames.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const xFrac = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
    const frameIdx = Math.floor(xFrac * frames.length);
    onSeekFrame(frameIdx);
    const spanIdx = frames[frameIdx]?.spanIndex ?? -1;
    onSelectSpan(spanIdx >= 0 ? spanIdx : null);
  };

  const hoverFrame = hover ? frames[hover.frameIdx] : null;
  const playheadPct = frames.length > 0 ? Math.min(100, Math.max(0, (playheadFrame / frames.length) * 100)) : 0;

  return (
    <div className="w-full">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
        <div className="flex items-baseline gap-2.5">
          <h3 className="text-sm font-semibold text-slate-900">40-Band Log Spectrogram</h3>
          <span className="text-xs text-slate-500">5 ms frame hop · 100 Hz – 8.0 kHz</span>
        </div>
        <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-600">
          {hoverFrame && hover ? (
            <>
              <span>{(hover.frameIdx * 5).toFixed(0)} ms</span>
              <span aria-hidden="true">·</span>
              <span>{BAND_CENTERS_HZ[hover.bandIdx]} Hz</span>
              <span aria-hidden="true">·</span>
              <span>
                {hoverFrame.bands ? hoverFrame.bands[hover.bandIdx].toFixed(2) : 'silence'}
              </span>
              <span aria-hidden="true">·</span>
              <span className="font-semibold text-[#0b6e99]">
                /{hoverFrame.isPause ? 'pau' : hoverFrame.phoneChar}/
              </span>
            </>
          ) : (
            <span className="text-slate-400">Hover to probe · Click to seek</span>
          )}
        </div>
      </div>

      <div className="flex items-stretch gap-2">
        {/* Frequency axis */}
        <div className="flex flex-col justify-between text-[10px] font-mono tabular-nums text-slate-500 py-0.5 select-none w-11 text-right shrink-0">
          <span>8.0 k</span>
          <span>4.1 k</span>
          <span>2.0 k</span>
          <span>1.0 k</span>
          <span>100 Hz</span>
        </div>

        {/* Spectrogram stage */}
        <div
          className="relative flex-1 h-[200px] border border-[#dce2e7] rounded-md overflow-hidden bg-[#f4f6f8] cursor-crosshair select-none"
          onMouseMove={handlePointerMove}
          onMouseLeave={() => setHover(null)}
          onClick={handleClick}
        >
          <canvas
            ref={canvasRef}
            className="w-full h-full block"
            style={{ imageRendering: 'pixelated' }}
          />

          {/* Subtle horizontal guide lines */}
          {[25, 50, 75].map((pct) => (
            <div
              key={pct}
              className="pointer-events-none absolute left-0 right-0 border-t border-slate-900/10"
              style={{ top: `${pct}%` }}
            />
          ))}

          {/* Playhead */}
          {playheadFrame > 0 && (
            <div
              className="pointer-events-none absolute top-0 bottom-0 w-px bg-[#b45309]"
              style={{ left: `${playheadPct}%` }}
            />
          )}

          {/* Crosshair */}
          {hover && (
            <>
              <div
                className="pointer-events-none absolute top-0 bottom-0 border-l border-slate-900/40"
                style={{ left: `${hover.xPct}%` }}
              />
              <div
                className="pointer-events-none absolute left-0 right-0 border-t border-slate-900/35"
                style={{ top: `${hover.yPct}%` }}
              />
            </>
          )}
        </div>
      </div>

      {/* Color legend */}
      <div className="flex items-center justify-end gap-2 mt-1.5 text-[11px] font-mono tabular-nums text-slate-500">
        <span>{energyRange.min.toFixed(1)}</span>
        <div
          className="w-28 h-2 rounded-sm border border-[#dce2e7]"
          style={{
            background:
              'linear-gradient(90deg, rgb(244,247,249) 0%, rgb(216,232,239) 25%, rgb(60,142,174) 55%, rgb(11,110,153) 80%, rgb(215,104,15) 100%)',
          }}
        />
        <span>{energyRange.max.toFixed(1)} log₂</span>
      </div>
    </div>
  );
}
