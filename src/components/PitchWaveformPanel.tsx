import { useEffect, useMemo, useRef, useState } from 'react';
import type { SynthesisFrame } from '../tts/types';

interface Props {
  frames: SynthesisFrame[];
  pcm: Int16Array;
  teacherPitch?: Float32Array | null;
  showTeacherOverlay: boolean;
  onToggleTeacher: () => void;
  teacherLoading: boolean;
  playheadFrame: number;
  onSeekFrame: (frameIndex: number) => void;
}

export function PitchWaveformPanel({
  frames,
  pcm,
  teacherPitch,
  showTeacherOverlay,
  onToggleTeacher,
  teacherLoading,
  playheadFrame,
  onSeekFrame,
}: Props) {
  const waveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const pitchPaths = useMemo(() => {
    const n = frames.length;
    if (n === 0) return { student: '', voicingArea: '', teacher: '' };
    const W = 1000;
    const H = 120;
    const fMin = 100;
    const fMax = 280;
    const mapY = (hz: number) => H - ((Math.max(fMin, Math.min(fMax, hz)) - fMin) / (fMax - fMin)) * H;

    let studentD = '';
    let prevPause = true;
    for (let i = 0; i < n; i++) {
      const fr = frames[i];
      if (fr.isPause) {
        prevPause = true;
        continue;
      }
      const x = (i / (n - 1 || 1)) * W;
      const y = mapY(fr.pitchHz);
      studentD += prevPause ? `M${x.toFixed(1)},${y.toFixed(1)}` : ` L${x.toFixed(1)},${y.toFixed(1)}`;
      prevPause = false;
    }

    // Voicing probability ribbon along bottom
    let vD = `M0,${H}`;
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1 || 1)) * W;
      const y = H - frames[i].voicing * 26;
      vD += ` L${x.toFixed(1)},${y.toFixed(1)}`;
    }
    vD += ` L${W},${H} Z`;

    let teacherD = '';
    if (teacherPitch && showTeacherOverlay) {
      let gap = true;
      for (let i = 0; i < Math.min(n, teacherPitch.length); i++) {
        const hz = teacherPitch[i];
        if (!Number.isFinite(hz)) {
          gap = true;
          continue;
        }
        const x = (i / (n - 1 || 1)) * W;
        const y = mapY(hz);
        teacherD += gap ? `M${x.toFixed(1)},${y.toFixed(1)}` : ` L${x.toFixed(1)},${y.toFixed(1)}`;
        gap = false;
      }
    }

    return { student: studentD, voicingArea: vD, teacher: teacherD };
  }, [frames, teacherPitch, showTeacherOverlay]);

  useEffect(() => {
    const canvas = waveCanvasRef.current;
    if (!canvas || pcm.length === 0) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(100, Math.floor(rect.width * dpr));
    const h = Math.max(40, Math.floor(rect.height * dpr));
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, w, h);
    const mid = h / 2;

    // Zero baseline
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = Math.max(1, dpr);
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    // Min/max envelope bars per pixel column
    ctx.fillStyle = '#334155';
    const samplesPerPx = pcm.length / w;
    for (let x = 0; x < w; x++) {
      const start = Math.floor(x * samplesPerPx);
      const end = Math.min(pcm.length, Math.max(start + 1, Math.floor((x + 1) * samplesPerPx)));
      let min = 0;
      let max = 0;
      for (let s = start; s < end; s++) {
        const v = pcm[s] / 32768;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const yTop = mid - max * (mid - 4 * dpr);
      const yBot = mid - min * (mid - 4 * dpr);
      const barH = Math.max(1, yBot - yTop);
      ctx.fillRect(x, yTop, 1, barH);
    }
  }, [pcm]);

  const playheadPct = frames.length > 0 ? Math.min(100, Math.max(0, (playheadFrame / frames.length) * 100)) : 0;
  const hovered = hoverIdx !== null ? frames[hoverIdx] : null;
  const hoveredTeacher =
    hoverIdx !== null && teacherPitch && showTeacherOverlay && Number.isFinite(teacherPitch[hoverIdx])
      ? teacherPitch[hoverIdx]
      : null;

  const handleSeek = (e: React.MouseEvent<HTMLDivElement>) => {
    if (frames.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
    onSeekFrame(Math.floor(frac * frames.length));
  };

  return (
    <div className="space-y-4">
      {/* Pitch F0 + Voicing */}
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <div className="flex items-baseline gap-2.5">
            <h3 className="text-sm font-semibold text-slate-900">Pitch Contour & Voicing</h3>
            <span className="text-xs text-slate-500">F0 Hz · solid blue student · shaded voicing</span>
          </div>
          <div className="flex items-center gap-4">
            {hovered && hoverIdx !== null && (
              <span className="text-xs font-mono tabular-nums text-slate-600">
                {(hoverIdx * 5).toFixed(0)} ms · {hovered.isPause ? '—' : `${hovered.pitchHz.toFixed(1)} Hz`}
                {hoveredTeacher !== null ? ` · SLT ${hoveredTeacher.toFixed(1)} Hz` : ''}
                {` · v=${hovered.voicing.toFixed(2)}`}
              </span>
            )}
            <button
              type="button"
              onClick={onToggleTeacher}
              disabled={teacherLoading}
              className={`px-2.5 py-1 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 ${
                showTeacherOverlay
                  ? 'bg-[#fef3c7] border-[#d97706] text-[#92400e]'
                  : 'bg-white border-[#dce2e7] text-slate-700 hover:bg-slate-50'
              }`}
            >
              {teacherLoading ? 'Loading SLT...' : showTeacherOverlay ? 'Hide HTS Teacher F0' : 'Overlay HTS Teacher F0'}
            </button>
          </div>
        </div>

        <div className="flex items-stretch gap-2">
          <div className="flex flex-col justify-between text-[10px] font-mono tabular-nums text-slate-500 py-0.5 select-none w-11 text-right shrink-0">
            <span>280 Hz</span>
            <span>190 Hz</span>
            <span>100 Hz</span>
          </div>
          <div
            className="relative flex-1 h-[116px] border border-[#dce2e7] rounded-md overflow-hidden bg-white cursor-crosshair"
            onMouseMove={(e) => {
              if (frames.length === 0) return;
              const rect = e.currentTarget.getBoundingClientRect();
              const frac = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
              setHoverIdx(Math.floor(frac * frames.length));
            }}
            onMouseLeave={() => setHoverIdx(null)}
            onClick={handleSeek}
          >
            <svg viewBox="0 0 1000 120" preserveAspectRatio="none" className="w-full h-full block">
              {[30, 60, 90].map((y) => (
                <line key={y} x1="0" y1={y} x2="1000" y2={y} stroke="#f1f5f9" strokeWidth="1" />
              ))}
              <path d={pitchPaths.voicingArea} fill="rgba(11, 110, 153, 0.11)" />
              {pitchPaths.teacher && (
                <path
                  d={pitchPaths.teacher}
                  fill="none"
                  stroke="#b45309"
                  strokeWidth="1.75"
                  strokeDasharray="6 4"
                />
              )}
              <path d={pitchPaths.student} fill="none" stroke="#0b6e99" strokeWidth="2" />
            </svg>

            {playheadFrame > 0 && (
              <div
                className="pointer-events-none absolute top-0 bottom-0 w-px bg-[#b45309]"
                style={{ left: `${playheadPct}%` }}
              />
            )}
            {hoverIdx !== null && frames.length > 0 && (
              <div
                className="pointer-events-none absolute top-0 bottom-0 border-l border-slate-900/35"
                style={{ left: `${(hoverIdx / frames.length) * 100}%` }}
              />
            )}
          </div>
        </div>
      </div>

      {/* Waveform */}
      <div>
        <div className="flex items-baseline justify-between gap-2 mb-1.5">
          <h3 className="text-sm font-semibold text-slate-900">16 kHz PCM Waveform</h3>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            {pcm.length.toLocaleString()} samples · int16 mono
          </span>
        </div>
        <div className="flex items-stretch gap-2">
          <div className="flex flex-col justify-between text-[10px] font-mono tabular-nums text-slate-500 py-0.5 select-none w-11 text-right shrink-0">
            <span>+1.0</span>
            <span>0.0</span>
            <span>-1.0</span>
          </div>
          <div
            className="relative flex-1 h-[76px] border border-[#dce2e7] rounded-md overflow-hidden bg-white cursor-pointer"
            onClick={handleSeek}
          >
            <canvas ref={waveCanvasRef} className="w-full h-full block" />
            {playheadFrame > 0 && (
              <div
                className="pointer-events-none absolute top-0 bottom-0 w-px bg-[#b45309]"
                style={{ left: `${playheadPct}%` }}
              />
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
