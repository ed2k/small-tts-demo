import { useEffect, useMemo, useRef, useState } from 'react';
import { buildAcousticInputNames, buildProsodyLabelNames } from '../tts/engine';
import { readWordWithTrace, splitPhrases, wordsToPhones } from '../tts/frontend';
import { computeWeightHistogram } from '../tts/rans';
import { buildHtsLabels } from '../tts/teacher';
import type { ModelWeights } from '../tts/types';

interface Props {
  weights: ModelWeights;
  voiceLabel: string;
}

type MatrixKey = 'H' | 'A' | 'U' | 'O';

const MATRIX_META: Record<MatrixKey, { rows: number; cols: number; limit: number; title: string; role: string }> = {
  H: {
    rows: 141,
    cols: 18,
    limit: 31,
    title: 'H (Prosody MLP)',
    role: '138 inputs → 18 tanh → 3 outputs (logdur, f0 start, f0 end) · 6-bit integers',
  },
  A: {
    rows: 210,
    cols: 44,
    limit: 15,
    title: 'A (Acoustic Layer 1)',
    role: '210 quadratic phone features → 44 tanh hidden units · 5-bit integers',
  },
  U: {
    rows: 40,
    cols: 44,
    limit: 15,
    title: 'U (Acoustic Layer 2)',
    role: '44 hidden units → 40 tanh hidden units · 5-bit integers',
  },
  O: {
    rows: 41,
    cols: 40,
    limit: 15,
    title: 'O (Acoustic Output)',
    role: '40 hidden units → 1 voicing + 40 log-energy bands · 5-bit integers',
  },
};

export function InspectView({ weights, voiceLabel }: Props) {
  const [matrixKey, setMatrixKey] = useState<MatrixKey>('H');
  const [hoverCell, setHoverCell] = useState<{ row: number; col: number; val: number } | null>(null);
  const [probeWord, setProbeWord] = useState('synthesizer');
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const meta = MATRIX_META[matrixKey];
  const mat = weights[matrixKey];

  const rowNames = useMemo(() => {
    if (matrixKey === 'H') return buildProsodyLabelNames();
    if (matrixKey === 'A') return buildAcousticInputNames();
    if (matrixKey === 'U') return Array.from({ length: 40 }, (_, i) => `hidden2[${i}]`);
    return ['voicing logit', ...Array.from({ length: 40 }, (_, i) => `band[${i}]`)];
  }, [matrixKey]);

  const histogram = useMemo(() => computeWeightHistogram(mat, meta.limit), [mat, meta.limit]);
  const maxHist = useMemo(() => Math.max(1, ...histogram.map((h) => h.count)), [histogram]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = meta.rows;
    canvas.height = meta.cols;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(meta.rows, meta.cols);
    const d = img.data;
    for (let r = 0; r < meta.rows; r++) {
      for (let c = 0; c < meta.cols; c++) {
        const val = mat[r * meta.cols + c];
        const norm = val / meta.limit; // -1..+1
        let R = 255;
        let G = 255;
        let B = 255;
        if (norm > 0) {
          R = Math.round(255 - norm * 244);
          G = Math.round(255 - norm * 145);
          B = Math.round(255 - norm * 102);
        } else if (norm < 0) {
          const k = -norm;
          R = Math.round(255 - k * 75);
          G = Math.round(255 - k * 172);
          B = Math.round(255 - k * 246);
        }
        const idx = (c * meta.rows + r) * 4;
        d[idx] = R;
        d[idx + 1] = G;
        d[idx + 2] = B;
        d[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [mat, meta]);

  const traceInfo = useMemo(() => {
    const clean = probeWord.toLowerCase().replace(/[^a-z]/g, '');
    if (!clean) return null;
    const traced = readWordWithTrace(clean);
    const { tokens } = wordsToPhones([clean]);
    const hts = buildHtsLabels([clean], '.', tokens);
    return { word: clean, ...traced, hts };
  }, [probeWord]);

  const samplePhraseInfo = useMemo(() => {
    const parsed = splitPhrases(probeWord);
    return parsed[0] ?? null;
  }, [probeWord]);

  return (
    <div className="space-y-6">
      {/* Architecture signal flow diagram */}
      <div className="bg-white border border-[#dce2e7] rounded-lg p-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
          <h2 className="text-sm font-semibold text-slate-900">Architecture Signal Flow</h2>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            Active weights: {voiceLabel} · 15,178 total integers
          </span>
        </div>
        <svg viewBox="0 0 980 110" className="w-full h-auto">
          {[
            { x: 10, w: 145, t: 'Text & Rules', s: '346 dict + 78 rules', k: 'G2P phones' },
            { x: 185, w: 165, t: 'Prosody MLP (H)', s: '141 × 18 · 6-bit', k: 'dur + f0 curve' },
            { x: 380, w: 185, t: 'Acoustic MLP (A,U,O)', s: '210→44→40→41 · 5-bit', k: 'voicing + 40 bands' },
            { x: 595, w: 160, t: 'EQ & Shaper', s: '40-band curve', k: 'bursts & formants' },
            { x: 785, w: 185, t: 'Cepstral Vocoder', s: '256-pt FFT · 5 ms hop', k: '16 kHz mono PCM' },
          ].map((box, i) => (
            <g key={box.t}>
              <rect
                x={box.x}
                y={16}
                width={box.w}
                height={76}
                rx={6}
                fill="#f8fafc"
                stroke="#cbd5e1"
                strokeWidth="1"
              />
              <text x={box.x + 12} y={40} fontSize="13" fontWeight="600" fill="#0f172a">
                {box.t}
              </text>
              <text x={box.x + 12} y={59} fontSize="11" fontFamily="JetBrains Mono, monospace" fill="#475569">
                {box.s}
              </text>
              <text x={box.x + 12} y={78} fontSize="11" fill="#0b6e99">
                {box.k}
              </text>
              {i < 4 && (
                <path
                  d={`M${box.x + box.w + 4} 54 L${box.x + box.w + 26} 54 M${box.x + box.w + 20} 49 L${box.x + box.w + 26} 54 L${box.x + box.w + 20} 59`}
                  fill="none"
                  stroke="#64748b"
                  strokeWidth="1.5"
                />
              )}
            </g>
          ))}
        </svg>
      </div>

      {/* Weight matrix inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-[1fr_360px] gap-6 items-start">
        <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-4 min-w-0">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">{meta.title}</h3>
              <p className="text-xs text-slate-500 mt-0.5">{meta.role}</p>
            </div>
            <div className="flex items-center gap-1 p-0.5 bg-[#f1f5f9] rounded-md border border-[#e2e8f0]">
              {(['H', 'A', 'U', 'O'] as MatrixKey[]).map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => {
                    setMatrixKey(k);
                    setHoverCell(null);
                  }}
                  className={`px-3 py-1 text-xs font-mono font-medium rounded transition-colors ${
                    matrixKey === k ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {k}
                </button>
              ))}
            </div>
          </div>

          <div
            className="relative h-[240px] border border-[#dce2e7] rounded-md overflow-hidden bg-white cursor-crosshair"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const xFrac = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / rect.width));
              const yFrac = Math.max(0, Math.min(0.9999, (e.clientY - rect.top) / rect.height));
              const row = Math.floor(xFrac * meta.rows);
              const col = Math.floor(yFrac * meta.cols);
              setHoverCell({ row, col, val: mat[row * meta.cols + col] });
            }}
            onMouseLeave={() => setHoverCell(null)}
          >
            <canvas
              ref={canvasRef}
              className="w-full h-full block"
              style={{ imageRendering: 'pixelated' }}
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums text-slate-600">
            <span>
              {hoverCell
                ? `row ${hoverCell.row} (${rowNames[hoverCell.row] ?? ''}) · col ${hoverCell.col} · value = ${
                    hoverCell.val > 0 ? '+' : ''
                  }${hoverCell.val}`
                : `Shape ${meta.rows} × ${meta.cols} (${(meta.rows * meta.cols).toLocaleString()} weights) — hover heatmap`}
            </span>
            <div className="flex items-center gap-2 text-[11px] text-slate-500">
              <span>-{meta.limit}</span>
              <div
                className="w-24 h-2 rounded-sm border border-[#dce2e7]"
                style={{ background: 'linear-gradient(90deg, #b45309 0%, #ffffff 50%, #0b6e99 100%)' }}
              />
              <span>+{meta.limit}</span>
            </div>
          </div>

          {/* Integer weight histogram */}
          <div className="border-t border-[#e8edf1] pt-4">
            <div className="flex items-baseline justify-between mb-2">
              <span className="text-xs font-semibold text-slate-700">Quantized Integer Distribution</span>
              <span className="text-[11px] font-mono tabular-nums text-slate-500">
                [{ -meta.limit }, +{ meta.limit }]
              </span>
            </div>
            <div className="h-[88px] flex items-end gap-[2px] border-b border-[#dce2e7] pb-0.5">
              {histogram.map((bin) => (
                <div
                  key={bin.value}
                  className="flex-1 bg-[#0b6e99]/80 hover:bg-[#0b6e99] transition-colors rounded-t-[1px]"
                  style={{ height: `${(bin.count / maxHist) * 100}%`, minHeight: bin.count > 0 ? 2 : 0 }}
                  title={`weight ${bin.value}: ${bin.count} occurrences`}
                />
              ))}
            </div>
          </div>
        </div>

        {/* G2P Rule Trace & HTS Label Inspector */}
        <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">G2P Rule Tracer</h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Inspect dictionary lookups, longest-match spelling rules, and HTS context labels.
            </p>
          </div>
          <input
            type="text"
            value={probeWord}
            onChange={(e) => setProbeWord(e.target.value)}
            placeholder="Type an English word..."
            className="w-full px-3 py-2 text-sm font-mono bg-[#f8fafc] border border-[#dce2e7] rounded-md focus:bg-white focus:border-[#0b6e99] focus:outline-none"
          />

          {traceInfo ? (
            <div className="space-y-4">
              <div className="flex items-baseline justify-between text-xs border-b border-[#e8edf1] pb-2">
                <span className="text-slate-600">
                  Source: <span className="font-mono text-slate-900">{traceInfo.source}</span>
                </span>
                <span className="font-mono font-semibold text-[#0b6e99]">/{traceInfo.phones}/</span>
              </div>

              <div className="max-h-[168px] overflow-y-auto">
                <table className="w-full text-xs border-collapse">
                  <thead className="text-slate-500 border-b border-[#e8edf1]">
                    <tr>
                      <th className="py-1 text-left font-medium">Letters</th>
                      <th className="py-1 text-left font-medium">Phone</th>
                      <th className="py-1 text-left font-medium">Rule</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#f1f5f9]">
                    {traceInfo.trace.map((st, idx) => (
                      <tr key={idx}>
                        <td className="py-1 font-mono text-slate-800 pr-2">{st.slice}</td>
                        <td className="py-1 font-mono font-semibold text-[#0b6e99] pr-2">{st.output}</td>
                        <td className="py-1 text-slate-600">{st.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="border-t border-[#e8edf1] pt-3 space-y-1.5">
                <div className="text-xs font-medium text-slate-600">
                  Sample HTS context label (for <span className="font-mono">slt.htsvoice</span>)
                </div>
                <div className="p-2 bg-[#f8fafc] border border-[#e2e8f0] rounded font-mono text-[10px] leading-relaxed text-slate-700 break-all max-h-[108px] overflow-y-auto">
                  {traceInfo.hts[0] ?? '—'}
                </div>
              </div>
            </div>
          ) : samplePhraseInfo ? (
            <p className="text-xs text-slate-500">Enter a single word with letters A–Z to trace spelling rules.</p>
          ) : (
            <p className="text-xs text-slate-500">Enter a word above.</p>
          )}
        </div>
      </div>
    </div>
  );
}
