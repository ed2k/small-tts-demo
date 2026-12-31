import { Play, RotateCcw, Square } from 'lucide-react';
import { useMemo, useState } from 'react';
import type { EvalSummary, TrainingConfig, TrainingPoint } from '../tts/types';

interface Props {
  config: TrainingConfig;
  onConfigChange: (next: TrainingConfig) => void;
  isBusy: boolean;
  phaseLabel: string;
  prepareProgress: { done: number; total: number; phones: number } | null;
  preparedInfo: { phraseCount: number; phoneCount: number; elapsedSec: number } | null;
  points: TrainingPoint[];
  logs: string[];
  shippedEval: EvalSummary | null;
  trainedEval: EvalSummary | null;
  hasTrainedVoice: boolean;
  activeVoice: 'shipped' | 'trained';
  onPrepare: () => void;
  onStartTrain: () => void;
  onStopTrain: () => void;
  onEvaluateShipped: () => void;
  onUseTrainedVoice: () => void;
  onResetToShipped: () => void;
  onAuditionSentence: (sentence: string) => void;
  datasetSourceLabel: string;
  availablePhraseCount: number;
  evalSourceLabel: string;
  teacherLabel: string;
  onOpenDataTab: () => void;
}

const PRESETS: { label: string; desc: string; patch: Partial<TrainingConfig> }[] = [
  {
    label: 'Quick',
    desc: '120 phrases · 1,200 + 600 steps',
    patch: { phraseCount: 120, prosodySteps: 1200, acousticSteps: 600 },
  },
  {
    label: 'Balanced',
    desc: '320 phrases · 3,000 + 1,400 steps',
    patch: { phraseCount: 320, prosodySteps: 3000, acousticSteps: 1400 },
  },
  {
    label: 'Full',
    desc: '1,600 phrases · 8,500 + 3,800 steps',
    patch: { phraseCount: 1600, prosodySteps: 8500, acousticSteps: 3800 },
  },
];

function LossChart({ points, phase, title }: { points: TrainingPoint[]; phase: 'prosody' | 'acoustic'; title: string }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const filtered = useMemo(() => points.filter((p) => p.phase === phase), [points, phase]);

  const geom = useMemo(() => {
    if (filtered.length < 2) return null;
    const W = 500;
    const H = 136;
    let maxLoss = 0;
    let minLoss = Infinity;
    for (const p of filtered) {
      if (p.loss > maxLoss) maxLoss = p.loss;
      if (p.loss < minLoss) minLoss = p.loss;
    }
    maxLoss = Math.max(maxLoss, minLoss + 0.05);
    minLoss = Math.max(0, minLoss * 0.9);
    const span = maxLoss - minLoss;
    const maxStep = filtered[filtered.length - 1].totalSteps;

    const lossD = filtered
      .map((p, i) => {
        const x = (p.step / maxStep) * W;
        const y = H - ((p.loss - minLoss) / span) * (H - 12) - 6;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

    const freezeD = filtered
      .map((p, i) => {
        const x = (p.step / maxStep) * W;
        const y = H - p.frozenFraction * (H - 12) - 6;
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

    return { lossD, freezeD, minLoss, maxLoss, maxStep };
  }, [filtered]);

  const latest = filtered.length > 0 ? filtered[filtered.length - 1] : null;
  const activePt = hoverIdx !== null && filtered[hoverIdx] ? filtered[hoverIdx] : latest;

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-xs font-semibold text-slate-800">{title}</span>
        {activePt ? (
          <span className="text-[11px] font-mono tabular-nums text-slate-600">
            step {activePt.step}/{activePt.totalSteps} · loss {activePt.loss.toFixed(4)} · frozen{' '}
            {(activePt.frozenFraction * 100).toFixed(0)}%
          </span>
        ) : (
          <span className="text-[11px] text-slate-400">Waiting for training steps</span>
        )}
      </div>
      <div
        className="relative h-[136px] border border-[#dce2e7] rounded-md bg-white overflow-hidden cursor-crosshair"
        onMouseMove={(e) => {
          if (filtered.length < 2) return;
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
          setHoverIdx(Math.min(filtered.length - 1, Math.round(frac * (filtered.length - 1))));
        }}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {geom ? (
          <svg viewBox="0 0 500 136" preserveAspectRatio="none" className="w-full h-full block">
            {[34, 68, 102].map((y) => (
              <line key={y} x1="0" y1={y} x2="500" y2={y} stroke="#f1f5f9" strokeWidth="1" />
            ))}
            <path d={geom.freezeD} fill="none" stroke="#b45309" strokeWidth="1.5" strokeDasharray="5 4" />
            <path d={geom.lossD} fill="none" stroke="#0b6e99" strokeWidth="2" />
          </svg>
        ) : (
          <div className="w-full h-full flex items-center justify-center text-xs text-slate-400">
            No curve data yet
          </div>
        )}
      </div>
      <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-500">
        <span>solid: Huber-like loss</span>
        <span>dashed: quantized weight %</span>
      </div>
    </div>
  );
}

export function TrainView({
  config,
  onConfigChange,
  isBusy,
  phaseLabel,
  prepareProgress,
  preparedInfo,
  points,
  logs,
  shippedEval,
  trainedEval,
  hasTrainedVoice,
  activeVoice,
  onPrepare,
  onStartTrain,
  onStopTrain,
  onEvaluateShipped,
  onUseTrainedVoice,
  onResetToShipped,
  onAuditionSentence,
  datasetSourceLabel,
  availablePhraseCount,
  evalSourceLabel,
  teacherLabel,
  onOpenDataTab,
}: Props) {
  const effectivePhraseCount = Math.min(config.phraseCount, availablePhraseCount);
  const [sortBy, setSortBy] = useState<'index' | 'dur' | 'pitch'>('index');
  const displayEval = trainedEval ?? shippedEval;

  const sortedSentences = useMemo(() => {
    if (!displayEval) return [];
    const copy = displayEval.sentences.slice();
    if (sortBy === 'dur') copy.sort((a, b) => b.durationMaeMs - a.durationMaeMs);
    else if (sortBy === 'pitch') copy.sort((a, b) => b.pitchMaeHz - a.pitchMaeHz);
    return copy;
  }, [displayEval, sortBy]);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[360px_1fr] gap-6 items-start">
      {/* Left configuration column */}
      <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Training Pipeline</h2>
          <p className="text-xs text-slate-500 mt-1 leading-relaxed">
            Runs <span className="font-mono">prepare → fit → evaluate</span> in a browser Web Worker against{' '}
            <span className="font-mono">{teacherLabel}</span>.
          </p>
        </div>

        {/* Active Dataset Summary */}
        <div className="bg-[#f8fafc] border border-[#e2e8f0] rounded-md p-3 space-y-1.5 text-xs">
          <div className="flex items-center justify-between gap-2">
            <span className="text-slate-500">Training corpus</span>
            <button
              type="button"
              onClick={onOpenDataTab}
              className="font-medium text-[#0b6e99] hover:text-[#095c80] whitespace-nowrap"
            >
              Inspect / edit
            </button>
          </div>
          <div className="font-mono text-slate-900 truncate">{datasetSourceLabel}</div>
          <div className="text-[11px] text-slate-500 truncate">Eval: {evalSourceLabel}</div>
        </div>

        {/* Presets */}
        <div className="space-y-2">
          <div className="text-xs font-medium text-slate-600">Preset profile</div>
          <div className="grid grid-cols-3 gap-1.5">
            {PRESETS.map((pr) => {
              const active =
                config.phraseCount === pr.patch.phraseCount &&
                config.prosodySteps === pr.patch.prosodySteps &&
                config.acousticSteps === pr.patch.acousticSteps;
              return (
                <button
                  key={pr.label}
                  type="button"
                  disabled={isBusy}
                  onClick={() => onConfigChange({ ...config, ...pr.patch })}
                  className={`px-2.5 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                    active
                      ? 'bg-[#0b6e99] text-white border-[#0b6e99]'
                      : 'bg-white text-slate-700 border-[#dce2e7] hover:bg-slate-50 disabled:text-slate-400'
                  }`}
                  title={pr.desc}
                >
                  {pr.label}
                </button>
              );
            })}
          </div>
          <p className="text-[11px] font-mono tabular-nums text-slate-500">
            {effectivePhraseCount} phrases · {config.prosodySteps} prosody · {config.acousticSteps} acoustic
          </p>
        </div>

        {/* Detailed sliders */}
        <div className="border-t border-[#e8edf1] pt-4 space-y-3.5 text-xs">
          <label className="block space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-700 font-medium">Training phrases used</span>
              <span className="font-mono tabular-nums text-slate-900">
                {effectivePhraseCount} / {availablePhraseCount}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={availablePhraseCount}
              step={availablePhraseCount > 100 ? 20 : 1}
              disabled={isBusy || availablePhraseCount <= 1}
              value={effectivePhraseCount}
              onChange={(e) => onConfigChange({ ...config, phraseCount: Number(e.target.value) })}
              className="w-full"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-700 font-medium">Prosody steps (H: 141×18, 6-bit)</span>
              <span className="font-mono tabular-nums text-slate-900">{config.prosodySteps}</span>
            </div>
            <input
              type="range"
              min={200}
              max={8500}
              step={100}
              disabled={isBusy}
              value={config.prosodySteps}
              onChange={(e) => onConfigChange({ ...config, prosodySteps: Number(e.target.value) })}
              className="w-full"
            />
          </label>

          <label className="block space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-700 font-medium">Acoustic steps (A/U/O, 5-bit)</span>
              <span className="font-mono tabular-nums text-slate-900">{config.acousticSteps}</span>
            </div>
            <input
              type="range"
              min={0}
              max={3800}
              step={100}
              disabled={isBusy}
              value={config.acousticSteps}
              onChange={(e) => onConfigChange({ ...config, acousticSteps: Number(e.target.value) })}
              className="w-full"
            />
          </label>

          <div className="grid grid-cols-2 gap-3 pt-1">
            <label className="block space-y-1">
              <span className="text-slate-600">Prosody seed</span>
              <input
                type="number"
                disabled={isBusy}
                value={config.prosodySeed}
                onChange={(e) => onConfigChange({ ...config, prosodySeed: Number(e.target.value) || 0 })}
                className="w-full px-2 py-1 font-mono tabular-nums text-xs border border-[#dce2e7] rounded bg-[#f8fafc]"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-slate-600">Acoustic seed</span>
              <input
                type="number"
                disabled={isBusy}
                value={config.acousticSeed}
                onChange={(e) => onConfigChange({ ...config, acousticSeed: Number(e.target.value) || 0 })}
                className="w-full px-2 py-1 font-mono tabular-nums text-xs border border-[#dce2e7] rounded bg-[#f8fafc]"
              />
            </label>
          </div>

          <label className="flex items-center gap-2 pt-1 cursor-pointer select-none">
            <input
              type="checkbox"
              disabled={isBusy}
              checked={config.useClassifiers}
              onChange={(e) => onConfigChange({ ...config, useClassifiers: e.target.checked })}
              className="accent-[#0b6e99]"
            />
            <span className="text-slate-700">Frozen ear & segment classifier gradients</span>
          </label>

          <label className="flex items-center gap-2 cursor-pointer select-none">
            <input
              type="checkbox"
              disabled={isBusy}
              checked={config.quantizeProgressively}
              onChange={(e) => onConfigChange({ ...config, quantizeProgressively: e.target.checked })}
              className="accent-[#0b6e99]"
            />
            <span className="text-slate-700">Progressive integer grid snapping</span>
          </label>
        </div>

        {/* Execution controls */}
        <div className="border-t border-[#e8edf1] pt-4 space-y-2">
          {isBusy ? (
            <button
              type="button"
              onClick={onStopTrain}
              className="w-full flex items-center justify-center gap-2 px-4 py-2 text-sm font-medium text-white bg-rose-700 hover:bg-rose-800 rounded-md transition-colors whitespace-nowrap"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              Stop training
            </button>
          ) : (
            <button
              type="button"
              onClick={onStartTrain}
              className="w-full flex items-center justify-center gap-2 px-4 py-2 text-sm font-medium text-white bg-[#0b6e99] hover:bg-[#095c80] rounded-md transition-colors whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              Train voice in browser
            </button>
          )}

          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              disabled={isBusy}
              onClick={onPrepare}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-[#dce2e7] hover:bg-slate-50 disabled:text-slate-400 rounded-md transition-colors whitespace-nowrap"
            >
              Prepare targets
            </button>
            <button
              type="button"
              disabled={isBusy}
              onClick={onEvaluateShipped}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-[#dce2e7] hover:bg-slate-50 disabled:text-slate-400 rounded-md transition-colors whitespace-nowrap"
            >
              Evaluate shipped
            </button>
          </div>

          {hasTrainedVoice && (
            <div className="grid grid-cols-2 gap-2 pt-1">
              <button
                type="button"
                onClick={onUseTrainedVoice}
                className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                  activeVoice === 'trained'
                    ? 'bg-[#e0f2fe] border-[#0b6e99] text-[#0b6e99]'
                    : 'bg-white border-[#dce2e7] text-slate-700 hover:bg-slate-50'
                }`}
              >
                {activeVoice === 'trained' ? 'Using retrained' : 'Use retrained'}
              </button>
              <button
                type="button"
                onClick={onResetToShipped}
                className="flex items-center justify-center gap-1 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-[#dce2e7] hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
              >
                <RotateCcw className="w-3 h-3" />
                Reset shipped
              </button>
            </div>
          )}
        </div>

        {/* Status summary */}
        <div className="border-t border-[#e8edf1] pt-3 text-xs text-slate-600 space-y-1">
          <div className="flex justify-between gap-2">
            <span>State</span>
            <span className="font-mono text-slate-900 truncate">{phaseLabel}</span>
          </div>
          {prepareProgress && isBusy && (
            <div className="flex justify-between gap-2">
              <span>Teacher extraction</span>
              <span className="font-mono tabular-nums text-slate-900">
                {prepareProgress.done}/{prepareProgress.total} ({prepareProgress.phones} phones)
              </span>
            </div>
          )}
          {preparedInfo && (
            <div className="flex justify-between gap-2">
              <span>Cached targets</span>
              <span className="font-mono tabular-nums text-slate-900">
                {preparedInfo.phraseCount} phrases · {preparedInfo.phoneCount} phones
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Right telemetry & evaluation stage */}
      <div className="space-y-6 min-w-0">
        {/* Live loss curves */}
        <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900">Training Curves</h3>
            <span className="text-xs text-slate-500">
              Adam (β₁=0.9, β₂=0.99) · fixed-order grid snapping
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            <LossChart points={points} phase="prosody" title="01. Prosody Network H (141×18)" />
            <LossChart points={points} phase="acoustic" title="02. Acoustic Adaptation A/U/O" />
          </div>

          {/* Log output */}
          <div className="border-t border-[#e8edf1] pt-3">
            <div className="text-xs font-medium text-slate-600 mb-1.5">Run log</div>
            <div className="h-[104px] overflow-y-auto bg-[#f8fafc] border border-[#e2e8f0] rounded-md p-2.5 font-mono text-[11px] leading-relaxed text-slate-700 space-y-0.5">
              {logs.length === 0 ? (
                <div className="text-slate-400">
                  Click "Evaluate shipped" to measure the built-in voice against CMU ARCTIC SLT 1.05, or "Train voice in browser" to rebuild H, A, U, O from scratch.
                </div>
              ) : (
                logs.map((line, i) => <div key={i}>{line}</div>)
              )}
            </div>
          </div>
        </div>

        {/* Held-out Evaluation */}
        <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Held-Out Evaluation</h3>
              <p className="text-xs text-slate-500 mt-0.5">
                {evalSourceLabel} compared to {teacherLabel} teacher trees.
              </p>
            </div>
            <div className="flex items-center gap-1 p-0.5 bg-[#f1f5f9] rounded border border-[#e2e8f0] text-xs">
              {(['index', 'dur', 'pitch'] as const).map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setSortBy(k)}
                  className={`px-2 py-0.5 rounded transition-colors whitespace-nowrap ${
                    sortBy === k ? 'bg-white text-slate-900 font-medium shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {k === 'index' ? 'Order' : k === 'dur' ? 'Dur MAE' : 'Pitch MAE'}
                </button>
              ))}
            </div>
          </div>

          {/* Comparison metrics strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-y border-[#e8edf1] py-3">
            <div>
              <div className="text-[11px] text-slate-500">Shipped duration MAE</div>
              <div className="font-mono tabular-nums text-lg font-semibold text-slate-900">
                {shippedEval ? shippedEval.durationMaeMs.toFixed(2) : '11.09'}
                <span className="text-xs font-normal text-slate-500 ml-1">ms</span>
              </div>
              <div className="text-[11px] text-slate-400">
                {shippedEval ? `${shippedEval.totalPhones} phones measured` : 'repo reference'}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Shipped pitch MAE</div>
              <div className="font-mono tabular-nums text-lg font-semibold text-slate-900">
                {shippedEval ? shippedEval.pitchMaeHz.toFixed(2) : '7.12'}
                <span className="text-xs font-normal text-slate-500 ml-1">Hz</span>
              </div>
              <div className="text-[11px] text-slate-400">
                {shippedEval ? `${shippedEval.totalVoicedPoints} voiced pts` : 'repo reference'}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Retrained duration MAE</div>
              <div className="font-mono tabular-nums text-lg font-semibold text-[#0b6e99]">
                {trainedEval ? trainedEval.durationMaeMs.toFixed(2) : '—'}
                {trainedEval && <span className="text-xs font-normal text-slate-500 ml-1">ms</span>}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Retrained pitch MAE</div>
              <div className="font-mono tabular-nums text-lg font-semibold text-[#0b6e99]">
                {trainedEval ? trainedEval.pitchMaeHz.toFixed(2) : '—'}
                {trainedEval && <span className="text-xs font-normal text-slate-500 ml-1">Hz</span>}
              </div>
            </div>
          </div>

          {displayEval ? (
            <div className="max-h-[280px] overflow-y-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead className="sticky top-0 bg-white border-b border-[#dce2e7] text-slate-500">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Sentence (click to load)</th>
                    <th className="py-2 px-2 font-medium text-right whitespace-nowrap">Phones</th>
                    <th className="py-2 px-2 font-medium text-right whitespace-nowrap">Dur MAE</th>
                    <th className="py-2 pl-2 font-medium text-right whitespace-nowrap">Pitch MAE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#eef2f5]">
                  {sortedSentences.map((s) => (
                    <tr key={s.sentence} className="hover:bg-[#f8fafc] transition-colors">
                      <td className="py-1.5 pr-3">
                        <button
                          type="button"
                          onClick={() => onAuditionSentence(s.sentence)}
                          className="text-left text-slate-800 hover:text-[#0b6e99] transition-colors"
                        >
                          {s.sentence}
                        </button>
                      </td>
                      <td className="py-1.5 px-2 text-right font-mono tabular-nums text-slate-600">
                        {s.phones}
                      </td>
                      <td className="py-1.5 px-2 text-right font-mono tabular-nums text-slate-900">
                        {s.durationMaeMs.toFixed(2)} ms
                      </td>
                      <td className="py-1.5 pl-2 text-right font-mono tabular-nums text-slate-900">
                        {s.pitchMaeHz.toFixed(2)} Hz
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="py-8 text-center text-xs text-slate-500">
              Click "Evaluate shipped" or finish a training run to inspect per-sentence errors on all 30 test phrases.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
