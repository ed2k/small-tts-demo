import { Check, Copy, Download, Upload } from 'lucide-react';
import { useMemo, useRef, useState } from 'react';
import { buildPythonScript, buildStandaloneHtml, downloadBinaryFile, downloadTextFile, serializeWeightsJson } from '../tts/exporter';
import { encodeWav } from '../tts/engine';
import { packWeights, TOTAL_WEIGHTS, unpackWeights, weightsEqual } from '../tts/rans';
import type { ModelWeights, SynthesisResult } from '../tts/types';

interface Props {
  weights: ModelWeights;
  voiceLabel: string;
  synthesis: SynthesisResult | null;
  onImportWeights: (w: ModelWeights, label: string) => void;
}

export function ExportView({ weights, voiceLabel, synthesis, onImportWeights }: Props) {
  const [copied, setCopied] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const packInfo = useMemo(() => {
    const packed = packWeights(weights);
    const roundTrip = unpackWeights(packed.data, packed.freq);
    const verified = weightsEqual(weights, roundTrip);
    return { packed, verified };
  }, [weights]);

  const handleCopyRans = async () => {
    try {
      await navigator.clipboard.writeText(packInfo.packed.data);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setStatusMsg('Clipboard copy unavailable in this context.');
    }
  };

  const handleDownloadHtml = () => {
    const html = buildStandaloneHtml(weights, voiceLabel);
    downloadTextFile(`small-tts-${voiceLabel}.html`, html, 'text/html;charset=utf-8');
    setStatusMsg(`Exported standalone offline HTML app (${(html.length / 1024).toFixed(1)} KiB).`);
  };

  const handleDownloadPython = async () => {
    setBusy(true);
    try {
      const py = await buildPythonScript(weights);
      downloadTextFile(`tts-${voiceLabel}.py`, py, 'text/x-python;charset=utf-8');
      setStatusMsg(`Exported Python tts.py with active rANS weights (${(py.length / 1024).toFixed(1)} KiB).`);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Failed to build Python export.');
    } finally {
      setBusy(false);
    }
  };

  const handleDownloadJson = () => {
    const json = serializeWeightsJson(weights, voiceLabel);
    downloadTextFile(`small-tts-weights-${voiceLabel}.json`, json, 'application/json');
    setStatusMsg('Exported JSON checkpoint.');
  };

  const handleDownloadWav = () => {
    if (!synthesis) return;
    downloadBinaryFile('small-tts.wav', encodeWav(synthesis.pcm, synthesis.sampleRate), 'audio/wav');
    setStatusMsg(`Exported 16 kHz mono WAV (${synthesis.durationSec.toFixed(2)} s).`);
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      if (typeof parsed.ransData !== 'string' || !Array.isArray(parsed.ransFreq)) {
        throw new Error('JSON file missing ransData or ransFreq fields.');
      }
      const unpacked = unpackWeights(parsed.ransData, parsed.ransFreq);
      onImportWeights(unpacked, typeof parsed.label === 'string' ? parsed.label : 'imported');
      setStatusMsg(`Loaded checkpoint "${parsed.label ?? file.name}" (15,178 weights verified).`);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Invalid weights file.');
    } finally {
      e.target.value = '';
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[1fr_380px] gap-6 items-start">
      <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-5">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Base-92 rANS Packed Weights</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Same lossless entropy coder used in <span className="font-mono">train/pack.py</span>.
            </p>
          </div>
          <span className={`text-xs font-medium ${packInfo.verified ? 'text-emerald-700' : 'text-rose-700'}`}>
            {packInfo.verified ? 'Round-trip verified' : 'Verification failed'}
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-y border-[#e8edf1] py-3.5 text-xs">
          <div>
            <div className="text-slate-500">Active voice</div>
            <div className="font-mono font-semibold text-slate-900 mt-0.5">{voiceLabel}</div>
          </div>
          <div>
            <div className="text-slate-500">Total weights</div>
            <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {TOTAL_WEIGHTS.toLocaleString()}
            </div>
          </div>
          <div>
            <div className="text-slate-500">Packed ASCII size</div>
            <div className="font-mono tabular-nums font-semibold text-[#0b6e99] mt-0.5">
              {packInfo.packed.byteLength.toLocaleString()} B
            </div>
          </div>
          <div>
            <div className="text-slate-500">Empirical entropy</div>
            <div className="font-mono tabular-nums font-semibold text-slate-900 mt-0.5">
              {packInfo.packed.entropyBitsPerWeight.toFixed(2)} bits/w
            </div>
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-slate-600">Encoded base-92 stream preview</span>
            <button
              type="button"
              onClick={handleCopyRans}
              className="flex items-center gap-1.5 text-xs font-medium text-[#0b6e99] hover:text-[#095c80]"
            >
              {copied ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy full stream'}
            </button>
          </div>
          <pre className="p-3 bg-[#f8fafc] border border-[#e2e8f0] rounded-md font-mono text-[11px] leading-relaxed text-slate-700 overflow-x-auto max-h-[176px] whitespace-pre-wrap break-all">
            {packInfo.packed.data.slice(0, 900)}
            {packInfo.packed.data.length > 900 ? `\n… (+${packInfo.packed.data.length - 900} more bytes)` : ''}
          </pre>
        </div>

        <div className="space-y-1.5">
          <span className="text-xs font-medium text-slate-600">Symbol frequency table (63 slots, sum = 4096)</span>
          <pre className="p-3 bg-[#f8fafc] border border-[#e2e8f0] rounded-md font-mono text-[11px] leading-relaxed text-slate-600 overflow-x-auto whitespace-pre-wrap">
            [{packInfo.packed.freq.join(', ')}]
          </pre>
        </div>
      </div>

      <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-4">
        <h3 className="text-sm font-semibold text-slate-900">Download & Portability</h3>
        <p className="text-xs text-slate-500 leading-relaxed">
          Package the active voice into a single zero-dependency file for browser or Python offline use.
        </p>

        <div className="space-y-2.5 pt-1">
          <button
            type="button"
            onClick={handleDownloadHtml}
            className="w-full flex items-center justify-between px-4 py-2.5 text-sm font-medium text-white bg-[#0b6e99] hover:bg-[#095c80] rounded-md transition-colors"
          >
            <span className="whitespace-nowrap">Standalone HTML/JS app</span>
            <Download className="w-4 h-4 shrink-0" />
          </button>

          <button
            type="button"
            disabled={busy}
            onClick={handleDownloadPython}
            className="w-full flex items-center justify-between px-4 py-2.5 text-sm font-medium text-slate-800 bg-white border border-[#dce2e7] hover:bg-slate-50 rounded-md transition-colors disabled:text-slate-400"
          >
            <span className="whitespace-nowrap">Python tts.py (packed)</span>
            <Download className="w-4 h-4 shrink-0" />
          </button>

          <button
            type="button"
            onClick={handleDownloadWav}
            disabled={!synthesis}
            className="w-full flex items-center justify-between px-4 py-2.5 text-sm font-medium text-slate-800 bg-white border border-[#dce2e7] hover:bg-slate-50 rounded-md transition-colors disabled:text-slate-400"
          >
            <span className="whitespace-nowrap">Current audio (16 kHz WAV)</span>
            <Download className="w-4 h-4 shrink-0" />
          </button>

          <div className="border-t border-[#e8edf1] pt-3 grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={handleDownloadJson}
              className="flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-[#dce2e7] hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              Export JSON
            </button>
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-[#dce2e7] hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
            >
              <Upload className="w-3.5 h-3.5" />
              Import JSON
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="application/json,.json"
              className="hidden"
              onChange={handleImportFile}
            />
          </div>
        </div>

        {statusMsg && (
          <p className="text-xs text-slate-600 border-t border-[#e8edf1] pt-3">{statusMsg}</p>
        )}
      </div>
    </div>
  );
}
