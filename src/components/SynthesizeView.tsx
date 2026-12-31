import { Download, Play, Square } from 'lucide-react';
import { useState } from 'react';
import { PHONE_NAMES } from '../tts/frontend';
import type { SynthesisResult } from '../tts/types';
import { PitchWaveformPanel } from './PitchWaveformPanel';
import { SpectrogramCanvas } from './SpectrogramCanvas';

const SAMPLE_PROMPTS = [
  'The rain has stopped, and the sun is coming out again.',
  'Can you hear my voice?',
  'There are 42 samples ready for synthesis today.',
  'My phone was still on the table when I came back.',
  'Natural speech synthesis in fifteen thousand integer weights.',
];

interface Props {
  text: string;
  onTextChange: (val: string) => void;
  synthesis: SynthesisResult | null;
  error: string | null;
  activeVoice: 'shipped' | 'trained';
  hasTrainedVoice: boolean;
  onSelectVoice: (voice: 'shipped' | 'trained') => void;
  isPlaying: boolean;
  playheadFrame: number;
  onPlay: (startFrame?: number) => void;
  onStop: () => void;
  onDownloadWav: () => void;
  showTeacherOverlay: boolean;
  onToggleTeacher: () => void;
  teacherLoading: boolean;
}

export function SynthesizeView({
  text,
  onTextChange,
  synthesis,
  error,
  activeVoice,
  hasTrainedVoice,
  onSelectVoice,
  isPlaying,
  playheadFrame,
  onPlay,
  onStop,
  onDownloadWav,
  showTeacherOverlay,
  onToggleTeacher,
  teacherLoading,
}: Props) {
  const [selectedSpanIndex, setSelectedSpanIndex] = useState<number | null>(null);
  const selectedSpan =
    selectedSpanIndex !== null && synthesis ? synthesis.spans[selectedSpanIndex] ?? null : null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[360px_1fr] gap-6 items-start">
      {/* Left control column */}
      <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-5">
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <label htmlFor="tts-input" className="text-sm font-semibold text-slate-900">
              Text Input
            </label>
            <span className="text-xs font-mono tabular-nums text-slate-500">
              {text.length} chars
            </span>
          </div>
          <textarea
            id="tts-input"
            value={text}
            onChange={(e) => {
              setSelectedSpanIndex(null);
              onTextChange(e.target.value);
            }}
            rows={4}
            placeholder="Enter English text or digits..."
            className="w-full px-3 py-2.5 text-sm leading-relaxed text-slate-900 bg-[#f8fafc] border border-[#dce2e7] rounded-md resize-y focus:bg-white focus:border-[#0b6e99] focus:outline-none"
          />
          {error && (
            <p className="text-xs text-rose-700 font-medium">{error}</p>
          )}
        </div>

        {/* Sample phrase selectors */}
        <div className="space-y-1.5">
          <div className="text-xs font-medium text-slate-500">Sample utterances</div>
          <div className="flex flex-col items-start gap-1">
            {SAMPLE_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                onClick={() => {
                  setSelectedSpanIndex(null);
                  onTextChange(prompt);
                }}
                className="text-left text-xs text-slate-600 hover:text-[#0b6e99] transition-colors truncate max-w-full py-0.5"
              >
                {prompt}
              </button>
            ))}
          </div>
        </div>

        <div className="border-t border-[#e8edf1] pt-4 space-y-3">
          {/* Active voice toggle */}
          <div className="flex items-center justify-between gap-3">
            <span className="text-xs font-medium text-slate-600">Model weights</span>
            <div className="flex items-center p-0.5 bg-[#f1f5f9] rounded-md border border-[#e2e8f0]">
              <button
                type="button"
                onClick={() => onSelectVoice('shipped')}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  activeVoice === 'shipped'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Shipped
              </button>
              <button
                type="button"
                disabled={!hasTrainedVoice}
                onClick={() => onSelectVoice('trained')}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  activeVoice === 'trained'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : hasTrainedVoice
                    ? 'text-slate-600 hover:text-slate-900'
                    : 'text-slate-400 cursor-not-allowed'
                }`}
              >
                Retrained
              </button>
            </div>
          </div>

          {/* Primary transport actions */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => (isPlaying ? onStop() : onPlay())}
              disabled={!synthesis}
              className="flex-1 flex items-center justify-center gap-2 px-4 py-2 text-sm font-medium text-white bg-[#0b6e99] hover:bg-[#095c80] disabled:bg-slate-300 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              {isPlaying ? <Square className="w-3.5 h-3.5 fill-current" /> : <Play className="w-3.5 h-3.5 fill-current" />}
              {isPlaying ? 'Stop' : 'Play audio'}
            </button>
            <button
              type="button"
              onClick={onDownloadWav}
              disabled={!synthesis}
              className="flex items-center justify-center gap-1.5 px-3.5 py-2 text-sm font-medium text-slate-700 bg-white border border-[#dce2e7] hover:bg-slate-50 disabled:text-slate-400 rounded-md transition-colors whitespace-nowrap shrink-0"
              title="Download 16 kHz mono WAV"
            >
              <Download className="w-3.5 h-3.5" />
              WAV
            </button>
          </div>
        </div>

        {/* Readout metrics */}
        {synthesis && (
          <div className="border-t border-[#e8edf1] pt-4 grid grid-cols-2 gap-y-3 gap-x-4 text-xs">
            <div>
              <div className="text-slate-500">Duration</div>
              <div className="font-mono tabular-nums text-base font-semibold text-slate-900">
                {synthesis.durationSec.toFixed(2)}
                <span className="text-xs font-normal text-slate-500 ml-1">s</span>
              </div>
            </div>
            <div>
              <div className="text-slate-500">PCM size</div>
              <div className="font-mono tabular-nums text-base font-semibold text-slate-900">
                {((synthesis.pcm.length * 2) / 1024).toFixed(1)}
                <span className="text-xs font-normal text-slate-500 ml-1">KiB</span>
              </div>
            </div>
            <div>
              <div className="text-slate-500">Frames (5 ms)</div>
              <div className="font-mono tabular-nums text-sm font-semibold text-slate-900">
                {synthesis.frames.length.toLocaleString()}
              </div>
            </div>
            <div>
              <div className="text-slate-500">Phones planned</div>
              <div className="font-mono tabular-nums text-sm font-semibold text-slate-900">
                {synthesis.spans.length}
              </div>
            </div>
          </div>
        )}

        {/* Pronunciation breakdown */}
        {synthesis && synthesis.phrases.length > 0 && (
          <div className="border-t border-[#e8edf1] pt-4 space-y-2.5">
            <div className="flex items-baseline justify-between">
              <h3 className="text-xs font-semibold text-slate-700">Pronunciation (G2P)</h3>
              <span className="text-[11px] text-slate-500">dict · rules · suffix</span>
            </div>
            <div className="flex flex-wrap gap-x-3 gap-y-1.5 text-xs leading-relaxed">
              {synthesis.phrases.map((ph, pi) =>
                ph.pronunciations.map((pr, wi) => (
                  <button
                    key={`${pi}-${wi}`}
                    type="button"
                    onClick={() => {
                      const idx = synthesis.spans.findIndex(
                        (s) => s.phraseIndex === pi && s.wordIndex === wi
                      );
                      if (idx >= 0) {
                        setSelectedSpanIndex(idx);
                        onPlay(synthesis.spans[idx].startFrame);
                      }
                    }}
                    className="group text-left hover:text-[#0b6e99] transition-colors"
                    title={`${pr.word} (${pr.source})`}
                  >
                    <span className="text-slate-800 group-hover:text-[#0b6e99] font-medium">
                      {pr.word}
                    </span>
                    <span className="font-mono text-slate-500 ml-1">/{pr.phones}/</span>
                  </button>
                ))
              )}
            </div>
          </div>
        )}
      </div>

      {/* Right visualization stage */}
      <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-6 min-w-0">
        {synthesis ? (
          <>
            <SpectrogramCanvas
              frames={synthesis.frames}
              playheadFrame={playheadFrame}
              selectedSpanIndex={selectedSpanIndex}
              onSeekFrame={(idx) => onPlay(idx)}
              onSelectSpan={setSelectedSpanIndex}
            />

            <PitchWaveformPanel
              frames={synthesis.frames}
              pcm={synthesis.pcm}
              teacherPitch={synthesis.teacherPitch}
              showTeacherOverlay={showTeacherOverlay}
              onToggleTeacher={onToggleTeacher}
              teacherLoading={teacherLoading}
              playheadFrame={playheadFrame}
              onSeekFrame={(idx) => onPlay(idx)}
            />

            {/* Phone alignment timeline */}
            <div className="border-t border-[#e8edf1] pt-4 space-y-2">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-900">Phone Duration Alignment</h3>
                <span className="text-xs font-mono tabular-nums text-slate-600">
                  {selectedSpan
                    ? `/${selectedSpan.char}/ · ${PHONE_NAMES[selectedSpan.char] ?? selectedSpan.char} · ${
                        selectedSpan.frames * 5
                      } ms (${selectedSpan.frames} frames)`
                    : 'Click any phone segment to audition'}
                </span>
              </div>

              <div className="flex items-stretch h-10 border border-[#dce2e7] rounded-md overflow-hidden bg-[#f8fafc]">
                {synthesis.frames.length > 0 &&
                  (() => {
                    const total = synthesis.frames.length;
                    const blocks: { key: string; label: string; spanIdx: number; start: number; len: number; isPause: boolean }[] = [];
                    let cursor = 0;
                    for (let i = 0; i < synthesis.spans.length; i++) {
                      const sp = synthesis.spans[i];
                      if (sp.startFrame > cursor) {
                        blocks.push({
                          key: `pau-${cursor}`,
                          label: '',
                          spanIdx: -1,
                          start: cursor,
                          len: sp.startFrame - cursor,
                          isPause: true,
                        });
                      }
                      blocks.push({
                        key: `sp-${i}`,
                        label: sp.char,
                        spanIdx: i,
                        start: sp.startFrame,
                        len: sp.frames,
                        isPause: false,
                      });
                      cursor = sp.startFrame + sp.frames;
                    }
                    if (cursor < total) {
                      blocks.push({
                        key: `pau-end`,
                        label: '',
                        spanIdx: -1,
                        start: cursor,
                        len: total - cursor,
                        isPause: true,
                      });
                    }
                    return blocks.map((b) => {
                      const widthPct = (b.len / total) * 100;
                      const isSel = b.spanIdx >= 0 && b.spanIdx === selectedSpanIndex;
                      if (b.isPause) {
                        return (
                          <div
                            key={b.key}
                            style={{ width: `${widthPct}%` }}
                            className="bg-[#f1f5f9] border-r border-[#e2e8f0] last:border-r-0"
                            title={`pause (${b.len * 5} ms)`}
                          />
                        );
                      }
                      return (
                        <button
                          key={b.key}
                          type="button"
                          onClick={() => {
                            setSelectedSpanIndex(b.spanIdx);
                            onPlay(b.start);
                          }}
                          style={{ width: `${widthPct}%` }}
                          className={`flex items-center justify-center font-mono text-[11px] border-r border-[#e2e8f0] last:border-r-0 transition-colors overflow-hidden ${
                            isSel
                              ? 'bg-[#0b6e99] text-white font-semibold'
                              : 'bg-white text-slate-700 hover:bg-[#e0f2fe]'
                          }`}
                          title={`/${b.label}/ — ${b.len * 5} ms`}
                        >
                          {widthPct >= 1.8 ? b.label : ''}
                        </button>
                      );
                    });
                  })()}
              </div>
            </div>
          </>
        ) : (
          <div className="h-[420px] flex flex-col items-center justify-center text-center text-sm text-slate-500">
            <p>Enter English text or digits on the left to synthesize speech and inspect its spectrum.</p>
          </div>
        )}
      </div>
    </div>
  );
}
