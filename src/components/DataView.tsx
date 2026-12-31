import { Play, Search, Trash2, Upload } from 'lucide-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { parseUploadedTrainingText, STARTER_CUSTOM_CORPUS } from '../tts/dataset';
import { P, PHONE_NAMES, wordsToPhones } from '../tts/frontend';
import type { DatasetPhraseInfo, DatasetStats, PhraseTargetPreview } from '../tts/types';

interface Props {
  datasetMode: 'bundled' | 'custom';
  onModeChange: (mode: 'bundled' | 'custom') => void;
  customText: string;
  onCustomTextChange: (val: string) => void;
  customTestText: string;
  onCustomTestTextChange: (val: string) => void;
  useCustomTest: boolean;
  onUseCustomTestChange: (val: boolean) => void;
  customTeacherName: string | null;
  onUploadCustomTeacher: (file: File) => void;
  onClearCustomTeacher: () => void;
  stats: DatasetStats;
  bundledLoading: boolean;
  onRequestPhrasePreview: (phrase: DatasetPhraseInfo) => void;
  phrasePreview: PhraseTargetPreview | null;
  previewLoading: boolean;
  onAuditionPhrase: (sentence: string) => void;
  onProceedToTrain: () => void;
}

type FilterMode = 'all' | 'questions' | 'oov' | 'duplicates' | 'overlaps';

function TeacherSpecCanvas({ preview }: { preview: PhraseTargetPreview }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || preview.numSpectrumFrames === 0) return;
    const width = preview.numSpectrumFrames;
    const height = 40;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let min = Infinity;
    let max = -Infinity;
    const spec = preview.spectrumFrames;
    for (let i = 0; i < spec.length; i++) {
      if (spec[i] < min) min = spec[i];
      if (spec[i] > max) max = spec[i];
    }
    const lo = Math.max(-10, min);
    const hi = Math.max(lo + 1, Math.min(2, max));
    const span = hi - lo;

    const img = ctx.createImageData(width, height);
    const data = img.data;
    for (let x = 0; x < width; x++) {
      for (let b = 0; b < 40; b++) {
        const val = spec[x * 40 + b];
        const t = Math.max(0, Math.min(1, (val - lo) / span));
        let r = 244;
        let g = 247;
        let bl = 249;
        if (t < 0.35) {
          const k = t / 0.35;
          r = Math.round(244 - k * 50);
          g = Math.round(247 - k * 25);
          bl = Math.round(249 - k * 14);
        } else if (t < 0.72) {
          const k = (t - 0.35) / 0.37;
          r = Math.round(194 - k * 183);
          g = Math.round(222 - k * 112);
          bl = Math.round(235 - k * 82);
        } else {
          const k = (t - 0.72) / 0.28;
          r = Math.round(11 + k * 200);
          g = Math.round(110 - k * 18);
          bl = Math.round(153 - k * 138);
        }
        const y = 39 - b;
        const idx = (y * width + x) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = bl;
        data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [preview]);

  return (
    <canvas
      ref={canvasRef}
      className="w-full h-[96px] block rounded border border-[#dce2e7] bg-[#f8fafc]"
      style={{ imageRendering: 'pixelated' }}
    />
  );
}

export function DataView({
  datasetMode,
  onModeChange,
  customText,
  onCustomTextChange,
  customTestText,
  onCustomTestTextChange,
  useCustomTest,
  onUseCustomTestChange,
  customTeacherName,
  onUploadCustomTeacher,
  onClearCustomTeacher,
  stats,
  bundledLoading,
  onRequestPhrasePreview,
  phrasePreview,
  previewLoading,
  onAuditionPhrase,
  onProceedToTrain,
}: Props) {
  const [search, setSearch] = useState('');
  const [filterMode, setFilterMode] = useState<FilterMode>('all');
  const [selectedPhone, setSelectedPhone] = useState<string | null>(null);
  const [selectedPhraseIndex, setSelectedPhraseIndex] = useState<number | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const [page, setPage] = useState(0);
  const PAGE_SIZE = 40;

  const trainFileRef = useRef<HTMLInputElement | null>(null);
  const testFileRef = useRef<HTMLInputElement | null>(null);
  const teacherFileRef = useRef<HTMLInputElement | null>(null);

  const maxPhoneCount = useMemo(() => {
    let m = 1;
    for (let i = 1; i < stats.phoneCounts.length; i++) {
      if (stats.phoneCounts[i] > m) m = stats.phoneCounts[i];
    }
    return m;
  }, [stats.phoneCounts]);

  const filteredPhrases = useMemo(() => {
    const q = search.trim().toLowerCase();
    return stats.phrases.filter((p) => {
      if (filterMode === 'questions' && !p.isQuestion) return false;
      if (filterMode === 'oov' && p.ruleWords === 0) return false;
      if (filterMode === 'duplicates' && !p.isDuplicate) return false;
      if (filterMode === 'overlaps' && !p.overlapsHoldout) return false;
      if (selectedPhone && !p.phones.includes(selectedPhone)) return false;
      if (q) {
        return (
          p.rawLine.toLowerCase().includes(q) ||
          p.phones.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [stats.phrases, search, filterMode, selectedPhone]);

  const pageCount = Math.max(1, Math.ceil(filteredPhrases.length / PAGE_SIZE));
  const safePage = Math.min(page, pageCount - 1);
  const pageItems = filteredPhrases.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  const selectedPhrase = useMemo(() => {
    if (selectedPhraseIndex === null) return null;
    return stats.phrases.find((p) => p.index === selectedPhraseIndex) ?? null;
  }, [selectedPhraseIndex, stats.phrases]);

  const selectedWordDetails = useMemo(() => {
    if (!selectedPhrase) return [];
    return wordsToPhones(selectedPhrase.words).pronunciations;
  }, [selectedPhrase]);

  const handleUploadTrainingFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const lines = parseUploadedTrainingText(text, file.name);
      if (lines.length === 0) {
        setUploadNotice(`No usable text lines found in ${file.name}.`);
      } else {
        onModeChange('custom');
        onCustomTextChange(lines.join('\n'));
        setPage(0);
        setSelectedPhraseIndex(null);
        setUploadNotice(`Imported ${lines.length.toLocaleString()} lines from ${file.name}.`);
      }
    } catch (err) {
      setUploadNotice(err instanceof Error ? err.message : 'Failed to read file.');
    } finally {
      e.target.value = '';
    }
  };

  const handleUploadTestFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const lines = parseUploadedTrainingText(text, file.name);
      if (lines.length > 0) {
        onUseCustomTestChange(true);
        onCustomTestTextChange(lines.join('\n'));
        setUploadNotice(`Loaded ${lines.length.toLocaleString()} holdout sentences from ${file.name}.`);
      }
    } catch (err) {
      setUploadNotice(err instanceof Error ? err.message : 'Failed to read holdout file.');
    } finally {
      e.target.value = '';
    }
  };

  const handleRemoveIssues = () => {
    const kept: string[] = [];
    const seen = new Set<string>();
    for (const p of stats.phrases) {
      const key = p.words.join(' ');
      if (seen.has(key) || p.overlapsHoldout) continue;
      seen.add(key);
      kept.push(p.rawLine);
    }
    onModeChange('custom');
    onCustomTextChange(kept.join('\n'));
    setSelectedPhraseIndex(null);
    setPage(0);
    setUploadNotice(`Cleaned dataset to ${kept.length} unique non-overlapping phrases.`);
  };

  const totalClassifiedWords = Math.max(1, stats.dictWords + stats.ruleWords + stats.suffixWords);
  const dictPct = (stats.dictWords / totalClassifiedWords) * 100;
  const rulesPct = (stats.ruleWords / totalClassifiedWords) * 100;
  const suffixPct = (stats.suffixWords / totalClassifiedWords) * 100;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[380px_1fr] gap-6 items-start">
      {/* Left column: data source & input */}
      <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-5">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Training Data</h2>
            <p className="text-xs text-slate-500 mt-0.5 leading-relaxed">
              Use the bundled corpus or provide custom sentences (<span className="font-mono">.txt</span>,{' '}
              <span className="font-mono">.csv</span>, <span className="font-mono">.tsv</span>, pipe-delimited).
            </p>
          </div>
        </div>

        {/* Source toggle */}
        <div className="flex items-center p-0.5 bg-[#f1f5f9] rounded-md border border-[#e2e8f0]">
          <button
            type="button"
            onClick={() => {
              onModeChange('bundled');
              setSelectedPhraseIndex(null);
              setPage(0);
            }}
            className={`flex-1 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
              datasetMode === 'bundled'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Bundled (phrases.txt)
          </button>
          <button
            type="button"
            onClick={() => {
              onModeChange('custom');
              setSelectedPhraseIndex(null);
              setPage(0);
            }}
            className={`flex-1 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
              datasetMode === 'custom'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Custom data
          </button>
        </div>

        {/* Custom editor / upload */}
        {datasetMode === 'custom' ? (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="custom-corpus-input" className="text-xs font-medium text-slate-700">
                Utterances (one phrase per line)
              </label>
              <button
                type="button"
                onClick={() => trainFileRef.current?.click()}
                className="flex items-center gap-1 text-xs font-medium text-[#0b6e99] hover:text-[#095c80]"
              >
                <Upload className="w-3.5 h-3.5" />
                Upload file
              </button>
              <input
                ref={trainFileRef}
                type="file"
                accept=".txt,.csv,.tsv,.psv,text/plain,text/csv"
                className="hidden"
                onChange={handleUploadTrainingFile}
              />
            </div>

            <textarea
              id="custom-corpus-input"
              value={customText}
              onChange={(e) => {
                onCustomTextChange(e.target.value);
                setSelectedPhraseIndex(null);
                setPage(0);
              }}
              rows={8}
              placeholder="Paste sentences here, one per line..."
              className="w-full px-3 py-2 text-xs font-mono leading-relaxed text-slate-900 bg-[#f8fafc] border border-[#dce2e7] rounded-md resize-y focus:bg-white focus:border-[#0b6e99] focus:outline-none"
            />

            <div className="flex items-center justify-between gap-2 text-xs">
              <button
                type="button"
                onClick={() => {
                  onCustomTextChange(STARTER_CUSTOM_CORPUS);
                  setSelectedPhraseIndex(null);
                  setPage(0);
                  setUploadNotice('Loaded 12-sentence starter corpus covering diverse English phones.');
                }}
                className="text-slate-600 hover:text-[#0b6e99] transition-colors"
              >
                Load starter sample
              </button>
              <button
                type="button"
                onClick={() => {
                  onCustomTextChange('');
                  setSelectedPhraseIndex(null);
                  setPage(0);
                }}
                className="flex items-center gap-1 text-slate-500 hover:text-rose-700 transition-colors"
              >
                <Trash2 className="w-3 h-3" />
                Clear
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-2 text-xs text-slate-600 bg-[#f8fafc] border border-[#e2e8f0] rounded-md p-3">
            <div className="font-medium text-slate-800">
              {bundledLoading ? 'Loading phrases.txt…' : `Bundled template corpus (${stats.validPhrases.toLocaleString()} phrases)`}
            </div>
            <p className="leading-relaxed">
              The original training sentences from <span className="font-mono">train/data/phrases.txt</span>. Switch to{' '}
              <span className="font-medium">Custom data</span> or upload a file to supply your own training set.
            </p>
            <button
              type="button"
              onClick={() => trainFileRef.current?.click()}
              className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-[#dce2e7] hover:bg-slate-50 rounded-md transition-colors"
            >
              <Upload className="w-3.5 h-3.5" />
              Import custom file
            </button>
            <input
              ref={trainFileRef}
              type="file"
              accept=".txt,.csv,.tsv,.psv,text/plain,text/csv"
              className="hidden"
              onChange={handleUploadTrainingFile}
            />
          </div>
        )}

        {/* Validation cleanup action */}
        {(stats.duplicatePhrases > 0 || stats.holdoutOverlaps > 0) && (
          <div className="border-t border-[#e8edf1] pt-3 space-y-2">
            <div className="text-xs text-amber-800 leading-relaxed">
              {stats.holdoutOverlaps > 0 && (
                <div>{stats.holdoutOverlaps} phrase{stats.holdoutOverlaps === 1 ? '' : 's'} overlap held-out test set.</div>
              )}
              {stats.duplicatePhrases > 0 && (
                <div>{stats.duplicatePhrases} duplicate phrase{stats.duplicatePhrases === 1 ? '' : 's'} detected.</div>
              )}
            </div>
            <button
              type="button"
              onClick={handleRemoveIssues}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-[#dce2e7] hover:bg-slate-50 rounded-md transition-colors"
            >
              Copy &amp; deduplicate to custom
            </button>
          </div>
        )}

        {/* Optional custom holdout test set */}
        <div className="border-t border-[#e8edf1] pt-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={useCustomTest}
                onChange={(e) => onUseCustomTestChange(e.target.checked)}
                className="accent-[#0b6e99]"
              />
              Custom holdout test.txt
            </label>
            <button
              type="button"
              onClick={() => testFileRef.current?.click()}
              className="text-xs font-medium text-[#0b6e99] hover:text-[#095c80]"
            >
              Upload
            </button>
            <input
              ref={testFileRef}
              type="file"
              accept=".txt,.csv,.tsv,text/plain,text/csv"
              className="hidden"
              onChange={handleUploadTestFile}
            />
          </div>
          {useCustomTest && (
            <textarea
              value={customTestText}
              onChange={(e) => onCustomTestTextChange(e.target.value)}
              rows={3}
              placeholder="Unseen evaluation sentences, one per line..."
              className="w-full px-2.5 py-2 text-xs font-mono leading-relaxed text-slate-900 bg-[#f8fafc] border border-[#dce2e7] rounded-md resize-y focus:bg-white focus:border-[#0b6e99] focus:outline-none"
            />
          )}
        </div>

        {/* Optional custom HTS teacher voice */}
        <div className="border-t border-[#e8edf1] pt-4 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-slate-700">HTS teacher voice</span>
            <button
              type="button"
              onClick={() => teacherFileRef.current?.click()}
              className="text-xs font-medium text-[#0b6e99] hover:text-[#095c80]"
            >
              Upload .htsvoice
            </button>
            <input
              ref={teacherFileRef}
              type="file"
              accept=".htsvoice"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onUploadCustomTeacher(file);
                e.target.value = '';
              }}
            />
          </div>
          <div className="flex items-center justify-between gap-2 text-xs text-slate-600">
            <span className="font-mono truncate">
              {customTeacherName ?? 'CMU ARCTIC SLT 1.05 (bundled)'}
            </span>
            {customTeacherName && (
              <button
                type="button"
                onClick={onClearCustomTeacher}
                className="text-slate-500 hover:text-rose-700 shrink-0"
              >
                Reset
              </button>
            )}
          </div>
        </div>

        {/* Primary CTA to Train */}
        <div className="border-t border-[#e8edf1] pt-4 space-y-2">
          <button
            type="button"
            disabled={stats.validPhrases === 0}
            onClick={onProceedToTrain}
            className="w-full px-4 py-2 text-sm font-medium text-white bg-[#0b6e99] hover:bg-[#095c80] disabled:bg-slate-300 rounded-md transition-colors"
          >
            Train on {stats.validPhrases.toLocaleString()} phrase{stats.validPhrases === 1 ? '' : 's'}
          </button>
          {uploadNotice && (
            <p className="text-[11px] text-slate-600">{uploadNotice}</p>
          )}
        </div>
      </div>

      {/* Right column: inspection & analytics */}
      <div className="space-y-6 min-w-0">
        {/* Summary KPI strip */}
        <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-5">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-b border-[#e8edf1] pb-4">
            <div>
              <div className="text-xs text-slate-500">Valid phrases</div>
              <div className="font-mono tabular-nums text-2xl font-semibold text-slate-900 mt-0.5">
                {stats.validPhrases.toLocaleString()}
              </div>
              <div className="text-[11px] text-slate-500">
                {stats.questionCount} questions · {stats.emptyOrInvalidLines} skipped
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Total phones</div>
              <div className="font-mono tabular-nums text-2xl font-semibold text-slate-900 mt-0.5">
                {stats.totalPhones.toLocaleString()}
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                avg {stats.avgPhonesPerPhrase.toFixed(1)} / phrase
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Phone coverage</div>
              <div className="font-mono tabular-nums text-2xl font-semibold text-[#0b6e99] mt-0.5">
                {stats.coveredPhoneCount}
                <span className="text-sm font-normal text-slate-500"> / 40</span>
              </div>
              <div className="text-[11px] text-slate-500 truncate">
                {stats.missingPhones.length === 0
                  ? 'All non-silence phones present'
                  : `Missing: ${stats.missingPhones.join(' ')}`}
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">G2P breakdown</div>
              <div className="font-mono tabular-nums text-2xl font-semibold text-slate-900 mt-0.5">
                {dictPct.toFixed(0)}
                <span className="text-sm font-normal text-slate-500">% dict</span>
              </div>
              <div className="text-[11px] font-mono tabular-nums text-slate-500">
                {rulesPct.toFixed(0)}% rules · {suffixPct.toFixed(0)}% suffix
              </div>
            </div>
          </div>

          {/* 40-Phone Coverage Histogram */}
          <div className="space-y-2">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <div className="flex items-baseline gap-2">
                <h3 className="text-sm font-semibold text-slate-900">Phone Coverage Distribution</h3>
                <span className="text-xs text-slate-500">
                  Click a bar to filter phrases containing that phone
                </span>
              </div>
              {selectedPhone && (
                <button
                  type="button"
                  onClick={() => {
                    setSelectedPhone(null);
                    setPage(0);
                  }}
                  className="text-xs font-medium text-[#0b6e99] hover:text-[#095c80]"
                >
                  Clear filter /{selectedPhone}/
                </button>
              )}
            </div>

            <div className="flex items-end gap-[3px] h-[96px] pt-2 border-b border-[#dce2e7]">
              {Array.from({ length: P.length - 1 }, (_, idx) => idx + 1).map((phoneIdx) => {
                const ch = P[phoneIdx];
                const count = stats.phoneCounts[phoneIdx] ?? 0;
                const heightPct = count > 0 ? Math.max(4, (count / maxPhoneCount) * 100) : 0;
                const isSelected = selectedPhone === ch;
                return (
                  <button
                    key={ch}
                    type="button"
                    onClick={() => {
                      setSelectedPhone(isSelected ? null : ch);
                      setPage(0);
                    }}
                    className="flex-1 h-full flex flex-col justify-end items-center group"
                    title={`/${ch}/ ${PHONE_NAMES[ch] ?? ch}: ${count.toLocaleString()} occurrences`}
                  >
                    <div
                      className={`w-full rounded-t-[2px] transition-colors ${
                        count === 0
                          ? 'bg-rose-200 h-[3px]'
                          : isSelected
                          ? 'bg-[#b45309]'
                          : 'bg-[#0b6e99]/80 group-hover:bg-[#0b6e99]'
                      }`}
                      style={count > 0 ? { height: `${heightPct}%` } : undefined}
                    />
                  </button>
                );
              })}
            </div>
            <div className="flex gap-[3px] font-mono text-[10px] text-slate-600 select-none">
              {Array.from({ length: P.length - 1 }, (_, idx) => idx + 1).map((phoneIdx) => {
                const ch = P[phoneIdx];
                const count = stats.phoneCounts[phoneIdx] ?? 0;
                const isSelected = selectedPhone === ch;
                return (
                  <button
                    key={ch}
                    type="button"
                    onClick={() => {
                      setSelectedPhone(isSelected ? null : ch);
                      setPage(0);
                    }}
                    className={`flex-1 text-center ${
                      isSelected
                        ? 'font-semibold text-[#b45309]'
                        : count === 0
                        ? 'text-rose-600 font-semibold'
                        : 'hover:text-[#0b6e99]'
                    }`}
                  >
                    {ch}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Phrase Inspector Table + Detail Drawer */}
        <div className="bg-white border border-[#dce2e7] rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="relative flex-1 min-w-[200px]">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(0);
                }}
                placeholder="Search text or phonemes..."
                className="w-full pl-8 pr-3 py-1.5 text-xs bg-[#f8fafc] border border-[#dce2e7] rounded-md focus:bg-white focus:border-[#0b6e99] focus:outline-none"
              />
            </div>

            <div className="flex items-center gap-1 p-0.5 bg-[#f1f5f9] rounded-md border border-[#e2e8f0] text-xs">
              {(
                [
                  ['all', 'All'],
                  ['questions', 'Questions'],
                  ['oov', 'Rule words'],
                  ['duplicates', 'Duplicates'],
                  ['overlaps', 'Overlaps'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => {
                    setFilterMode(key);
                    setPage(0);
                  }}
                  className={`px-2 py-1 rounded transition-colors whitespace-nowrap shrink-0 ${
                    filterMode === key
                      ? 'bg-white text-slate-900 font-medium shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="max-h-[290px] overflow-y-auto border-y border-[#e8edf1]">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="sticky top-0 bg-white border-b border-[#dce2e7] text-slate-500">
                <tr>
                  <th className="py-2 pr-2 font-medium w-10">#</th>
                  <th className="py-2 px-2 font-medium">Utterance</th>
                  <th className="py-2 px-2 font-medium">Phones</th>
                  <th className="py-2 px-2 font-medium text-right whitespace-nowrap">Count</th>
                  <th className="py-2 pl-2 font-medium text-right whitespace-nowrap">Flags</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#eef2f5]">
                {pageItems.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="py-8 text-center text-slate-400">
                      {stats.validPhrases === 0
                        ? 'No valid training phrases loaded yet.'
                        : 'No phrases match the current search or filter.'}
                    </td>
                  </tr>
                ) : (
                  pageItems.map((p) => {
                    const active = selectedPhraseIndex === p.index;
                    const flags: string[] = [];
                    if (p.overlapsHoldout) flags.push('overlap');
                    if (p.isDuplicate) flags.push('dup');
                    if (p.ruleWords > 0) flags.push(`${p.ruleWords} rule`);
                    return (
                      <tr
                        key={p.index}
                        onClick={() => {
                          setSelectedPhraseIndex(p.index);
                          onRequestPhrasePreview(p);
                        }}
                        className={`cursor-pointer transition-colors ${
                          active ? 'bg-[#e0f2fe]/60' : 'hover:bg-[#f8fafc]'
                        }`}
                      >
                        <td className="py-1.5 pr-2 font-mono tabular-nums text-slate-400">
                          {p.index + 1}
                        </td>
                        <td className="py-1.5 px-2 text-slate-900 max-w-[260px] truncate">
                          {p.rawLine}
                        </td>
                        <td className="py-1.5 px-2 font-mono text-slate-600 max-w-[220px] truncate">
                          {p.phones}
                        </td>
                        <td className="py-1.5 px-2 text-right font-mono tabular-nums text-slate-600 whitespace-nowrap">
                          {p.wordCount}w · {p.phoneCount}p
                        </td>
                        <td className="py-1.5 pl-2 text-right text-[11px] whitespace-nowrap">
                          {flags.length > 0 ? (
                            <span
                              className={
                                p.overlapsHoldout
                                  ? 'text-rose-700 font-medium'
                                  : p.isDuplicate
                                  ? 'text-amber-700 font-medium'
                                  : 'text-slate-500'
                              }
                            >
                              {flags.join(' · ')}
                            </span>
                          ) : (
                            <span className="text-slate-300">—</span>
                          )}
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span className="font-mono tabular-nums">
              Showing {filteredPhrases.length === 0 ? 0 : safePage * PAGE_SIZE + 1}–
              {Math.min(filteredPhrases.length, (safePage + 1) * PAGE_SIZE)} of{' '}
              {filteredPhrases.length.toLocaleString()} phrases
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={safePage === 0}
                onClick={() => setPage((p) => Math.max(0, p - 1))}
                className="px-2.5 py-1 border border-[#dce2e7] rounded hover:bg-slate-50 disabled:text-slate-300"
              >
                Previous
              </button>
              <span className="font-mono tabular-nums">
                {safePage + 1} / {pageCount}
              </span>
              <button
                type="button"
                disabled={safePage >= pageCount - 1}
                onClick={() => setPage((p) => Math.min(pageCount - 1, p + 1))}
                className="px-2.5 py-1 border border-[#dce2e7] rounded hover:bg-slate-50 disabled:text-slate-300"
              >
                Next
              </button>
            </div>
          </div>

          {/* Selected Phrase Detail & HTS Teacher Target Inspector */}
          {selectedPhrase && (
            <div className="border-t border-[#dce2e7] pt-4 space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-xs text-slate-500">
                    Phrase #{selectedPhrase.index + 1} · {selectedPhrase.wordCount} words ·{' '}
                    {selectedPhrase.phoneCount} phones
                  </div>
                  <div className="text-sm font-semibold text-slate-900 mt-0.5">
                    {selectedPhrase.rawLine}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onAuditionPhrase(selectedPhrase.rawLine)}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-[#0b6e99] hover:bg-[#095c80] rounded-md transition-colors whitespace-nowrap shrink-0"
                >
                  <Play className="w-3 h-3 fill-current" />
                  Audition
                </button>
              </div>

              {/* Word G2P Breakdown */}
              <div className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs">
                {selectedWordDetails.map((w, i) => (
                  <span key={`${w.word}-${i}`} className="text-slate-700">
                    <span className="font-medium text-slate-900">{w.word}</span>
                    <span className="font-mono text-[#0b6e99] ml-1">/{w.phones}/</span>
                    <span className="text-[11px] text-slate-400 ml-1">{w.source}</span>
                  </span>
                ))}
              </div>

              {/* HTS Teacher Targets */}
              <div className="space-y-2">
                <div className="flex items-baseline justify-between gap-2">
                  <h4 className="text-xs font-semibold text-slate-800">
                    HTS Teacher Targets ({customTeacherName ?? 'CMU ARCTIC SLT 1.05'})
                  </h4>
                  <span className="text-[11px] text-slate-500">
                    {previewLoading
                      ? 'Extracting targets...'
                      : phrasePreview && phrasePreview.phraseIndex === selectedPhrase.index
                      ? `${phrasePreview.numSpectrumFrames} frames (9 per phone) · 40 bands`
                      : ''}
                  </span>
                </div>

                {previewLoading ? (
                  <div className="h-[96px] flex items-center justify-center border border-[#e2e8f0] rounded bg-[#f8fafc] text-xs text-slate-500">
                    Querying HTS duration, pitch, and cepstral decision trees…
                  </div>
                ) : phrasePreview && phrasePreview.phraseIndex === selectedPhrase.index ? (
                  <>
                    <TeacherSpecCanvas preview={phrasePreview} />
                    <div className="max-h-[160px] overflow-y-auto border border-[#e8edf1] rounded">
                      <table className="w-full text-[11px] font-mono tabular-nums border-collapse">
                        <thead className="sticky top-0 bg-[#f8fafc] text-slate-500 border-b border-[#e8edf1]">
                          <tr>
                            <th className="py-1 px-2 text-left font-medium">Phone</th>
                            <th className="py-1 px-2 text-right font-medium">Dur (ms)</th>
                            <th className="py-1 px-2 text-right font-medium">F0 start</th>
                            <th className="py-1 px-2 text-right font-medium">F0 mid</th>
                            <th className="py-1 px-2 text-right font-medium">F0 end</th>
                            <th className="py-1 px-2 text-right font-medium">Voiced</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[#f1f5f9]">
                          {phrasePreview.phones.map((ph, i) => (
                            <tr key={i}>
                              <td className="py-1 px-2 font-semibold text-[#0b6e99]">/{ph.char}/</td>
                              <td className="py-1 px-2 text-right text-slate-800">{ph.durationMs.toFixed(1)}</td>
                              <td className="py-1 px-2 text-right text-slate-700">{ph.pitchStartHz.toFixed(1)}</td>
                              <td className="py-1 px-2 text-right text-slate-700">{ph.pitchMidHz.toFixed(1)}</td>
                              <td className="py-1 px-2 text-right text-slate-700">{ph.pitchEndHz.toFixed(1)}</td>
                              <td className="py-1 px-2 text-right text-slate-600">{Math.round(ph.voicedRatio * 100)}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </>
                ) : null}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
