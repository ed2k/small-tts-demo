import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { DataView } from './components/DataView';
import { ExportView } from './components/ExportView';
import { InspectView } from './components/InspectView';
import { SynthesizeView } from './components/SynthesizeView';
import { TrainView } from './components/TrainView';
import { analyzeDataset, STARTER_CUSTOM_CORPUS } from './tts/dataset';
import { encodeWav, getShippedWeights, synthesize } from './tts/engine';
import { downloadBinaryFile } from './tts/exporter';
import { packWeights, unpackWeights } from './tts/rans';
import { computeTeacherPitchOverlay, loadHtsTeacher, type HtsTeacher } from './tts/teacher';
import type {
  DatasetPhraseInfo,
  EvalSummary,
  ModelWeights,
  PhraseTargetPreview,
  SynthesisResult,
  TrainingConfig,
  TrainingPoint,
} from './tts/types';

type Tab = 'synthesize' | 'data' | 'train' | 'inspect' | 'export';

const STORAGE_KEY = 'small_tts_trained_checkpoint_v1';
const CUSTOM_DATA_KEY = 'small_tts_custom_dataset_v1';

const DEFAULT_CONFIG: TrainingConfig = {
  phraseCount: 160,
  prosodySteps: 1600,
  acousticSteps: 800,
  prosodyBatch: 240,
  acousticBatch: 78,
  useClassifiers: true,
  quantizeProgressively: true,
  prosodySeed: 804,
  acousticSeed: 3254,
};

export default function App() {
  const [tab, setTab] = useState<Tab>('synthesize');
  const [text, setText] = useState('The rain has stopped, and the sun is coming out again.');
  const [activeVoice, setActiveVoice] = useState<'shipped' | 'trained'>('shipped');
  const [trainedWeights, setTrainedWeights] = useState<ModelWeights | null>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (!saved) return null;
      const parsed = JSON.parse(saved);
      if (typeof parsed.ransData === 'string' && Array.isArray(parsed.ransFreq)) {
        return unpackWeights(parsed.ransData, parsed.ransFreq);
      }
    } catch {
      // ignore corrupted storage
    }
    return null;
  });

  const shippedWeights = useMemo(() => getShippedWeights(), []);
  const currentWeights = activeVoice === 'trained' && trainedWeights ? trainedWeights : shippedWeights;

  // Web Audio playback state
  const audioCtxRef = useRef<AudioContext | null>(null);
  const srcNodeRef = useRef<AudioBufferSourceNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const playStartCtxTimeRef = useRef(0);
  const playOffsetSecRef = useRef(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playheadFrame, setPlayheadFrame] = useState(0);

  // Teacher F0 overlay state
  const teacherRef = useRef<HtsTeacher | null>(null);
  const [showTeacherOverlay, setShowTeacherOverlay] = useState(false);
  const [teacherLoading, setTeacherLoading] = useState(false);
  const [teacherVersion, setTeacherVersion] = useState(0);

  // Synthesize on text or weight changes
  const { synthesis, synthError } = useMemo<{ synthesis: SynthesisResult | null; synthError: string | null }>(() => {
    if (!text.trim()) {
      return { synthesis: null, synthError: null };
    }
    try {
      const res = synthesize(text, currentWeights);
      if (showTeacherOverlay && teacherRef.current) {
        res.teacherPitch = computeTeacherPitchOverlay(teacherRef.current, text, res.spans);
      }
      return { synthesis: res, synthError: null };
    } catch (err) {
      return { synthesis: null, synthError: err instanceof Error ? err.message : String(err) };
    }
    // teacherVersion intentionally included to recompute overlay after async teacher load
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text, currentWeights, showTeacherOverlay, teacherVersion]);

  const stopAudio = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (srcNodeRef.current) {
      try {
        srcNodeRef.current.stop();
        srcNodeRef.current.disconnect();
      } catch {
        // already stopped
      }
      srcNodeRef.current = null;
    }
    setIsPlaying(false);
    setPlayheadFrame(0);
  }, []);

  const playAudio = useCallback(
    async (startFrame = 0) => {
      if (!synthesis || synthesis.pcm.length === 0) return;
      stopAudio();

      if (!audioCtxRef.current) {
        const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
        audioCtxRef.current = new AudioCtx({ sampleRate: 16000 });
      }
      const ctx = audioCtxRef.current;
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      const buf = ctx.createBuffer(1, synthesis.pcm.length, synthesis.sampleRate);
      const ch = buf.getChannelData(0);
      for (let i = 0; i < synthesis.pcm.length; i++) {
        ch[i] = synthesis.pcm[i] / 32768;
      }

      const startSec = Math.max(0, Math.min(synthesis.durationSec - 0.01, (startFrame * 5) / 1000));
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(ctx.destination);
      srcNodeRef.current = src;
      playStartCtxTimeRef.current = ctx.currentTime;
      playOffsetSecRef.current = startSec;
      setIsPlaying(true);

      const tick = () => {
        if (!srcNodeRef.current || !audioCtxRef.current) return;
        const elapsed = audioCtxRef.current.currentTime - playStartCtxTimeRef.current + playOffsetSecRef.current;
        const f = Math.min(synthesis.frames.length, Math.floor((elapsed * 1000) / 5));
        setPlayheadFrame(f);
        if (elapsed < synthesis.durationSec) {
          rafRef.current = requestAnimationFrame(tick);
        } else {
          setIsPlaying(false);
          setPlayheadFrame(0);
        }
      };

      src.onended = () => {
        if (srcNodeRef.current === src) {
          srcNodeRef.current = null;
          setIsPlaying(false);
          setPlayheadFrame(0);
          if (rafRef.current !== null) {
            cancelAnimationFrame(rafRef.current);
            rafRef.current = null;
          }
        }
      };

      src.start(0, startSec);
      rafRef.current = requestAnimationFrame(tick);
    },
    [synthesis, stopAudio]
  );

  useEffect(() => {
    return () => stopAudio();
  }, [stopAudio]);

  const handleToggleTeacher = useCallback(async () => {
    if (showTeacherOverlay) {
      setShowTeacherOverlay(false);
      return;
    }
    if (!teacherRef.current) {
      setTeacherLoading(true);
      try {
        const res = await fetch('/data/slt.htsvoice');
        if (!res.ok) throw new Error('Failed to load slt.htsvoice');
        const buf = await res.arrayBuffer();
        teacherRef.current = loadHtsTeacher(buf);
        setTeacherVersion((v) => v + 1);
      } catch (err) {
        console.error(err);
      } finally {
        setTeacherLoading(false);
      }
    }
    setShowTeacherOverlay(true);
  }, [showTeacherOverlay]);

  const handleDownloadWav = useCallback(() => {
    if (!synthesis) return;
    downloadBinaryFile('small-tts.wav', encodeWav(synthesis.pcm, synthesis.sampleRate), 'audio/wav');
  }, [synthesis]);

  // ==================== DATASETS (BUNDLED + USER CUSTOM) ====================
  const [datasetMode, setDatasetMode] = useState<'bundled' | 'custom'>(() => {
    try {
      const saved = localStorage.getItem(CUSTOM_DATA_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        return parsed.mode === 'custom' ? 'custom' : 'bundled';
      }
    } catch {
      // ignore
    }
    return 'bundled';
  });
  const [customText, setCustomText] = useState<string>(() => {
    try {
      const saved = localStorage.getItem(CUSTOM_DATA_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (typeof parsed.customText === 'string') return parsed.customText;
      }
    } catch {
      // ignore
    }
    return STARTER_CUSTOM_CORPUS;
  });
  const [customTestText, setCustomTestText] = useState<string>(() => {
    try {
      const saved = localStorage.getItem(CUSTOM_DATA_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        if (typeof parsed.customTestText === 'string') return parsed.customTestText;
      }
    } catch {
      // ignore
    }
    return '';
  });
  const [useCustomTest, setUseCustomTest] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem(CUSTOM_DATA_KEY);
      if (saved) {
        const parsed = JSON.parse(saved);
        return Boolean(parsed.useCustomTest);
      }
    } catch {
      // ignore
    }
    return false;
  });

  const [bundledPhrases, setBundledPhrases] = useState<string[]>([]);
  const [bundledTestLines, setBundledTestLines] = useState<string[]>([]);
  const [bundledLoading, setBundledLoading] = useState(false);
  const [customTeacherName, setCustomTeacherName] = useState<string | null>(null);
  const [phrasePreview, setPhrasePreview] = useState<PhraseTargetPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);

  // Persist custom training data settings
  useEffect(() => {
    try {
      localStorage.setItem(
        CUSTOM_DATA_KEY,
        JSON.stringify({ mode: datasetMode, customText, customTestText, useCustomTest })
      );
    } catch {
      // ignore storage quota errors
    }
  }, [datasetMode, customText, customTestText, useCustomTest]);

  // Lazy-load bundled phrases.txt and test.txt when inspecting data
  useEffect(() => {
    if (bundledPhrases.length > 0 || bundledLoading) return;
    if (tab !== 'data' && tab !== 'train') return;
    setBundledLoading(true);
    Promise.all([
      fetch('/data/phrases.txt').then((r) => r.text()),
      fetch('/data/test.txt').then((r) => r.text()),
    ])
      .then(([pTxt, tTxt]) => {
        setBundledPhrases(pTxt.split('\n').filter((l) => l.trim().length > 0));
        setBundledTestLines(tTxt.split('\n').filter((l) => l.trim().length > 0));
      })
      .catch(() => {
        // leave empty if fetch fails
      })
      .finally(() => setBundledLoading(false));
  }, [tab, bundledPhrases.length, bundledLoading]);

  const activeHoldoutLines = useMemo(() => {
    if (useCustomTest && customTestText.trim()) {
      return customTestText.split(/\r?\n/).filter((l) => l.trim().length > 0);
    }
    return bundledTestLines;
  }, [useCustomTest, customTestText, bundledTestLines]);

  const activeCustomPhrases = useMemo(() => {
    return customText.split(/\r?\n/).filter((l) => l.trim().length > 0);
  }, [customText]);

  const datasetStats = useMemo(() => {
    const lines = datasetMode === 'custom' ? customText.split(/\r?\n/) : bundledPhrases;
    return analyzeDataset(lines, activeHoldoutLines);
  }, [datasetMode, customText, bundledPhrases, activeHoldoutLines]);

  const [trainConfig, setTrainConfig] = useState<TrainingConfig>(DEFAULT_CONFIG);

  const datasetKey = useMemo(() => {
    const sourceTag = datasetMode === 'custom' ? `custom:${activeCustomPhrases.length}:${customText.length}` : 'bundled';
    const maxP = Math.min(trainConfig.phraseCount, datasetMode === 'custom' ? activeCustomPhrases.length : 1600);
    return `${sourceTag}:${customTeacherName ?? 'slt'}:${maxP}`;
  }, [datasetMode, activeCustomPhrases.length, customText.length, customTeacherName, trainConfig.phraseCount]);

  // ==================== TRAINING WORKER ====================
  const workerRef = useRef<Worker | null>(null);
  const [isTrainBusy, setIsTrainBusy] = useState(false);
  const [phaseLabel, setPhaseLabel] = useState('Idle');
  const [prepareProgress, setPrepareProgress] = useState<{ done: number; total: number; phones: number } | null>(null);
  const [preparedInfo, setPreparedInfo] = useState<{ phraseCount: number; phoneCount: number; elapsedSec: number } | null>(null);
  const [trainPoints, setTrainPoints] = useState<TrainingPoint[]>([]);
  const [trainLogs, setTrainLogs] = useState<string[]>([]);
  const [shippedEval, setShippedEval] = useState<EvalSummary | null>(null);
  const [trainedEval, setTrainedEval] = useState<EvalSummary | null>(null);

  const appendLog = useCallback((msg: string) => {
    setTrainLogs((prev) => [...prev.slice(-120), msg]);
  }, []);

  const ensureWorker = useCallback(() => {
    if (workerRef.current) return workerRef.current;
    const w = new Worker(new URL('./tts/trainWorker.ts', import.meta.url), { type: 'module' });
    w.onmessage = (e: MessageEvent) => {
      const m = e.data;
      if (m.type === 'log') {
        appendLog(m.message);
      } else if (m.type === 'customTeacherLoaded') {
        setCustomTeacherName(m.name);
        setPreparedInfo(null);
        setPhrasePreview(null);
      } else if (m.type === 'phrasePreview') {
        setPhrasePreview(m.preview);
        setPreviewLoading(false);
      } else if (m.type === 'prepareProgress') {
        setPrepareProgress({ done: m.done, total: m.total, phones: m.phones });
        setPhaseLabel(`Preparing teacher targets (${m.done}/${m.total})`);
      } else if (m.type === 'prepared') {
        setPreparedInfo({ phraseCount: m.phraseCount, phoneCount: m.phoneCount, elapsedSec: m.elapsedSec });
        setPrepareProgress(null);
        appendLog(
          `Prepared ${m.phraseCount} ${m.source ?? ''} phrases (${m.phoneCount} phones) in ${m.elapsedSec} s.`
        );
        setPhaseLabel('Targets ready');
        setIsTrainBusy((busy) => (busy ? busy : false));
      } else if (m.type === 'point') {
        const pt: TrainingPoint = m.point;
        setTrainPoints((prev) => [...prev, pt]);
        setPhaseLabel(`${pt.phase === 'prosody' ? 'Prosody' : 'Acoustic'} ${pt.step}/${pt.totalSteps}`);
      } else if (m.type === 'trained') {
        const wts: ModelWeights = m.weights;
        setTrainedWeights(wts);
        setTrainedEval(m.evaluation);
        setActiveVoice('trained');
        setIsTrainBusy(false);
        setPhaseLabel('Training complete');
        appendLog(
          `Held-out eval (retrained): duration MAE ${m.evaluation.durationMaeMs.toFixed(2)} ms · pitch MAE ${m.evaluation.pitchMaeHz.toFixed(2)} Hz.`
        );
        try {
          const packed = packWeights(wts);
          localStorage.setItem(
            STORAGE_KEY,
            JSON.stringify({ ransData: packed.data, ransFreq: packed.freq })
          );
        } catch {
          // ignore storage quota errors
        }
      } else if (m.type === 'evaluated') {
        if (m.id === 'shipped') {
          setShippedEval(m.evaluation);
          appendLog(
            `Held-out eval (shipped): duration MAE ${m.evaluation.durationMaeMs.toFixed(2)} ms · pitch MAE ${m.evaluation.pitchMaeHz.toFixed(2)} Hz.`
          );
        } else {
          setTrainedEval(m.evaluation);
        }
        setIsTrainBusy(false);
        setPhaseLabel('Evaluation complete');
      } else if (m.type === 'error') {
        appendLog(`Error: ${m.message}`);
        setIsTrainBusy(false);
        setPreviewLoading(false);
        setPhaseLabel('Error');
      }
    };
    workerRef.current = w;
    return w;
  }, [appendLog]);

  useEffect(() => {
    return () => {
      workerRef.current?.terminate();
      workerRef.current = null;
    };
  }, []);

  const handleUploadCustomTeacher = async (file: File) => {
    try {
      const buf = await file.arrayBuffer();
      const loaded = loadHtsTeacher(buf);
      teacherRef.current = loaded;
      setTeacherVersion((v) => v + 1);
      const w = ensureWorker();
      w.postMessage({ type: 'setCustomTeacher', name: file.name, bytes: buf.slice(0) });
    } catch (err) {
      appendLog(`Custom HTS teacher error: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleClearCustomTeacher = () => {
    teacherRef.current = null;
    setShowTeacherOverlay(false);
    setCustomTeacherName(null);
    setPhrasePreview(null);
    workerRef.current?.postMessage({ type: 'setCustomTeacher', bytes: null });
  };

  const handleRequestPhrasePreview = (phrase: DatasetPhraseInfo) => {
    const w = ensureWorker();
    setPreviewLoading(true);
    w.postMessage({
      type: 'previewPhrase',
      phraseIndex: phrase.index,
      words: phrase.words,
      punc: phrase.punc,
    });
  };

  const handlePrepare = () => {
    const w = ensureWorker();
    setIsTrainBusy(true);
    setPhaseLabel('Loading teacher assets');
    const customPhrases = datasetMode === 'custom' ? activeCustomPhrases : null;
    const effectiveCount =
      datasetMode === 'custom'
        ? Math.max(1, datasetStats.validPhrases)
        : trainConfig.phraseCount;
    w.postMessage({
      type: 'prepare',
      phraseCount: effectiveCount,
      customPhrases,
      datasetKey,
    });
    const orig = w.onmessage;
    if (orig) {
      const wrapped = (ev: MessageEvent) => {
        orig.call(w, ev);
        if (ev.data.type === 'prepared' || ev.data.type === 'error') {
          setIsTrainBusy(false);
          w.onmessage = orig;
        }
      };
      w.onmessage = wrapped;
    }
  };

  const handleStartTrain = () => {
    const w = ensureWorker();
    setTrainPoints([]);
    setIsTrainBusy(true);
    setPhaseLabel('Starting training');
    const customPhrases = datasetMode === 'custom' ? activeCustomPhrases : null;
    const customTestLines = useCustomTest && activeHoldoutLines.length > 0 ? activeHoldoutLines : null;
    const effectiveConfig: TrainingConfig = {
      ...trainConfig,
      phraseCount:
        datasetMode === 'custom'
          ? Math.max(1, Math.min(trainConfig.phraseCount, datasetStats.validPhrases))
          : trainConfig.phraseCount,
    };
    w.postMessage({
      type: 'train',
      config: effectiveConfig,
      customPhrases,
      customTestLines,
      datasetKey,
    });
  };

  const handleStopTrain = () => {
    workerRef.current?.postMessage({ type: 'stop' });
    setPhaseLabel('Stopping...');
  };

  const handleEvaluateShipped = () => {
    const w = ensureWorker();
    setIsTrainBusy(true);
    setPhaseLabel('Evaluating shipped voice');
    const customTestLines = useCustomTest && activeHoldoutLines.length > 0 ? activeHoldoutLines : null;
    w.postMessage({
      type: 'evaluate',
      id: 'shipped',
      weights: shippedWeights,
      customTestLines,
    });
  };

  const handleImportWeights = (w: ModelWeights, label: string) => {
    setTrainedWeights(w);
    setActiveVoice('trained');
    setTrainedEval(null);
    appendLog(`Imported custom checkpoint "${label}".`);
    try {
      const packed = packWeights(w);
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ ransData: packed.data, ransFreq: packed.freq }));
    } catch {
      // ignore storage errors
    }
  };

  // Keep trainConfig initialized above datasetKey reference
  const voiceLabel = activeVoice === 'trained' && trainedWeights ? 'retrained' : 'shipped';

  return (
    <div className="min-h-screen flex flex-col bg-[#f6f8f9] text-slate-900">
      {/* Strictly 3-zone Top Bar Contract */}
      <header className="bg-white border-b border-[#dce2e7] sticky top-0 z-20">
        <div className="max-w-[1360px] mx-auto px-5 h-14 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => setTab('synthesize')}
            className="text-lg font-semibold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            small-tts
          </button>

          <nav className="flex items-center gap-6 text-sm font-medium">
            {(
              [
                ['synthesize', 'Synthesize'],
                ['data', 'Data'],
                ['train', 'Train'],
                ['inspect', 'Inspect'],
                ['export', 'Export'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`py-4 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                  tab === key
                    ? 'border-[#0b6e99] text-slate-900'
                    : 'border-transparent text-slate-600 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => {
                if (tab !== 'synthesize') setTab('synthesize');
                if (isPlaying) stopAudio();
                else playAudio();
              }}
              className="px-4 py-1.5 text-sm font-medium text-white bg-[#0b6e99] hover:bg-[#095c80] rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              {isPlaying ? 'Stop' : 'Speak'}
            </button>
          </div>
        </div>
      </header>

      {/* Main workspace */}
      <main className="flex-1 max-w-[1360px] w-full mx-auto px-5 py-6">
        {tab === 'synthesize' && (
          <SynthesizeView
            text={text}
            onTextChange={(val) => {
              stopAudio();
              setText(val);
            }}
            synthesis={synthesis}
            error={synthError}
            activeVoice={activeVoice}
            hasTrainedVoice={Boolean(trainedWeights)}
            onSelectVoice={(v) => {
              stopAudio();
              setActiveVoice(v);
            }}
            isPlaying={isPlaying}
            playheadFrame={playheadFrame}
            onPlay={(startFrame) => playAudio(startFrame)}
            onStop={stopAudio}
            onDownloadWav={handleDownloadWav}
            showTeacherOverlay={showTeacherOverlay}
            onToggleTeacher={handleToggleTeacher}
            teacherLoading={teacherLoading}
          />
        )}

        {tab === 'data' && (
          <DataView
            datasetMode={datasetMode}
            onModeChange={setDatasetMode}
            customText={customText}
            onCustomTextChange={setCustomText}
            customTestText={customTestText}
            onCustomTestTextChange={setCustomTestText}
            useCustomTest={useCustomTest}
            onUseCustomTestChange={setUseCustomTest}
            customTeacherName={customTeacherName}
            onUploadCustomTeacher={handleUploadCustomTeacher}
            onClearCustomTeacher={handleClearCustomTeacher}
            stats={datasetStats}
            bundledLoading={bundledLoading}
            onRequestPhrasePreview={handleRequestPhrasePreview}
            phrasePreview={phrasePreview}
            previewLoading={previewLoading}
            onAuditionPhrase={(sentence) => {
              stopAudio();
              setText(sentence);
              setTab('synthesize');
            }}
            onProceedToTrain={() => {
              if (datasetMode === 'custom' && datasetStats.validPhrases > 0) {
                setTrainConfig((prev) => ({
                  ...prev,
                  phraseCount: datasetStats.validPhrases,
                }));
              }
              setTab('train');
            }}
          />
        )}

        {tab === 'train' && (
          <TrainView
            config={trainConfig}
            onConfigChange={setTrainConfig}
            isBusy={isTrainBusy}
            phaseLabel={phaseLabel}
            prepareProgress={prepareProgress}
            preparedInfo={preparedInfo}
            points={trainPoints}
            logs={trainLogs}
            shippedEval={shippedEval}
            trainedEval={trainedEval}
            hasTrainedVoice={Boolean(trainedWeights)}
            activeVoice={activeVoice}
            onPrepare={handlePrepare}
            onStartTrain={handleStartTrain}
            onStopTrain={handleStopTrain}
            onEvaluateShipped={handleEvaluateShipped}
            onUseTrainedVoice={() => setActiveVoice('trained')}
            onResetToShipped={() => {
              setActiveVoice('shipped');
              setTrainedWeights(null);
              setTrainedEval(null);
              try {
                localStorage.removeItem(STORAGE_KEY);
              } catch {
                // ignore
              }
            }}
            onAuditionSentence={(sentence) => {
              stopAudio();
              setText(sentence);
              setTab('synthesize');
            }}
            datasetSourceLabel={
              datasetMode === 'custom'
                ? `Custom (${datasetStats.validPhrases} phrases)`
                : `Bundled phrases.txt (${bundledPhrases.length || 1600} phrases)`
            }
            availablePhraseCount={
              datasetMode === 'custom' ? Math.max(1, datasetStats.validPhrases) : 1600
            }
            evalSourceLabel={
              useCustomTest && activeHoldoutLines.length > 0
                ? `Custom holdout (${activeHoldoutLines.length} sentences)`
                : 'Bundled test.txt (30 sentences)'
            }
            teacherLabel={customTeacherName ?? 'CMU ARCTIC SLT 1.05'}
            onOpenDataTab={() => setTab('data')}
          />
        )}

        {tab === 'inspect' && <InspectView weights={currentWeights} voiceLabel={voiceLabel} />}

        {tab === 'export' && (
          <ExportView
            weights={currentWeights}
            voiceLabel={voiceLabel}
            synthesis={synthesis}
            onImportWeights={handleImportWeights}
          />
        )}
      </main>

      {/* Quiet attribution footer */}
      <footer className="border-t border-[#dce2e7] bg-white">
        <div className="max-w-[1360px] mx-auto px-5 py-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            Ported from rockyfellr/small-tts (Vox Lilt) · Offline 16 kHz synthesis &amp; in-browser training
          </span>
          <span>
            Teacher weights adapted from HTS Working Group CMU ARCTIC SLT 1.05 (CC BY 3.0)
          </span>
        </div>
      </footer>
    </div>
  );
}
