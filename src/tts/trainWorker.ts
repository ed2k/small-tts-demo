import { inspectPhraseTargets } from './dataset';
import { evaluateAgainstTeacher, loadHtsTeacher, prepareTeacherDataset, type HtsTeacher } from './teacher';
import { decodeBinaryAssets, runTrainingPipeline, type BinaryAssets } from './trainer';
import type { ModelWeights, TeacherTargets, TrainingConfig, TrainingPoint } from './types';

let bundledTeacher: HtsTeacher | null = null;
let customTeacher: HtsTeacher | null = null;
let assets: BinaryAssets | null = null;
let bundledPhrases: string[] = [];
let bundledTestLines: string[] = [];
let targets: TeacherTargets | null = null;
let targetsKey = '';
let stopRequested = false;

async function ensureAssetsLoaded() {
  if (bundledTeacher && assets && bundledPhrases.length > 0) return;
  postMessage({ type: 'log', message: 'Loading CMU ARCTIC SLT 1.05 teacher voice and classifier weights...' });

  const [htsRes, novaRes, earRes, segRes, phRes, teRes] = await Promise.all([
    fetch('/data/slt.htsvoice'),
    fetch('/data/nova.bin'),
    fetch('/data/ear.bin'),
    fetch('/data/segment.bin'),
    fetch('/data/phrases.txt'),
    fetch('/data/test.txt'),
  ]);

  if (!htsRes.ok || !novaRes.ok || !earRes.ok || !segRes.ok) {
    throw new Error('Failed to load training assets from /data/');
  }

  const [htsBuf, novaBuf, earBuf, segBuf, phText, teText] = await Promise.all([
    htsRes.arrayBuffer(),
    novaRes.arrayBuffer(),
    earRes.arrayBuffer(),
    segRes.arrayBuffer(),
    phRes.text(),
    teRes.text(),
  ]);

  bundledTeacher = loadHtsTeacher(htsBuf);
  assets = decodeBinaryAssets(novaBuf, earBuf, segBuf);
  bundledPhrases = phText.split('\n').filter((l) => l.trim().length > 0);
  bundledTestLines = teText.split('\n').filter((l) => l.trim().length > 0);

  postMessage({
    type: 'log',
    message: `Loaded bundled HTS teacher (${bundledPhrases.length} phrases, ${bundledTestLines.length} held-out sentences) and Nova/Ear/Segment models.`,
  });
}

function getActiveTeacher(): HtsTeacher {
  return customTeacher ?? bundledTeacher!;
}

self.onmessage = async (event: MessageEvent) => {
  const msg = event.data;

  try {
    if (msg.type === 'stop') {
      stopRequested = true;
      return;
    }

    if (msg.type === 'setCustomTeacher') {
      if (msg.bytes instanceof ArrayBuffer) {
        customTeacher = loadHtsTeacher(msg.bytes);
        targets = null;
        targetsKey = '';
        postMessage({
          type: 'customTeacherLoaded',
          name: typeof msg.name === 'string' ? msg.name : 'custom.htsvoice',
        });
        postMessage({ type: 'log', message: `Loaded custom HTS teacher "${msg.name ?? 'custom.htsvoice'}".` });
      } else {
        customTeacher = null;
        targets = null;
        targetsKey = '';
        postMessage({ type: 'customTeacherLoaded', name: null });
        postMessage({ type: 'log', message: 'Reverted to bundled CMU ARCTIC SLT 1.05 teacher.' });
      }
      return;
    }

    if (msg.type === 'previewPhrase') {
      await ensureAssetsLoaded();
      const teacher = getActiveTeacher();
      const preview = inspectPhraseTargets(teacher, msg.phraseIndex, msg.words, msg.punc);
      postMessage({ type: 'phrasePreview', preview });
      return;
    }

    if (msg.type === 'prepare') {
      await ensureAssetsLoaded();
      const sourceLines: string[] =
        Array.isArray(msg.customPhrases) && msg.customPhrases.length > 0
          ? msg.customPhrases
          : bundledPhrases;
      const maxPhrases: number = Math.min(msg.phraseCount ?? sourceLines.length, sourceLines.length);
      const key: string = msg.datasetKey ?? `bundled:${maxPhrases}`;

      const t0 = performance.now();
      targets = prepareTeacherDataset(getActiveTeacher(), sourceLines, maxPhrases, (done, total, phones) => {
        postMessage({ type: 'prepareProgress', done, total, phones });
      });
      targetsKey = key;
      const sec = Number(((performance.now() - t0) / 1000).toFixed(2));
      postMessage({
        type: 'prepared',
        phraseCount: targets.phraseCount,
        phoneCount: targets.count,
        elapsedSec: sec,
        source: Array.isArray(msg.customPhrases) && msg.customPhrases.length > 0 ? 'custom' : 'bundled',
      });
      return;
    }

    if (msg.type === 'train') {
      stopRequested = false;
      const config: TrainingConfig = msg.config;
      await ensureAssetsLoaded();

      const sourceLines: string[] =
        Array.isArray(msg.customPhrases) && msg.customPhrases.length > 0
          ? msg.customPhrases
          : bundledPhrases;
      const evalLines: string[] =
        Array.isArray(msg.customTestLines) && msg.customTestLines.length > 0
          ? msg.customTestLines
          : bundledTestLines;
      const maxPhrases = Math.min(config.phraseCount, sourceLines.length);
      const key: string = msg.datasetKey ?? `bundled:${maxPhrases}`;
      const teacher = getActiveTeacher();

      if (!targets || targetsKey !== key) {
        const t0 = performance.now();
        targets = prepareTeacherDataset(teacher, sourceLines, maxPhrases, (done, total, phones) => {
          postMessage({ type: 'prepareProgress', done, total, phones });
        });
        targetsKey = key;
        postMessage({
          type: 'prepared',
          phraseCount: targets.phraseCount,
          phoneCount: targets.count,
          elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(2)),
          source: Array.isArray(msg.customPhrases) && msg.customPhrases.length > 0 ? 'custom' : 'bundled',
        });
      }

      if (targets.count === 0) {
        throw new Error('Training dataset has 0 valid phones. Add English phrases or digits first.');
      }

      const weights = runTrainingPipeline(targets, assets!, config, {
        onPoint: (pt: TrainingPoint) => postMessage({ type: 'point', point: pt }),
        onLog: (message: string) => postMessage({ type: 'log', message }),
        shouldStop: () => stopRequested,
      });

      const evalSummary = evaluateAgainstTeacher(teacher, weights, evalLines);
      postMessage({
        type: 'trained',
        weights: {
          A: weights.A,
          U: weights.U,
          O: weights.O,
          H: weights.H,
        },
        evaluation: evalSummary,
      });
      return;
    }

    if (msg.type === 'evaluate') {
      await ensureAssetsLoaded();
      const weights: ModelWeights = msg.weights;
      const evalLines: string[] =
        Array.isArray(msg.customTestLines) && msg.customTestLines.length > 0
          ? msg.customTestLines
          : bundledTestLines;
      const targetId: string = msg.id ?? 'shipped';
      const evalSummary = evaluateAgainstTeacher(getActiveTeacher(), weights, evalLines);
      postMessage({ type: 'evaluated', id: targetId, evaluation: evalSummary });
      return;
    }
  } catch (err) {
    postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
