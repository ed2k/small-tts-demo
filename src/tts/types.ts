export type Matrix = Int8Array[];

export interface ModelWeights {
  /** Acoustic input -> hidden1: 210 x 44 (5-bit int in [-15, 15]) */
  A: Int8Array;
  /** Acoustic hidden1 -> hidden2: 40 x 44 (5-bit int in [-15, 15]) */
  U: Int8Array;
  /** Acoustic hidden2 -> output: 41 x 40 (5-bit int in [-15, 15]) */
  O: Int8Array;
  /** Prosody input + output rows: 141 x 18 (6-bit int in [-31, 31]) */
  H: Int8Array;
}

export interface PackedWeights {
  data: string;
  freq: number[];
  byteLength: number;
  entropyBitsPerWeight: number;
}

export interface PhoneToken {
  id: number;
  char: string;
  begin: number; // -0.5 or 0.5
  end: number;   // -0.5 or 0.5
  stress: number; // -0.5 or 0.5
  lastWord: number; // 0 or 1
  weak: number; // 0 or 1
  peak: number; // 0 or 1
  wordIndex: number;
}

export interface WordPronunciation {
  word: string;
  phones: string;
  source: 'dict' | 'rules' | 'suffix';
  stressIndex: number;
  weak: boolean;
  trace: RuleStep[];
}

export interface RuleStep {
  slice: string;
  output: string;
  reason: string;
}

export interface PlannedSpan {
  l: number;
  c: number;
  r: number;
  char: string;
  b: number;
  e: number;
  s: number;
  frames: number;
  weak: boolean;
  wordIndex: number;
  phraseIndex: number;
  startFrame: number; // frame offset in the full utterance (including pauses)
}

export interface SynthesisFrame {
  pitchHz: number;
  voicing: number;
  bands: Float32Array | null; // 40 log-energy bands or null during pause
  rms: number;
  phoneChar: string;
  phoneId: number;
  spanIndex: number;
  isPause: boolean;
}

export interface SynthesisResult {
  pcm: Int16Array;
  sampleRate: number;
  durationSec: number;
  frames: SynthesisFrame[];
  spans: PlannedSpan[];
  phrases: { words: string[]; punc: string; startFrame: number; endFrame: number; pronunciations: WordPronunciation[] }[];
  teacherPitch?: Float32Array; // aligned per frame if overlay requested
}

export interface TeacherTargets {
  phones: Float32Array; // N * 8
  duration: Float32Array; // N
  pitch: Float32Array; // N * 9
  voiced: Uint8Array; // N * 9
  spectrum: Float32Array; // N * 9 * 40
  question: Uint8Array; // N
  phrase: Int32Array; // N
  count: number;
  phraseCount: number;
}

export interface TrainingConfig {
  phraseCount: number;
  prosodySteps: number;
  acousticSteps: number;
  prosodyBatch: number;
  acousticBatch: number;
  useClassifiers: boolean;
  quantizeProgressively: boolean;
  prosodySeed: number;
  acousticSeed: number;
}

export interface TrainingPoint {
  step: number;
  totalSteps: number;
  phase: 'prosody' | 'acoustic';
  loss: number;
  frozenFraction: number;
  lr: number;
}

export interface EvalSentenceResult {
  sentence: string;
  words: number;
  phones: number;
  durationMaeMs: number;
  pitchMaeHz: number;
  voicedPoints: number;
}

export interface EvalSummary {
  durationMaeMs: number;
  pitchMaeHz: number;
  totalPhones: number;
  totalVoicedPoints: number;
  sentences: EvalSentenceResult[];
}

export interface DatasetPhraseInfo {
  index: number;
  rawLine: string;
  words: string[];
  punc: string;
  phones: string;
  phoneCount: number;
  wordCount: number;
  isQuestion: boolean;
  dictWords: number;
  ruleWords: number;
  suffixWords: number;
  isDuplicate: boolean;
  overlapsHoldout: boolean;
}

export interface DatasetStats {
  totalLines: number;
  validPhrases: number;
  emptyOrInvalidLines: number;
  duplicatePhrases: number;
  holdoutOverlaps: number;
  totalWords: number;
  uniqueWords: number;
  totalPhones: number;
  dictWords: number;
  ruleWords: number;
  suffixWords: number;
  questionCount: number;
  coveredPhoneCount: number;
  phoneCounts: number[]; // length 41 matching P
  missingPhones: string[];
  avgPhonesPerPhrase: number;
  phrases: DatasetPhraseInfo[];
}

export interface PhraseTargetPreview {
  phraseIndex: number;
  phones: {
    char: string;
    durationMs: number;
    pitchStartHz: number;
    pitchMidHz: number;
    pitchEndHz: number;
    voicedRatio: number;
  }[];
  /** Flattened (numPhones * 9) * 40 log-energy spectrum sampled from HTS teacher */
  spectrumFrames: Float32Array;
  numSpectrumFrames: number;
}

