import { EQ, isVowelId, P, SHIPPED_RANS_DATA, SHIPPED_RANS_FREQ, splitPhrases, wordsToPhones } from './frontend';
import { unpackWeights } from './rans';
import type { ModelWeights, PlannedSpan, SynthesisFrame, SynthesisResult, WordPronunciation } from './types';

let cachedShippedWeights: ModelWeights | null = null;

export function getShippedWeights(): ModelWeights {
  if (!cachedShippedWeights) {
    cachedShippedWeights = unpackWeights(SHIPPED_RANS_DATA, SHIPPED_RANS_FREQ);
  }
  return cachedShippedWeights;
}

function fastTanh(x: number): number {
  if (x > 20) return 1;
  if (x < -20) return -1;
  const e = Math.exp(-2 * x);
  return 2 / (1 + e) - 1;
}

/**
 * Exact port of tts.py:plan(ws, punc) using integer matrix H (141 x 18).
 */
export function planPhrase(
  ws: string[],
  punc: string,
  H: Int8Array,
  phraseIndex = 0,
  frameOffset = 0
): { spans: PlannedSpan[]; pitch: Float64Array; pronunciations: WordPronunciation[] } {
  const { tokens: ps, pronunciations } = wordsToPhones(ws);
  const len = ps.length;
  const spans: PlannedSpan[] = [];
  const pitchList: number[] = [];
  const beats: [number, number][] = [];
  const h = new Float64Array(18);
  const q = punc === '?' ? 1 : 0;

  let curOffset = frameOffset;

  for (let i = 0; i < len; i++) {
    const tk = ps[i];
    const c = tk.id;
    const l = i > 0 ? ps[i - 1].id : 0;
    const d = len - 1 - i;
    const r = d > 0 ? ps[i + 1].id : 0;

    // 15 scalar features matching tts.py:262-263
    const g0 = tk.begin;
    const g1 = tk.end;
    const g2 = tk.stress;
    const g3 = tk.lastWord;
    const g4 = tk.weak;
    const g5 = tk.peak;
    const g6 = tk.wordIndex === 0 ? 1 : 0;
    const g7 = i / len - 0.5;
    const g8 = 1 / (1 + i * 0.4);
    const g9 = 1 / (1 + d * 0.4);
    const g10 = d < 3 ? 1 : 0;
    const g11 = q;
    const g12 = q / (1 + d * 0.3);
    const g13 = isVowelId(c) ? 1 : 0;
    const g14 = 1;

    const cBase = c * 18;
    const lBase = (41 + l) * 18;
    const rBase = (82 + r) * 18;

    for (let j = 0; j < 18; j++) {
      const s =
        H[cBase + j] +
        H[lBase + j] +
        H[rBase + j] +
        g0 * H[123 * 18 + j] +
        g1 * H[124 * 18 + j] +
        g2 * H[125 * 18 + j] +
        g3 * H[126 * 18 + j] +
        g4 * H[127 * 18 + j] +
        g5 * H[128 * 18 + j] +
        g6 * H[129 * 18 + j] +
        g7 * H[130 * 18 + j] +
        g8 * H[131 * 18 + j] +
        g9 * H[132 * 18 + j] +
        g10 * H[133 * 18 + j] +
        g11 * H[134 * 18 + j] +
        g12 * H[135 * 18 + j] +
        g13 * H[136 * 18 + j] +
        g14 * H[137 * 18 + j];
      h[j] = fastTanh(s / 16);
    }

    let logdur = 0;
    let a = 0;
    let u = 0;
    for (let j = 0; j < 18; j++) {
      const hj = h[j];
      logdur += hj * H[138 * 18 + j];
      a += hj * H[139 * 18 + j];
      u += hj * H[140 * 18 + j];
    }
    logdur /= 16;
    a /= 16;
    u /= 16;

    // Python round() uses banker's rounding (half-to-even), close to Math.round
    let n = Math.max(7, Math.min(47, Math.round(16 * Math.pow(2, logdur / 1.7) * (1 - 0.14 * tk.weak) + 1.5)));
    const pch = P[c];
    if (pch === 'v') n += 4;
    if (pch === 't') n = Math.max(8, Math.round(n * 0.77));

    spans.push({
      l,
      c,
      r,
      char: pch,
      b: tk.begin,
      e: tk.end,
      s: tk.stress,
      frames: n,
      weak: tk.weak === 1,
      wordIndex: tk.wordIndex,
      phraseIndex,
      startFrame: curOffset,
    });
    curOffset += n;

    if (tk.peak === 1 && tk.weak === 0) {
      beats.push([pitchList.length + n * 0.47, Math.cos(tk.wordIndex * 1.38 * Math.PI * 0.5)]);
    }
    for (let k = 0; k < n; k++) {
      pitchList.push(a + (u - a) * ((k + 0.5) / n - 0.26) * 2);
    }
  }

  const size = pitchList.length;
  let pitch = Float64Array.from(pitchList);

  if (size > 0) {
    const tmp = new Float64Array(size);
    for (let pass = 0; pass < 3; pass++) {
      const first = pitch[0];
      const last = pitch[size - 1];
      for (let j = 0; j < size; j++) {
        let sum = 0;
        for (let m = -6; m <= 6; m++) {
          const idx = j + m;
          sum += idx < 0 ? first : idx >= size ? last : pitch[idx];
        }
        tmp[j] = sum / 13;
      }
      pitch = Float64Array.from(tmp);
    }
    for (let b = 0; b < beats.length; b++) {
      const [bj, by] = beats[b];
      const lo = Math.max(0, Math.floor(bj) - 61);
      const hi = Math.min(size, Math.floor(bj) + 62);
      const amp = 0.18 + 0.41 * by;
      for (let k = lo; k < hi; k++) {
        const z = (k - bj) / 25;
        pitch[k] += amp * Math.exp(-(z * z));
      }
    }
  }

  return { spans, pitch, pronunciations };
}

/**
 * Exact port of tts.py:predict() using A (210x44), U (40x44), O (41x40).
 */
export function predictAcoustic(
  l: number,
  c: number,
  r: number,
  b: number,
  e: number,
  s: number,
  d: number,
  t: number,
  weights: ModelWeights,
  outBuf: Float64Array
): void {
  const { A, U, O } = weights;
  const h1 = new Float64Array(44);
  const h2 = new Float64Array(40);
  const t2 = t * t;
  const leftMix = ((1 - t) * (1 - t)) / 4;
  const rightMix = ((1 + t) * (1 + t)) / 4;

  const r0 = c * 44;
  const r1 = (41 + c) * 44;
  const r2 = (82 + c) * 44;
  const r3 = (123 + l) * 44;
  const r4 = (164 + r) * 44;
  const s22 = 2.2 / 15;

  for (let j = 0; j < 44; j++) {
    const val =
      A[r0 + j] +
      A[r1 + j] * t +
      A[r2 + j] * t2 +
      A[r3 + j] * leftMix +
      A[r4 + j] * rightMix +
      0.65 * (b * A[205 * 44 + j] + e * A[206 * 44 + j] + s * A[207 * 44 + j]) +
      d * A[208 * 44 + j] +
      A[209 * 44 + j];
    h1[j] = fastTanh(val * s22);
  }

  const s145 = 1.45 / 15;
  for (let i = 0; i < 40; i++) {
    const rowOff = i * 44;
    let sum = 0;
    for (let j = 0; j < 44; j++) {
      sum += U[rowOff + j] * h1[j];
    }
    h2[i] = fastTanh(sum * s145);
  }

  const s17 = 1.7 / 15;
  for (let i = 0; i < 41; i++) {
    const rowOff = i * 40;
    let sum = 0;
    for (let j = 0; j < 40; j++) {
      sum += O[rowOff + j] * h2[j];
    }
    outBuf[i] = sum * s17;
  }
}

/**
 * Exact port of tts.py:spectrum(c, t, s, out).
 */
export function shapeSpectrum(
  c: string,
  t: number,
  s: number,
  out: Float64Array
): { v: number; x: Float32Array; rms: number } {
  let v = 'psSktTfhB'.includes(c) ? 0 : Math.min(1, Math.max(0, (out[0] / 7 + 0.5) * 1.14 - 0.066));
  const raw = new Float64Array(40);
  for (let i = 0; i < 40; i++) {
    raw[i] = out[i + 1] - Math.min((i + 1) * 0.39 + 1.75, 6.3) + EQ[i] * 0.0084;
  }
  let gain = 'ptkdbgfThvD'.includes(c) ? 0.95 : 'szSZBC'.includes(c) ? 0.15 : 'mnlN'.includes(c) ? 0.08 : 0;
  if (s < 0) gain -= 0.35;

  const x = new Float32Array(40);
  const first = raw[0];
  const last = raw[39];
  for (let i = 0; i < 40; i++) {
    let sum = 0;
    for (let m = -4; m <= 4; m++) {
      const idx = i + m;
      sum += idx < 0 ? first : idx >= 40 ? last : raw[idx];
    }
    x[i] = raw[i] + gain + 0.235 * (raw[i] - sum / 9);
  }

  if ('szS'.includes(c)) {
    for (let i = 0; i < 40; i++) x[i] += 0.27;
  }
  if (c === 'n' || c === 'm') {
    v = 0.95;
    for (let i = 0; i < 40; i++) x[i] += i < 4 ? 0.32 : i > 11 ? 0.28 : 0.45;
  }
  if (c === 'a') {
    const adj = [-0.61, -0.65, -0.02, 0.97, 1.4, 0.86, 0.28];
    for (let i = 0; i < 7; i++) x[4 + i] += adj[i];
  }
  if (c === 'e') {
    for (let i = 5; i < 8; i++) x[i] += 0.23;
  }
  if ('bdg'.includes(c)) {
    const release = Math.max(-0.5, 0.93 - 8 * Math.abs(t - 0.78));
    const lo = c === 'd' ? 0.51 : -0.47;
    const hi = c === 'd' ? -0.41 : 0.38;
    for (let i = 0; i < 40; i++) x[i] += release + (i < 5 ? lo : i > 11 ? hi : 0);
  }
  if (c === 'p' || c === 'b') {
    const burst = Math.max(0, 1 - 5 * Math.abs(t - 0.68));
    for (let i = 0; i < 40; i++) x[i] += burst * (i > 5 && i < 14 ? 1.2 : i > 17 ? -1 : 0.38);
  }
  if (c === 'p' || c === 'k') {
    const burst = Math.max(-0.65, 1.02 - 8 * Math.abs(t - 0.68));
    for (let i = 0; i < 40; i++) x[i] += burst;
  }
  if (c === 'p') {
    for (let i = 0; i < 40; i++) x[i] += i >= 3 && i < 12 ? -0.6 : 0.58;
  }
  if (c === 'v') {
    const h = Math.max(0, 1 - 5 * (t - 0.5) * (t - 0.5));
    v = Math.min(v, 1 - 0.38 * h);
    for (let i = 0; i < 40; i++) {
      if (i < 6) x[i] -= 0.28 * h;
      else x[i] = Math.max(x[i], -5.2 - Math.pow((i - 32) / 10, 2) + 3.8 * (h - 1));
    }
  }
  if (c === 'I' || c === 'i') {
    for (let i = 0; i < 40; i++) x[i] += i < 5 ? 0.53 : i > 10 ? -0.42 : -0.3;
  }
  if (c === 'T') {
    for (let i = 26; i < 40; i++) x[i] += 0.42;
  }
  if (c === 't') {
    const g = Math.max(-5, -27 * Math.abs(t - 0.57));
    for (let i = 0; i < 8; i++) x[i] += 0.3;
    for (let i = 8; i < 40; i++) x[i] = Math.min(x[i] + g * 0.18 + 0.25, -1.72 + g);
    for (let i = 24; i < 40; i++) x[i] = Math.max(x[i], g - 1.86 - Math.max(0, 36 - i) * 0.07);
  }

  let powSum = 0;
  for (let i = 0; i < 40; i++) powSum += Math.pow(4, x[i]);
  const rms = Math.pow(Math.sqrt(powSum) + 0.3, -0.15);
  return { v, x, rms };
}

// ---------- Precomputed 256-point FFT & band mapping ----------
const REV256 = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  let r = 0;
  let v = i;
  for (let b = 0; b < 8; b++) {
    r = (r << 1) | (v & 1);
    v >>= 1;
  }
  REV256[i] = r;
}

const TWIDDLE_RE: Float64Array[] = [];
const TWIDDLE_IM: Float64Array[] = [];
for (const n of [1, 2, 4, 8, 16, 32, 64, 128]) {
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const angle = (i * Math.PI) / n;
    re[i] = Math.cos(angle);
    im[i] = Math.sin(angle);
  }
  TWIDDLE_RE.push(re);
  TWIDDLE_IM.push(im);
}

const WINDOW256 = new Float64Array(256);
for (let i = 0; i < 256; i++) {
  WINDOW256[i] = Math.sin((i * Math.PI) / 256);
}

const BAND_EDGES = [
  ...Array.from({ length: 33 }, (_, i) => i * 100),
  3500, 3800, 4150, 4600, 5200, 5900, 6700, 7600, 8000,
];

export const BAND_CENTERS_HZ: number[] = Array.from({ length: 40 }, (_, i) =>
  Math.round((BAND_EDGES[i] + BAND_EDGES[i + 1]) / 2)
);

const BIN_IDX = new Uint8Array(129);
const BIN_LO = new Float64Array(129);
const BIN_HI = new Float64Array(129);
const BIN_VOICED_SCALE = new Float64Array(129);
{
  let bi = 0;
  for (let j = 0; j < 129; j++) {
    const f = (16000 * j) / 256;
    while (BAND_EDGES[bi + 1] < f) bi++;
    const a = (f - BAND_EDGES[bi]) / (BAND_EDGES[bi + 1] - BAND_EDGES[bi]);
    BIN_IDX[j] = bi;
    BIN_LO[j] = 1 - a;
    BIN_HI[j] = a;
    BIN_VOICED_SCALE[j] =
      0.998 -
      Math.min(0.31, 0.3 * Math.pow(f / 3500, 2)) -
      0.54 * Math.min(1, Math.pow(f / 4800, 2));
  }
}

function fft256(srcRe: Float64Array, srcIm: Float64Array, dstRe: Float64Array, dstIm: Float64Array): void {
  for (let i = 0; i < 256; i++) {
    const r = REV256[i];
    dstRe[i] = srcRe[r];
    dstIm[i] = srcIm[r];
  }
  for (let s = 0; s < 8; s++) {
    const n = 1 << s;
    const step = n << 1;
    const wRe = TWIDDLE_RE[s];
    const wIm = TWIDDLE_IM[s];
    for (let j = 0; j < 256; j += step) {
      for (let i = 0; i < n; i++) {
        const idxA = j + i;
        const idxB = idxA + n;
        const wr = wRe[i];
        const wi = wIm[i];
        const br = dstRe[idxB];
        const bi = dstIm[idxB];
        const tr = wr * br - wi * bi;
        const ti = wr * bi + wi * br;
        const ar = dstRe[idxA];
        const ai = dstIm[idxA];
        dstRe[idxA] = ar + tr;
        dstIm[idxA] = ai + ti;
        dstRe[idxB] = ar - tr;
        dstIm[idxB] = ai - ti;
      }
    }
  }
}

const LN2 = Math.LN2;

// Scratch buffers for vocoder
const _xBlend = new Float64Array(42);
const _inRe = new Float64Array(256);
const _inIm = new Float64Array(256);
const _cepRe = new Float64Array(256);
const _cepIm = new Float64Array(256);
const _envRe = new Float64Array(256);
const _envIm = new Float64Array(256);
const _sigRe = new Float64Array(256);
const _sigIm = new Float64Array(256);
const _bandRe = new Float64Array(256);
const _bandIm = new Float64Array(256);
const _curRe = new Float64Array(256);
const _curIm = new Float64Array(256);

function filterFrame(
  wRe: Float64Array,
  wIm: Float64Array,
  prev: Float32Array | null,
  x: Float32Array,
  nxt: Float32Array | null,
  v: number
): void {
  const p = prev || x;
  const n = nxt || x;
  for (let i = 0; i < 40; i++) {
    _xBlend[i + 1] = p[i] * 0.3 + x[i] * 0.4 + n[i] * 0.3;
  }
  _xBlend[0] = _xBlend[1] - 2;
  _xBlend[41] = _xBlend[40] - 1.6;

  _inIm.fill(0);
  for (let j = 0; j < 129; j++) {
    const idx = BIN_IDX[j];
    const g = _xBlend[idx] * BIN_LO[j] + _xBlend[idx + 1] * BIN_HI[j];
    _inRe[j] = g;
    if (j > 0 && j < 128) _inRe[256 - j] = g;
  }

  fft256(_inRe, _inIm, _cepRe, _cepIm);

  _inRe.fill(0);
  _inIm.fill(0);
  _inRe[0] = _cepRe[0] / 256;
  for (let m = 1; m < 128; m++) _inRe[m] = _cepRe[m] / 128;
  _inRe[128] = _cepRe[128] / 256;

  fft256(_inRe, _inIm, _envRe, _envIm);

  for (let i = 0; i < 256; i++) {
    const win = WINDOW256[i];
    _inRe[i] = win * wRe[i];
    _inIm[i] = win * wIm[i];
  }
  fft256(_inRe, _inIm, _sigRe, _sigIm);

  _bandRe[0] = 0;
  _bandIm[0] = 0;
  const vPow = Math.pow(v, 0.73);
  for (let i = 1; i < 129; i++) {
    const ar = _sigRe[i];
    const ai = _sigIm[i];
    const ni = 256 - i;
    const br = _sigRe[ni];
    const bi = -_sigIm[ni]; // conjugate

    const q = BIN_VOICED_SCALE[i] * vPow;
    const sq = Math.sqrt(Math.max(0, q));
    const smq = Math.sqrt(Math.max(0, 1 - q));

    // (a + b)*sq - 1j*(a - b)*smq
    const sr = (ar + br) * sq + (ai - bi) * smq;
    const si = (ai + bi) * sq - (ar - br) * smq;

    // Multiply by 2**env[i] = 2^er * (cos(ei*ln2) + i*sin(ei*ln2))
    const mag = Math.pow(2, _envRe[i]);
    const ph = _envIm[i] * LN2;
    const mr = mag * Math.cos(ph);
    const mi = mag * Math.sin(ph);

    const fr = sr * mr - si * mi;
    const fi = sr * mi + si * mr;
    _bandRe[i] = fr;
    _bandIm[i] = fi;
    if (i < 128) {
      _bandRe[ni] = fr;
      _bandIm[ni] = -fi;
    }
  }

  fft256(_bandRe, _bandIm, _curRe, _curIm);
}

/**
 * Full synthesis returning 16 kHz mono signed 16-bit PCM plus per-frame metadata for visualization.
 */
export function synthesize(text: string, customWeights?: ModelWeights): SynthesisResult {
  const weights = customWeights ?? getShippedWeights();
  const parsedPhrases = splitPhrases(text);
  if (parsedPhrases.length === 0) {
    throw new Error('Expected English text or digits.');
  }

  const frameList: SynthesisFrame[] = [];
  const allSpans: PlannedSpan[] = [];
  const phraseMeta: SynthesisResult['phrases'] = [];
  const outBuf = new Float64Array(41);

  const pushPause = (count: number) => {
    for (let k = 0; k < count; k++) {
      frameList.push({
        pitchHz: 183,
        voicing: 0,
        bands: null,
        rms: 0,
        phoneChar: ' ',
        phoneId: 0,
        spanIndex: -1,
        isPause: true,
      });
    }
  };

  pushPause(20);

  for (let pi = 0; pi < parsedPhrases.length; pi++) {
    const { words, punc } = parsedPhrases[pi];
    const startFrame = frameList.length;
    const { spans, pitch, pronunciations } = planPhrase(words, punc, weights.H, pi, startFrame);
    let i = 0;
    const totalPitch = pitch.length;

    for (let si = 0; si < spans.length; si++) {
      const sp = spans[si];
      const globalSpanIndex = allSpans.length;
      allSpans.push(sp);

      // Exact log2(n/17) rational approximation from tts.py:333-336
      let g = sp.frames / 17;
      let j = 0;
      while (g < 0.7) {
        g *= 2;
        j -= 1;
      }
      while (g > 1.4) {
        g /= 2;
        j += 1;
      }
      const d = 0.46 * (j + (2.88539 * (g - 1)) / (g + 1));

      for (let k = 0; k < sp.frames; k++) {
        const t = (k + 0.5) / sp.frames;
        const left = totalPitch - i;
        let f = 179 + pitch[i] * 20 + 4 * Math.sin(i * 0.036 * Math.PI * 0.5);
        const tail = Math.max(0, 1 - left / 69);
        f += Math.pow(tail, 1.6) * (punc === '?' ? 49 : punc === ',' ? 24 : -8);

        predictAcoustic(sp.l, sp.c, sp.r, sp.b, sp.e, sp.s, d, t * 2 - 1, weights, outBuf);
        const spec = shapeSpectrum(sp.char, t, sp.s, outBuf);
        let rms = spec.rms;
        const ampOsc = Math.sin(i * 0.029 * Math.PI * 0.5);
        rms *= 0.87 + 0.19 * ampOsc * ampOsc;
        rms *= 1 - 0.24 * (sp.weak ? 1 : 0) + 0.094 * pitch[i] + 0.1 * sp.s;
        const fade = Math.max(0, 1 - left / 32);
        rms *= 1 - 0.55 * fade * fade;

        frameList.push({
          pitchHz: Math.min(259, Math.max(117, f)),
          voicing: spec.v,
          bands: spec.x,
          rms,
          phoneChar: sp.char,
          phoneId: sp.c,
          spanIndex: globalSpanIndex,
          isPause: false,
        });
        i++;
      }
    }

    const endFrame = frameList.length;
    phraseMeta.push({ words, punc, startFrame, endFrame, pronunciations });
    pushPause(',;:'.includes(punc) ? 31 : 57);
  }

  // Vocoder synthesis matching tts.py:399-430
  let z = 123;
  let phase = 0;
  let step = 1;
  const wRe = new Float64Array(512);
  const wIm = new Float64Array(512);
  let wLen = 128; // initial [0j] * 128
  const y = new Float64Array(256);

  const buf: SynthesisFrame[] = [];
  const pcmChunks: number[] = [];

  for (let fi = 0; fi < frameList.length; fi++) {
    const fr = frameList[fi];
    buf.push(fr);
    if (buf.length > 4) buf.shift();

    for (let s = 0; s < 80; s++) {
      const idx = wLen + s;
      z = (z * 48271) % 2147483647;
      wRe[idx] = 0;
      wIm[idx] = (z / 1073741824 - 1) * 1.73205;
      phase += fr.pitchHz / 16000;
      if (phase >= step) {
        phase -= step;
        step = 1 + 0.008 * (z / 1073741824 - 1);
        const t = (phase * 16000) / fr.pitchHz;
        const a = Math.sqrt(16000 / fr.pitchHz) * (0.9 + (0.2 * z) / 2147483648);
        wRe[idx] += a * (1 - t);
        wRe[idx - 1] += a * t;
      }
    }
    wLen += 80;

    if (buf.length < 3) continue;

    const target = buf[buf.length - 3];
    if (target.bands) {
      filterFrame(wRe, wIm, buf[0].bands, target.bands, buf[buf.length - 2].bands, target.voicing);
      const gain = (target.rms * 80) / 65536;
      for (let i = 0; i < 256; i++) {
        const revIdx = (256 - i) & 255;
        y[i] += WINDOW256[i] * _curRe[revIdx] * gain;
      }
    }
    for (let i = 0; i < 80; i++) {
      let a = y[i] * 1.74;
      a = Math.min(0.995, Math.max(-0.995, a / (1 + 0.18 * a * a)));
      pcmChunks.push(Math.trunc(a * 31700));
    }
    y.copyWithin(0, 80);
    y.fill(0, 176);

    wRe.copyWithin(0, 80, wLen);
    wIm.copyWithin(0, 80, wLen);
    wLen -= 80;
  }

  const pcm = Int16Array.from(pcmChunks);
  return {
    pcm,
    sampleRate: 16000,
    durationSec: pcm.length / 16000,
    frames: frameList,
    spans: allSpans,
    phrases: phraseMeta,
  };
}

/**
 * Encodes signed 16-bit mono PCM @ 16 kHz into a standard RIFF WAV ArrayBuffer.
 */
export function encodeWav(pcm: Int16Array, sampleRate = 16000): ArrayBuffer {
  const byteLength = pcm.length * 2;
  const buf = new ArrayBuffer(44 + byteLength);
  const view = new DataView(buf);

  const writeAscii = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, byteLength + 36, true);
  writeAscii(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, 'data');
  view.setUint32(40, byteLength, true);

  let offset = 44;
  for (let i = 0; i < pcm.length; i++) {
    view.setInt16(offset, pcm[i], true);
    offset += 2;
  }
  return buf;
}

/**
 * Returns the exact 138-dim feature vector used by plan() for a single phone.
 */
export function buildProsodyLabelNames(): string[] {
  const names: string[] = [];
  for (let i = 0; i < 41; i++) names.push(`center '${P[i] === ' ' ? 'pau' : P[i]}'`);
  for (let i = 0; i < 41; i++) names.push(`left '${P[i] === ' ' ? 'pau' : P[i]}'`);
  for (let i = 0; i < 41; i++) names.push(`right '${P[i] === ' ' ? 'pau' : P[i]}'`);
  names.push(
    'word begin',
    'word end',
    'stress',
    'last word',
    'weak word',
    'vowel peak',
    'first word',
    'phrase pos',
    '1/(1+0.4i)',
    '1/(1+0.4d)',
    'd < 3',
    'question',
    'q/(1+0.3d)',
    'is vowel',
    'bias',
    'out: logdur',
    'out: f0 start',
    'out: f0 end'
  );
  return names;
}

export function buildAcousticInputNames(): string[] {
  const names: string[] = [];
  for (let i = 0; i < 41; i++) names.push(`center '${P[i] === ' ' ? 'pau' : P[i]}'`);
  for (let i = 0; i < 41; i++) names.push(`center·t '${P[i] === ' ' ? 'pau' : P[i]}'`);
  for (let i = 0; i < 41; i++) names.push(`center·t² '${P[i] === ' ' ? 'pau' : P[i]}'`);
  for (let i = 0; i < 41; i++) names.push(`left·(1-t)²/4 '${P[i] === ' ' ? 'pau' : P[i]}'`);
  for (let i = 0; i < 41; i++) names.push(`right·(1+t)²/4 '${P[i] === ' ' ? 'pau' : P[i]}'`);
  names.push('word begin', 'word end', 'stress', 'log2(dur/17)', 'bias');
  return names;
}
