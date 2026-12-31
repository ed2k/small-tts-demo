import { isVowelId, P, V } from './frontend';
import { gaussianFilter1d } from './teacher';
import type { ModelWeights, TeacherTargets, TrainingConfig, TrainingPoint } from './types';

function phoneIds(symbols: string): Set<number> {
  const s = new Set<number>();
  for (let i = 0; i < symbols.length; i++) {
    const idx = P.indexOf(symbols[i]);
    if (idx >= 0) s.add(idx);
  }
  return s;
}

/** Deterministic PRNG (Mulberry32) for reproducible training runs. */
function makeRng(seed: number) {
  let a = seed >>> 0;
  const rand = (): number => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const normal = (): number => {
    const u1 = Math.max(1e-7, rand());
    const u2 = rand();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  const int = (max: number): number => Math.floor(rand() * max);
  return { rand, normal, int };
}

class QuantAdamOptimizer {
  params: Float32Array[];
  scales: number[];
  limit: number;
  m: Float32Array[];
  v: Float32Array[];
  order: Float32Array[];
  free: Uint8Array[];

  constructor(params: Float32Array[], scales: number[], limit: number, rng: ReturnType<typeof makeRng>) {
    this.params = params;
    this.scales = scales;
    this.limit = limit;
    this.m = params.map((p) => new Float32Array(p.length));
    this.v = params.map((p) => new Float32Array(p.length));
    this.free = params.map((p) => new Uint8Array(p.length).fill(1));
    this.order = params.map((p) => {
      const idx = new Int32Array(p.length);
      for (let i = 0; i < p.length; i++) idx[i] = i;
      for (let i = p.length - 1; i > 0; i--) {
        const j = rng.int(i + 1);
        const tmp = idx[i];
        idx[i] = idx[j];
        idx[j] = tmp;
      }
      const rank = new Float32Array(p.length);
      for (let i = 0; i < p.length; i++) rank[idx[i]] = i / p.length;
      return rank;
    });
  }

  freeze(fraction: number): void {
    for (let k = 0; k < this.params.length; k++) {
      const p = this.params[k];
      const step = this.scales[k];
      const ord = this.order[k];
      const fr = this.free[k];
      for (let i = 0; i < p.length; i++) {
        if (ord[i] < fraction) {
          fr[i] = 0;
          p[i] = Math.round(p[i] / step) * step;
        } else {
          fr[i] = 1;
        }
      }
    }
  }

  update(grads: Float32Array[], rate: number, decay: number): void {
    for (let k = 0; k < this.params.length; k++) {
      const p = this.params[k];
      const g = grads[k];
      const m = this.m[k];
      const v = this.v[k];
      const fr = this.free[k];
      const bound = this.limit * this.scales[k];
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] + p[i] * decay;
        const mi = m[i] * 0.9 + gi * 0.1;
        const vi = v[i] * 0.99 + gi * gi * 0.01;
        m[i] = mi;
        v[i] = vi;
        if (fr[i]) {
          let next = p[i] - (rate * mi) / (1e-6 + Math.sqrt(vi));
          if (next > bound) next = bound;
          else if (next < -bound) next = -bound;
          p[i] = next;
        }
      }
    }
  }

  quantize(): Int8Array[] {
    return this.params.map((p, k) => {
      const step = this.scales[k];
      const out = new Int8Array(p.length);
      for (let i = 0; i < p.length; i++) {
        const q = Math.round(p[i] / step);
        out[i] = Math.max(-this.limit, Math.min(this.limit, q));
      }
      return out;
    });
  }
}

export interface BinaryAssets {
  nova: { A: Int8Array; U: Int8Array; O: Int8Array };
  ear: { a: Float32Array; b: Float32Array; o: Float32Array; u: Float32Array };
  segment: { a: Float32Array; b: Float32Array; o: Float32Array; u: Float32Array };
}

export function decodeBinaryAssets(novaBuf: ArrayBuffer, earBuf: ArrayBuffer, segBuf: ArrayBuffer): BinaryAssets {
  const nArr = new Int8Array(novaBuf);
  const novaA = nArr.subarray(0, 210 * 44);
  const novaU = nArr.subarray(210 * 44, 210 * 44 + 40 * 44);
  const novaO = nArr.subarray(210 * 44 + 40 * 44, 210 * 44 + 40 * 44 + 41 * 40);

  const eArr = new Float32Array(earBuf);
  let eOff = 0;
  const earA = eArr.subarray(eOff, (eOff += 41 * 80));
  const earB = eArr.subarray(eOff, (eOff += 80));
  const earO = eArr.subarray(eOff, (eOff += 80 * 41));
  const earU = eArr.subarray(eOff, (eOff += 41));

  const sArr = new Float32Array(segBuf);
  let sOff = 0;
  const segA = sArr.subarray(sOff, (sOff += 205 * 112));
  const segB = sArr.subarray(sOff, (sOff += 112));
  const segO = sArr.subarray(sOff, (sOff += 112 * 41));
  const segU = sArr.subarray(sOff, (sOff += 41));

  return {
    nova: { A: new Int8Array(novaA), U: new Int8Array(novaU), O: new Int8Array(novaO) },
    ear: { a: earA, b: earB, o: earO, u: earU },
    segment: { a: segA, b: segB, o: segO, u: segU },
  };
}

interface PhoneFeatures {
  left: Int32Array;
  center: Int32Array;
  right: Int32Array;
  scalars: Float32Array; // N * 15
}

function buildFeatures(data: TeacherTargets): PhoneFeatures {
  const N = data.count;
  const left = new Int32Array(N);
  const center = new Int32Array(N);
  const right = new Int32Array(N);
  const scalars = new Float32Array(N * 15);

  // Compute phrase lengths
  const phraseCounts = new Map<number, number>();
  for (let i = 0; i < N; i++) {
    const pid = data.phrase[i];
    phraseCounts.set(pid, (phraseCounts.get(pid) ?? 0) + 1);
  }

  let pos = 0;
  for (let i = 0; i < N; i++) {
    const c = Math.round(data.phones[i * 8 + 0]);
    const pid = data.phrase[i];
    const samePrev = i > 0 && data.phrase[i - 1] === pid;
    const sameNext = i + 1 < N && data.phrase[i + 1] === pid;
    center[i] = c;
    left[i] = samePrev ? Math.round(data.phones[(i - 1) * 8 + 0]) : 0;
    right[i] = sameNext ? Math.round(data.phones[(i + 1) * 8 + 0]) : 0;

    if (!samePrev) pos = 0;
    const size = phraseCounts.get(pid) ?? 1;
    const rem = size - 1 - pos;
    const q = data.question[i];

    const off = i * 15;
    scalars[off + 0] = data.phones[i * 8 + 1]; // begin
    scalars[off + 1] = data.phones[i * 8 + 2]; // end
    scalars[off + 2] = data.phones[i * 8 + 3]; // stress
    scalars[off + 3] = data.phones[i * 8 + 4]; // lastWord
    scalars[off + 4] = data.phones[i * 8 + 5]; // weak
    scalars[off + 5] = data.phones[i * 8 + 6]; // peak
    scalars[off + 6] = data.phones[i * 8 + 7] === 0 ? 1 : 0; // word == 0
    scalars[off + 7] = pos / size - 0.5;
    scalars[off + 8] = 1 / (1 + pos * 0.4);
    scalars[off + 9] = 1 / (1 + rem * 0.4);
    scalars[off + 10] = rem < 3 ? 1 : 0;
    scalars[off + 11] = q;
    scalars[off + 12] = q / (1 + rem * 0.3);
    scalars[off + 13] = isVowelId(c) ? 1 : 0;
    scalars[off + 14] = 1;

    pos++;
  }

  return { left, center, right, scalars };
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

function transpose(src: Float32Array | Int8Array, rows: number, cols: number, scale = 1): Float32Array {
  const dst = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      dst[c * rows + r] = src[r * cols + c] * scale;
    }
  }
  return dst;
}

function transposeToInt8(src: Int8Array, rows: number, cols: number): Int8Array {
  const dst = new Int8Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      dst[c * rows + r] = src[r * cols + c];
    }
  }
  return dst;
}

/**
 * Computes classifier input gradient (ear.npz or segment.npz).
 */
function classifierGrad(
  clf: { a: Float32Array; b: Float32Array; o: Float32Array; u: Float32Array },
  inDim: number,
  hidDim: number,
  x: Float32Array,
  labels: Int32Array,
  nSamples: number,
  scale: number,
  outGrad: Float32Array
): void {
  const h = new Float32Array(hidDim);
  const logits = new Float32Array(41);
  const dH = new Float32Array(hidDim);
  const { a, b, o, u } = clf;

  for (let s = 0; s < nSamples; s++) {
    const xOff = s * inDim;
    for (let j = 0; j < hidDim; j++) {
      let acc = b[j];
      for (let i = 0; i < inDim; i++) acc += x[xOff + i] * a[i * hidDim + j];
      h[j] = Math.tanh(acc);
    }

    let maxLog = -Infinity;
    for (let k = 0; k < 41; k++) {
      let acc = u[k];
      for (let j = 0; j < hidDim; j++) acc += h[j] * o[j * 41 + k];
      const val = acc * scale;
      logits[k] = val;
      if (val > maxLog) maxLog = val;
    }

    let sumExp = 0;
    for (let k = 0; k < 41; k++) {
      const e = Math.exp(logits[k] - maxLog);
      logits[k] = e;
      sumExp += e;
    }
    const invSum = 1 / sumExp;
    for (let k = 0; k < 41; k++) logits[k] *= invSum;
    logits[labels[s]] -= 1;

    for (let j = 0; j < hidDim; j++) {
      let acc = 0;
      const oOff = j * 41;
      for (let k = 0; k < 41; k++) acc += logits[k] * o[oOff + k];
      dH[j] = acc * (1 - h[j] * h[j]);
    }

    for (let i = 0; i < inDim; i++) {
      let acc = 0;
      const aOff = i * hidDim;
      for (let j = 0; j < hidDim; j++) acc += dH[j] * a[aOff + j];
      outGrad[xOff + i] = acc;
    }
  }
}

export interface TrainCallbacks {
  onPoint: (pt: TrainingPoint) => void;
  onLog: (msg: string) => void;
  shouldStop: () => boolean;
}

/**
 * Full browser port of train/fit.py (prosody MLP + Nova acoustic adaptation with frozen classifiers).
 */
export function runTrainingPipeline(
  data: TeacherTargets,
  assets: BinaryAssets,
  config: TrainingConfig,
  cb: TrainCallbacks
): ModelWeights {
  const N = data.count;
  const feat = buildFeatures(data);
  const { left, center, right, scalars } = feat;

  // ==================== PHASE 1: PROSODY NETWORK H (141 x 18) ====================
  cb.onLog(`Phase 1: training prosody network H (141×18) for ${config.prosodySteps} steps on ${N} phones.`);
  const pRng = makeRng(config.prosodySeed);

  const pTargets = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const dur = Math.max(1, data.duration[i]);
    const p1 = (data.pitch[i * 9 + 1] + data.pitch[i * 9 + 2] + data.pitch[i * 9 + 3]) / 3;
    const p2 = (data.pitch[i * 9 + 5] + data.pitch[i * 9 + 6] + data.pitch[i * 9 + 7]) / 3;
    pTargets[i * 3 + 0] = Math.log2(dur / 16) * 1.7;
    pTargets[i * 3 + 1] = (p1 - 180) / 14;
    pTargets[i * 3 + 2] = (p2 - 180) / 14;
  }

  const wH = new Float32Array(138 * 18);
  const outH = new Float32Array(18 * 3);
  for (let i = 0; i < wH.length; i++) wH[i] = pRng.normal() * 0.16;
  for (let i = 0; i < outH.length; i++) outH[i] = pRng.normal() * 0.16;

  const optH = new QuantAdamOptimizer([wH, outH], [1 / 16, 1 / 16], 31, pRng);
  const gW = new Float32Array(138 * 18);
  const gOut = new Float32Array(18 * 3);
  const hidden = new Float32Array(18);
  const back = new Float32Array(18);
  const pWeights = [2.1, 0.72, 0.72];

  const batchP = Math.max(16, Math.min(config.prosodyBatch, N));
  let curFrozenP = 0;

  for (let step = 0; step < config.prosodySteps; step++) {
    if (cb.shouldStop()) {
      cb.onLog(`Stopped prosody training at step ${step}.`);
      break;
    }
    const progress = step / config.prosodySteps;
    if (step % 100 === 0) {
      curFrozenP = config.quantizeProgressively ? Math.pow(Math.max(0, 2 * progress - 1), 0.75) : 0;
      optH.freeze(curFrozenP);
    }
    const rate = 0.009 * Math.pow(1 - progress, 0.65) + 0.0001;

    gW.fill(0);
    gOut.fill(0);
    let lossSum = 0;

    for (let bi = 0; bi < batchP; bi++) {
      const idx = pRng.int(N);
      const c = center[idx];
      const l = left[idx];
      const r = right[idx];
      const sOff = idx * 15;

      // Forward sparse lookup (exact same as x @ w)
      for (let j = 0; j < 18; j++) {
        let s = wH[c * 18 + j] + wH[(41 + l) * 18 + j] + wH[(82 + r) * 18 + j];
        for (let k = 0; k < 15; k++) {
          s += scalars[sOff + k] * wH[(123 + k) * 18 + j];
        }
        hidden[j] = Math.tanh(s);
      }

      const vMask = 0.6 + 0.4 * data.voiced[idx * 9 + 4];
      const tOff = idx * 3;
      const gErr = [0, 0, 0];
      for (let o = 0; o < 3; o++) {
        let pred = 0;
        for (let j = 0; j < 18; j++) pred += hidden[j] * outH[j * 3 + o];
        const err = pred - pTargets[tOff + o];
        const scale = o === 0 ? 1 : vMask;
        lossSum += scale * pWeights[o] * (Math.sqrt(1 + err * err * 0.7) - 1);
        gErr[o] = ((err * pWeights[o]) / Math.sqrt(1 + err * err * 0.7)) * scale;
      }

      for (let j = 0; j < 18; j++) {
        const hj = hidden[j];
        let bAcc = 0;
        for (let o = 0; o < 3; o++) {
          gOut[j * 3 + o] += hj * gErr[o];
          bAcc += gErr[o] * outH[j * 3 + o];
        }
        back[j] = bAcc * (1 - hj * hj);
      }

      for (let j = 0; j < 18; j++) {
        const bj = back[j];
        gW[c * 18 + j] += bj;
        gW[(41 + l) * 18 + j] += bj;
        gW[(82 + r) * 18 + j] += bj;
        for (let k = 0; k < 15; k++) {
          gW[(123 + k) * 18 + j] += scalars[sOff + k] * bj;
        }
      }
    }

    optH.update([gW, gOut], rate, 0.014);

    if (step % Math.max(1, Math.floor(config.prosodySteps / 60)) === 0 || step === config.prosodySteps - 1) {
      cb.onPoint({
        step: step + 1,
        totalSteps: config.prosodySteps,
        phase: 'prosody',
        loss: lossSum / batchP,
        frozenFraction: curFrozenP,
        lr: rate,
      });
    }
  }

  const [hqA, hqB] = optH.quantize(); // hqA: 138x18, hqB: 18x3
  const H = new Int8Array(141 * 18);
  H.set(hqA, 0);
  // Stack out.T (3x18) at rows 138..140
  for (let j = 0; j < 18; j++) {
    for (let o = 0; o < 3; o++) {
      H[(138 + o) * 18 + j] = hqB[j * 3 + o];
    }
  }
  cb.onLog('Prosody network H quantized to 6-bit integers [-31, 31].');

  // ==================== PHASE 2: ACOUSTIC ADAPTATION (A, U, O) ====================
  const aRng = makeRng(config.acousticSeed);
  const s0 = 2.2 / 15;
  const s1 = 1.45 / 15;
  const s2 = 1.7 / 15;

  const wA = new Float32Array(210 * 44);
  for (let i = 0; i < wA.length; i++) wA[i] = assets.nova.A[i] * s0;
  const wU = transpose(assets.nova.U, 40, 44, s1); // 44 x 40
  const wO = transpose(assets.nova.O, 41, 40, s2); // 40 x 41

  if (cb.shouldStop() || config.acousticSteps <= 0) {
    return {
      A: new Int8Array(assets.nova.A),
      U: new Int8Array(assets.nova.U),
      O: new Int8Array(assets.nova.O),
      H,
    };
  }

  cb.onLog(`Phase 2: computing Vox Nova baseline & channel-adapted teacher residuals (${N} phones).`);
  const tVals = [-0.8, -0.4, 0, 0.4, 0.8];

  // Build target spectra adapted from teacher residuals (exact adapt() in fit.py)
  const adapted = new Float32Array(N * 5 * 41);
  const residual = new Float32Array(N * 5 * 40);
  const stableIds = phoneIds(V + 'rnlmNwy');
  const bandTilt = new Float32Array(40);
  for (let b = 0; b < 40; b++) bandTilt[b] = Math.min((b + 1) * 0.39 + 1.75, 6.3);

  const h1 = new Float32Array(44);
  const h2 = new Float32Array(40);
  const pred = new Float32Array(41);

  const evalPhoneAt = (idx: number, f: number, outArr: Float32Array) => {
    const t = tVals[f];
    const t2 = t * t;
    const lm = ((1 - t) * (1 - t)) / 4;
    const rm = ((1 + t) * (1 + t)) / 4;
    const c = center[idx];
    const l = left[idx];
    const r = right[idx];
    const sOff = idx * 15;
    const bVal = scalars[sOff + 0] * 0.65;
    const eVal = scalars[sOff + 1] * 0.65;
    const stVal = scalars[sOff + 2] * 0.65;
    const dVal = Math.log2(Math.max(1, data.duration[idx]) / 17) * 0.46;

    for (let j = 0; j < 44; j++) {
      const s =
        wA[c * 44 + j] +
        wA[(41 + c) * 44 + j] * t +
        wA[(82 + c) * 44 + j] * t2 +
        wA[(123 + l) * 44 + j] * lm +
        wA[(164 + r) * 44 + j] * rm +
        bVal * wA[205 * 44 + j] +
        eVal * wA[206 * 44 + j] +
        stVal * wA[207 * 44 + j] +
        dVal * wA[208 * 44 + j] +
        wA[209 * 44 + j];
      h1[j] = Math.tanh(s);
    }
    for (let k = 0; k < 40; k++) {
      let s = 0;
      for (let j = 0; j < 44; j++) s += h1[j] * wU[j * 40 + k];
      h2[k] = Math.tanh(s);
    }
    for (let o = 0; o < 41; o++) {
      let s = 0;
      for (let k = 0; k < 40; k++) s += h2[k] * wO[k * 41 + o];
      outArr[o] = s;
    }
  };

  for (let i = 0; i < N; i++) {
    for (let f = 0; f < 5; f++) {
      evalPhoneAt(i, f, pred);
      const aOff = (i * 5 + f) * 41;
      adapted.set(pred, aOff);
      const spOff = (i * 9 + f * 2) * 40;
      const rOff = (i * 5 + f) * 40;
      for (let b = 0; b < 40; b++) {
        residual[rOff + b] = data.spectrum[spOff + b] + bandTilt[b] - pred[1 + b];
      }
    }
  }

  // Channel difference median across stable voiced phones (frames 1..3)
  const channel = new Float64Array(40);
  for (let b = 0; b < 40; b++) {
    const vals: number[] = [];
    for (let i = 0; i < N; i++) {
      if (stableIds.has(center[i]) && data.voiced[i * 9 + 4] > 0) {
        vals.push(residual[(i * 5 + 1) * 40 + b]);
        vals.push(residual[(i * 5 + 2) * 40 + b]);
        vals.push(residual[(i * 5 + 3) * 40 + b]);
      }
    }
    channel[b] = medianOf(vals);
  }
  const smoothChan = gaussianFilter1d(channel, 2.5);

  const tmpBand = new Float64Array(40);
  const lowVals: number[] = new Array(25);
  for (let i = 0; i < N; i++) {
    for (let f = 0; f < 5; f++) {
      const rOff = (i * 5 + f) * 40;
      for (let b = 0; b < 40; b++) {
        const v = residual[rOff + b] - smoothChan[b];
        tmpBand[b] = v;
        if (b < 25) lowVals[b] = v;
      }
      const medLow = 0.6 * medianOf(lowVals);
      for (let b = 0; b < 40; b++) tmpBand[b] -= medLow;
      const sm = gaussianFilter1d(tmpBand, 0.6);
      for (let b = 0; b < 40; b++) residual[rOff + b] = sm[b];
    }
  }

  // Per-phone typical residual (median)
  const typical = new Float32Array(41 * 5 * 40);
  const byPhone: number[][] = Array.from({ length: 41 }, () => []);
  for (let i = 0; i < N; i++) byPhone[center[i]].push(i);
  for (let k = 0; k < 41; k++) {
    const idxs = byPhone[k];
    if (idxs.length === 0) continue;
    for (let f = 0; f < 5; f++) {
      for (let b = 0; b < 40; b++) {
        const vals = idxs.map((i) => residual[(i * 5 + f) * 40 + b]);
        typical[(k * 5 + f) * 40 + b] = medianOf(vals);
      }
    }
  }

  const resWeights = new Float32Array(41).fill(1);
  for (const id of phoneIds('ptkbdgBCT')) resWeights[id] = 0.56;
  for (const id of phoneIds('Y@aeEOiu')) resWeights[id] = 0.74;

  for (let i = 0; i < N; i++) {
    const c = center[i];
    const w = 0.34 * resWeights[c];
    for (let f = 0; f < 5; f++) {
      const aOff = (i * 5 + f) * 41;
      const rOff = (i * 5 + f) * 40;
      const tOff = (c * 5 + f) * 40;
      for (let b = 0; b < 40; b++) {
        const mixed = 0.32 * typical[tOff + b] + 0.68 * residual[rOff + b];
        adapted[aOff + 1 + b] += w * Math.max(-2, Math.min(2, mixed));
      }
      const vTgt = 7 * (data.voiced[i * 9 + f * 2] - 0.5);
      const vDiff = Math.max(-2, Math.min(2, vTgt - adapted[aOff]));
      adapted[aOff] += 0.46 * 0.34 * vDiff;
    }
  }

  // Build frequency-balanced sampling probabilities (count^-0.61)
  const counts = new Int32Array(41);
  for (let i = 0; i < N; i++) counts[center[i]]++;
  const cdf = new Float64Array(N);
  let pSum = 0;
  for (let i = 0; i < N; i++) {
    const pr = Math.pow(Math.max(1, counts[center[i]]), -0.61);
    pSum += pr;
    cdf[i] = pSum;
  }
  for (let i = 0; i < N; i++) cdf[i] /= pSum;
  const sampleIdx = (): number => {
    const u = aRng.rand();
    let lo = 0;
    let hi = N - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] < u) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };

  const optA = new QuantAdamOptimizer([wA, wU, wO], [s0, s1, s2], 15, aRng);
  const gA = new Float32Array(210 * 44);
  const gU = new Float32Array(44 * 40);
  const gO = new Float32Array(40 * 41);

  const fWeights = new Float32Array(41).fill(1);
  for (let i = 0; i < 26; i++) fWeights[i] = 1.22;
  fWeights[0] = 1.6;

  const confidence = new Float32Array(41).fill(1);
  for (const id of phoneIds('YWQ@BCRoyhrvDfT')) confidence[id] = 0.28;
  const emphasis = new Float32Array(41).fill(1);
  for (const id of phoneIds('bnmdpIv')) emphasis[id] = 1.6;
  const taper = [0.17, 0.6, 1, 0.6, 0.17];

  const batchA = Math.max(8, Math.min(config.acousticBatch, N));
  const batchLabels = new Int32Array(batchA);
  const batchPred = new Float32Array(batchA * 5 * 41);
  const batchGrad = new Float32Array(batchA * 5 * 41);
  const frameLabels = new Int32Array(batchA * 5);
  const noisyFrame = new Float32Array(batchA * 5 * 41);
  const frameClfGrad = new Float32Array(batchA * 5 * 41);
  const noisySeg = new Float32Array(batchA * 205);
  const segClfGrad = new Float32Array(batchA * 205);
  const batchIdxs = new Int32Array(batchA);

  const batchH1 = new Float32Array(batchA * 5 * 44);
  const batchH2 = new Float32Array(batchA * 5 * 40);
  const dB = new Float32Array(40);
  const dH1 = new Float32Array(44);

  cb.onLog(
    `Training acoustic network A/U/O (12,640 weights) for ${config.acousticSteps} steps` +
      (config.useClassifiers ? ' with frozen ear/segment classifiers.' : '.')
  );

  let curFrozenA = 0;
  for (let step = 0; step < config.acousticSteps; step++) {
    if (cb.shouldStop()) {
      cb.onLog(`Stopped acoustic training at step ${step}.`);
      break;
    }
    const progress = step / config.acousticSteps;
    if (step % 80 === 0) {
      curFrozenA = config.quantizeProgressively
        ? Math.pow(Math.max(0, (progress - 0.25) / 0.75), 0.85)
        : 0;
      optA.freeze(curFrozenA);
    }
    const rate =
      (0.00165 * Math.pow(1 - progress, 0.65) + 0.0001) * (1 - 0.39 * ((step % 80) / 80));

    let lossSum = 0;

    // Forward pass for entire batch
    for (let bi = 0; bi < batchA; bi++) {
      const idx = sampleIdx();
      batchIdxs[bi] = idx;
      const lbl = center[idx];
      batchLabels[bi] = lbl;

      const c = lbl;
      const l = left[idx];
      const r = right[idx];
      const sOff = idx * 15;
      const bVal = scalars[sOff + 0] * 0.65;
      const eVal = scalars[sOff + 1] * 0.65;
      const stVal = scalars[sOff + 2] * 0.65;
      const dVal = Math.log2(Math.max(1, data.duration[idx]) / 17) * 0.46;

      for (let f = 0; f < 5; f++) {
        const slot = bi * 5 + f;
        frameLabels[slot] = lbl;
        const t = tVals[f];
        const t2 = t * t;
        const lm = ((1 - t) * (1 - t)) / 4;
        const rm = ((1 + t) * (1 + t)) / 4;

        const h1Off = slot * 44;
        for (let j = 0; j < 44; j++) {
          const s =
            wA[c * 44 + j] +
            wA[(41 + c) * 44 + j] * t +
            wA[(82 + c) * 44 + j] * t2 +
            wA[(123 + l) * 44 + j] * lm +
            wA[(164 + r) * 44 + j] * rm +
            bVal * wA[205 * 44 + j] +
            eVal * wA[206 * 44 + j] +
            stVal * wA[207 * 44 + j] +
            dVal * wA[208 * 44 + j] +
            wA[209 * 44 + j];
          batchH1[h1Off + j] = Math.tanh(s);
        }

        const h2Off = slot * 40;
        for (let k = 0; k < 40; k++) {
          let s = 0;
          for (let j = 0; j < 44; j++) s += batchH1[h1Off + j] * wU[j * 40 + k];
          batchH2[h2Off + k] = Math.tanh(s);
        }

        const pOff = slot * 41;
        const tgtOff = (idx * 5 + f) * 41;
        for (let o = 0; o < 41; o++) {
          let s = 0;
          for (let k = 0; k < 40; k++) s += batchH2[h2Off + k] * wO[k * 41 + o];
          batchPred[pOff + o] = s;
          const err = s - adapted[tgtOff + o];
          const errW = fWeights[o];
          lossSum += errW * (Math.sqrt(1 + (err / 1.75) * (err / 1.75)) - 1);
          batchGrad[pOff + o] = (err * errW) / Math.sqrt(1 + (err / 1.75) * (err / 1.75));
        }

        // Band-difference smoothness gradient
        for (let o = 1; o < 40; o++) {
          const eCurr = batchPred[pOff + o] - adapted[tgtOff + o];
          const eNext = batchPred[pOff + o + 1] - adapted[tgtOff + o + 1];
          const delta = 0.64 * (eNext - eCurr);
          batchGrad[pOff + o + 1] += delta;
          batchGrad[pOff + o] -= delta;
        }
      }
    }

    // Optional frozen classifiers (ear.npz & segment.npz)
    if (config.useClassifiers) {
      for (let slot = 0; slot < batchA * 5; slot++) {
        const pOff = slot * 41;
        const gainNoise = aRng.normal() * 0.28;
        for (let o = 0; o < 41; o++) {
          noisyFrame[pOff + o] =
            batchPred[pOff + o] + aRng.normal() * 0.14 + (o > 0 ? gainNoise : 0);
        }
      }
      classifierGrad(
        assets.ear,
        41,
        80,
        noisyFrame,
        frameLabels,
        batchA * 5,
        1.0,
        frameClfGrad
      );
      for (let bi = 0; bi < batchA; bi++) {
        const conf = confidence[batchLabels[bi]];
        for (let f = 0; f < 5; f++) {
          const slot = bi * 5 + f;
          const scale = conf * taper[f] * 1.5;
          const pOff = slot * 41;
          for (let o = 0; o < 41; o++) batchGrad[pOff + o] += frameClfGrad[pOff + o] * scale;
        }
      }

      for (let bi = 0; bi < batchA; bi++) {
        const segOff = bi * 205;
        const gainN = aRng.normal() * 0.37;
        const tiltN = aRng.normal();
        for (let f = 0; f < 5; f++) {
          const pOff = (bi * 5 + f) * 41;
          for (let o = 0; o < 41; o++) {
            const bandTiltN = o > 0 ? gainN + (-0.44 + (0.88 * (o - 1)) / 39) * tiltN : 0;
            noisySeg[segOff + f * 41 + o] =
              batchPred[pOff + o] + aRng.normal() * 0.14 + bandTiltN;
          }
        }
      }
      classifierGrad(
        assets.segment,
        205,
        112,
        noisySeg,
        batchLabels,
        batchA,
        0.72,
        segClfGrad
      );
      for (let bi = 0; bi < batchA; bi++) {
        const emp = emphasis[batchLabels[bi]] * 12;
        const segOff = bi * 205;
        for (let f = 0; f < 5; f++) {
          const pOff = (bi * 5 + f) * 41;
          for (let o = 0; o < 41; o++) {
            batchGrad[pOff + o] += segClfGrad[segOff + f * 41 + o] * emp;
          }
        }
      }
    }

    // Backprop through O -> U -> A
    gA.fill(0);
    gU.fill(0);
    gO.fill(0);

    for (let bi = 0; bi < batchA; bi++) {
      const idx = batchIdxs[bi];
      const c = center[idx];
      const l = left[idx];
      const r = right[idx];
      const sOff = idx * 15;
      const bVal = scalars[sOff + 0] * 0.65;
      const eVal = scalars[sOff + 1] * 0.65;
      const stVal = scalars[sOff + 2] * 0.65;
      const dVal = Math.log2(Math.max(1, data.duration[idx]) / 17) * 0.46;

      for (let f = 0; f < 5; f++) {
        const slot = bi * 5 + f;
        const h1Off = slot * 44;
        const h2Off = slot * 40;
        const pOff = slot * 41;

        for (let k = 0; k < 40; k++) {
          const hk = batchH2[h2Off + k];
          let acc = 0;
          const oRow = k * 41;
          for (let o = 0; o < 41; o++) {
            const go = batchGrad[pOff + o];
            gO[oRow + o] += hk * go;
            acc += go * wO[oRow + o];
          }
          dB[k] = acc * (1 - hk * hk);
        }

        for (let j = 0; j < 44; j++) {
          const hj = batchH1[h1Off + j];
          let acc = 0;
          const uRow = j * 40;
          for (let k = 0; k < 40; k++) {
            const dk = dB[k];
            gU[uRow + k] += hj * dk;
            acc += dk * wU[uRow + k];
          }
          dH1[j] = acc * (1 - hj * hj);
        }

        const t = tVals[f];
        const t2 = t * t;
        const lm = ((1 - t) * (1 - t)) / 4;
        const rm = ((1 + t) * (1 + t)) / 4;

        for (let j = 0; j < 44; j++) {
          const dj = dH1[j];
          gA[c * 44 + j] += dj;
          gA[(41 + c) * 44 + j] += dj * t;
          gA[(82 + c) * 44 + j] += dj * t2;
          gA[(123 + l) * 44 + j] += dj * lm;
          gA[(164 + r) * 44 + j] += dj * rm;
          gA[205 * 44 + j] += dj * bVal;
          gA[206 * 44 + j] += dj * eVal;
          gA[207 * 44 + j] += dj * stVal;
          gA[208 * 44 + j] += dj * dVal;
          gA[209 * 44 + j] += dj;
        }
      }
    }

    optA.update([gA, gU, gO], rate, 0.016);

    if (step % Math.max(1, Math.floor(config.acousticSteps / 60)) === 0 || step === config.acousticSteps - 1) {
      cb.onPoint({
        step: step + 1,
        totalSteps: config.acousticSteps,
        phase: 'acoustic',
        loss: lossSum / (batchA * 5),
        frozenFraction: curFrozenA,
        lr: rate,
      });
    }
  }

  const [qA, qU, qO] = optA.quantize();
  cb.onLog('Acoustic network A/U/O quantized to 5-bit integers [-15, 15]. Training complete.');

  return {
    A: qA,
    U: transposeToInt8(qU, 44, 40),
    O: transposeToInt8(qO, 40, 41),
    H,
  };
}
