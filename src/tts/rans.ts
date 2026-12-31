import type { ModelWeights, PackedWeights } from './types';

export const SHAPES: readonly [number, number][] = [
  [210, 44], // A: 9240
  [40, 44],  // U: 1760
  [41, 40],  // O: 1640
  [141, 18], // H: 2538
];

export const TOTAL_WEIGHTS = 210 * 44 + 40 * 44 + 41 * 40 + 141 * 18; // 15,178
const TOTAL_FREQ = 4096;
const TOTAL_FREQ_BIG = 4096n;
const BASE_BIG = 92n;
const MIN_STATE = 1n << 24n;

// ASCII 33..126 excluding '"' (34) and '\' (92)
const ALPHABET: string[] = [];
for (let i = 33; i < 127; i++) {
  if (i !== 34 && i !== 92) {
    ALPHABET.push(String.fromCharCode(i));
  }
}
export const RANS_ALPHABET = ALPHABET.join('');

/**
 * Exact base-92 rANS decoder mirroring tts.py:unpack().
 * Returns flat row-major Int8Arrays for A, U, O, H.
 */
export function unpackWeights(data: string, freq: number[]): ModelWeights {
  if (freq.length !== 63) {
    throw new Error(`Expected 63 frequency slots, got ${freq.length}`);
  }
  const lutVal = new Int8Array(TOTAL_FREQ);
  const lutN = new Int32Array(TOTAL_FREQ);
  const lutStart = new Int32Array(TOTAL_FREQ);
  let cursor = 0;
  for (let i = 0; i < 63; i++) {
    const n = freq[i];
    const start = cursor;
    for (let k = 0; k < n; k++) {
      lutVal[cursor] = i - 31;
      lutN[cursor] = n;
      lutStart[cursor] = start;
      cursor++;
    }
  }
  if (cursor !== TOTAL_FREQ) {
    throw new Error(`Frequency table sums to ${cursor}, expected ${TOTAL_FREQ}`);
  }

  let state = 0n;
  let pos = 0;

  const readMatrix = (rows: number, cols: number): Int8Array => {
    const out = new Int8Array(rows * cols);
    for (let i = 0; i < out.length; i++) {
      while (state < MIN_STATE) {
        if (pos >= data.length) {
          throw new Error('Unexpected end of rANS stream');
        }
        const c = data.charCodeAt(pos++);
        const digit = c - 33 - (c > 34 ? 1 : 0) - (c > 92 ? 1 : 0);
        state = state * BASE_BIG + BigInt(digit);
      }
      const block = state / TOTAL_FREQ_BIG;
      const offset = Number(state % TOTAL_FREQ_BIG);
      const n = lutN[offset];
      const start = lutStart[offset];
      state = block * BigInt(n) + BigInt(offset - start);
      out[i] = lutVal[offset];
    }
    return out;
  };

  return {
    A: readMatrix(210, 44),
    U: readMatrix(40, 44),
    O: readMatrix(41, 40),
    H: readMatrix(141, 18),
  };
}

/**
 * Exact base-92 rANS encoder mirroring train/pack.py:encode().
 */
export function packWeights(weights: ModelWeights): PackedWeights {
  const arrays = [weights.A, weights.U, weights.O, weights.H];
  const expected = [210 * 44, 40 * 44, 41 * 40, 141 * 18];
  for (let i = 0; i < 4; i++) {
    if (arrays[i].length !== expected[i]) {
      throw new Error(`Unexpected weight matrix size at index ${i}`);
    }
  }

  const symbols = new Uint8Array(TOTAL_WEIGHTS);
  const counts = new Float64Array(63);
  let p = 0;
  for (const arr of arrays) {
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      if (v < -31 || v > 31) {
        throw new Error(`Weight out of [-31, 31] range: ${v}`);
      }
      const sym = v + 31;
      symbols[p++] = sym;
      counts[sym]++;
    }
  }

  // Reserve 1 slot per symbol, distribute remainder by fractional part (largest remainder)
  const target = new Float64Array(63);
  const freq = new Int32Array(63);
  let freqSum = 0;
  const remainderOrder: { idx: number; diff: number }[] = [];
  for (let i = 0; i < 63; i++) {
    target[i] = 1 + (counts[i] * (TOTAL_FREQ - 63)) / TOTAL_WEIGHTS;
    const f = Math.trunc(target[i]);
    freq[i] = f;
    freqSum += f;
    remainderOrder.push({ idx: i, diff: f - target[i] });
  }
  remainderOrder.sort((a, b) => a.diff - b.diff);
  const leftover = TOTAL_FREQ - freqSum;
  for (let k = 0; k < leftover; k++) {
    freq[remainderOrder[k].idx] += 1;
  }

  const start = new Int32Array(63);
  let acc = 0;
  for (let i = 0; i < 63; i++) {
    start[i] = acc;
    acc += freq[i];
  }

  let state = MIN_STATE;
  const digits: string[] = [];
  const limitFactor = TOTAL_FREQ_BIG * BASE_BIG;

  for (let i = symbols.length - 1; i >= 0; i--) {
    const sym = symbols[i];
    const width = BigInt(freq[sym]);
    const maxState = limitFactor * width;
    while (state >= maxState) {
      const digit = Number(state % BASE_BIG);
      state = state / BASE_BIG;
      digits.push(ALPHABET[digit]);
    }
    const block = state / width;
    const offset = state % width;
    state = block * TOTAL_FREQ_BIG + offset + BigInt(start[sym]);
  }
  while (state > 0n) {
    const digit = Number(state % BASE_BIG);
    state = state / BASE_BIG;
    digits.push(ALPHABET[digit]);
  }

  digits.reverse();
  const data = digits.join('');

  // Shannon entropy of empirical weight distribution
  let entropy = 0;
  for (let i = 0; i < 63; i++) {
    if (counts[i] > 0) {
      const pr = counts[i] / TOTAL_WEIGHTS;
      entropy -= pr * Math.log2(pr);
    }
  }

  return {
    data,
    freq: Array.from(freq),
    byteLength: data.length,
    entropyBitsPerWeight: entropy,
  };
}

/**
 * Formats packed weights into the exact Python unpack() assignment from train/pack.py.
 */
export function formatPythonAssignment(packed: PackedWeights): string {
  const chunks: string[] = [];
  for (let i = 0; i < packed.data.length; i += 120) {
    chunks.push(` b"${packed.data.slice(i, i + 120)}"`);
  }
  return `A,U,O,H = unpack(\n${chunks.join('\n')},\n [${packed.freq.join(', ')}])`;
}

export function cloneWeights(w: ModelWeights): ModelWeights {
  return {
    A: new Int8Array(w.A),
    U: new Int8Array(w.U),
    O: new Int8Array(w.O),
    H: new Int8Array(w.H),
  };
}

export function weightsEqual(a: ModelWeights, b: ModelWeights): boolean {
  const keys: (keyof ModelWeights)[] = ['A', 'U', 'O', 'H'];
  for (const k of keys) {
    if (a[k].length !== b[k].length) return false;
    for (let i = 0; i < a[k].length; i++) {
      if (a[k][i] !== b[k][i]) return false;
    }
  }
  return true;
}

export function computeWeightHistogram(arr: Int8Array, limit: number): { value: number; count: number }[] {
  const map = new Int32Array(limit * 2 + 1);
  for (let i = 0; i < arr.length; i++) {
    const idx = arr[i] + limit;
    if (idx >= 0 && idx < map.length) {
      map[idx]++;
    }
  }
  const out: { value: number; count: number }[] = [];
  for (let v = -limit; v <= limit; v++) {
    out.push({ value: v, count: map[v + limit] });
  }
  return out;
}
