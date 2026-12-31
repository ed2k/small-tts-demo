import { isVowel, P, splitPhrases, wordsToPhones } from './frontend';
import { planPhrase, synthesize } from './engine';
import type { EvalSentenceResult, EvalSummary, ModelWeights, PhoneToken, TeacherTargets } from './types';

const CMU =
  'pau iy ih eh ae aa ao ow uh uw ah ax er ey y w r l m n ng s z sh zh f v th dh hh p b t d k g ay aw oy ch jh'.split(
    ' '
  );

const POS: Record<string, string> = {};
for (const [k, t] of [
  ['aux', 'are were am is was be do did have will would shall can could might may should has does had'],
  ['cc', 'and or but nor'],
  ['in', 'of in on for by from with at into after out as than before about across up over'],
  ['to', 'to'],
  ['wp', 'what when where how why who which'],
  ['pps', 'he i they we she her his you me your my our their them us it him'],
  ['det', 'a an the this that these those some'],
] as const) {
  for (const w of t.split(' ')) POS[w] = k;
}

const MEL_FREQS = [
  ...Array.from({ length: 32 }, (_, i) => (i + 1) * 100),
  3500, 3800, 4150, 4600, 5200, 5900, 6700, 7600,
];

// Basis matrix: 35 x 40 projecting mel-cepstral coeffs to 40 log bands
const BASIS = new Float32Array(35 * 40);
{
  const invLn2 = 1 / Math.LN2;
  for (let b = 0; b < 40; b++) {
    const angle = (2 * Math.PI * MEL_FREQS[b]) / 48000;
    const warped = angle + 2 * Math.atan2(0.55 * Math.sin(angle), 1 - 0.55 * Math.cos(angle));
    for (let c = 0; c < 35; c++) {
      BASIS[c * 40 + b] = Math.cos(c * warped) * invLn2;
    }
  }
}

interface TreeNode {
  test: RegExp;
  no: number | Float32Array;
  yes: number | Float32Array;
}

type TreeLookup = (label: string) => Float32Array;

function escapeRegex(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function maskToRegexSource(mask: string): string {
  const startWild = mask.startsWith('*');
  const endWild = mask.endsWith('*');
  let core = mask;
  while (core.startsWith('*')) core = core.slice(1);
  while (core.endsWith('*')) core = core.slice(0, -1);
  const literal = escapeRegex(core).replace(/\\\?/g, '.');
  return (startWild ? '' : '^') + literal + (endWild ? '' : '$');
}

function parseTree(text: string, questions: Map<string, RegExp>, leaves: Float32Array[], width: number): TreeLookup {
  const nodes = new Map<number, TreeNode>();
  const branch = (token: string): number | Float32Array => {
    if (token.startsWith('"')) {
      const cleaned = token.replace(/"/g, '');
      const idx = parseInt(cleaned.slice(cleaned.lastIndexOf('_') + 1), 10) - 1;
      return leaves[idx];
    }
    return parseInt(token, 10);
  };

  const lines = text.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const fields = lines[i].trim().split(/\s+/);
    if (fields.length === 4) {
      const idx = parseInt(fields[0], 10);
      const q = questions.get(fields[1]);
      if (q && !Number.isNaN(idx)) {
        nodes.set(idx, {
          test: q,
          no: branch(fields[2]),
          yes: branch(fields[3]),
        });
      }
    }
  }

  return (label: string): Float32Array => {
    let cur: number | Float32Array = 0;
    while (typeof cur === 'number') {
      const node = nodes.get(cur);
      if (!node) return new Float32Array(width);
      cur = node.test.test(label) ? node.yes : node.no;
    }
    return cur;
  };
}

function parseForest(
  sections: Map<string, Uint8Array>,
  stream: string | null,
  width: number
): TreeLookup[] {
  const treeKey = stream ? `STREAM_TREE[${stream}]` : 'DURATION_TREE';
  const pdfKey = stream ? `STREAM_PDF[${stream}]` : 'DURATION_PDF';
  const treeBytes = sections.get(treeKey);
  const pdfBytes = sections.get(pdfKey);
  if (!treeBytes || !pdfBytes) {
    throw new Error(`Missing HTS section ${treeKey} or ${pdfKey}`);
  }

  const decoder = new TextDecoder('ascii');
  const fullText = decoder.decode(treeBytes);
  const parts = fullText.split(/\{\*\}\[\d+\]/);
  const header = parts[0];
  const trees = parts.slice(1);

  const questions = new Map<string, RegExp>();
  const hLines = header.split('\n');
  for (let i = 0; i < hLines.length; i++) {
    const line = hLines[i];
    if (line.startsWith('QS ')) {
      const spaceIdx = line.indexOf(' ', 3);
      const name = line.slice(3, spaceIdx);
      const masks: string[] = [];
      const reMask = /"([^"]+)"/g;
      let m: RegExpExecArray | null;
      while ((m = reMask.exec(line)) !== null) {
        masks.push(maskToRegexSource(m[1]));
      }
      questions.set(name, new RegExp(masks.join('|')));
    }
  }

  const view = new DataView(pdfBytes.buffer, pdfBytes.byteOffset, pdfBytes.byteLength);
  const counts: number[] = [];
  for (let i = 0; i < trees.length; i++) {
    counts.push(view.getUint32(i * 4, true));
  }
  let floatOff = trees.length * 4;
  const lookups: TreeLookup[] = [];

  for (let t = 0; t < trees.length; t++) {
    const nLeaves = counts[t];
    const leaves: Float32Array[] = new Array(nLeaves);
    for (let l = 0; l < nLeaves; l++) {
      const arr = new Float32Array(width);
      for (let w = 0; w < width; w++) {
        arr[w] = view.getFloat32(floatOff, true);
        floatOff += 4;
      }
      leaves[l] = arr;
    }
    lookups.push(parseTree(trees[t], questions, leaves, width));
  }

  return lookups;
}

/**
 * Generates approximate HTS full-context labels mirroring train/teacher.py:labels().
 */
export function buildHtsLabels(words: string[], punc: string, tokens: PhoneToken[]): string[] {
  const wordCount = words.length;
  const tags = words.map((w) => POS[w] ?? 'content');

  const syllables: [number, number, number, string, number, number, number][] = [];
  const counts: number[] = [];
  const numbers: number[] = [];

  for (let j = 0; j < wordCount; j++) {
    const indices: number[] = [];
    for (let i = 0; i < tokens.length; i++) {
      if (tokens[i].wordIndex === j) indices.push(i);
    }
    if (indices.length === 0) {
      counts.push(0);
      continue;
    }
    const vowels = indices.filter((i) => isVowel(P[tokens[i].id]));
    const vowelList = vowels.length > 0 ? vowels : [indices[0]];
    const bounds: number[] = [indices[0]];
    for (let vi = 0; vi < vowelList.length - 1; vi++) {
      bounds.push(Math.max(vowelList[vi] + 1, vowelList[vi + 1] - 1));
    }
    bounds.push(indices[indices.length - 1] + 1);
    counts.push(vowelList.length);

    for (let local = 0; local < vowelList.length; local++) {
      const start = bounds[local];
      const end = bounds[local + 1];
      const k = vowelList[local];
      const sylId = syllables.length;
      for (let m = start; m < end; m++) numbers.push(sylId);
      const stress = tokens[k].stress > 0 && (!tokens[k].weak || vowelList.length > 1) ? 1 : 0;
      const accent = stress && tags[j] === 'content' ? 1 : 0;
      syllables.push([stress, accent, end - start, CMU[tokens[k].id], j, start, local]);
    }
  }

  const sylCount = syllables.length;
  const seq = ['x', 'pau', ...tokens.map((z) => CMU[z.id]), 'pau', 'x'];
  const wordScores = tags.map((k) => k === 'content');
  const tone = punc === '?' || punc === ',' ? 'L-H%' : 'L-L%';

  const neighbors = (q: boolean[], idx: number): [number, number, number, number] => {
    let beforeCount = 0;
    let afterCount = 0;
    let minBefore = 0;
    let minAfter = 0;
    for (let j = 0; j < idx; j++) {
      if (q[j]) {
        beforeCount++;
        const d = idx - j;
        if (minBefore === 0 || d < minBefore) minBefore = d;
      }
    }
    for (let j = idx + 1; j < q.length; j++) {
      if (q[j]) {
        afterCount++;
        const d = j - idx;
        if (minAfter === 0 || d < minAfter) minAfter = d;
      }
    }
    return [beforeCount, afterCount, minBefore, minAfter];
  };

  const wordLabel = (j: number) => (j >= 0 && j < wordCount ? `${tags[j]}_${counts[j]}` : '0_0');
  const group = (i: number, sep: string) =>
    i >= 0 && i < sylCount ? `${syllables[i][0]}${sep}${syllables[i][1]}${sep}${syllables[i][2]}` : `0${sep}0${sep}0`;

  const stressFlags = syllables.map((s) => s[0] === 1);
  const accentFlags = syllables.map((s) => s[1] === 1);

  const out: string[] = [];
  for (let i = 0; i < numbers.length; i++) {
    const k = numbers[i];
    const [stress, accent, n, vowel, j, start, offset] = syllables[k];
    const [sa, sb, sc, sd] = neighbors(stressFlags, k);
    const [aa, ab, ax, ay] = neighbors(accentFlags, k);
    const [wa, wb, wc, wd] = neighbors(wordScores, j);
    const ol = seq[i];
    const l = seq[i + 1];
    const c = seq[i + 2];
    const r = seq[i + 3];
    const or = seq[i + 4];
    out.push(
      `${ol}^${l}-${c}+${r}=${or}@${i - start + 1}_${n - i + start}/A:${group(k - 1, '_')}` +
        `/B:${stress}-${accent}-${n}@${offset + 1}-${counts[j] - offset}&${k + 1}-${sylCount - k}` +
        `#${sa}-${sb}$${aa}-${ab}!${sc}-${sd};${ax}-${ay}|${vowel}/C:${group(k + 1, '+')}` +
        `/D:${wordLabel(j - 1)}/E:${tags[j]}+${counts[j]}@${j + 1}+${wordCount - j}&${wa}+${wb}#${wc}+${wd}` +
        `/F:${wordLabel(j + 1)}/G:0_0/H:${sylCount}=${wordCount}^1=1|${tone}/I:0=0/J:${sylCount}+${wordCount}-1`
    );
  }
  return out;
}

/**
 * Exact banded SPD LDL^T solver for bandwidth 2 (replaces scipy.linalg.solveh_banded).
 */
function solvePentadiagonalSPD(d0: Float64Array, d1: Float64Array, d2: Float64Array, rhs: Float64Array): Float64Array {
  const n = rhs.length;
  const diag = new Float64Array(n);
  const l1 = new Float64Array(n); // l[i, i-1]
  const l2 = new Float64Array(n); // l[i, i-2]

  for (let i = 0; i < n; i++) {
    let s = d0[i];
    if (i >= 1) s -= l1[i] * l1[i] * diag[i - 1];
    if (i >= 2) s -= l2[i] * l2[i] * diag[i - 2];
    diag[i] = Math.max(s, 1e-12);

    if (i + 1 < n) {
      let c1 = d1[i];
      if (i >= 1) c1 -= l2[i + 1] * l1[i] * diag[i - 1];
      l1[i + 1] = c1 / diag[i];
    }
    if (i + 2 < n) {
      l2[i + 2] = d2[i] / diag[i];
    }
  }

  // Forward solve L y = rhs
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = rhs[i];
    if (i >= 1) s -= l1[i] * y[i - 1];
    if (i >= 2) s -= l2[i] * y[i - 2];
    y[i] = s;
  }

  // Diagonal solve D z = y
  for (let i = 0; i < n; i++) {
    y[i] /= diag[i];
  }

  // Backward solve L^T x = z
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    if (i + 1 < n) s -= l1[i + 1] * x[i + 1];
    if (i + 2 < n) s -= l2[i + 2] * x[i + 2];
    x[i] = s;
  }
  return x;
}

/**
 * Exact 1D Gaussian filter matching scipy.ndimage.gaussian_filter1d (truncate=4.0, mode='reflect').
 */
export function gaussianFilter1d(input: Float64Array, sigma: number): Float64Array {
  const n = input.length;
  if (n === 0 || sigma <= 0) return Float64Array.from(input);
  const radius = Math.floor(4 * sigma + 0.5);
  const kernel = new Float64Array(radius * 2 + 1);
  let sum = 0;
  const inv2s2 = 1 / (2 * sigma * sigma);
  for (let k = -radius; k <= radius; k++) {
    const v = Math.exp(-(k * k) * inv2s2);
    kernel[k + radius] = v;
    sum += v;
  }
  for (let k = 0; k < kernel.length; k++) kernel[k] /= sum;

  const reflect = (idx: number): number => {
    let i = idx;
    while (i < 0 || i >= n) {
      if (i < 0) i = -i - 1;
      else i = 2 * n - 1 - i;
    }
    return i;
  };

  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let k = -radius; k <= radius; k++) {
      acc += input[reflect(i + k)] * kernel[k + radius];
    }
    out[i] = acc;
  }
  return out;
}

function solveTrajectory(run: Float32Array[], start: number, end: number): Float64Array {
  const len = end - start;
  if (len <= 2) {
    const res = new Float64Array(len);
    for (let i = 0; i < len; i++) res[i] = run[start + i][0];
    return res;
  }

  const d0 = new Float64Array(len);
  const d1 = new Float64Array(len);
  const d2 = new Float64Array(len);
  const rhs = new Float64Array(len);

  for (let i = 0; i < len; i++) {
    const p = run[start + i];
    const prec0 = 1 / Math.max(p[3], 1e-8);
    d0[i] = prec0;
    rhs[i] = p[0] * prec0;
  }

  const windows: [number, number[]][] = [
    [1, [-0.5, 0, 0.5]],
    [2, [1, -2, 1]],
  ];

  for (const [k, coef] of windows) {
    for (let pos = 1; pos < len - 1; pos++) {
      const p = run[start + pos];
      const w = 1 / Math.max(p[3 + k], 1e-8);
      const mean = p[k];
      const r0 = pos - 1;
      for (let i = 0; i < 3; i++) {
        const row = r0 + i;
        rhs[row] += coef[i] * w * mean;
        for (let j = i; j < 3; j++) {
          const val = coef[i] * coef[j] * w;
          if (j - i === 0) d0[row] += val;
          else if (j - i === 1) d1[row] += val;
          else d2[row] += val;
        }
      }
    }
  }

  return solvePentadiagonalSPD(d0, d1, d2, rhs);
}

export interface HtsTeacher {
  durationTree: TreeLookup;
  pitchTrees: TreeLookup[];
  cepstraTrees: TreeLookup[];
  getTargets: (words: string[], punc: string, tokens: PhoneToken[], includeSpectrum?: boolean) => {
    duration: Float32Array;
    pitch: Float32Array;    // P * 9
    voiced: Uint8Array;     // P * 9
    spectrum: Float32Array; // P * 9 * 40 (empty if !includeSpectrum)
    framePitch: Float32Array; // raw per-frame F0 aligned with teacher frames
  };
}

export function loadHtsTeacher(bytes: ArrayBuffer): HtsTeacher {
  const arr = new Uint8Array(bytes);
  // Find "[DATA]\n"
  const marker = [91, 68, 65, 84, 65, 93, 10];
  let splitIdx = -1;
  for (let i = 0; i < Math.min(arr.length, 4096); i++) {
    let ok = true;
    for (let k = 0; k < marker.length; k++) {
      if (arr[i + k] !== marker[k]) {
        ok = false;
        break;
      }
    }
    if (ok) {
      splitIdx = i;
      break;
    }
  }
  if (splitIdx < 0) throw new Error('Invalid HTS voice file: missing [DATA] marker');

  const header = new TextDecoder('ascii').decode(arr.subarray(0, splitIdx));
  const data = arr.subarray(splitIdx + marker.length);
  const sections = new Map<string, Uint8Array>();
  const reOff = /(\w+(?:\[\w+\])?):(\d+)-(\d+)/g;
  let m: RegExpExecArray | null;
  while ((m = reOff.exec(header)) !== null) {
    const lo = parseInt(m[2], 10);
    const hi = parseInt(m[3], 10);
    sections.set(m[1], data.subarray(lo, hi + 1));
  }

  const [durationTree] = parseForest(sections, null, 10);
  const pitchTrees = parseForest(sections, 'LF0', 7);
  const cepstraTrees = parseForest(sections, 'MCP', 210);

  const relGrid = Array.from({ length: 9 }, (_, i) => 0.06 + (0.88 * i) / 8);

  const getTargets = (
    words: string[],
    punc: string,
    tokens: PhoneToken[],
    includeSpectrum = true
  ) => {
    const ctx = buildHtsLabels(words, punc, tokens);
    const nPhones = ctx.length;
    const duration = new Float32Array(nPhones);
    const widths = new Int32Array(nPhones);
    const starts = new Int32Array(nPhones);

    const frameParams: Float32Array[] = [];
    const frameStarts: number[] = [];
    const frameRepeats: number[] = [];

    let totalFrames = 0;
    for (let i = 0; i < nPhones; i++) {
      const label = ctx[i];
      const durLeaf = durationTree(label);
      let dSum = 0;
      let wSum = 0;
      starts[i] = totalFrames;
      for (let st = 0; st < 5; st++) {
        const l = durLeaf[st];
        dSum += l;
        const f = Math.max(1, Math.round(l));
        wSum += f;
        const pLeaf = pitchTrees[st](label);
        frameStarts.push(totalFrames);
        frameRepeats.push(f);
        for (let k = 0; k < f; k++) frameParams.push(pLeaf);
        totalFrames += f;
      }
      duration[i] = dSum;
      widths[i] = wSum;
    }

    const voicedFrames = new Uint8Array(totalFrames);
    const voicedIndices: number[] = [];
    for (let i = 0; i < totalFrames; i++) {
      const p = frameParams[i];
      const v = p[6] > 0.5 && p[0] > 4.6 && p[0] < 5.9;
      voicedFrames[i] = v ? 1 : 0;
      if (v) voicedIndices.push(i);
    }

    const logF0 = new Float64Array(totalFrames);
    logF0.fill(Math.log(175));
    if (voicedIndices.length > 0) {
      let runStart = 0;
      for (let i = 1; i <= voicedIndices.length; i++) {
        const isEnd = i === voicedIndices.length || voicedIndices[i] - voicedIndices[i - 1] > 1;
        if (isEnd) {
          const slice = frameParams.slice(voicedIndices[runStart], voicedIndices[i - 1] + 1);
          const solved = solveTrajectory(slice, 0, slice.length);
          for (let k = 0; k < solved.length; k++) {
            logF0[voicedIndices[runStart] + k] = solved[k];
          }
          runStart = i;
        }
      }
      // Linear interp across unvoiced gaps
      let vi = 0;
      for (let i = 0; i < totalFrames; i++) {
        if (voicedFrames[i]) continue;
        while (vi < voicedIndices.length && voicedIndices[vi] < i) vi++;
        if (vi === 0) logF0[i] = logF0[voicedIndices[0]];
        else if (vi === voicedIndices.length) logF0[i] = logF0[voicedIndices[vi - 1]];
        else {
          const a = voicedIndices[vi - 1];
          const b = voicedIndices[vi];
          const t = (i - a) / (b - a);
          logF0[i] = logF0[a] * (1 - t) + logF0[b] * t;
        }
      }
    }

    const smoothedLogF0 = gaussianFilter1d(logF0, 3);
    const framePitch = new Float32Array(totalFrames);
    for (let i = 0; i < totalFrames; i++) framePitch[i] = Math.exp(smoothedLogF0[i]);

    const pitch = new Float32Array(nPhones * 9);
    const voiced = new Uint8Array(nPhones * 9);
    for (let i = 0; i < nPhones; i++) {
      const s = starts[i];
      const w = widths[i];
      for (let g = 0; g < 9; g++) {
        const idx = Math.min(totalFrames - 1, Math.floor(s + w * relGrid[g]));
        pitch[i * 9 + g] = framePitch[idx];
        voiced[i * 9 + g] = voicedFrames[idx];
      }
    }

    const spectrum = includeSpectrum ? new Float32Array(nPhones * 9 * 40) : new Float32Array(0);
    if (includeSpectrum) {
      // Project cepstra onto 40 bands for each state frame, then Gaussian smooth along time
      const fullSpec = new Float32Array(totalFrames * 40);
      let cursor = 0;
      for (let i = 0; i < nPhones; i++) {
        const label = ctx[i];
        for (let st = 0; st < 5; st++) {
          const rep = frameRepeats[i * 5 + st];
          const cLeaf = cepstraTrees[st](label);
          const bandVec = new Float32Array(40);
          for (let b = 0; b < 40; b++) {
            let acc = 0;
            for (let c = 0; c < 35; c++) acc += cLeaf[c] * BASIS[c * 40 + b];
            bandVec[b] = acc;
          }
          for (let r = 0; r < rep; r++) {
            fullSpec.set(bandVec, (cursor + r) * 40);
          }
          cursor += rep;
        }
      }

      // Smooth along time axis per frequency band (sigma=1.6)
      const colBuf = new Float64Array(totalFrames);
      for (let b = 0; b < 40; b++) {
        for (let t = 0; t < totalFrames; t++) colBuf[t] = fullSpec[t * 40 + b];
        const sm = gaussianFilter1d(colBuf, 1.6);
        for (let t = 0; t < totalFrames; t++) fullSpec[t * 40 + b] = sm[t];
      }

      for (let i = 0; i < nPhones; i++) {
        const s = starts[i];
        const w = widths[i];
        for (let g = 0; g < 9; g++) {
          const idx = Math.min(totalFrames - 1, Math.floor(s + w * relGrid[g]));
          spectrum.set(fullSpec.subarray(idx * 40, idx * 40 + 40), (i * 9 + g) * 40);
        }
      }
    }

    return { duration, pitch, voiced, spectrum, framePitch };
  };

  return { durationTree, pitchTrees, cepstraTrees, getTargets };
}

/**
 * Prepares TeacherTargets for a slice of phrases mirroring train/prepare.py.
 */
export function prepareTeacherDataset(
  teacher: HtsTeacher,
  phraseLines: string[],
  maxPhrases: number,
  onProgress?: (done: number, total: number, phones: number) => void
): TeacherTargets {
  const parsed: { words: string[]; punc: string }[] = [];
  for (const line of phraseLines) {
    for (const ph of splitPhrases(line)) {
      parsed.push(ph);
      if (parsed.length >= maxPhrases) break;
    }
    if (parsed.length >= maxPhrases) break;
  }

  const pRows: Float32Array[] = [];
  const dRows: Float32Array[] = [];
  const fRows: Float32Array[] = [];
  const vRows: Uint8Array[] = [];
  const sRows: Float32Array[] = [];
  const qRows: Uint8Array[] = [];
  const phIdxRows: Int32Array[] = [];

  let totalPhones = 0;
  for (let idx = 0; idx < parsed.length; idx++) {
    const { words, punc } = parsed[idx];
    const { tokens } = wordsToPhones(words);
    const t = teacher.getTargets(words, punc, tokens, true);
    const n = tokens.length;

    const pArr = new Float32Array(n * 8);
    const qArr = new Uint8Array(n);
    const piArr = new Int32Array(n);
    const isQ = punc === '?' ? 1 : 0;

    for (let i = 0; i < n; i++) {
      const tk = tokens[i];
      pArr[i * 8 + 0] = tk.id;
      pArr[i * 8 + 1] = tk.begin;
      pArr[i * 8 + 2] = tk.end;
      pArr[i * 8 + 3] = tk.stress;
      pArr[i * 8 + 4] = tk.lastWord;
      pArr[i * 8 + 5] = tk.weak;
      pArr[i * 8 + 6] = tk.peak;
      pArr[i * 8 + 7] = tk.wordIndex;
      qArr[i] = isQ;
      piArr[i] = idx;
    }

    pRows.push(pArr);
    dRows.push(t.duration);
    fRows.push(t.pitch);
    vRows.push(t.voiced);
    sRows.push(t.spectrum);
    qRows.push(qArr);
    phIdxRows.push(piArr);

    totalPhones += n;
    if (onProgress && (idx % 10 === 0 || idx === parsed.length - 1)) {
      onProgress(idx + 1, parsed.length, totalPhones);
    }
  }

  const phones = new Float32Array(totalPhones * 8);
  const duration = new Float32Array(totalPhones);
  const pitch = new Float32Array(totalPhones * 9);
  const voiced = new Uint8Array(totalPhones * 9);
  const spectrum = new Float32Array(totalPhones * 9 * 40);
  const question = new Uint8Array(totalPhones);
  const phrase = new Int32Array(totalPhones);

  let off = 0;
  for (let i = 0; i < pRows.length; i++) {
    const n = dRows[i].length;
    phones.set(pRows[i], off * 8);
    duration.set(dRows[i], off);
    pitch.set(fRows[i], off * 9);
    voiced.set(vRows[i], off * 9);
    spectrum.set(sRows[i], off * 360);
    question.set(qRows[i], off);
    phrase.set(phIdxRows[i], off);
    off += n;
  }

  return {
    phones,
    duration,
    pitch,
    voiced,
    spectrum,
    question,
    phrase,
    count: totalPhones,
    phraseCount: parsed.length,
  };
}

/**
 * Exact evaluation mirroring train/evaluate.py on held-out sentences.
 */
export function evaluateAgainstTeacher(
  teacher: HtsTeacher,
  weights: ModelWeights,
  testLines: string[]
): EvalSummary {
  const sentences: EvalSentenceResult[] = [];
  let sumDurErr = 0;
  let totalPhones = 0;
  let sumPitchErr = 0;
  let totalVoiced = 0;

  const relGrid = Array.from({ length: 9 }, (_, i) => 0.06 + (0.88 * i) / 8);

  for (const line of testLines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const phrases = splitPhrases(trimmed);
    let sDurErr = 0;
    let sPhones = 0;
    let sPitchErr = 0;
    let sVoiced = 0;

    for (const { words, punc } of phrases) {
      const { tokens } = wordsToPhones(words);
      const t = teacher.getTargets(words, punc, tokens, false);
      const synth = synthesize(words.join(' ') + punc, weights);
      const spans = synth.spans;
      const lengths = spans.map((sp) => sp.frames);

      let offset = 20; // leading pause in frames()
      for (let i = 0; i < spans.length; i++) {
        const len = lengths[i];
        sDurErr += 5 * Math.abs(len - t.duration[i]);
        sPhones++;

        for (let g = 0; g < 9; g++) {
          if (!t.voiced[i * 9 + g]) continue;
          const rel = relGrid[g];
          // Interpolate student curve at rel from frame centers (k + 0.5)/len
          const pos = rel * len - 0.5;
          let predF: number;
          if (pos <= 0) {
            predF = synth.frames[offset].pitchHz;
          } else if (pos >= len - 1) {
            predF = synth.frames[offset + len - 1].pitchHz;
          } else {
            const idx = Math.floor(pos);
            const frac = pos - idx;
            predF =
              synth.frames[offset + idx].pitchHz * (1 - frac) +
              synth.frames[offset + idx + 1].pitchHz * frac;
          }
          sPitchErr += Math.abs(predF - t.pitch[i * 9 + g]);
          sVoiced++;
        }
        offset += len;
      }
    }

    sumDurErr += sDurErr;
    totalPhones += sPhones;
    sumPitchErr += sPitchErr;
    totalVoiced += sVoiced;

    sentences.push({
      sentence: trimmed,
      words: trimmed.split(/\s+/).length,
      phones: sPhones,
      durationMaeMs: sPhones > 0 ? sDurErr / sPhones : 0,
      pitchMaeHz: sVoiced > 0 ? sPitchErr / sVoiced : 0,
      voicedPoints: sVoiced,
    });
  }

  return {
    durationMaeMs: totalPhones > 0 ? sumDurErr / totalPhones : 0,
    pitchMaeHz: totalVoiced > 0 ? sumPitchErr / totalVoiced : 0,
    totalPhones,
    totalVoicedPoints: totalVoiced,
    sentences,
  };
}

/**
 * Helper to compute teacher F0 contour aligned per frame to a student synthesis result.
 */
export function computeTeacherPitchOverlay(
  teacher: HtsTeacher,
  text: string,
  studentSpans: { wordIndex: number; phraseIndex: number; frames: number; startFrame: number }[]
): Float32Array {
  const phrases = splitPhrases(text);
  const totalFrames = studentSpans.length
    ? studentSpans[studentSpans.length - 1].startFrame + studentSpans[studentSpans.length - 1].frames + 60
    : 0;
  const out = new Float32Array(totalFrames);
  out.fill(NaN);

  let spanCursor = 0;
  for (let pi = 0; pi < phrases.length; pi++) {
    const { words, punc } = phrases[pi];
    const { tokens } = wordsToPhones(words);
    const t = teacher.getTargets(words, punc, tokens, false);

    // Map each phone's 9 relative pitch points across the student span
    for (let i = 0; i < tokens.length && spanCursor < studentSpans.length; i++, spanCursor++) {
      const sp = studentSpans[spanCursor];
      const len = sp.frames;
      for (let k = 0; k < len; k++) {
        const rel = (k + 0.5) / len;
        const gPos = ((rel - 0.06) / 0.88) * 8;
        const clamped = Math.max(0, Math.min(8, gPos));
        const g0 = Math.floor(clamped);
        const g1 = Math.min(8, g0 + 1);
        const frac = clamped - g0;
        const v0 = t.voiced[i * 9 + g0];
        const v1 = t.voiced[i * 9 + g1];
        if (v0 || v1) {
          out[sp.startFrame + k] = t.pitch[i * 9 + g0] * (1 - frac) + t.pitch[i * 9 + g1] * frac;
        }
      }
    }
  }
  return out;
}

// Re-export planPhrase just in case callers want direct access
export { planPhrase };
