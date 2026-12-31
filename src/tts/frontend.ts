import modelData from './modelData.json';
import type { PhoneToken, RuleStep, WordPronunciation } from './types';

export const P: string = modelData.P;
export const V: string = modelData.V;
export const EQ: number[] = modelData.EQ;
export const WORDS: Record<string, string> = modelData.words;
export const RULES: Record<string, string> = modelData.rules;
export const SHIPPED_RANS_DATA: string = modelData.ransData;
export const SHIPPED_RANS_FREQ: number[] = modelData.ransFreq;

const PHONE_INDEX: Map<string, number> = new Map();
for (let i = 0; i < P.length; i++) {
  PHONE_INDEX.set(P[i], i);
}

const VOWEL_SET = new Set(V.split(''));

const STRESS_SECOND_WORDS = new Set(
  'computer about before hello believe remember behind connection without today together tomorrow tonight example around because begin repeat above'.split(' ')
);

const WEAK_WORDS = new Set(
  'a an the of and or to as is it on at in with for by are has that can will was from be do could would should were'.split(' ')
);

const DIGIT_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'];

export function phoneId(ch: string): number {
  return PHONE_INDEX.get(ch) ?? 0;
}

export function isVowel(ch: string): boolean {
  return VOWEL_SET.has(ch);
}

export function isVowelId(id: number): boolean {
  return id >= 0 && id < P.length && VOWEL_SET.has(P[id]);
}

/**
 * Exact port of tts.py:read(w), plus optional rule-by-rule trace for inspection.
 */
export function readWordWithTrace(w: string): { phones: string; source: 'dict' | 'rules' | 'suffix'; trace: RuleStep[] } {
  const lower = w.toLowerCase();
  if (Object.prototype.hasOwnProperty.call(WORDS, lower)) {
    return {
      phones: WORDS[lower],
      source: 'dict',
      trace: [{ slice: lower, output: WORDS[lower], reason: 'dictionary lookup' }],
    };
  }

  // Suffix -s
  if (
    lower.endsWith('s') &&
    (Object.prototype.hasOwnProperty.call(WORDS, lower.slice(0, -1)) ||
      (lower.length > 4 &&
        (lower.endsWith('es') || lower.endsWith('ings')) &&
        !lower.endsWith('ches') &&
        !lower.endsWith('shes') &&
        !lower.endsWith('xes') &&
        !lower.endsWith('sses') &&
        !lower.endsWith('zes')))
  ) {
    const base = readWordWithTrace(lower.slice(0, -1));
    const last = base.phones.slice(-1);
    const suf = 'ptkfT'.includes(last) ? 's' : 'szSZBC'.includes(last) ? 'Iz' : 'z';
    return {
      phones: base.phones + suf,
      source: 'suffix',
      trace: [...base.trace, { slice: '-s', output: suf, reason: `plural/3sg after '${last}'` }],
    };
  }

  // Suffix -ing
  if (lower.length > 4 && lower.endsWith('ing')) {
    const r = lower.slice(0, -3);
    if (Object.prototype.hasOwnProperty.call(WORDS, r) || r.endsWith('y')) {
      const base = readWordWithTrace(r);
      return {
        phones: base.phones + 'IN',
        source: 'suffix',
        trace: [...base.trace, { slice: '-ing', output: 'IN', reason: 'progressive suffix' }],
      };
    }
    if (
      Object.prototype.hasOwnProperty.call(WORDS, r + 'e') ||
      (r.length >= 2 && 'vnz'.includes(r[r.length - 1]) && 'io'.includes(r[r.length - 2]))
    ) {
      const base = readWordWithTrace(r + 'e');
      return {
        phones: base.phones + 'IN',
        source: 'suffix',
        trace: [...base.trace, { slice: '-ing', output: 'IN', reason: 'silent-e restoration + -ing' }],
      };
    }
  }

  // Suffix -ed
  if (lower.length > 4 && lower.endsWith('ed') && !'aeiouy'.includes(lower[lower.length - 3])) {
    const r = lower.slice(0, -2);
    const stem = Object.prototype.hasOwnProperty.call(WORDS, r + 'e') ? r + 'e' : r;
    const base = readWordWithTrace(stem);
    const last = base.phones.slice(-1);
    const suf = 'td'.includes(last) ? 'Id' : 'pkfsSTB'.includes(last) ? 't' : 'd';
    return {
      phones: base.phones + suf,
      source: 'suffix',
      trace: [...base.trace, { slice: '-ed', output: suf, reason: `past suffix after '${last}'` }],
    };
  }

  // Longest-match spelling rules
  let out = '';
  let rem = lower + '_';
  const trace: RuleStep[] = [];
  while (rem.length > 1) {
    const padded = rem + '   ';
    const a = padded[0];
    const b = padded[1];
    const c = padded[2];
    const d = padded[3];

    let n = 1;
    for (const k of [4, 3, 2]) {
      if (rem.length >= k && Object.prototype.hasOwnProperty.call(RULES, rem.slice(0, k))) {
        n = k;
        break;
      }
    }
    const prev = out.slice(-1);
    let seen = false;
    for (let i = 0; i < out.length; i++) {
      if (VOWEL_SET.has(out[i])) {
        seen = true;
        break;
      }
    }

    let p = '';
    let reason = '';
    let consumed = n;

    if (n > 1) {
      const slice = rem.slice(0, n);
      p = RULES[slice];
      reason = `rule '${slice}'`;
    } else if (
      'aeiou'.includes(a) &&
      !'aeiouywx'.includes(b) &&
      ((c === 'e' && '_ds'.includes(d)) || (c === 'y' && d === '_') || rem.slice(1, 5) === 'tion')
    ) {
      const idx = 'aeiou'.indexOf(a);
      p = ['E', 'i', 'Y', 'o', 'yu'][idx];
      reason = 'magic-e / open syllable';
    } else if ((a === 'c' || a === 'g') && 'eiy'.includes(b)) {
      p = a === 'c' ? 's' : 'C';
      reason = `soft '${a}' before '${b}'`;
    } else if (a === 'e' && (b === 's' || b === 'd') && c === '_' && seen) {
      const triggers = b === 's' ? 'szSBCZ' : 'td';
      p = triggers.includes(prev) ? 'I' : '';
      reason = p ? `epenthetic I before '${b}'` : `silent e before '${b}'`;
    } else if (rem === 's_' && (V + 'ndgbvylmrN').includes(prev)) {
      p = 'z';
      reason = `voiced final s after '${prev}'`;
    } else if (a === 'y' && !'aeiou_'.includes(b)) {
      p = 'I';
      reason = 'medial y as vowel';
    } else if (rem === 'y_') {
      p = seen ? 'i' : 'Y';
      reason = seen ? 'final y (unstressed)' : 'final y (stressed)';
    } else if (rem === 'le_' && !(V + 'y').includes(prev)) {
      p = '@l';
      reason = 'syllabic -le';
    } else {
      p = Object.prototype.hasOwnProperty.call(RULES, a) ? RULES[a] : a;
      reason = Object.prototype.hasOwnProperty.call(RULES, a) ? `single-letter rule '${a}'` : 'passthrough';
      if (a === b) {
        consumed += 1;
        reason += ' (doubled)';
      }
    }

    trace.push({ slice: rem.slice(0, consumed), output: p || '(silent)', reason });
    out += p;
    rem = rem.slice(consumed);
  }

  return { phones: out, source: 'rules', trace };
}

export function readWord(w: string): string {
  return readWordWithTrace(w).phones;
}

/**
 * Exact port of tts.py:phones(ws).
 */
export function wordsToPhones(ws: string[]): { tokens: PhoneToken[]; pronunciations: WordPronunciation[] } {
  const tokens: PhoneToken[] = [];
  const pronunciations: WordPronunciation[] = [];

  for (let j = 0; j < ws.length; j++) {
    const w = ws[j];
    const info = readWordWithTrace(w);
    const p = info.phones;
    const vs: number[] = [];
    for (let i = 0; i < p.length; i++) {
      if (VOWEL_SET.has(p[i])) vs.push(i);
    }
    let k = vs.find((idx) => p[idx] !== '@');
    if (k === undefined) k = vs.length > 0 ? vs[0] : 0;
    if (vs.length > 1 && STRESS_SECOND_WORDS.has(w)) {
      k = vs[1];
    }
    const weak = WEAK_WORDS.has(w);

    pronunciations.push({
      word: w,
      phones: p,
      source: info.source,
      stressIndex: k,
      weak,
      trace: info.trace,
    });

    for (let i = 0; i < p.length; i++) {
      const c = p[i];
      const dist = (x: number) => Math.abs(x - i) + (x < i ? 0.3 : 0);
      const dk = dist(k);
      const first4 = vs.slice(0, 4);
      const stress =
        Math.abs(k - i) <= 2 &&
        p[k] !== '@' &&
        first4.every((x) => dist(x) >= dk);

      tokens.push({
        id: phoneId(c),
        char: c,
        begin: (i === 0 ? 1 : 0) - 0.5,
        end: (i + 1 === p.length ? 1 : 0) - 0.5,
        stress: (stress ? 1 : 0) - 0.5,
        lastWord: j === ws.length - 1 ? 1 : 0,
        weak: weak ? 1 : 0,
        peak: i === k ? 1 : 0,
        wordIndex: j,
      });
    }
  }

  return { tokens, pronunciations };
}

/**
 * Exact port of tts.py:phrases(text).
 */
export function splitPhrases(text: string): { words: string[]; punc: string }[] {
  const out: { words: string[]; punc: string }[] = [];
  let ws: string[] = [];
  let w = '';
  const cleaned = text.toLowerCase().trim() + '.';

  for (let i = 0; i < cleaned.length; i++) {
    const c = cleaned[i];
    if (c >= 'a' && c <= 'z') {
      w += c;
    } else if (c !== "'" && c !== '\u2019') {
      if (w.length > 0) {
        for (let k = 0; k < w.length; k += 80) {
          ws.push(w.slice(k, k + 80));
        }
        w = '';
      }
      if (c >= '0' && c <= '9') {
        ws.push(DIGIT_WORDS[c.charCodeAt(0) - 48]);
      }
      if (ws.length > 0 && ('.,!?;:\n'.includes(c) || ws.length > 28)) {
        out.push({ words: ws, punc: c });
        ws = [];
      }
    }
  }

  return out;
}

export const PHONE_NAMES: Record<string, string> = {
  ' ': 'silence (pau)',
  i: 'iy (fleece)',
  I: 'ih (kit)',
  e: 'eh (dress)',
  a: 'ae (trap)',
  A: 'aa (palm)',
  O: 'ao (thought)',
  o: 'ow (goat)',
  U: 'uh (foot)',
  u: 'uw (goose)',
  V: 'ah (strut)',
  '@': 'ax (comma)',
  R: 'er (nurse)',
  E: 'ey (face)',
  y: 'y (yes)',
  w: 'w (we)',
  r: 'r (red)',
  l: 'l (led)',
  m: 'm (mat)',
  n: 'n (nap)',
  N: 'ng (sing)',
  s: 's (sip)',
  z: 'z (zip)',
  S: 'sh (she)',
  Z: 'zh (vision)',
  f: 'f (fat)',
  v: 'v (vat)',
  T: 'th (thin)',
  D: 'dh (this)',
  h: 'hh (hat)',
  p: 'p (pat)',
  b: 'b (bat)',
  t: 't (tap)',
  d: 'd (dad)',
  k: 'k (cat)',
  g: 'g (gap)',
  Y: 'ay (price)',
  W: 'aw (mouth)',
  Q: 'oy (choice)',
  B: 'ch (chin)',
  C: 'jh (gin)',
};
