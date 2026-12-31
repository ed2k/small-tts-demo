import { P, splitPhrases, wordsToPhones } from './frontend';
import type { DatasetPhraseInfo, DatasetStats, PhraseTargetPreview } from './types';
import type { HtsTeacher } from './teacher';

/**
 * Parses raw user-provided text (.txt, .csv, .tsv, or pasted lines) into utterance lines.
 * For CSV/TSV with multiple columns (e.g. LJSpeech "id|text|norm" or "text,speaker"),
 * picks the most text-like column automatically while preserving plain one-line-per-phrase text.
 */
export function parseUploadedTrainingText(raw: string, filename = ''): string[] {
  const lower = filename.toLowerCase();
  const lines = raw.split(/\r?\n/);
  const out: string[] = [];

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    if (lower.endsWith('.csv') || lower.endsWith('.tsv') || trimmed.includes('|')) {
      const delim = trimmed.includes('|') ? '|' : lower.endsWith('.tsv') ? '\t' : ',';
      // Basic quoted CSV split
      const cols: string[] = [];
      let cur = '';
      let inQ = false;
      for (let i = 0; i < trimmed.length; i++) {
        const ch = trimmed[i];
        if (ch === '"') {
          inQ = !inQ;
        } else if (ch === delim && !inQ) {
          cols.push(cur.trim());
          cur = '';
        } else {
          cur += ch;
        }
      }
      cols.push(cur.trim());

      // Skip obvious header rows
      if (
        out.length === 0 &&
        cols.some((c) => /^(text|transcript|sentence|utterance|phrase)$/i.test(c))
      ) {
        continue;
      }

      // Prefer the longest alphabetic column (handles id|raw|normalized formats)
      let best = cols[0] ?? '';
      let bestScore = -1;
      for (const col of cols) {
        const letters = (col.match(/[a-zA-Z]/g) ?? []).length;
        const spaces = (col.match(/\s/g) ?? []).length;
        const score = letters + spaces * 3;
        if (score > bestScore) {
          bestScore = score;
          best = col;
        }
      }
      if (best.trim()) out.push(best.trim());
    } else {
      out.push(trimmed);
    }
  }
  return out;
}

/**
 * Analyzes training phrase lines against optional holdout lines, returning full validation,
 * phone coverage histogram (41 phones), G2P source breakdown, and per-phrase records.
 */
export function analyzeDataset(lines: string[], holdoutLines: string[] = []): DatasetStats {
  const holdoutKeys = new Set<string>();
  for (const h of holdoutLines) {
    for (const ph of splitPhrases(h)) {
      holdoutKeys.add(ph.words.join(' '));
    }
  }

  const phoneCounts = new Array<number>(P.length).fill(0);
  const seenPhrases = new Set<string>();
  const uniqueWords = new Set<string>();
  const phrases: DatasetPhraseInfo[] = [];

  let emptyOrInvalidLines = 0;
  let duplicatePhrases = 0;
  let holdoutOverlaps = 0;
  let totalWords = 0;
  let totalPhones = 0;
  let dictWords = 0;
  let ruleWords = 0;
  let suffixWords = 0;
  let questionCount = 0;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      emptyOrInvalidLines++;
      continue;
    }
    const parsed = splitPhrases(trimmed);
    if (parsed.length === 0) {
      emptyOrInvalidLines++;
      continue;
    }

    for (const { words, punc } of parsed) {
      const key = words.join(' ');
      const isDuplicate = seenPhrases.has(key);
      if (isDuplicate) duplicatePhrases++;
      seenPhrases.add(key);

      const overlapsHoldout = holdoutKeys.has(key);
      if (overlapsHoldout) holdoutOverlaps++;

      const { tokens, pronunciations } = wordsToPhones(words);
      let dCount = 0;
      let rCount = 0;
      let sCount = 0;
      for (const pr of pronunciations) {
        uniqueWords.add(pr.word);
        if (pr.source === 'dict') dCount++;
        else if (pr.source === 'rules') rCount++;
        else sCount++;
      }

      for (const tk of tokens) {
        if (tk.id >= 0 && tk.id < phoneCounts.length) {
          phoneCounts[tk.id]++;
        }
      }

      const phoneStr = pronunciations.map((p) => p.phones).join(' ');
      const isQuestion = punc === '?';
      if (isQuestion) questionCount++;

      totalWords += words.length;
      totalPhones += tokens.length;
      dictWords += dCount;
      ruleWords += rCount;
      suffixWords += sCount;

      phrases.push({
        index: phrases.length,
        rawLine: `${words.join(' ')}${punc}`,
        words,
        punc,
        phones: phoneStr,
        phoneCount: tokens.length,
        wordCount: words.length,
        isQuestion,
        dictWords: dCount,
        ruleWords: rCount,
        suffixWords: sCount,
        isDuplicate,
        overlapsHoldout,
      });
    }
  }

  // Silence index 0 (' ') is not emitted by wordsToPhones; count non-silence phones (1..40)
  const missingPhones: string[] = [];
  let coveredPhoneCount = 0;
  for (let i = 1; i < P.length; i++) {
    if (phoneCounts[i] > 0) coveredPhoneCount++;
    else missingPhones.push(P[i]);
  }

  return {
    totalLines: lines.length,
    validPhrases: phrases.length,
    emptyOrInvalidLines,
    duplicatePhrases,
    holdoutOverlaps,
    totalWords,
    uniqueWords: uniqueWords.size,
    totalPhones,
    dictWords,
    ruleWords,
    suffixWords,
    questionCount,
    coveredPhoneCount,
    phoneCounts,
    missingPhones,
    avgPhonesPerPhrase: phrases.length > 0 ? totalPhones / phrases.length : 0,
    phrases,
  };
}

/**
 * Extracts HTS teacher target details for a single phrase so users can inspect exact
 * duration (ms), pitch (Hz), voicing ratio, and 40-band spectrum targets.
 */
export function inspectPhraseTargets(
  teacher: HtsTeacher,
  phraseIndex: number,
  words: string[],
  punc: string
): PhraseTargetPreview {
  const { tokens } = wordsToPhones(words);
  const t = teacher.getTargets(words, punc, tokens, true);
  const n = tokens.length;
  const phones: PhraseTargetPreview['phones'] = [];

  for (let i = 0; i < n; i++) {
    const pStart = t.pitch[i * 9 + 1];
    const pMid = t.pitch[i * 9 + 4];
    const pEnd = t.pitch[i * 9 + 7];
    let vSum = 0;
    for (let g = 0; g < 9; g++) vSum += t.voiced[i * 9 + g];
    phones.push({
      char: P[tokens[i].id],
      durationMs: t.duration[i] * 5,
      pitchStartHz: pStart,
      pitchMidHz: pMid,
      pitchEndHz: pEnd,
      voicedRatio: vSum / 9,
    });
  }

  return {
    phraseIndex,
    phones,
    spectrumFrames: t.spectrum,
    numSpectrumFrames: n * 9,
  };
}

export const STARTER_CUSTOM_CORPUS = [
  'The quick brown fox jumps over the lazy dog.',
  'Are we ready to test the new custom voice model?',
  'Please check the level on channel four before recording.',
  'She picked up a bright yellow box from the kitchen table.',
  'Good morning! How long will the morning train take today?',
  'Clear weather is expected across the northern valley.',
  'Zero, one, two, three, four, five, six, seven, eight, nine.',
  'Choice words and sharp rhythm make synthetic speech clearer.',
  'We measure pitch, duration, and spectral energy every five milliseconds.',
  'Did you remember to save your work before closing the window?',
  'The gentle breeze moved quietly through the tall pine trees.',
  'Every single phone from silence to affricate matters in training.',
].join('\n');
