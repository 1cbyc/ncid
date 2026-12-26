export interface EdgeBundle {
  schema_version: number;
  model: string;
  dataset_sha256: string;
  classes: string[];
  word: { vocab: Record<string, number>; idf: number[] };
  char: { vocab: Record<string, number>; idf: number[] };
  single_label: { coef: number[][]; intercept: number[] };
  calibration: {
    temperature: number;
    before: { ece: number; brier: number };
    after: { ece: number; brier: number };
  };
  multi_label: {
    threshold: number;
    coef: number[][];
    intercept: number[];
    challenge_metrics: {
      threshold: number;
      count: number;
      micro_f1: number;
      macro_f1: number;
      exact_match: number;
      hamming_loss: number;
    };
  };
  notice: string;
}

export interface EdgePrediction {
  status: "uncertain" | "tentative";
  prediction: string;
  alternatives: Array<{ label: string; score: number; raw_score: number }>;
  multi_label_candidates: Array<{ label: string; score: number }>;
  multi_label_threshold: number;
  calibration_temperature: number;
  model: string;
  notice: string;
}

const WORD_RE = /\b[\p{L}\p{N}_]{2,}\b/gu;

function extractWordNgrams(text: string, minN: number, maxN: number): string[] {
  const tokens = text.toLowerCase().match(WORD_RE) ?? [];
  const out: string[] = [];
  for (let n = minN; n <= maxN; n++) {
    for (let i = 0; i <= tokens.length - n; i++) {
      out.push(tokens.slice(i, i + n).join(" "));
    }
  }
  return out;
}

function extractCharWbNgrams(text: string, minN: number, maxN: number): string[] {
  const words = text.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const out: string[] = [];
  for (const word of words) {
    const padded = ` ${word} `;
    for (let n = minN; n <= maxN; n++) {
      if (padded.length >= n) {
        for (let i = 0; i <= padded.length - n; i++) {
          out.push(padded.slice(i, i + n));
        }
      }
    }
  }
  return out;
}

function tfidfVector(
  ngrams: string[],
  vocab: Record<string, number>,
  idf: number[],
): Map<number, number> {
  const counts = new Map<string, number>();
  for (const gram of ngrams) {
    counts.set(gram, (counts.get(gram) ?? 0) + 1);
  }
  const vec = new Map<number, number>();
  let normSq = 0;
  for (const [term, count] of counts.entries()) {
    const idx = vocab[term];
    if (idx !== undefined) {
      const val = (1 + Math.log(count)) * idf[idx];
      vec.set(idx, val);
      normSq += val * val;
    }
  }
  if (normSq > 0) {
    const invNorm = 1 / Math.sqrt(normSq);
    for (const [idx, val] of vec.entries()) {
      vec.set(idx, val * invNorm);
    }
  }
  return vec;
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function predictIntent(bundle: EdgeBundle, text: string): EdgePrediction {
  const wordVec = tfidfVector(extractWordNgrams(text, 1, 2), bundle.word.vocab, bundle.word.idf);
  const charVec = tfidfVector(extractCharWbNgrams(text, 3, 5), bundle.char.vocab, bundle.char.idf);
  const offset = bundle.word.idf.length;
  const classes = bundle.classes;

  const logits: number[] = [];
  for (let c = 0; c < classes.length; c++) {
    let score = bundle.single_label.intercept[c];
    const coef = bundle.single_label.coef[c];
    for (const [idx, val] of wordVec.entries()) {
      score += coef[idx] * val;
    }
    for (const [idx, val] of charVec.entries()) {
      score += coef[offset + idx] * val;
    }
    logits.push(score);
  }

  const rawProbs = softmax(logits);
  const temp = bundle.calibration.temperature;
  const calProbs = softmax(logits.map((x) => x / temp));

  const order = classes.map((_, i) => i).sort((a, b) => rawProbs[b] - rawProbs[a]);
  const top3 = order.slice(0, 3).map((i) => ({
    label: classes[i],
    score: calProbs[i],
    raw_score: rawProbs[i],
  }));

  const multiCandidates: Array<{ label: string; score: number }> = [];
  for (let c = 0; c < classes.length; c++) {
    let mScore = bundle.multi_label.intercept[c];
    const mCoef = bundle.multi_label.coef[c];
    for (const [idx, val] of wordVec.entries()) {
      mScore += mCoef[idx] * val;
    }
    for (const [idx, val] of charVec.entries()) {
      mScore += mCoef[offset + idx] * val;
    }
    const prob = 1 / (1 + Math.exp(-mScore));
    if (prob >= bundle.multi_label.threshold) {
      multiCandidates.push({ label: classes[c], score: prob });
    }
  }
  multiCandidates.sort((a, b) => b.score - a.score);

  return {
    status: "uncertain",
    prediction: top3[0].label,
    alternatives: top3,
    multi_label_candidates: multiCandidates,
    multi_label_threshold: bundle.multi_label.threshold,
    calibration_temperature: temp,
    model: bundle.model,
    notice: bundle.notice,
  };
}
