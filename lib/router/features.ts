// Prompt features for routing. This file is the single source of truth: the
// Python training code calls scripts/extract-features.ts instead of
// re-implementing these, so training and serving can never drift apart.

export interface HistoryMessage {
  role: "user" | "assistant";
  content: string;
}

export const FEATURE_NAMES = [
  "log_chars", // size of the prompt
  "log_lines",
  "has_code", // fenced code or code-looking lines
  "code_ratio", // share of lines that look like code
  "has_math", // LaTeX, equations, math vocabulary
  "n_questions",
  "reasoning_kw", // prove, optimize, debug, trade-off ...
  "simple_kw", // translate, define, fix grammar ...
  "creative_kw", // poem, story, slogan ...
  "constraints", // must / at least / numbered requirements
  "log_history_turns",
  "log_history_chars",
] as const;

export type FeatureName = (typeof FEATURE_NAMES)[number];
export type Features = Record<FeatureName, number>;

const CODE_LINE =
  /^\s*(def |class |import |from \S+ import|function |const |let |var |return |if \(|for \(|while \(|#include|public |private |SELECT |INSERT |UPDATE |CREATE |\}|\{|<\/?[a-z]+[ >])|;\s*$|=>|\)\s*\{/i;

const REASONING =
  /\b(prove|proof|derive|derivation|optimi[sz]e|optimal|architect\w*|design an?|trade-?offs?|debug\w*|refactor\w*|why (does|is|do|would)|explain why|compare|contrast|strategy|strategic|edge cases?|complexity|algorithm\w*|step[- ]by[- ]step|rigorous\w*|critique|evaluate|assess|counterexample|bevisa|förklara varför|optimera|jämför)\b/gi;

const SIMPLE =
  /\b(translate|translation|define|definition|synonyms?|spell\w*|capital of|convert|fix (the )?(grammar|typos?|spelling)|proofread|tl;?dr|one sentence|in short|hi|hello|hey|thanks|thank you|stava)\b|översätt/gi;

const CREATIVE = /\b(poem|story|slogan|tweet|caption|haiku|lyrics|joke|tagline|rewrite|rephrase|tone)\b/gi;

const MATH =
  /(\$[^$]+\$|\\frac|\\sum|\\int|\\mathbb|∑|∫|√|≤|≥|\b(integral|derivative|eigen\w*|matrix|probability|variance|covariance|regression|estimators?|unbiased|ols|theorem|lemma|p-value|likelihood|hypothesis|distribution|expectation|expected value|gradient|convergence|bayes\w*|stochastic)\b|\b\d+\s*[\^*/]\s*\d+)/i;

// Asking for code counts as a coding task even before any code is pasted.
const CODE_REQUEST =
  /\b(sql|python|javascript|typescript|java|c\+\+|rust|golang|regex|function|script|code|query|api|endpoint|stack ?trace|compile|bug|unit tests?|dataframe|pandas|numpy)\b/i;

const CONSTRAINT = /\b(must|should not|shouldn't|at least|at most|no more than|exactly|without using|make sure|requirements?)\b/gi;

function count(re: RegExp, s: string): number {
  return (s.match(re) ?? []).length;
}

export function extractFeatures(prompt: string, history: HistoryMessage[] = []): Features {
  const lines = prompt.split("\n");
  const nonEmpty = lines.filter((l) => l.trim().length > 0);
  const fenced = /```/.test(prompt);
  const codeLines = nonEmpty.filter((l) => CODE_LINE.test(l)).length;
  const codeRatio = nonEmpty.length ? codeLines / nonEmpty.length : 0;
  const numbered = lines.filter((l) => /^\s*(\d+[.)]|[-*•])\s+/.test(l)).length;
  const historyChars = history.reduce((n, m) => n + m.content.length, 0);

  return {
    log_chars: Math.log1p(prompt.length),
    log_lines: Math.log1p(nonEmpty.length),
    has_code: fenced || codeLines >= 2 || CODE_REQUEST.test(prompt) ? 1 : 0,
    code_ratio: codeRatio,
    has_math: MATH.test(prompt) ? 1 : 0,
    n_questions: Math.min(count(/\?/g, prompt), 10),
    reasoning_kw: Math.min(count(REASONING, prompt), 10),
    simple_kw: Math.min(count(SIMPLE, prompt), 10),
    creative_kw: Math.min(count(CREATIVE, prompt), 10),
    constraints: Math.min(count(CONSTRAINT, prompt) + numbered, 20),
    log_history_turns: Math.log1p(history.length),
    log_history_chars: Math.log1p(historyChars),
  };
}

export function featureVector(f: Features): number[] {
  return FEATURE_NAMES.map((n) => f[n]);
}

/** Rough token estimate (Claude 5.5 tokenizers average ~3.5 chars per token on English). */
export function estimateTokens(text: string): number {
  return Math.ceil(text.length / 3.5);
}
