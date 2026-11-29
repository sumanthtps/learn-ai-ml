export const REPLY = ['There', '’s', ' a', ' missing', ' colon', ' after', ' the', ' function', ' name', '.', ' Add', ' one', '.', '<|im_end|>'] as const;

export const END_TOKEN = '<|im_end|>';

export type StopReason = 'end token' | 'max new tokens' | 'context full' | 'running';

export type GenerationRun = {
  steps: number;
  tokens: string[];
  reason: StopReason;
  processedNoCache: number;
  perStep: number[];
};

export function fullRun(inputLen: number, maxNew: number, maxCtx: number): GenerationRun {
  const tokens: string[] = [];
  const perStep: number[] = [];
  let reason: StopReason = 'context full';
  if (inputLen >= maxCtx) {
    return {steps: 0, tokens, reason, processedNoCache: 0, perStep};
  }
  for (let i = 1; i <= REPLY.length; i++) {
    perStep.push(inputLen + i - 1);
    tokens.push(REPLY[i - 1]);
    if (REPLY[i - 1] === END_TOKEN) {
      reason = 'end token';
      break;
    }
    if (i >= maxNew) {
      reason = 'max new tokens';
      break;
    }
    if (inputLen + i >= maxCtx) {
      reason = 'context full';
      break;
    }
  }
  const processedNoCache = perStep.reduce((a, b) => a + b, 0);
  return {steps: tokens.length, tokens, reason, processedNoCache, perStep};
}

export function partialRun(run: GenerationRun, shown: number) {
  const n = Math.max(0, Math.min(run.steps, shown));
  return {
    tokens: run.tokens.slice(0, n),
    forwardPasses: n,
    processed: run.perStep.slice(0, n).reduce((a, b) => a + b, 0),
    finished: n >= run.steps,
  };
}
