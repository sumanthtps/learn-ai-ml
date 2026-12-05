export type CellState = 'new' | 'cached' | 'redone' | 'none';

export const STEP_WORDS = [
  'The', 'dog', 'bit', 'the', 'man', 'twice', 'today', 'again',
  'and', 'then', 'he', 'ran', 'away', 'very', 'fast', 'home',
];

export const STEP_MODELS = [
  {name: 'Llama 2 7B', bytesPerToken: 2 * 32 * 32 * 128 * 2},
  {name: 'Qwen3-8B', bytesPerToken: 2 * 36 * 8 * 128 * 2},
  {name: 'GPT-3 175B', bytesPerToken: 2 * 96 * 96 * 128 * 2},
];

export function sequenceLength(prompt: number, step: number): number {
  return prompt + step;
}

export function rowsAtStep(prompt: number, step: number, cached: boolean): number {
  if (step === 0) return prompt;
  return cached ? 1 : sequenceLength(prompt, step);
}

export function rowsUpTo(prompt: number, step: number, cached: boolean): number {
  let total = 0;
  for (let s = 0; s <= step; s += 1) total += rowsAtStep(prompt, s, cached);
  return total;
}

export function scoresAtStep(prompt: number, step: number, cached: boolean): number {
  const t = sequenceLength(prompt, step);
  if (step === 0) return prompt * prompt;
  return cached ? t : t * t;
}

export function scoresUpTo(prompt: number, step: number, cached: boolean): number {
  let total = 0;
  for (let s = 0; s <= step; s += 1) total += scoresAtStep(prompt, s, cached);
  return total;
}

export function cellState(position: number, step: number, prompt: number, cached: boolean): CellState {
  const length = sequenceLength(prompt, step);
  if (position >= length) return 'none';
  if (step === 0 || position === length - 1) return 'new';
  return cached ? 'cached' : 'redone';
}

export function cacheBytes(tokens: number, bytesPerToken: number, batch: number): number {
  return tokens * bytesPerToken * batch;
}

export function formatBytes(bytes: number): string {
  if (bytes >= 2 ** 30) return `${(bytes / 2 ** 30).toFixed(2)} GiB`;
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(2)} MiB`;
  return `${(bytes / 2 ** 10).toFixed(1)} KiB`;
}
