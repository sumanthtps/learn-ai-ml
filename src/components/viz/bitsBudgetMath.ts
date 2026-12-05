export type BudgetModel = {
  id: string;
  label: string;
  paramsB: number;
  seqMax: number;
  layers: number;
  kvHeads: number;
  headDim: number;
  source: string;
};

export const BUDGET_MODELS: BudgetModel[] = [
  {id: 'llama2-7b', label: 'Llama 2 7B', paramsB: 7, seqMax: 4096, layers: 32, kvHeads: 32, headDim: 128, source: 'slide figures'},
  {id: 'qwen3-8b', label: 'Qwen3-8B', paramsB: 8.2, seqMax: 32768, layers: 36, kvHeads: 8, headDim: 128, source: 'slide figures'},
  {id: 'gpt3', label: 'GPT-3 175B', paramsB: 175, seqMax: 2048, layers: 96, kvHeads: 96, headDim: 128, source: 'slide figures'},
  {id: 'model70b', label: '70B example', paramsB: 70, seqMax: 32768, layers: 80, kvHeads: 8, headDim: 128, source: 'illustrative cache shape'},
];

export const WEIGHT_FORMATS = [
  {label: 'FP32', bytes: 4},
  {label: 'FP16', bytes: 2},
  {label: 'INT8', bytes: 1},
  {label: 'INT4', bytes: 0.5},
];

export const BUDGET_STEPS = 32;

export function weightsGB(paramsB: number, bytesPerWeight: number): number {
  return paramsB * bytesPerWeight;
}

export function kvPerTokenBytes(m: BudgetModel, bytesPerValue: number): number {
  return 2 * m.layers * m.kvHeads * m.headDim * bytesPerValue;
}

export function kvGB(m: BudgetModel, tokens: number, batch: number, bytesPerValue: number): number {
  return (batch * tokens * kvPerTokenBytes(m, bytesPerValue)) / 1e9;
}

export function roomGB(vramGB: number, weights: number, activations: number): number {
  return vramGB - weights - activations;
}

export function maxTokens(m: BudgetModel, room: number, batch: number, bytesPerValue: number): number {
  if (room <= 0) return 0;
  return Math.floor((room * 1e9) / (batch * kvPerTokenBytes(m, bytesPerValue)));
}

export function stepMs(weights: number, kv: number, tbPerSecond: number): number {
  return (weights + kv) / tbPerSecond;
}

export function tokensAt(step: number, m: BudgetModel): number {
  return Math.round((step / BUDGET_STEPS) * m.seqMax);
}
