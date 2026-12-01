export function emat(hit: number, tCache: number, tMemory: number): number {
  return hit * tCache + (1 - hit) * tMemory;
}

export function missShare(hit: number, tCache: number, tMemory: number): number {
  return ((1 - hit) * tMemory) / emat(hit, tCache, tMemory);
}

export function hitFromStep(step: number): number {
  return 1 - step / 100;
}
