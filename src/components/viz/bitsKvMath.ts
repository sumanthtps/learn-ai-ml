export function kvBytes(
  layers: number,
  heads: number,
  dHead: number,
  seqLen: number,
  batch: number,
  bytesPer: number,
): number {
  return 2 * layers * heads * dHead * seqLen * batch * bytesPer;
}

export function blocksNeeded(tokens: number, blockSize: number): number {
  return Math.ceil(tokens / blockSize);
}

export function wasted(used: number, reserved: number): number {
  return reserved === 0 ? 0 : 1 - used / reserved;
}

export const KV_MAX_TOKENS = 2048;
export const KV_STEP = 64;
