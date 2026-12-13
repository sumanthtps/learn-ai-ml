export type Traffic = {nn: number; naive: number; tiled: number; ratio: number; sMiB: number};

export function traffic(n: number, dk: number, bytes: number): Traffic {
  const nn = n * n;
  const base = 4 * n * dk;
  const naive = 4 * nn + base;
  const tiled = base;
  return {nn, naive, tiled, ratio: naive / tiled, sMiB: (nn * bytes) / 1048576};
}

export const FLASH_N = [256, 512, 1024, 2000, 4096, 8192, 12000, 16384];
export const FLASH_DK = [64, 128];
