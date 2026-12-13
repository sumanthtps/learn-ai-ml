export type KvScheme = 'MHA' | 'GQA' | 'MQA' | 'MLA';

export const KV_SCHEMES: KvScheme[] = ['MHA', 'GQA', 'MQA', 'MLA'];

export type KvConfig = {
  heads: number;
  headDim: number;
  groups: number;
  latent: number;
  layers: number;
  tokens: number;
  bytes: number;
};

export function valuesPerToken(scheme: KvScheme, c: KvConfig): number {
  if (scheme === 'MHA') return 2 * c.heads * c.headDim;
  if (scheme === 'GQA') return 2 * c.groups * c.headDim;
  if (scheme === 'MQA') return 2 * c.headDim;
  return c.latent;
}

export function cacheMiB(scheme: KvScheme, c: KvConfig): number {
  return (valuesPerToken(scheme, c) * c.layers * c.tokens * c.bytes) / 1048576;
}

export function shrink(scheme: KvScheme, c: KvConfig): number {
  return valuesPerToken('MHA', c) / valuesPerToken(scheme, c);
}

export function validGroups(heads: number): number[] {
  const out: number[] = [];
  for (let g = 1; g <= heads; g++) if (heads % g === 0) out.push(g);
  return out;
}

export const KV_DEFAULTS: KvConfig = {heads: 8, headDim: 64, groups: 2, latent: 128, layers: 32, tokens: 4096, bytes: 2};
