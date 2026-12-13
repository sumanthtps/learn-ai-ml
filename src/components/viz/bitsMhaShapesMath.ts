export type Shapes = {
  ok: boolean;
  dk: number;
  perHeadW: number;
  qkvParams: number;
  woParams: number;
  totalParams: number;
  attnCost: number;
  singleHeadCost: number;
};

export function shapes(n: number, d: number, h: number): Shapes {
  const ok = d % h === 0;
  const dk = d / h;
  const perHeadW = d * dk;
  const qkvParams = 3 * perHeadW * h;
  const woParams = d * d;
  return {
    ok,
    dk,
    perHeadW,
    qkvParams,
    woParams,
    totalParams: qkvParams + woParams,
    attnCost: h * n * n * dk,
    singleHeadCost: n * n * d,
  };
}

export const MHA_HEADS = [1, 2, 4, 6, 8, 12, 16];
