export const MIRAGE_PARAMS = [1e8, 3e8, 1e9, 3e9, 1e10, 3e10, 1e11, 3e11, 1e12];

export function perTokenAccuracy(params: number): number {
  return 0.5 + (0.48 * (Math.log10(params) - 8)) / 4;
}

export function exactMatch(perToken: number, answerLength: number): number {
  return perToken ** answerLength;
}

export function mirageRows(answerLength: number): {params: number; perToken: number; exact: number}[] {
  return MIRAGE_PARAMS.map((params) => {
    const perToken = perTokenAccuracy(params);
    return {params, perToken, exact: exactMatch(perToken, answerLength)};
  });
}

export function mirageSteps(answerLength: number): {minTokenStep: number; firstExactStep: number; lastExactStep: number} {
  const rows = mirageRows(answerLength);
  const tokenSteps = rows.slice(1).map((r, i) => r.perToken - rows[i].perToken);
  const exactSteps = rows.slice(1).map((r, i) => r.exact - rows[i].exact);
  return {
    minTokenStep: Math.min(...tokenSteps),
    firstExactStep: exactSteps[0],
    lastExactStep: exactSteps[exactSteps.length - 1],
  };
}
