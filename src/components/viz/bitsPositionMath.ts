export const POS_TOKENS = ['brown', 'dog', 'fox', 'jumps', 'lazy', 'over'];

export const POS_E: number[][] = [
  [-1.1258, -1.1524, -0.2506, -0.4339],
  [0.8487, 0.692, -0.316, -2.1152],
  [0.4681, -0.1577, 1.4437, 0.266],
  [0.1665, 0.8744, -0.1435, -0.1116],
  [0.9318, 1.259, 2.005, 0.0537],
  [0.6181, -0.4128, -0.8411, -2.316],
];

export function sinusoidal(nPositions: number, d: number): number[][] {
  const rows: number[][] = [];
  for (let pos = 0; pos < nPositions; pos++) {
    const row: number[] = new Array(d).fill(0);
    for (let i = 0; i < d; i += 2) {
      const angle = pos / Math.pow(10000, i / d);
      row[i] = Math.sin(angle);
      row[i + 1] = Math.cos(angle);
    }
    rows.push(row);
  }
  return rows;
}

export function buildInput(ids: number[], withPosition: boolean, E: number[][] = POS_E): {
  tokenRows: number[][];
  positionRows: number[][];
  inputRows: number[][];
} {
  const d = E[0].length;
  const pe = sinusoidal(ids.length, d);
  const tokenRows = ids.map((k) => E[k]);
  const positionRows = pe.map((row) => (withPosition ? row : row.map(() => 0)));
  const inputRows = tokenRows.map((row, i) => row.map((v, j) => v + positionRows[i][j]));
  return {tokenRows, positionRows, inputRows};
}
