import {PlayBar, useTicker} from './MlsoAnim';
import {systolicPartials} from './mlsoMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 320;
const WEIGHTS = [
  [1, 2, 3],
  [4, 5, 6],
  [7, 8, 9],
];
const X = [1, 2, 3];
const CELL = 86;

export default function MlsoSystolicLab() {
  const dark = useDarkViz();
  const partial = systolicPartials(WEIGHTS, X);
  const tick = useTicker(6, 900);
  const t = tick.t;
  const colIn = seriesColor(0, dark);
  const colSum = seriesColor(1, dark);
  const y = [0, 1, 2].map((j) => partial[2][j]);
  const x0 = 90;
  const y0 = 40;

  return (
    <VizPanel
      title="A 3 by 3 systolic array computing y = W x"
      hint="Weights stay in the cells. Inputs enter from the left, skewed by one cycle per row. A cell fires at cycle row + column, and partial sums flow down."
      legend={[
        {label: 'input x moving right', color: colIn},
        {label: 'partial sum moving down', color: colSum},
      ]}
      table={{
        columns: ['output', 'dot product', 'value'],
        rows: [0, 1, 2].map((j) => [`y${j + 1}`, `${WEIGHTS.map((r, i) => `${r[j]}x${X[i]}`).join(' + ')}`, y[j]]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <span className={s.value} aria-live="polite">
            cycle {t}: {[0, 1, 2].filter((j) => t >= 4 + j).map((j) => `y${j + 1} = ${y[j]}`).join(', ') || 'no output yet'}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Systolic array wavefront">
        {[0, 1, 2].map((i) => (
          <text key={i} className={s.tick} x={x0 - 14} y={y0 + i * CELL + CELL / 2 + 4} textAnchor="end" fill={colIn}>
            x{i + 1}={X[i]} →
          </text>
        ))}
        {[0, 1, 2].map((i) =>
          [0, 1, 2].map((j) => {
            const fired = t >= i + j + 1;
            const active = t === i + j + 1;
            return (
              <g key={`${i}${j}`}>
                <rect x={x0 + j * CELL} y={y0 + i * CELL} width={CELL - 10} height={CELL - 10} rx={8} fill={active ? colSum : 'none'} fillOpacity={active ? 0.35 : 1} stroke={fired ? colSum : colIn} strokeWidth={active ? 3 : 1.5} />
                <text x={x0 + j * CELL + (CELL - 10) / 2} y={y0 + i * CELL + 28} textAnchor="middle" className={s.tick}>
                  w={WEIGHTS[i][j]}
                </text>
                {fired && (
                  <text x={x0 + j * CELL + (CELL - 10) / 2} y={y0 + i * CELL + 52} textAnchor="middle" fill={colSum} fontSize={15}>
                    Σ={partial[i][j]}
                  </text>
                )}
              </g>
            );
          }),
        )}
        {[0, 1, 2].map((j) => (
          <text key={j} x={x0 + j * CELL + (CELL - 10) / 2} y={y0 + 3 * CELL + 12} textAnchor="middle" fill={t >= 4 + j ? colSum : 'currentColor'} fontSize={15} opacity={t >= 4 + j ? 1 : 0.35}>
            y{j + 1} = {y[j]}
          </text>
        ))}
      </svg>
    </VizPanel>
  );
}
