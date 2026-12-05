import {useState} from 'react';

import {
  SLO_INCIDENTS,
  SLO_WINDOW_DAYS,
  budgetMinutes,
  burnRate,
  consumedMinutes,
  exhaustedOn,
} from './bitsSloMath';
import {PlayBar, useTicker} from './MlsoAnim';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 260;
const LEFT = 56;
const TOP = 16;
const PLOT_H = 190;

export default function BitsSloBudgetLab() {
  const dark = useDarkViz();
  const tick = useTicker(SLO_WINDOW_DAYS, 350);
  const [slo, setSlo] = useState(99.5);
  const [scale, setScale] = useState(1);

  const day = tick.t;
  const budget = budgetMinutes(slo);
  const used = consumedMinutes(day, scale);
  const pct = (used / budget) * 100;
  const burn = burnRate(day, slo, scale);
  const gone = exhaustedOn(slo, scale);
  const maxY = Math.max(budget, consumedMinutes(SLO_WINDOW_DAYS, scale)) * 1.1;
  const x = (d: number) => LEFT + (d / SLO_WINDOW_DAYS) * (W - LEFT - 20);
  const y = (m: number) => TOP + PLOT_H - (m / maxY) * PLOT_H;
  const full = Array.from({length: SLO_WINDOW_DAYS + 1}, (_, d) => `${x(d)},${y(consumedMinutes(d, scale))}`).join(' ');
  const sofar = Array.from({length: day + 1}, (_, d) => `${x(d)},${y(consumedMinutes(d, scale))}`).join(' ');
  const spent = seriesColor(0, dark);
  const limit = seriesColor(1, dark);
  const mark = seriesColor(2, dark);
  const status = used > budget ? 'budget exhausted' : burn > 1 ? 'burning too fast' : 'within budget';

  return (
    <VizPanel
      title="Error budget and burn rate over 30 days"
      hint="Press Play. At 99.5 percent the budget is 216 minutes; the four incidents use 185 minutes by day 30 (85.6 percent, burn rate 0.86). Burn rate peaks at 1.13 on day 19."
      legend={[
        {label: 'minutes of bad time so far', color: spent},
        {label: 'error budget', color: limit},
        {label: 'current day', color: mark},
      ]}
      table={{
        columns: ['day', 'consumed min', 'percent of budget', 'burn rate'],
        rows: [4, 11, 19, 26, 30].map((d) => [
          d,
          consumedMinutes(d, scale).toFixed(0),
          ((consumedMinutes(d, scale) / budget) * 100).toFixed(1),
          burnRate(d, slo, scale).toFixed(2),
        ]),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            day: {day}
            <input type="range" min={0} max={SLO_WINDOW_DAYS} step={1} value={day} aria-label="Day of the 30-day window"
              onChange={(e) => tick.setT(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            SLO percent
            <select className={s.select} value={slo} aria-label="Availability target in percent"
              onChange={(e) => setSlo(Number(e.target.value))}>
              {[99, 99.5, 99.9].map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          </label>
          <label className={s.control}>
            incident length factor
            <select className={s.select} value={scale} aria-label="Multiply every incident length by this factor"
              onChange={(e) => setScale(Number(e.target.value))}>
              {[0.5, 1, 2].map((o) => <option key={o} value={o}>{o}</option>)}
            </select>
          </label>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`Day ${day}: ${used.toFixed(0)} of ${budget.toFixed(1)} budget minutes used, burn rate ${burn.toFixed(2)}, ${status}`}>
        <line x1={LEFT} x2={LEFT} y1={TOP} y2={TOP + PLOT_H} stroke="currentColor" opacity={0.4} />
        <line x1={LEFT} x2={W - 20} y1={TOP + PLOT_H} y2={TOP + PLOT_H} stroke="currentColor" opacity={0.4} />
        <line x1={LEFT} x2={W - 20} y1={y(budget)} y2={y(budget)} stroke={limit} strokeWidth={2} strokeDasharray="6 4" />
        <text x={LEFT - 4} y={y(budget) + 4} fontSize={11} textAnchor="end" fill="currentColor">{budget.toFixed(1)}</text>
        <text x={LEFT - 4} y={TOP + PLOT_H + 4} fontSize={11} textAnchor="end" fill="currentColor">0</text>
        <text x={W - 20} y={TOP + PLOT_H + 18} fontSize={11} textAnchor="end" fill="currentColor">day {SLO_WINDOW_DAYS}</text>
        <polyline points={full} fill="none" stroke={spent} strokeWidth={2} opacity={0.35} />
        <polyline points={sofar} fill="none" stroke={spent} strokeWidth={3} />
        {SLO_INCIDENTS.map(([d, m]) => (
          <g key={d}>
            <line x1={x(d)} x2={x(d)} y1={TOP + PLOT_H} y2={TOP + PLOT_H - 8} stroke={spent} strokeWidth={3} />
            <text x={x(d)} y={TOP + PLOT_H + 32} fontSize={10} textAnchor="middle" fill="currentColor">{`${(m * scale).toFixed(0)} min`}</text>
          </g>
        ))}
        <line x1={x(day)} x2={x(day)} y1={TOP} y2={TOP + PLOT_H} stroke={mark} strokeWidth={2} />
        <text x={LEFT} y={H - 6} fontSize={12} fontFamily="monospace" fill="currentColor">
          {`day ${day}: ${used.toFixed(0)}/${budget.toFixed(1)} min (${pct.toFixed(1)}%), burn ${burn.toFixed(2)}, ${status}${gone ? `, gone on day ${gone}` : ''}`}
        </text>
      </svg>
    </VizPanel>
  );
}
