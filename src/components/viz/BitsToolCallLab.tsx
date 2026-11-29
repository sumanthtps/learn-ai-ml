import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {TOOL_CASES, emi, formatRupees, parallelMs, sequentialMs, validateCall} from './bitsToolCallMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const X_APP = 150;
const X_MODEL = 540;
const ROW = 54;
const TOP = 40;
const TIMING_TOP = TOP + ROW * 5 + 46;
const BAR_X = 130;
const BAR_W = 440;
const OK = '#2e8b57';
const BAD = '#c0392b';

function arrow(x1: number, x2: number, y: number, color: string, key: string) {
  const dir = x2 > x1 ? 1 : -1;
  return (
    <g key={key}>
      <line x1={x1} y1={y} x2={x2 - dir * 8} y2={y} stroke={color} strokeWidth={2} />
      <polygon points={`${x2},${y} ${x2 - dir * 9},${y - 5} ${x2 - dir * 9},${y + 5}`} fill={color} />
    </g>
  );
}

export default function BitsToolCallLab() {
  const dark = useDarkViz();
  const [caseIndex, setCaseIndex] = useState(0);
  const [calendarMs, setCalendarMs] = useState(500);
  const [weatherMs, setWeatherMs] = useState(800);
  const [dependent, setDependent] = useState(false);
  const tick = useTicker(5, 900);

  const chosen = TOOL_CASES[caseIndex];
  const check = validateCall(chosen.tool, chosen.args);
  const argsText = JSON.stringify(chosen.args);
  const result = check.ok
    ? emi(chosen.args.principal as number, chosen.args.annual_rate as number, chosen.args.years as number)
    : 0;
  const runs = check.ok && tick.t >= 3 ? 1 : 0;
  const base = seriesColor(0, dark);
  const second = seriesColor(1, dark);
  const verdict = check.ok ? OK : BAD;

  const sequential = sequentialMs([calendarMs, weatherMs]);
  const parallel = dependent ? sequential : parallelMs([calendarMs, weatherMs]);
  const scale = BAR_W / Math.max(sequential, 1);
  const height = TIMING_TOP + 150;

  const steps = [
    {from: X_APP, to: X_MODEL, title: '1 prompt + tool declarations', detail: 'user: "EMI for 40 lakh at 8.5% for 20 years?"  tools: calculate_emi'},
    {from: X_MODEL, to: X_APP, title: '2 model writes a request', detail: `${chosen.tool}(${argsText})`},
    {from: X_APP, to: X_APP, title: check.ok ? '3 validate, then run' : '3 validate: rejected, nothing runs', detail: check.ok ? `ok, calculate_emi ran, emi ${formatRupees(result)}` : check.message},
    {from: X_APP, to: X_MODEL, title: check.ok ? '4 result goes back' : '4 error goes back', detail: check.ok ? `{"emi": ${result}}` : `{"error": "${check.message}"}`},
    {from: X_MODEL, to: X_APP, title: check.ok ? '5 model writes the answer' : '5 model reads the error', detail: check.ok ? `Your EMI is Rs ${formatRupees(result)} a month.` : 'it can retry with fixed arguments (a new round trip)'},
  ];

  const rows = [
    ...TOOL_CASES.map((c) => {
      const v = validateCall(c.tool, c.args);
      return [c.label, v.ok ? 'accepted, runs 1' : 'rejected, runs 0', v.message];
    }),
    ['calendar then weather', `${sequential} ms`, 'one after another'],
    ['calendar with weather', `${parallel} ms`, dependent ? 'dependent, cannot overlap' : 'independent, overlapped'],
  ];

  return (
    <VizPanel
      title="One function call, step by step, and the time it takes"
      hint="Press Play to walk the five steps. Pick a case: a bad request is stopped at step 3 and the function never runs."
      legend={[
        {label: 'calendar tool', color: base},
        {label: 'weather tool', color: second},
        {label: 'accepted', color: OK},
        {label: 'rejected', color: BAD},
      ]}
      table={{columns: ['item', 'result', 'detail'], rows}}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            request
            <select className={s.select} value={caseIndex} aria-label="Which request the model writes"
              onChange={(e) => { setCaseIndex(Number(e.target.value)); tick.reset(); }}>
              {TOOL_CASES.map((c, i) => (
                <option key={c.id} value={i}>{c.label}</option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            calendar tool: {calendarMs} ms
            <input type="range" min={100} max={1500} step={50} value={calendarMs} aria-label="Calendar tool time in milliseconds"
              onChange={(e) => setCalendarMs(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            weather tool: {weatherMs} ms
            <input type="range" min={100} max={1500} step={50} value={weatherMs} aria-label="Weather tool time in milliseconds"
              onChange={(e) => setWeatherMs(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            second tool needs the first tool's output
            <input type="checkbox" checked={dependent} aria-label="Second tool depends on the first"
              onChange={(e) => setDependent(e.target.checked)} />
          </label>
          <span className={s.value} aria-live="polite">
            step {tick.t} of 5 · calculate_emi ran {runs} times · sequential {sequential} ms · parallel {parallel} ms
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`${chosen.label}: ${check.ok ? 'accepted and run once' : 'rejected, function not run'}. Sequential ${sequential} milliseconds, parallel ${parallel} milliseconds.`}>
        <text x={X_APP} y={18} textAnchor="middle" fontSize={13} fontWeight={700} fill="currentColor">Application (runs the code)</text>
        <text x={X_MODEL} y={18} textAnchor="middle" fontSize={13} fontWeight={700} fill="currentColor">Model (writes text)</text>
        <line x1={X_APP} y1={26} x2={X_APP} y2={TOP + ROW * 5 - 6} stroke="currentColor" opacity={0.25} strokeDasharray="4 4" />
        <line x1={X_MODEL} y1={26} x2={X_MODEL} y2={TOP + ROW * 5 - 6} stroke="currentColor" opacity={0.25} strokeDasharray="4 4" />
        {steps.map((st, i) => {
          if (tick.t < i + 1) return null;
          const top = TOP + i * ROW;
          const active = tick.t === i + 1;
          const color = i >= 2 && !check.ok ? BAD : i === 2 ? OK : base;
          const mid = (st.from + st.to) / 2;
          return (
            <g key={st.title} opacity={active ? 1 : 0.7}>
              <text x={st.from === st.to ? X_APP : mid} y={st.from === st.to ? top + 19 : top + 12} textAnchor="middle" fontSize={12} fontWeight={active ? 700 : 400} fill="currentColor">
                {st.title}
              </text>
              {st.from === st.to ? (
                <rect x={X_APP - 130} y={top + 4} width={260} height={22} rx={4} fill="none" stroke={verdict} strokeWidth={2} />
              ) : (
                arrow(st.from, st.to, top + 20, color, st.title)
              )}
              <text x={8} y={top + 40} fontSize={11} fontFamily="monospace" fill="currentColor" opacity={0.9}>
                {st.detail.length > 92 ? `${st.detail.slice(0, 89)}...` : st.detail}
              </text>
            </g>
          );
        })}
        <text x={8} y={TIMING_TOP - 20} fontSize={13} fontWeight={700} fill="currentColor">Two tools in one turn (calendar, weather)</text>
        {[
          {label: 'one after another', calendar: 0, weather: calendarMs, total: sequential},
          {label: dependent ? 'together (blocked)' : 'together', calendar: 0, weather: dependent ? calendarMs : 0, total: parallel},
        ].map((row, i) => {
          const y = TIMING_TOP + i * 52;
          return (
            <g key={row.label}>
              <text x={8} y={y + 20} fontSize={12} fill="currentColor">{row.label}</text>
              <rect x={BAR_X + row.calendar * scale} y={y} width={calendarMs * scale} height={18} rx={3} fill={base} />
              <rect x={BAR_X + row.weather * scale} y={y + 22} width={weatherMs * scale} height={18} rx={3} fill={second} />
              <text x={BAR_X + row.total * scale + 6} y={y + 32} fontSize={12} fontFamily="monospace" fill="currentColor" fontWeight={700}>
                {row.total} ms
              </text>
            </g>
          );
        })}
        <text x={8} y={height - 10} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {`saved by overlapping: ${sequential - parallel} ms`}
        </text>
      </svg>
    </VizPanel>
  );
}
