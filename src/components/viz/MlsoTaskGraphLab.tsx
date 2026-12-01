import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {
  GRAPH_EDGES,
  GRAPH_TASKS,
  MAX_WORKERS,
  criticalChain,
  criticalPath,
  makespanOf,
  simulate,
  stateAt,
  summary,
  totalWork,
} from './mlsoTaskGraphMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const COL_X = [70, 210, 350, 490];
const ROW_Y = 52;
const GRAPH_TOP = 34;
const NODE_R = 22;
const GANTT_TOP = 262;
const GANTT_LEFT = 70;
const GANTT_ROW = 28;
const MAX_TIME = 18;
const SCALE = (W - GANTT_LEFT - 24) / MAX_TIME;

function pos(id: string): {x: number; y: number} {
  const t = GRAPH_TASKS.find((g) => g.id === id)!;
  return {x: COL_X[t.col], y: GRAPH_TOP + t.row * ROW_Y + NODE_R};
}

export default function MlsoTaskGraphLab() {
  const dark = useDarkViz();
  const [workers, setWorkers] = useState(2);
  const run = simulate(workers);
  const span = makespanOf(run);
  const tick = useTicker(span, 800);
  const t = tick.t;
  const work = totalWork();
  const cp = criticalPath();
  const chain = criticalChain();
  const H = GANTT_TOP + workers * GANTT_ROW + 40;
  const inkColor = dark ? '#e8eaed' : '#1f2328';
  const edgeColor = dark ? '#848c99' : '#9aa0a6';
  const busy = GRAPH_TASKS.filter((g) => stateAt(run, g.id, t) === 'running').length;

  return (
    <VizPanel
      title="A task graph on a pool of workers"
      hint="Eight tasks with their costs. Press Play: the scheduler starts every ready task on a free worker, one time unit per step. Then change the worker count."
      legend={[
        {label: 'waiting: a dependency is not finished', color: edgeColor},
        {label: 'ready: dashed ring, can start now', color: inkColor},
        ...Array.from({length: workers}, (_, w) => ({label: `worker ${w + 1}`, color: seriesColor(w, dark)})),
      ]}
      table={{
        columns: ['workers', 'makespan', 'speedup', 'efficiency'],
        rows: Array.from({length: MAX_WORKERS}, (_, i) => {
          const r = summary(i + 1);
          return [i + 1, r.makespan, r.speedup.toFixed(3), r.efficiency.toFixed(3)];
        }),
      }}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            workers
            <input
              type="range"
              min={1}
              max={MAX_WORKERS}
              value={workers}
              aria-label="Number of workers"
              onChange={(e) => {
                setWorkers(Number(e.target.value));
                tick.reset();
              }}
            />
            <span className={s.value}>{workers}</span>
          </label>
          <span className={s.value} aria-live="polite">
            time {t} of {span} · running {busy} · work {work} · critical path {cp} ({chain.join('-')}) · makespan {span} · speedup {(work / span).toFixed(2)} of at most {(work / cp).toFixed(2)} · efficiency {(work / span / workers).toFixed(2)}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Eight tasks on ${workers} workers finish in ${span} time units; critical path ${cp}`}>
        <defs>
          <marker id="tgArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill={edgeColor} />
          </marker>
        </defs>
        {GRAPH_EDGES.map(([from, to]) => {
          const a = pos(from);
          const b = pos(to);
          const dx = b.x - a.x;
          const dy = b.y - a.y;
          const len = Math.hypot(dx, dy);
          return (
            <line
              key={`${from}${to}`}
              x1={a.x + (dx / len) * NODE_R}
              y1={a.y + (dy / len) * NODE_R}
              x2={b.x - (dx / len) * (NODE_R + 4)}
              y2={b.y - (dy / len) * (NODE_R + 4)}
              stroke={edgeColor}
              strokeWidth={1.5}
              markerEnd="url(#tgArrow)"
            />
          );
        })}
        {GRAPH_TASKS.map((g) => {
          const p = pos(g.id);
          const st = stateAt(run, g.id, t);
          const color = seriesColor(run.owner[g.id], dark);
          const fill = st === 'running' ? color : st === 'done' ? color : 'none';
          const stroke = st === 'ready' ? inkColor : st === 'waiting' ? edgeColor : color;
          return (
            <g key={g.id}>
              <circle cx={p.x} cy={p.y} r={NODE_R} fill={fill} fillOpacity={st === 'done' ? 0.45 : 1} stroke={stroke} strokeWidth={st === 'ready' ? 3 : 2} strokeDasharray={st === 'ready' ? '5 3' : undefined} />
              <text x={p.x} y={p.y - 2} textAnchor="middle" fontSize={14} fontWeight={700} fill={st === 'running' ? '#fff' : inkColor}>
                {g.id}
              </text>
              <text x={p.x} y={p.y + 12} textAnchor="middle" fontSize={10} fill={st === 'running' ? '#fff' : inkColor}>
                cost {g.cost}
              </text>
            </g>
          );
        })}
        {Array.from({length: workers}, (_, w) => (
          <text key={w} className={s.tick} x={GANTT_LEFT - 8} y={GANTT_TOP + w * GANTT_ROW + 18} textAnchor="end">
            worker {w + 1}
          </text>
        ))}
        {Array.from({length: MAX_TIME / 2 + 1}, (_, i) => i * 2).map((h) => (
          <g key={h}>
            <line x1={GANTT_LEFT + h * SCALE} y1={GANTT_TOP - 6} x2={GANTT_LEFT + h * SCALE} y2={GANTT_TOP + workers * GANTT_ROW} className={s.grid} />
            <text className={s.tick} x={GANTT_LEFT + h * SCALE} y={GANTT_TOP + workers * GANTT_ROW + 14} textAnchor="middle">
              {h}
            </text>
          </g>
        ))}
        {GRAPH_TASKS.filter((g) => g.id in run.start && run.start[g.id] < t).map((g) => {
          const shownEnd = Math.min(run.end[g.id], t);
          return (
            <g key={g.id}>
              <rect
                x={GANTT_LEFT + run.start[g.id] * SCALE + 1}
                y={GANTT_TOP + run.owner[g.id] * GANTT_ROW}
                width={(shownEnd - run.start[g.id]) * SCALE - 2}
                height={GANTT_ROW - 6}
                rx={4}
                fill={seriesColor(run.owner[g.id], dark)}
              />
              <text x={GANTT_LEFT + run.start[g.id] * SCALE + 8} y={GANTT_TOP + run.owner[g.id] * GANTT_ROW + 16} fontSize={12} fill="#fff">
                {g.id}
              </text>
            </g>
          );
        })}
        <line x1={GANTT_LEFT + cp * SCALE} y1={GANTT_TOP - 6} x2={GANTT_LEFT + cp * SCALE} y2={GANTT_TOP + workers * GANTT_ROW} stroke={seriesColor(1, dark)} strokeWidth={2} strokeDasharray="5 4" />
        <text className={s.axisLabel} x={GANTT_LEFT + cp * SCALE + 4} y={GANTT_TOP - 10}>
          critical path {cp}
        </text>
        <line x1={GANTT_LEFT + t * SCALE} y1={GANTT_TOP - 6} x2={GANTT_LEFT + t * SCALE} y2={GANTT_TOP + workers * GANTT_ROW} stroke={inkColor} strokeWidth={1.5} />
      </svg>
    </VizPanel>
  );
}
