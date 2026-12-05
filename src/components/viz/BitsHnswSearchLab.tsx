import {useMemo, useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {LAYERS, POINTS, buildGraph, edges, gridStats, search, type Pt} from './bitsHnswSearchMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 330;
const PANES = [2, 1, 0];
const PW = 200;
const SC = 19;
const PY = 50;
const px = (pane: number, v: number) => 12 + pane * 214 + v * SC;
const py = (v: number) => PY + 190 - v * SC;

export default function BitsHnswSearchLab() {
  const dark = useDarkViz();
  const [m, setM] = useState(2);
  const [allLayers, setAllLayers] = useState(true);
  const [qx, setQx] = useState(5);
  const [qy, setQy] = useState(4);
  const q: Pt = [qx, qy];
  const top = allLayers ? 2 : 0;
  const graph = useMemo(() => buildGraph(m), [m]);
  const res = useMemo(() => search(graph, q, top), [graph, qx, qy, top]);
  const tick = useTicker(res.steps.length, 900);
  const t = Math.min(tick.t, res.steps.length);
  const shown = res.steps.slice(0, t);
  const seenNow = new Set<number>();
  shown.forEach((st) => {
    seenNow.add(st.node);
    st.examined.forEach((v) => seenNow.add(v));
  });
  const last = shown[shown.length - 1];
  const hopsNow = shown.filter((st) => st.moved).length;
  const done = t >= res.steps.length;
  const rows = useMemo(
    () =>
      [1, 2, 3, 4].flatMap((mm) =>
        [2, 0].map((tl) => {
          const g = gridStats(mm, tl);
          return [mm, tl === 2 ? 'all layers' : 'layer 0 only', `${g.exact} of ${g.count}`, g.meanHops.toFixed(2), g.meanComputations.toFixed(2)];
        }),
      ),
    [],
  );
  const g = rows.find((r) => r[0] === m && r[1] === (allLayers ? 'all layers' : 'layer 0 only')) as (string | number)[];
  const status = `${res.hops} hops, ${res.computations} distance computations against 12 for a linear scan; answer node ${res.answer}, true nearest node ${res.truth}; over 100 grid queries this setting is exact ${g[2]}`;
  const change = (fn: () => void) => {
    fn();
    tick.reset();
  };

  return (
    <VizPanel
      title="HNSW: drop through the layers, count the hops"
      hint="Defaults (M 2, all layers, query 5.0 and 4.0) give 3 hops (2, 4, 7), 9 distance computations against 12, answer node 7, which is the true nearest. Over a grid of 100 queries M 2 with all layers is exact 97 times, and starting on layer 0 only drops that to 69."
      legend={[
        {label: 'examined', color: seriesColor(0, dark)},
        {label: 'current node', color: seriesColor(1, dark)},
        {label: 'query', color: seriesColor(3, dark)},
        {label: 'not touched', color: '#868e96'},
      ]}
      table={{columns: ['M', 'start', 'exact answers', 'mean hops', 'mean distance computations'], rows}}
      controls={
        <>
          <label className={s.control}>
            M (links per node)
            <input type="range" min={1} max={4} value={m} aria-label="Links per node M" onChange={(e) => change(() => setM(Number(e.target.value)))} />
            <span className={s.value}>{m}</span>
          </label>
          <label className={s.control}>
            start
            <select className={s.select} value={allLayers ? 'all' : 'flat'} aria-label="Start layer" onChange={(e) => change(() => setAllLayers(e.target.value === 'all'))}>
              <option value="all">top layer, all layers</option>
              <option value="flat">layer 0 only</option>
            </select>
          </label>
          <label className={s.control}>
            query x
            <input type="range" min={0} max={10} step={0.1} value={qx} aria-label="Query x" onChange={(e) => change(() => setQx(Number(e.target.value)))} />
            <span className={s.value}>{qx.toFixed(1)}</span>
          </label>
          <label className={s.control}>
            query y
            <input type="range" min={0} max={10} step={0.1} value={qy} aria-label="Query y" onChange={(e) => change(() => setQy(Number(e.target.value)))} />
            <span className={s.value}>{qy.toFixed(1)}</span>
          </label>
          <PlayBar playing={tick.playing} toggle={tick.toggle} step={tick.step} reset={tick.reset} />
          <span className={s.value} aria-live="polite">
            {status}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`HNSW search after ${t} of ${res.steps.length} steps. ${status}`}>
        {PANES.map((lv, pane) => {
          const used = lv <= top;
          return (
            <g key={lv} opacity={used ? 1 : 0.3}>
              <rect x={px(pane, 0)} y={py(10)} width={PW - 10} height={190} fill="none" stroke="#868e96" />
              <text className={s.dataLabel} x={px(pane, 0)} y={PY - 10}>
                {`layer ${lv}`}
              </text>
              {edges(graph, lv).map(([a, b]) => (
                <line key={`${a}-${b}`} x1={px(pane, POINTS[a][0])} y1={py(POINTS[a][1])} x2={px(pane, POINTS[b][0])} y2={py(POINTS[b][1])} stroke="#868e96" strokeOpacity={0.6} />
              ))}
              {shown
                .filter((st) => st.moved && st.layer === lv)
                .map((st, i) => {
                  const next = res.steps[res.steps.indexOf(st) + 1];
                  return next && next.layer === lv ? (
                    <line key={i} x1={px(pane, POINTS[st.node][0])} y1={py(POINTS[st.node][1])} x2={px(pane, POINTS[next.node][0])} y2={py(POINTS[next.node][1])} stroke={seriesColor(1, dark)} strokeWidth={3} />
                  ) : null;
                })}
              {LAYERS[lv].map((id) => {
                const isCur = last && last.layer === lv && last.node === id;
                return (
                  <g key={id}>
                    <circle cx={px(pane, POINTS[id][0])} cy={py(POINTS[id][1])} r={isCur ? 8 : 5} fill={isCur ? seriesColor(1, dark) : seenNow.has(id) ? seriesColor(0, dark) : '#868e96'} fillOpacity={seenNow.has(id) || isCur ? 0.95 : 0.5} />
                    <text className={s.tick} x={px(pane, POINTS[id][0]) + 7} y={py(POINTS[id][1]) - 6}>
                      {id}
                    </text>
                  </g>
                );
              })}
              <polygon points={`${px(pane, qx)},${py(qy) - 7} ${px(pane, qx) + 6},${py(qy)} ${px(pane, qx)},${py(qy) + 7} ${px(pane, qx) - 6},${py(qy)}`} fill={seriesColor(3, dark)} />
            </g>
          );
        })}
        <text className={s.dataLabel} x={12} y={272}>
          {t === 0 ? 'step 0: the search starts at node 1' : `step ${t}: standing on node ${last.node} in layer ${last.layer}${last.moved ? ', a neighbour is closer, so move' : ', no neighbour is closer, so drop a layer'}`}
        </text>
        <text className={s.tick} x={12} y={292}>
          {`hops so far ${hopsNow}; nodes whose distance was computed ${seenNow.size}; a linear scan computes 12`}
        </text>
        <text className={s.tick} x={12} y={312}>
          {done ? `answer node ${res.answer}; true nearest node ${res.truth}${res.answer === res.truth ? ', the same' : ', different: greedy search got stuck'}` : 'press Play or Step'}
        </text>
      </svg>
    </VizPanel>
  );
}
