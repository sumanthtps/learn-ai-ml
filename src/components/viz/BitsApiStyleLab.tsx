import {useState} from 'react';

import {PlayBar, useTicker} from './MlsoAnim';
import {FIELDS, STYLES, totals, wireCost, type Field, type Style} from './bitsApiStyleMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const X_CLIENT = 110;
const X_SERVER = 530;
const ROW = 44;
const TOP = 36;
const BARS_TOP = TOP + ROW * 3 + 56;
const BAR_X = 190;
const BAR_W = 360;

function arrow(x1: number, x2: number, y: number, color: string, key: string) {
  const dir = x2 > x1 ? 1 : -1;
  return (
    <g key={key}>
      <line x1={x1} y1={y} x2={x2 - dir * 8} y2={y} stroke={color} strokeWidth={2} />
      <polygon points={`${x2},${y} ${x2 - dir * 9},${y - 5} ${x2 - dir * 9},${y + 5}`} fill={color} />
    </g>
  );
}

function wireLabel(style: Style): string {
  if (style === 'rest') return 'HTTP/1.1, JSON text';
  if (style === 'graphql') return 'HTTP/1.1, JSON text';
  return 'HTTP/2, protobuf binary';
}

export default function BitsApiStyleLab() {
  const dark = useDarkViz();
  const [style, setStyle] = useState<Style>('graphql');
  const [wanted, setWanted] = useState<Field[]>(['title', 'author']);
  const [extra, setExtra] = useState(0);
  const [calls, setCalls] = useState(1);
  const [reuse, setReuse] = useState(true);
  const tick = useTicker(3, 900);

  const up = seriesColor(0, dark);
  const down = seriesColor(1, dark);

  const all = STYLES.map((st) => {
    const cost = wireCost(st.id, wanted, extra);
    return {st, cost, sum: totals(cost, calls, reuse)};
  });
  const chosen = all.find((a) => a.st.id === style) ?? all[0];
  const {cost, sum} = chosen;
  const maxTotal = Math.max(...all.map((a) => a.sum.total), 1);
  const scale = BAR_W / maxTotal;
  const height = BARS_TOP + all.length * 34 + 34;

  const toggleField = (f: Field) => {
    setWanted((prev) => {
      if (prev.includes(f)) return prev.length === 1 ? prev : prev.filter((x) => x !== f);
      return [...prev, f];
    });
  };

  const steps = [
    {from: X_CLIENT, to: X_SERVER, title: style === 'grpc-full' || style === 'grpc-slim' ? '1 open HTTP/2 connection (included in the first call)' : '1 open TCP connection (no app bytes)', detail: sum.connections === 1 ? 'one connection for all calls' : `${sum.connections} connections, one per call`},
    {from: X_CLIENT, to: X_SERVER, title: `2 request: ${cost.firstUp} bytes first, ${cost.repeatUp} on a repeat`, detail: wireLabel(style)},
    {from: X_SERVER, to: X_CLIENT, title: `3 response: ${cost.firstDown} bytes first, ${cost.repeatDown} on a repeat`, detail: `${cost.fieldsDelivered} fields sent, ${cost.fieldsWanted} wanted, ${cost.overFetched} over-fetched`},
  ];

  const rows = all.map((a) => [
    a.st.label,
    `${a.cost.firstUp} up, ${a.cost.firstDown} down`,
    `${a.cost.repeatUp} up, ${a.cost.repeatDown} down`,
    a.sum.total,
    a.sum.roundTrips,
    a.cost.overFetched,
  ]);

  return (
    <VizPanel
      title="One book's title and author, over REST, GraphQL and gRPC"
      hint="Press Play to see one call. Change the wanted fields, the extra fields in the record and the number of calls, and compare the four bars."
      legend={[
        {label: 'bytes sent by the client', color: up},
        {label: 'bytes sent by the server', color: down},
      ]}
      table={{columns: ['style', 'first call (bytes)', 'repeat call (bytes)', `total for ${calls} calls`, 'round trips', 'fields over-fetched'], rows}}
      controls={
        <>
          <PlayBar {...tick} />
          <label className={s.control}>
            style
            <select className={s.select} value={style} aria-label="Which API style to animate"
              onChange={(e) => { setStyle(e.target.value as Style); tick.reset(); }}>
              {STYLES.map((st) => (
                <option key={st.id} value={st.id}>{st.label}</option>
              ))}
            </select>
          </label>
          <fieldset className={s.control} aria-label="Fields the client wants" style={{border: 'none', padding: 0, margin: 0, display: 'flex', flexWrap: 'wrap', gap: '0.6rem'}}>
            <legend style={{float: 'left', padding: 0, marginRight: '0.6rem'}}>fields wanted</legend>
            {FIELDS.map((f) => (
              <label key={f}>
                <input type="checkbox" checked={wanted.includes(f)} aria-label={`Want field ${f}`} onChange={() => toggleField(f)} />
                {f}
              </label>
            ))}
          </fieldset>
          <label className={s.control}>
            extra fields in the record: {extra}
            <input type="range" min={0} max={300} step={1} value={extra} aria-label="Extra unneeded fields in the record"
              onChange={(e) => setExtra(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            calls: {calls}
            <input type="range" min={1} max={50} step={1} value={calls} aria-label="Number of identical calls"
              onChange={(e) => setCalls(Number(e.target.value))} />
          </label>
          <label className={s.control}>
            reuse one connection
            <input type="checkbox" checked={reuse} aria-label="Reuse one connection for all calls"
              onChange={(e) => setReuse(e.target.checked)} />
          </label>
          <span className={s.value} aria-live="polite">
            {chosen.st.label}: {sum.total} bytes in {calls} calls · {sum.roundTrips} round trips · {cost.overFetched} fields over-fetched
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${height}`} role="img"
        aria-label={`${chosen.st.label}: first call ${cost.firstUp} bytes up and ${cost.firstDown} bytes down, ${sum.total} bytes in ${calls} calls, ${cost.overFetched} fields over-fetched.`}>
        <text x={X_CLIENT} y={18} textAnchor="middle" fontSize={13} fontWeight={700} fill="currentColor">Client</text>
        <text x={X_SERVER} y={18} textAnchor="middle" fontSize={13} fontWeight={700} fill="currentColor">Server</text>
        <line x1={X_CLIENT} y1={26} x2={X_CLIENT} y2={TOP + ROW * 3 - 8} stroke="currentColor" opacity={0.25} strokeDasharray="4 4" />
        <line x1={X_SERVER} y1={26} x2={X_SERVER} y2={TOP + ROW * 3 - 8} stroke="currentColor" opacity={0.25} strokeDasharray="4 4" />
        {steps.map((st, i) => {
          if (tick.t < i + 1) return null;
          const top = TOP + i * ROW;
          const active = tick.t === i + 1;
          return (
            <g key={st.title} opacity={active ? 1 : 0.7}>
              <text x={(X_CLIENT + X_SERVER) / 2} y={top + 10} textAnchor="middle" fontSize={12} fontWeight={active ? 700 : 400} fill="currentColor">
                {st.title}
              </text>
              {arrow(st.from, st.to, top + 18, i === 2 ? down : up, st.title)}
              <text x={(X_CLIENT + X_SERVER) / 2} y={top + 35} textAnchor="middle" fontSize={11} fontFamily="monospace" fill="currentColor" opacity={0.9}>
                {st.detail}
              </text>
            </g>
          );
        })}
        <text x={8} y={BARS_TOP - 14} fontSize={13} fontWeight={700} fill="currentColor">
          {`Total bytes for ${calls} call${calls === 1 ? '' : 's'}${reuse ? ' on one connection' : ', one connection each'}`}
        </text>
        {all.map((a, i) => {
          const y = BARS_TOP + i * 34;
          const picked = a.st.id === style;
          return (
            <g key={a.st.id}>
              <text x={8} y={y + 15} fontSize={11} fontWeight={picked ? 700 : 400} fill="currentColor">
                {a.st.id === 'rest' ? 'REST' : a.st.id === 'graphql' ? 'GraphQL' : a.st.id === 'grpc-full' ? 'gRPC full message' : 'gRPC wanted fields'}
              </text>
              <rect x={BAR_X} y={y} width={a.sum.totalUp * scale} height={20} rx={3} fill={up} stroke={picked ? 'currentColor' : 'none'} strokeWidth={2} />
              <rect x={BAR_X + a.sum.totalUp * scale} y={y} width={a.sum.totalDown * scale} height={20} rx={3} fill={down} stroke={picked ? 'currentColor' : 'none'} strokeWidth={2} />
              <text x={BAR_X + a.sum.total * scale + 6} y={y + 15} fontSize={12} fontFamily="monospace" fontWeight={700} fill="currentColor">
                {a.sum.total}
              </text>
            </g>
          );
        })}
        <text x={8} y={height - 10} fontSize={12} fontFamily="monospace" fill="currentColor" opacity={0.85}>
          {`HTTP/1.1 text has no header compression; gRPC repeat calls reuse earlier headers`}
        </text>
      </svg>
    </VizPanel>
  );
}
