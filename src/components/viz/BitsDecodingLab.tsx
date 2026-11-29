import {useEffect, useState} from 'react';

import {decode, drawCounts, METHODS, PROBS, WORDS, type Method} from './bitsDecodingMath';
import {seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const W = 640;
const H = 300;
const LEFT = 36;
const TOP = 24;
const BOTTOM = 64;

export default function BitsDecodingLab() {
  const dark = useDarkViz();
  const [method, setMethod] = useState<Method>('top-k');
  const [k, setK] = useState(3);
  const [p, setP] = useState(0.8);
  const [temperature, setTemperature] = useState(1.0);
  const [draws, setDraws] = useState(0);
  const [playing, setPlaying] = useState(false);

  const d = decode(method, k, p, temperature);
  const order = d.probs.map((_, i) => i).sort((a, b) => d.probs[b] - d.probs[a] || a - b);
  const {counts, last} = drawCounts(d.renorm, draws);

  useEffect(() => {
    if (!playing) return undefined;
    const id = setInterval(() => {
      setDraws((v) => {
        if (v >= 200) {
          setPlaying(false);
          return v;
        }
        return v + 1;
      });
    }, 120);
    return () => clearInterval(id);
  }, [playing]);

  const change = (fn: () => void) => {
    fn();
    setDraws(0);
    setPlaying(false);
  };

  const innerW = W - LEFT - 16;
  const innerH = H - TOP - BOTTOM;
  const bw = innerW / WORDS.length;
  const yMax = Math.max(...d.probs, ...d.renorm) * 1.1;
  const y = (v: number) => TOP + innerH - (v / yMax) * innerH;
  const keptNames = order.filter((i) => d.keep[i]).map((i) => WORDS[i]);
  const status = `${method}, temperature ${temperature.toFixed(1)}: kept ${keptNames.join(', ')} (${(d.mass * 100).toFixed(1)} per cent of the mass); ${draws} draws${last >= 0 ? `, last ${WORDS[last]}` : ''}`;

  return (
    <VizPanel
      title="Decoding: which words may the model pick?"
      hint={`Next word after "The hero opened the chest and found". The logits are the natural log of the probabilities in the table. Defaults (top-k, k = 3, temperature 1.0) keep gold, a, treasure with 0.80 of the mass, renormalised to 0.5000, 0.3125, 0.1875. Top-p 0.80 keeps the same three; top-p 0.90 adds an. Order: temperature, then cut, then renormalise, then sample.`}
      legend={[
        {label: 'probability after temperature', color: seriesColor(0, dark)},
        {label: 'renormalised, kept window', color: seriesColor(1, dark)},
        {label: 'cumulative probability (top-p)', color: seriesColor(2, dark)},
      ]}
      table={{
        columns: ['word', 'original p', 'after temperature', 'kept', 'renormalised', 'cumulative', 'draws'],
        rows: order.map((i) => [WORDS[i], PROBS[i].toFixed(3), d.probs[i].toFixed(4), d.keep[i] ? 'yes' : 'no', d.renorm[i].toFixed(4), d.cumulative[i].toFixed(4), counts[i]]),
      }}
      controls={
        <>
          <label className={s.control}>
            method
            <select className={s.select} value={method} aria-label="Decoding method" onChange={(e) => change(() => setMethod(e.target.value as Method))}>
              {METHODS.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>
          <label className={s.control}>
            k
            <input type="range" min={1} max={8} value={k} aria-label="k for top-k" onChange={(e) => change(() => setK(Number(e.target.value)))} />
            <span className={s.value}>{k}</span>
          </label>
          <label className={s.control}>
            p
            <input type="range" min={0.1} max={1} step={0.05} value={p} aria-label="p for top-p" onChange={(e) => change(() => setP(Number(e.target.value)))} />
            <span className={s.value}>{p.toFixed(2)}</span>
          </label>
          <label className={s.control}>
            temperature
            <input type="range" min={0.2} max={2} step={0.1} value={temperature} aria-label="Temperature" onChange={(e) => change(() => setTemperature(Number(e.target.value)))} />
            <span className={s.value}>{temperature.toFixed(1)}</span>
          </label>
          <button type="button" className={s.button} aria-label={playing ? 'Pause sampling' : 'Sample one word at a time'} onClick={() => setPlaying((v) => !v)}>
            {playing ? 'Pause' : 'Sample'}
          </button>
          <button type="button" className={s.button} aria-label="Draw 1000 samples" onClick={() => { setPlaying(false); setDraws(1000); }}>
            Draw 1000
          </button>
          <button type="button" className={s.button} aria-label="Reset draws" onClick={() => { setPlaying(false); setDraws(0); }}>
            Reset
          </button>
          <span className={s.value} aria-live="polite">
            {status}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Sorted bars of next-word probabilities. ${status}`}>
        <line className={s.axis} x1={LEFT} y1={TOP + innerH} x2={W - 16} y2={TOP + innerH} />
        {order.map((i, pos) => {
          const x = LEFT + pos * bw + bw * 0.12;
          const w = bw * 0.76;
          const kept = d.keep[i];
          const emp = draws > 0 ? counts[i] / draws : 0;
          return (
            <g key={i}>
              {kept && <rect x={LEFT + pos * bw} y={TOP - 6} width={bw} height={innerH + 6} fill={seriesColor(1, dark)} opacity={0.12} />}
              <rect x={x} y={y(d.probs[i])} width={w} height={TOP + innerH - y(d.probs[i])} fill={seriesColor(0, dark)} opacity={kept ? 1 : 0.4} />
              {kept && <rect x={x + w * 0.25} y={y(d.renorm[i])} width={w * 0.5} height={TOP + innerH - y(d.renorm[i])} fill={seriesColor(1, dark)} />}
              <text className={s.tick} x={x + w / 2} y={TOP + innerH + 14} textAnchor="middle">
                {WORDS[i]}
              </text>
              <text className={s.tick} x={x + w / 2} y={y(d.probs[i]) - 4} textAnchor="middle">
                {d.probs[i].toFixed(3)}
              </text>
              <text className={s.tick} x={x + w / 2} y={TOP + innerH + 30} textAnchor="middle">
                {draws > 0 ? `${counts[i]} (${(emp * 100).toFixed(0)}%)` : '-'}
              </text>
            </g>
          );
        })}
        {method === 'top-p' && (
          <polyline
            fill="none"
            stroke={seriesColor(2, dark)}
            strokeWidth={2}
            points={order.map((i, pos) => `${LEFT + pos * bw + bw / 2},${TOP + innerH - d.cumulative[i] * innerH}`).join(' ')}
          />
        )}
        {method === 'top-p' && (
          <g>
            <line x1={LEFT} y1={TOP + innerH - p * innerH} x2={W - 16} y2={TOP + innerH - p * innerH} stroke="#868e96" strokeDasharray="4 4" />
            <text className={s.tick} x={W - 16} y={TOP + innerH - p * innerH - 4} textAnchor="end">
              {`p = ${p.toFixed(2)} (cumulative axis 0 to 1)`}
            </text>
          </g>
        )}
        <text className={s.dataLabel} x={W / 2} y={H - 8} textAnchor="middle">
          {`kept mass ${d.mass.toFixed(4)}   draws ${draws}${last >= 0 ? `   last: ${WORDS[last]}` : ''}`}
        </text>
      </svg>
    </VizPanel>
  );
}
