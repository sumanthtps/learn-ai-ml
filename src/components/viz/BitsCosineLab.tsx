import {useState} from 'react';

import {
  BITS_ONE_HOT_VOCAB,
  PARTNER_LABELS,
  type Partner,
  compare,
  vectorsFor,
} from './bitsCosineMath';
import {DIVERGING, seriesColor} from './palette';
import VizPanel, {useDarkViz, vizStyles as s} from './VizPanel';

const PARTNERS: Partner[] = ['queen', 'banana', 'triple', 'negative'];
const W = 640;
const H = 300;
const OX = 320;
const OY = 200;
const R = 150;
const BAR_X0 = 80;
const BAR_X1 = 560;
const BAR_Y = 262;

type Choice = Partner | 'custom';
type Rep = 'dense' | 'onehot';

const fmt = (v: number) => v.toFixed(3);
const vecText = (v: number[]) => `[${v.map((x) => Number(x.toFixed(2))).join(', ')}]`;

export default function BitsCosineLab() {
  const dark = useDarkViz();
  const [rep, setRep] = useState<Rep>('dense');
  const [choice, setChoice] = useState<Choice>('queen');
  const [customAngle, setCustomAngle] = useState(45);

  const picked = choice === 'custom' ? null : compare(vectorsFor(choice, rep).a, vectorsFor(choice, rep).b);
  const vectors = choice === 'custom' ? null : vectorsFor(choice, rep);
  const angle = picked ? picked.angle : customAngle;
  const cos = picked ? picked.cosine : Math.cos((customAngle * Math.PI) / 180);

  const rad = (angle * Math.PI) / 180;
  const bx = OX + R * Math.cos(rad);
  const by = OY - R * Math.sin(rad);
  const arcR = 46;
  const ax2 = OX + arcR * Math.cos(rad);
  const ay2 = OY - arcR * Math.sin(rad);
  const barX = BAR_X0 + ((cos + 1) / 2) * (BAR_X1 - BAR_X0);

  const colA = seriesColor(0, dark);
  const colB = seriesColor(1, dark);
  const ink = dark ? DIVERGING.dark.mid : DIVERGING.light.mid;
  const cosColor = cos >= 0 ? (dark ? DIVERGING.dark.positive : DIVERGING.light.positive)
    : (dark ? DIVERGING.dark.negative : DIVERGING.light.negative);
  const bName = choice === 'custom' ? `b at ${angle.toFixed(1)}°` : PARTNER_LABELS[choice];

  const rows = PARTNERS.map((p) => {
    const v = vectorsFor(p, rep);
    const r = compare(v.a, v.b);
    return [`king vs ${PARTNER_LABELS[p]}`, vecText(v.b), fmt(r.dot), fmt(r.normA), fmt(r.normB), fmt(r.cosine), r.angle.toFixed(1)];
  });

  return (
    <VizPanel
      title="Cosine similarity is the angle between two vectors"
      hint="Pick a word to compare with king, or drag the angle yourself. Length never changes the score; only direction does. Switch to one-hot and every pair of different words sits at 90 degrees."
      legend={[
        {label: 'king (vector a)', color: colA},
        {label: bName + ' (vector b)', color: colB},
      ]}
      table={{columns: ['pair', 'b', 'a . b', '|a|', '|b|', 'cosine', 'angle (degrees)'], rows}}
      controls={
        <>
          <label className={s.control}>
            representation
            <select className={s.select} value={rep} aria-label="Vector representation"
              onChange={(e) => setRep(e.target.value as Rep)}>
              <option value="dense">dense embedding (royal, person, fruit)</option>
              <option value="onehot">one-hot over [{BITS_ONE_HOT_VOCAB.join(', ')}]</option>
            </select>
          </label>
          <label className={s.control}>
            compare king with
            <select className={s.select} value={choice} aria-label="Word to compare with king"
              onChange={(e) => setChoice(e.target.value as Choice)}>
              {PARTNERS.map((p) => (
                <option key={p} value={p}>{PARTNER_LABELS[p]}</option>
              ))}
              <option value="custom">custom angle</option>
            </select>
          </label>
          <label className={s.control}>
            angle between a and b: {angle.toFixed(1)}°
            <input type="range" min={0} max={180} step={0.5} value={Number(angle.toFixed(1))}
              aria-label="Angle between the two vectors in degrees"
              onChange={(e) => {
                setCustomAngle(Number(e.target.value));
                setChoice('custom');
              }} />
          </label>
          <span className={s.value} aria-live="polite">
            cosine = {fmt(cos)}
            {picked ? ` = ${fmt(picked.dot)} / (${fmt(picked.normA)} x ${fmt(picked.normB)})` : ' = cos(angle)'}
          </span>
        </>
      }>
      <svg className={s.svg} viewBox={`0 0 ${W} ${H}`} role="img"
        aria-label={`Vector a is king. Vector b is ${bName}. The angle between them is ${angle.toFixed(1)} degrees and the cosine similarity is ${fmt(cos)}.`}>
        <line x1={OX - R - 20} y1={OY} x2={OX + R + 20} y2={OY} stroke={ink} strokeDasharray="4 4" />
        <path d={`M ${OX + arcR} ${OY} A ${arcR} ${arcR} 0 0 0 ${ax2.toFixed(1)} ${ay2.toFixed(1)}`}
          fill="none" stroke={cosColor} strokeWidth={3} />
        <line x1={OX} y1={OY} x2={OX + R} y2={OY} stroke={colA} strokeWidth={5} strokeLinecap="round" />
        <line x1={OX} y1={OY} x2={bx} y2={by} stroke={colB} strokeWidth={5} strokeLinecap="round" />
        <circle cx={OX} cy={OY} r={5} fill={ink} />
        <text className={s.dataLabel} x={OX + R + 8} y={OY - 8} fill={colA}>king</text>
        <text className={s.dataLabel} x={bx + (angle > 90 ? -8 : 8)} y={by - 8}
          textAnchor={angle > 90 ? 'end' : 'start'} fill={colB}>{bName}</text>
        <text className={s.dataLabel} x={20} y={28}>angle {angle.toFixed(1)}°</text>
        <text className={s.dataLabel} x={20} y={50} fill={cosColor}>cosine {fmt(cos)}</text>
        {vectors && (
          <>
            <text className={s.axisLabel} x={W - 20} y={28} textAnchor="end">a = {vecText(vectors.a)}</text>
            <text className={s.axisLabel} x={W - 20} y={48} textAnchor="end">b = {vecText(vectors.b)}</text>
          </>
        )}
        <text className={s.axisLabel} x={OX} y={OY + 24} textAnchor="middle">
          both arrows drawn at the same length: only the direction is compared
        </text>
        <line x1={BAR_X0} y1={BAR_Y} x2={BAR_X1} y2={BAR_Y} stroke={ink} strokeWidth={6} strokeLinecap="round" />
        <circle cx={barX} cy={BAR_Y} r={8} fill={cosColor} />
        <text className={s.tick} x={BAR_X0} y={BAR_Y + 26} textAnchor="middle">-1 opposite</text>
        <text className={s.tick} x={(BAR_X0 + BAR_X1) / 2} y={BAR_Y + 26} textAnchor="middle">0 unrelated</text>
        <text className={s.tick} x={BAR_X1} y={BAR_Y + 26} textAnchor="middle">1 same direction</text>
      </svg>
    </VizPanel>
  );
}
