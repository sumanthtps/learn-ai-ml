import {useEffect, useState} from 'react';
import {useDocsIndex, sectionOf} from '@site/src/lib/docsIndex';
import {useReadDocs} from '@site/src/lib/progress';
import {updateStudy, useStudy} from '@site/src/lib/study';
import ContinueLearning from '@site/src/components/ContinueLearning';
import Link from '@docusaurus/Link';
import FocusTimer from './FocusTimer';

function dayKey(date: Date) {
  return [date.getFullYear(), date.getMonth() + 1, date.getDate()].join('-');
}
export default function Activity() {
  const docs = useDocsIndex();
  const read = useReadDocs();
  const {dailyGoal} = useStudy();
  const [now, setNow] = useState<Date | null>(null);
  useEffect(() => {
    const refresh = () => setNow(new Date());
    refresh();
    const id = window.setInterval(refresh, 60000);
    return () => window.clearInterval(id);
  }, []);
  const days = new Map<string, number>();
  const sections = new Map<string, {label: string; done: number; total: number}>();
  docs.forEach((d) => {
    const section = sectionOf(d);
    const entry = sections.get(section.key) ?? {label: section.label, done: 0, total: 0};
    entry.total++;
    sections.set(section.key, entry);
    if (!read[d.permalink]) return;
    entry.done++;
    const key = dayKey(new Date(read[d.permalink]));
    days.set(key, (days.get(key) ?? 0) + 1);

  });
  const week = Array.from({length: now ? 7 : 0}, (_, i) => {
    const date = new Date(now!);
    date.setDate(date.getDate() - 6 + i);
    return {
      label: date.toLocaleDateString(undefined, {weekday: 'short'}),
      count: days.get(dayKey(date)) ?? 0,
    };
  });
  const today = week.at(-1)?.count ?? 0;
  let streak = 0;
  if (now) {
    const cursor = new Date(now);
    if (!today) cursor.setDate(cursor.getDate() - 1);
    while (days.has(dayKey(cursor))) {
      streak++;
      cursor.setDate(cursor.getDate() - 1);
    }
  }
  return (
    <div className="desk-grid">
      <section className="study-panel">
        <h2>Daily reading goal</h2>
        <label>
          Notes per day{' '}
          <select
            value={dailyGoal}
            onChange={(e) =>
              updateStudy((s) => ({...s, dailyGoal: Number(e.target.value)}))
            }
          >
            {Array.from({length: 20}, (_, i) => (
              <option key={i}>{i + 1}</option>
            ))}
          </select>
        </label>
        <strong>
          {today} of {dailyGoal} completed today
        </strong>
        <br />
        <progress
          aria-label="Daily goal"
          value={Math.min(today, dailyGoal)}
          max={dailyGoal}
        />
        <p>
          {today >= dailyGoal
            ? 'Daily goal reached.'
            : `${dailyGoal - today} more to reach your goal.`}
        </p>
        <h3>Last seven days</h3>
        <div className="desk-week">
          {week.map((d) => (
            <div key={d.label}>
              <span>{d.label}</span>
              <strong>{d.count}</strong>
            </div>
          ))}
        </div>
        <p>
          {week.reduce((n, d) => n + d.count, 0)} notes this week · {streak}-day
          reading streak
        </p>
      </section>
      <FocusTimer />
      <ContinueLearning />
      <section className="study-panel">
        <details><summary>Progress by collection</summary><ul>
          {[...sections].sort((a,b) => b[1].done-a[1].done).map(([key,s]) => <li key={key}><Link to={`/explore?topic=${key}`}>{s.label}</Link> · {s.done}/{s.total}</li>)}
        </ul></details>
      </section>
    </div>
  );
}
