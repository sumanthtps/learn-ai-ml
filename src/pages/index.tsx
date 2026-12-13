import Link from '@docusaurus/Link';
import Layout from '@theme/Layout';
import {useEffect, useMemo, useState} from 'react';

import {useCourses, useDocsIndex, useSectionCounts, type IndexedDoc} from '@site/src/lib/docsIndex';
import {useLastVisited, useReadDocs, type ReadMap} from '@site/src/lib/progress';
import {useResumeDoc, useStageProgress} from '@site/src/lib/stageProgress';
import {useStudy} from '@site/src/lib/study';

import styles from './index.module.css';

const shelves = [
  {name: 'Foundations', items: [
    {key: 'stats', title: 'Statistics & probability', text: 'Measure uncertainty and make sense of data.'},
    {key: 'ml', title: 'Machine learning', text: 'Fit models, test predictions and explain errors.'},
    {key: 'dnn', title: 'Deep learning', text: 'Build neural networks from the first gradient.'},
  ]},
  {name: 'Practice', items: [
    {key: 'code', title: 'Code tracks', text: 'Work through Python, PyTorch and the data stack.'},
    {key: 'cheatsheets', title: 'Cheatsheets', text: 'Look up a command, formula or library call.'},
    {key: 'interviews', title: 'Interview prep', text: 'Practise explaining engineering decisions.'},
  ]},
  {name: 'Engineering', items: [
    {key: 'research-papers', title: 'Research papers', text: 'Recreate the ideas behind published results.'},
    {key: 'scaler', title: 'Engineering & systems', text: 'Study algorithms and the systems that run them.'},
    {key: 'genai', title: 'Generative AI', text: 'Build applications with language models.'},
  ]},
];

const trim = (permalink: string) => permalink.replace(/\/+$/, '');
const isRead = (read: ReadMap, permalink: string) => Boolean(read[permalink] || read[trim(permalink)]);

function dayKey(time: number) {
  const date = new Date(time);
  return `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}`;
}

function streakOf(read: ReadMap, now: number) {
  const days = new Set(Object.values(read).map(dayKey));
  let streak = 0;
  const cursor = new Date(now);
  if (!days.has(dayKey(cursor.getTime()))) cursor.setDate(cursor.getDate() - 1);
  while (days.has(dayKey(cursor.getTime()))) {
    streak += 1;
    cursor.setDate(cursor.getDate() - 1);
  }
  return streak;
}

function useNow() {
  const [now, setNow] = useState<number | null>(null);
  useEffect(() => setNow(Date.now()), []);
  return now;
}

function GoalRing({done, goal}: {done: number; goal: number}) {
  const circumference = 2 * Math.PI * 27;
  const filled = Math.min(1, goal ? done / goal : 0) * circumference;
  return (
    <svg width="64" height="64" viewBox="0 0 64 64" role="img" aria-label={`${done} of ${goal} chapters today`}>
      <circle cx="32" cy="32" r="27" fill="none" stroke="var(--surface-2)" strokeWidth="7" />
      <circle cx="32" cy="32" r="27" fill="none" stroke="var(--brand-600)" strokeWidth="7" strokeLinecap="round"
        strokeDasharray={`${filled} ${circumference}`} transform="rotate(-90 32 32)" />
    </svg>
  );
}

export default function Home() {
  const docs = useDocsIndex();
  const counts = useSectionCounts();
  const courses = useCourses();
  const read = useReadDocs();
  const last = useLastVisited();
  const study = useStudy();
  const progress = useStageProgress();
  const pathNext = useResumeDoc(progress);
  const now = useNow();

  const byPermalink = useMemo(() => new Map(docs.map((doc) => [trim(doc.permalink), doc])), [docs]);
  const resume = last ? byPermalink.get(trim(last.permalink)) ?? null : null;
  const labs = docs.filter((doc) => doc.formats.includes('lab')).length;
  const projects = docs.filter((doc) => doc.formats.includes('project')).length;

  const today = now ? Object.values(read).filter((at) => dayKey(at) === dayKey(now)).length : 0;
  const streak = now ? streakOf(read, now) : 0;
  const due = now ? study.cards.filter((card) => card.due <= now).length : 0;
  const queued: IndexedDoc | null = study.queue
    .map((path) => byPermalink.get(trim(path)))
    .find((doc): doc is IndexedDoc => Boolean(doc && !isRead(read, doc.permalink) && doc.permalink !== resume?.permalink)) ?? null;
  const suggestion = queued ?? (pathNext && pathNext.permalink !== resume?.permalink ? pathNext : null);

  const daily = docs
    .filter((doc) => doc.dir === 'daily')
    .sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0) || b.permalink.localeCompare(a.permalink))
    .slice(0, 3);

  const courseCards = courses.map((course) => {
    const parts = course.sessions.flatMap((session) => session.lectures[0].parts);
    const done = parts.filter((part) => isRead(read, part.permalink)).length;
    return {course, done, total: parts.length};
  });

  return (
    <Layout title="AI & ML field notes" description="Field notes on machine intelligence: worked examples by hand, code you can run and a lab for every idea that moves.">
      <main className={styles.home}>
        <section className={styles.hero}>
          <div className={styles.copy}>
            <p className={styles.eyebrow}>Field notes on machine intelligence</p>
            <h1>Learn AI the way you read <em>a good book.</em></h1>
            <p className={styles.intro}>
              Worked examples by hand, code you can run, and a lab for every idea that moves. Pick up exactly where you stopped.
            </p>
            <div className={styles.actions}>
              <Link className={styles.primary} to={resume?.permalink ?? pathNext?.permalink ?? '/path'}>
                {resume ? <>Continue: {resume.title}<span> · {resume.minutes} min</span></> : 'Start the learning path'}
              </Link>
              <Link className={styles.secondary} to="/path">Find my starting point</Link>
            </div>
            <nav className={styles.stats} aria-label="Library at a glance">
              <Link to="/explore"><strong>{docs.length}</strong><span>field notes</span></Link>
              <Link to="/explore?format=lab"><strong>{labs}</strong><span>with interactive labs</span></Link>
              <Link to="/explore?format=project"><strong>{projects}</strong><span>project notes</span></Link>
              <Link to="/courses"><strong>{courses.length}</strong><span>courses</span></Link>
            </nav>
          </div>

          <aside className={styles.today} aria-label="Today">
            <div className={styles.todayHead}>
              <h2>Today</h2>
              {now && <span>{new Date(now).toLocaleDateString(undefined, {weekday: 'long', day: 'numeric', month: 'long'})}</span>}
            </div>
            <div className={styles.goal}>
              <GoalRing done={today} goal={study.dailyGoal} />
              <div>
                <strong>{today} of {study.dailyGoal} chapters</strong>
                <span>{streak > 0 ? `${streak}-day reading streak` : 'Finish a chapter to start a streak'}</span>
              </div>
            </div>
            <ol className={styles.plan}>
              <li>
                <Link to={resume?.permalink ?? pathNext?.permalink ?? '/path'}>
                  <span className={styles.step} data-tone="green">1</span>
                  <span><strong>{resume ? `Finish “${resume.title}”` : pathNext ? `Start “${pathNext.title}”` : 'Open the learning path'}</strong>
                    <small>{(resume ?? pathNext) ? `${(resume ?? pathNext)!.minutes} min` : 'Twelve stages, one path'}</small></span>
                </Link>
              </li>
              <li>
                <Link to="/desk">
                  <span className={styles.step} data-tone="warm">2</span>
                  <span><strong>{due ? `Review ${due} recall ${due === 1 ? 'card' : 'cards'}` : 'No cards due'}</strong>
                    <small>{due ? 'On your study desk' : 'Make cards from any chapter'}</small></span>
                </Link>
              </li>
              {suggestion && (
                <li>
                  <Link to={suggestion.permalink}>
                    <span className={styles.step}>3</span>
                    <span><strong>Next: {suggestion.title}</strong>
                      <small>{queued ? 'From your reading queue' : 'Next on your path'} · {suggestion.minutes} min</small></span>
                  </Link>
                </li>
              )}
            </ol>
          </aside>
        </section>

        <section className={styles.band}>
          <div className={styles.sectionHead}>
            <div><p className={styles.eyebrow}>Stay current</p><h2>Keep up with AI</h2></div>
          </div>
          <div className={styles.aiGrid}>
            <Link to="/ai-news" className={styles.aiCard} data-tone="green">
              <span className={styles.aiKicker}>AI updates</span>
              <strong>Fresh papers, models, tools and videos</strong>
              <span>Check public research, model and developer sources on demand, with every summary linked to its source.</span>
              <em>Open AI updates →</em>
            </Link>
            <div className={styles.aiCard}>
              <span className={styles.aiKicker}>Daily notes</span>
              {daily.length > 0 ? (
                <ul className={styles.dailyList}>
                  {daily.map((doc) => (
                    <li key={doc.permalink}>
                      <Link to={doc.permalink}>{doc.title}<span>{doc.minutes} min</span></Link>
                    </li>
                  ))}
                </ul>
              ) : (
                <span>Short notes on what you studied today.</span>
              )}
              <Link to="/docs/category/daily" className={styles.aiMore}>All daily notes →</Link>
            </div>
            <Link to="/llm-roadmap" className={styles.aiCard} data-tone="warm">
              <span className={styles.aiKicker}>Production LLM track</span>
              <strong>From transformers to production LLM systems</strong>
              <span>A seven-month plan with modules, papers, build-alongs, capstones and a progress tracker.</span>
              <em>Open the track →</em>
            </Link>
          </div>
        </section>

        {courseCards.length > 0 && (
          <section className={styles.band}>
            <div className={styles.sectionHead}>
              <div><p className={styles.eyebrow}>Courses</p><h2>Session by session</h2></div>
              <Link to="/courses">All courses →</Link>
            </div>
            <div className={styles.courseGrid}>
              {courseCards.map(({course, done, total}) => (
                <Link key={course.id} to={`/courses?course=${course.id}`} className={styles.course}>
                  <strong>{course.title}</strong>
                  <span>{course.sessions.length} sessions · {done} of {total} parts read</span>
                  <span className={styles.bar}><span style={{width: `${total ? (done / total) * 100 : 0}%`}} /></span>
                </Link>
              ))}
            </div>
          </section>
        )}

        <section className={styles.mapBand}>
          <div className={styles.inner}>
            <div className={styles.sectionHead}>
              <div><p className={styles.eyebrow}>Your map</p><h2>{progress.length} stages, one path</h2></div>
              <Link to="/path">Open the full learning path →</Link>
            </div>
            <ol className={styles.stages}>
              {progress.map(({stage, status, pct}, index) => (
                <li key={stage.id} data-status={status}>
                  <Link to="/path">
                    <span className={styles.stageState}>
                      {status === 'done' ? 'Done' : status === 'active' ? `You are here · ${pct}%` : pct > 0 ? `Started · ${pct}%` : `Stage ${index + 1}`}
                    </span>
                    <strong>{stage.title}</strong>
                    <span className={styles.bar}><span style={{width: `${pct}%`}} /></span>
                  </Link>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section className={styles.band}>
          <div className={styles.sectionHead}>
            <h2>The library, by shelf</h2>
            <Link to="/explore">Search the library →</Link>
          </div>
          <div className={styles.shelves}>
            {shelves.map((shelf) => (
              <div key={shelf.name}>
                <h3 className={styles.shelfName}>{shelf.name}</h3>
                {shelf.items.map((item) => (
                  <Link key={item.key} to={`/explore?topic=${item.key}`} className={styles.shelfItem}>
                    <strong>{item.title}</strong>
                    <span>{item.text} <em>{counts.get(item.key) ?? 0} notes</em></span>
                  </Link>
                ))}
              </div>
            ))}
          </div>
        </section>
      </main>
    </Layout>
  );
}
