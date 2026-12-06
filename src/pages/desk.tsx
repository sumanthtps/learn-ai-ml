import Link from '@docusaurus/Link';
import {useLocation} from '@docusaurus/router';
import useIsBrowser from '@docusaurus/useIsBrowser';
import Layout from '@theme/Layout';
import {useMemo, useState, useEffect} from 'react';
import {useDocsIndex, type IndexedDoc} from '@site/src/lib/docsIndex';
import {useReadDocs, setRead} from '@site/src/lib/progress';
import {
  downloadFile,
  mergeBackup,
  parseStudy,
  toggleQueue,
  updateStudy,
  useStudy,
  type Card,
} from '@site/src/lib/study';
import {NoteEditor} from '@site/src/components/Study/ChapterTools';
import ChapterPicker from '@site/src/components/Study/ChapterPicker';
import ReadingTime from '@site/src/components/Study/ReadingTime';
import Activity from '@site/src/components/Study/Activity';

type DocMap = Map<string, IndexedDoc>;
function Queue({index}: {index: DocMap}) {
  const {queue} = useStudy();
  const read = useReadDocs();
  const [budget, setBudget] = useState(30);
  const known = queue.flatMap((path) => index.get(path) ?? []);
  let remaining = budget;
  const plan = known.filter((d) => {
    if (read[d.permalink] || d.minutes > remaining) return false;
    remaining -= d.minutes;
    return true;
  });
  function move(path: string, delta: number) {
    updateStudy((s) => {
      const next = [...s.queue];
      const i = next.indexOf(path),
        j = i + delta;
      if (i < 0 || j < 0 || j >= next.length) return s;
      [next[i], next[j]] = [next[j], next[i]];
      return {...s, queue: next};
    });
  }
  return (
    <>
      <section className="study-panel">
        <h2>Reading queue</h2>
        {queue.length ? (
          <ol className="desk-list">
            {queue.map((path, i) => {
              const doc = index.get(path);
              return (
                <li key={path}>
                  <div>
                    {doc ? (
                      <Link to={path}>{doc.title}</Link>
                    ) : (
                      <span>Archived chapter · {path}</span>
                    )}
                    <small>{doc && <ReadingTime doc={doc} />}</small>
                  </div>
                  <div className="study-actions">
                    <button
                      className="study-action"
                      disabled={i === 0}
                      onClick={() => move(path, -1)}
                    >
                      Move up
                    </button>
                    <button
                      className="study-action"
                      disabled={i === queue.length - 1}
                      onClick={() => move(path, 1)}
                    >
                      Move down
                    </button>
                    {doc && (
                      <button
                        className="study-action"
                        aria-pressed={!!read[path]}
                        onClick={() => setRead(path, !read[path])}
                      >
                        {read[path] ? 'Read' : 'Mark read'}
                      </button>
                    )}
                    <button
                      className="study-action"
                      onClick={() => toggleQueue(path)}
                    >
                      Remove
                    </button>
                  </div>
                </li>
              );
            })}
          </ol>
        ) : (
          <p>
            Add a note with the <b>+ Queue</b> button in the library or on a
            chapter.
          </p>
        )}
        <Link to="/explore">Find notes for your queue</Link>
      </section>
      <details className="study-panel">
        <summary>Plan a reading session</summary>
        <label>
          Available time{' '}
          <select
            value={budget}
            onChange={(e) => setBudget(Number(e.target.value))}
          >
            {[10, 20, 30, 45, 60, 90].map((n) => (
              <option key={n} value={n}>
                {n} minutes
              </option>
            ))}
          </select>
        </label>
        {plan.length ? (
          <>
            <p>
              {plan.length} unread{' '}
              {plan.length === 1 ? 'note fits' : 'notes fit'} in about{' '}
              {budget - remaining} minutes, following queue order.
            </p>
            <ol>
              {plan.map((d) => (
                <li key={d.permalink}>
                  <Link to={d.permalink}>{d.title}</Link> · {d.minutes} min
                </li>
              ))}
            </ol>
          </>
        ) : (
          <p>
            No unread queued notes fit this session.{' '}
            <Link to={`/explore?status=unread&minutes=${budget}`}>
              Find a shorter read
            </Link>
            .
          </p>
        )}
      </details>
    </>
  );
}

function Notebook({index}: {index: DocMap}) {
  const {notes} = useStudy();
  const [query, setQuery] = useState('');
  const [editing, setEditing] = useState('');
  const matches = Object.entries(notes).filter(([path, text]) =>
    `${index.get(path)?.title ?? path} ${text}`
      .toLowerCase()
      .includes(query.trim().toLowerCase()),
  );
  const items = matches.map(([path]) => path);
  if (editing && !items.includes(editing)) items.unshift(editing);
  return (
    <section className="study-panel">
      <h2>Chapter notebook</h2>
      <ChapterPicker kind="note" />
      <label>
        Search your notes{' '}
        <input
          type="search"
          value={query}
          onChange={(e) => {
            setEditing('');
            setQuery(e.target.value);
          }}
        />
      </label>
      {items.length ? (
        <>
          <button
            className="study-action"
            disabled={!matches.length}
            onClick={() =>
              downloadFile(
                'chapter-notebook.md',
                matches
                  .map(
                    ([p, t]) =>
                      `## ${index.get(p)?.title ?? p}\n\n${p}\n\n${t}`,
                  )
                  .join('\n\n'),
                'text/markdown',
              )
            }
          >
            Export matching notes
          </button>
          {items.map((path) => (
            <details
              key={path}
              className="desk-entry"
              onFocus={() => setEditing(path)}
              onToggle={(event) => {
                if (!event.currentTarget.open)
                  setEditing((old) => (old === path ? '' : old));
              }}
            >
              <summary>{index.get(path)?.title ?? path}</summary>
              <NoteEditor path={path} />
              {index.has(path) && <Link to={path}>Open chapter</Link>}
            </details>
          ))}
        </>
      ) : (
        <p>
          {query
            ? 'No entries match your search.'
            : 'Write your first note here or open Study tools in a chapter.'}
        </p>
      )}
    </section>
  );
}

function Review({index}: {index: DocMap}) {
  const {cards} = useStudy();
  const [now, setNow] = useState(0);
  const [shown, setShown] = useState('');
  const [all, setAll] = useState(false);
  useEffect(() => {
    setNow(Date.now());
    const id = window.setInterval(() => setNow(Date.now()), 30000);
    return () => window.clearInterval(id);
  }, [cards]);
  const due = cards.filter((c) => c.due <= now).sort((a, b) => a.due - b.due);
  const card = due[0];
  const grade = (done: boolean) => {
    const time = Date.now();
    updateStudy((s) => ({
      ...s,
      cards: s.cards.map((c) => {
        if (c.id !== card.id) return c;
        const interval = done ? Math.min(60, Math.max(1, c.interval * 2)) : 0;
        return {
          ...c,
          interval,
          due: time + (done ? interval * 86400000 : 60000),
        };
      }),
    }));
    setNow(time);
    setShown('');
  };
  const source = (c: Card) =>
    index.has(c.path) && <Link to={c.path}>{index.get(c.path)!.title}</Link>;
  return (
    <section className="study-panel">
      <h2>Recall cards</h2>
      <ChapterPicker kind="card" />
      <p>
        {due.length} due · {cards.length} in your deck
      </p>
      {card ? (
        <div className="desk-review">
          <small>Recall question</small>
          <h3>{card.question}</h3>
          {shown === card.id ? (
            <>
              <p className="desk-answer">{card.answer}</p>
              <div className="study-actions">
                <button className="study-action" onClick={() => grade(false)}>
                  Again in 1 minute
                </button>
                <button className="study-action" onClick={() => grade(true)}>
                  Remembered
                </button>
              </div>
            </>
          ) : (
            <button className="study-action" onClick={() => setShown(card.id)}>
              Reveal answer
            </button>
          )}
          <p>From {source(card) || 'an archived chapter'}</p>
        </div>
      ) : (
        <p>
          {cards.length
            ? 'Review complete. Your next card is due ' +
              new Date(Math.min(...cards.map((c) => c.due))).toLocaleString() +
              '.'
            : 'Make a card here or save one while reading a chapter.'}
        </p>
      )}
      {!!cards.length && (
        <>
          <button
            className="study-action"
            aria-expanded={all}
            onClick={() => setAll(!all)}
          >
            Manage deck
          </button>
          {all && (
            <ul className="desk-list">
              {cards.map((c) => (
                <li key={c.id}>
                  <div>
                    <b>{c.question}</b>
                    <small>{source(c)}</small>
                  </div>
                  <button
                    className="study-action"
                    onClick={() => {
                      if (window.confirm('Delete this recall card?'))
                        updateStudy((s) => ({
                          ...s,
                          cards: s.cards.filter((item) => item.id !== c.id),
                        }));
                    }}
                  >
                    Delete card
                  </button>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </section>
  );
}

function Backup() {
  const study = useStudy();
  const [message, setMessage] = useState('');
  return (
    <section className="study-panel">
      <h2>Back up your desk</h2>
      <p>
        Take your reading queue, chapter notes, recall cards and goal to another
        browser. Import merges saved work and keeps existing notes if a chapter
        appears twice.
      </p>
      <button
        className="study-action"
        onClick={() =>
          downloadFile(
            'study-desk.json',
            JSON.stringify(study, null, 2),
            'application/json',
          )
        }
      >
        Download backup
      </button>
      <label>
        Import a desk backup{' '}
        <input
          type="file"
          accept=".json,application/json"
          onChange={async (e) => {
            const file = e.target.files?.[0];
            e.target.value = '';
            if (!file) return;
            try {
              const imported = parseStudy(JSON.parse(await file.text()));
              updateStudy((s) => ({
                ...mergeBackup(s, imported),
                dailyGoal: imported.dailyGoal,
              }));
              setMessage('Backup merged into this desk.');
            } catch {
              setMessage('Import failed. Choose a valid Study desk JSON file.');
            }
          }}
        />
      </label>
      <p role="status">{message}</p>
    </section>
  );
}

const tabs = {
  queue: 'Reading queue',
  notebook: 'Notebook',
  review: 'Recall cards',
  activity: 'Activity & timer',
  backup: 'Backup',
};
export default function Desk() {
  const docs = useDocsIndex();
  const index = useMemo(
    () => new Map(docs.map((d) => [d.permalink, d])),
    [docs],
  );
  const study = useStudy();
  const counts: Record<string, number> = {
    queue: study.queue.length,
    notebook: Object.keys(study.notes).length,
    review: study.cards.length,
  };
  const {search} = useLocation();
  const tab =
    new URLSearchParams(useIsBrowser() ? search : '').get('tab') || 'queue';
  const active = Object.hasOwn(tabs, tab) ? tab : 'queue';
  return (
    <Layout
      title="Study desk"
      description="Your reading queue, chapter notebook, recall deck and study activity."
    >
      <main className="study-page">
        <header className="study-heading">
          <div>
            <h1>Study desk</h1>
            <p>Your reading and practice, saved in this browser.</p>
          </div>
          <Link className="study-action" to="/explore">
            Explore the library
          </Link>
        </header>
        <div className="desk-layout">
          <nav className="desk-tabs" aria-label="Study desk sections">
            {Object.entries(tabs).map(([key, label]) => (
              <Link
                key={key}
                to={`/desk?tab=${key}`}
                aria-current={active === key ? 'page' : undefined}
              >
                {label}
                {key in counts && (
                  <small aria-hidden="true">{counts[key]}</small>
                )}
              </Link>
            ))}
          </nav>
          <div className="desk-content">
            {active === 'queue' && <Queue index={index} />}{' '}
            {active === 'notebook' && <Notebook index={index} />}{' '}
            {active === 'review' && <Review index={index} />}{' '}
            {active === 'activity' && <Activity />}{' '}
            {active === 'backup' && <Backup />}
          </div>
        </div>
      </main>
    </Layout>
  );
}
