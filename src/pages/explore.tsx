import Link from '@docusaurus/Link';
import {useHistory, useLocation} from '@docusaurus/router';
import useIsBrowser from '@docusaurus/useIsBrowser';
import Layout from '@theme/Layout';
import {useMemo, useRef, useState} from 'react';
import {STAGES} from '@site/src/data/learningPath';
import {SECTIONS, sectionOf, useDocsIndex} from '@site/src/lib/docsIndex';
import {setRead, useReadDocs} from '@site/src/lib/progress';
import {useStudy} from '@site/src/lib/study';
import {
  FORMATS,
  normalise,
  orderNotes,
  searchWords,
} from '@site/src/lib/catalogue';
import ReadingTime from '@site/src/components/Study/ReadingTime';
import QueueButton from '@site/src/components/Study/QueueButton';
import styles from './explore.module.css';

const sorts = {
  order: 'Course order',
  title: 'A to Z',
  reverse: 'Z to A',
  shortest: 'Shortest first',
  updated: 'Recently updated',
};
const statuses = {
  all: 'All notes',
  unread: 'Unread',
  read: 'Completed',
  queued: 'In reading queue',
  annotated: 'With my notes',
};
const budgets = {
  '': 'Any length',
  '5': 'Up to 5 minutes',
  '10': 'Up to 10 minutes',
  '15': 'Up to 15 minutes',
  '20': 'Up to 20 minutes',
  '30': 'Up to 30 minutes',
  '45': 'Up to 45 minutes',
  '60': 'Up to 60 minutes',
  '90': 'Up to 90 minutes',
};
function Choice({
  label,
  value,
  options,
  change,
}: {
  label: string;
  value: string;
  options: Record<string, string>;
  change: (value: string) => void;
}) {
  return (
    <label className={styles.choice}>
      {label}
      <select
        aria-label={label}
        value={value}
        onChange={(e) => change(e.target.value)}
      >
        {Object.entries(options).map(([k, v]) => (
          <option key={k} value={k}>
            {v}
          </option>
        ))}
      </select>
    </label>
  );
}

export default function Explore() {
  const docs = useDocsIndex();
  const read = useReadDocs();
  const study = useStudy();
  const history = useHistory();
  const location = useLocation();
  const params = new URLSearchParams(useIsBrowser() ? location.search : '');
  const get = (key: string, fallback = '') => params.get(key) || fallback;
  const query = get('q'),
    tag = get('tag');
  const known = (
    key: string,
    options: Record<string, unknown>,
    fallback = '',
  ) => (Object.hasOwn(options, get(key)) ? get(key) : fallback);
  const format = known('format', FORMATS);
  const budget = known('minutes', budgets);
  const status = known('status', statuses, 'all');
  const compact = get('view') === 'compact';
  const [share, setShare] = useState('');
  const [expanded, setExpanded] = useState(false);
  const resultHead = useRef<HTMLHeadingElement>(null);
  const searchRef = useRef<HTMLInputElement>(null);
  const update = (key: string, value: string, replace = false) => {
    const next = new URLSearchParams(location.search);
    if (value) next.set(key, value);
    else next.delete(key);
    if (key !== 'page') next.delete('page');
    history[replace ? 'replace' : 'push']({
      pathname: location.pathname,
      search: next.toString(),
    });
    setShare('');
  };
  const rows = useMemo(
    () =>
      docs.map((doc) => {
        const section = sectionOf(doc);
        return {
          doc,
          section,
          haystack: normalise(
            [
              doc.title,
              doc.description,
              ...doc.tags,
              section.label,
              doc.dir,
            ].join(' '),
          ),
        };
      }),
    [docs],
  );

  const topics = useMemo(() => {
    const counts = new Map<string, number>();
    rows.forEach(({section}) =>
      counts.set(section.key, (counts.get(section.key) ?? 0) + 1),
    );
    return Object.fromEntries(
      SECTIONS.filter((s) => counts.has(s.key)).map((s) => [
        s.key,
        `${s.label} (${counts.get(s.key)})`,
      ]),
    );
  }, [rows]);
  const stages = useMemo(
    () =>
      Object.fromEntries(
        STAGES.filter((s) => docs.some((d) => d.stage === s.id)).map((s) => [
          s.id,
          s.title,
        ]),
      ),
    [docs],
  );
  const availableSorts = useMemo(
    () =>
      docs.some((d) => d.updatedAt)
        ? sorts
        : Object.fromEntries(
            Object.entries(sorts).filter(([key]) => key !== 'updated'),
          ),
    [docs],
  );
  const sort = known('sort', availableSorts, 'order');
  const topic = known('topic', topics),
    stage = known('stage', stages);
  const results = useMemo(() => {
    const words = searchWords(query);
    return rows
      .filter(
        ({doc, section, haystack}) =>
          (!topic || section.key === topic) &&
          (!stage || doc.stage === stage) &&
          (!format || doc.formats.includes(format)) &&
          (!tag || doc.tags.includes(tag)) &&
          (!budget || doc.minutes <= Number(budget)) &&
          words.every((word) => haystack.includes(word)) &&
          (status !== 'read' || read[doc.permalink]) &&
          (status !== 'unread' || !read[doc.permalink]) &&
          (status !== 'queued' || study.queue.includes(doc.permalink)) &&
          (status !== 'annotated' || study.notes[doc.permalink]),
      )
      .sort((a, b) => orderNotes(a.doc, b.doc, sort));
  }, [
    rows,
    query,
    topic,
    stage,
    format,
    tag,
    budget,
    status,
    read,
    study,
    sort,
  ]);
  const pageCount = Math.max(1, Math.ceil(results.length / 24));
  const page = Math.max(
    1,
    Math.min(pageCount, Math.floor(Number(get('page'))) || 1),
  );
  const start = (page - 1) * 24;
  const visitPage = (p: number) => {
    update('page', String(p));
    resultHead.current?.focus();
  };
  const chips = [
    ['q', query],
    ['topic', topics[topic] || topic],
    ['stage', stages[stage] || stage],
    ['format', FORMATS[format] || format],
    ['minutes', budget && budgets[budget as keyof typeof budgets]],
    ['tag', tag],
    [
      'status',
      status === 'all' ? '' : statuses[status as keyof typeof statuses],
    ],
  ].filter(([, value]) => value);
  const reset = () => {
    const next = new URLSearchParams();
    if (sort !== 'order') next.set('sort', sort);
    if (compact) next.set('view', 'compact');
    history.push({pathname: location.pathname, search: next.toString()});
    setShare('');
    searchRef.current?.focus();
  };
  return (
    <Layout
      title="Explore the library"
      description="Find field notes, labs, practice questions and projects by topic, reading time or stage."
    >
      <main className="study-page">
        <header className="study-heading">
          <div>
            <h1>Library</h1>
            <p>
              {docs.length} notes across {Object.keys(topics).length}{' '}
              collections.
            </p>
          </div>
          <Link className="study-action" to="/desk">
            My study desk
          </Link>
        </header>
        <section
          className={styles.filters}
          aria-label="Search and filter notes"
        >
          <label className={styles.search}>
            Search the library
            <input
              ref={searchRef}
              type="search"
              value={query}
              placeholder="Try gradient descent or PyTorch"
              onChange={(e) => update('q', e.target.value, true)}
            />
          </label>
          <div className={styles.mainFilters}>
            <Choice
              label="Format"
              value={format}
              options={{'': 'All formats', ...FORMATS}}
              change={(v) => update('format', v)}
            />
            <button
              className="study-action"
              aria-expanded={expanded}
              aria-controls="library-filters"
              onClick={() => setExpanded(!expanded)}
            >
              Filters
            </button>
          </div>
          <div
            id="library-filters"
            className={styles.filterGrid}
            hidden={!expanded}
          >
            <Choice
              label="Collection"
              value={topic}
              options={{'': 'All collections', ...topics}}
              change={(v) => update('topic', v)}
            />
            <Choice
              label="Reading time"
              value={budget}
              options={budgets}
              change={(v) => update('minutes', v)}
            />
            <Choice
              label="Reading status"
              value={status}
              options={statuses}
              change={(v) => update('status', v)}
            />
            <Choice
              label="Path stage"
              value={stage}
              options={{'': 'All stages', ...stages}}
              change={(v) => update('stage', v)}
            />
          </div>
          {chips.length > 0 && (
            <div className={styles.chips}>
              {chips.map(([k, v]) => (
                <button
                  className="study-action"
                  key={k}
                  aria-label={`Remove filter ${v}`}
                  onClick={() => update(k, '')}
                >
                  {v} ×
                </button>
              ))}
              <button className="study-link" onClick={reset}>
                Clear filters
              </button>
            </div>
          )}
        </section>
        <div className={styles.toolbar}>
          <div>
            <h2 ref={resultHead} tabIndex={-1}>
              Library results
            </h2>
            <span role="status">
              {results.length
                ? `${start + 1}–${Math.min(start + 24, results.length)} of ${results.length} notes`
                : 'No matching notes'}
            </span>
          </div>
          <div className="study-actions">
            <Choice
              label="Sort"
              value={sort}
              options={availableSorts}
              change={(v) => update('sort', v)}
            />
            <button
              className="study-action"
              aria-pressed={compact}
              onClick={() => update('view', compact ? '' : 'compact')}
            >
              Compact view
            </button>
            <button
              className="study-action"
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(window.location.href);
                  setShare('Link copied.');
                } catch {
                  setShare(
                    'Copy the address from your browser to share these filters.',
                  );
                }
              }}
            >
              Share view
            </button>
          </div>
        </div>
        {share && <p role="status">{share}</p>}
        {!!results.length && (
          <ul className={styles.results} data-compact={compact}>
            {results.slice(start, start + 24).map(({doc, section}) => (
              <li key={doc.permalink}>
                <div className={styles.body}>
                  <div className={styles.meta}>
                    {section.label}
                    <span>·</span>
                    <ReadingTime doc={doc} />
                    {doc.formats.includes('lab') && <b>Lab</b>}
                  </div>
                  <Link to={doc.permalink} className={styles.title}>
                    {doc.title}
                  </Link>
                  {!compact && (
                    <>
                      {doc.description && <p>{doc.description}</p>}
                      <div className={styles.tags}>
                        {doc.tags.slice(0, 4).map((t) => (
                          <button
                            key={t}
                            aria-label={`Filter by tag ${t}`}
                            onClick={() => update('tag', t)}
                          >
                            {t}
                          </button>
                        ))}
                      </div>
                    </>
                  )}
                </div>
                <div className={styles.rowActions}>
                  <QueueButton path={doc.permalink} title={doc.title} />
                  <button
                    className="study-action"
                    aria-pressed={Boolean(read[doc.permalink])}
                    onClick={() => setRead(doc.permalink, !read[doc.permalink])}
                  >
                    {read[doc.permalink] ? '✓ Read' : 'Mark read'}
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
        {!results.length && (
          <div className="study-empty">
            <h3>No notes match these filters</h3>
            <p>Remove a filter or try a broader search term.</p>
            <button className="study-action" onClick={reset}>
              Show all notes
            </button>
          </div>
        )}
        {pageCount > 1 && (
          <nav className={styles.pager} aria-label="Library pages">
            <button
              className="study-action"
              disabled={page === 1}
              onClick={() => visitPage(page - 1)}
            >
              Previous
            </button>
            <label>
              Page{' '}
              <select
                aria-label="Results page"
                value={page}
                onChange={(e) => visitPage(Number(e.target.value))}
              >
                {Array.from({length: pageCount}, (_, i) => (
                  <option key={i}>{i + 1}</option>
                ))}
              </select>{' '}
              of {pageCount}
            </label>
            <button
              className="study-action"
              disabled={page === pageCount}
              onClick={() => visitPage(page + 1)}
            >
              Next
            </button>
          </nav>
        )}
      </main>
    </Layout>
  );
}
