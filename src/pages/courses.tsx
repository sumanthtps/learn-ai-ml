import Link from '@docusaurus/Link';
import Layout from '@theme/Layout';
import {useEffect, useMemo, useState} from 'react';

import {useCourses, type Course, type CourseLecture} from '@site/src/lib/docsIndex';
import {useReadDocs, type ReadMap} from '@site/src/lib/progress';

import styles from './courses.module.css';

const trim = (permalink: string) => permalink.replace(/\/+$/, '');

function isRead(read: ReadMap, permalink: string) {
  return Boolean(read[permalink] || read[trim(permalink)] || read[`${trim(permalink)}/`]);
}

function lectureProgress(lecture: CourseLecture, read: ReadMap) {
  const done = lecture.parts.filter((part) => isRead(read, part.permalink)).length;
  return {done, total: lecture.parts.length};
}

function courseProgress(course: Course, read: ReadMap) {
  let done = 0;
  let total = 0;
  let next: {permalink: string; title: string; session: number} | null = null;
  for (const session of course.sessions) {
    const lecture = session.lectures[0];
    for (const part of lecture.parts) {
      total += 1;
      if (isRead(read, part.permalink)) done += 1;
      else if (!next) next = {permalink: part.permalink, title: part.title, session: session.number};
    }
  }
  return {done, total, next};
}

function minutes(value: number | null) {
  return value ? `${value} min` : '';
}

function CourseView({course, read, others, onPick}: {course: Course; read: ReadMap; others: Course[]; onPick: (id: string) => void}) {
  const progress = courseProgress(course, read);
  const firstOpen = progress.next?.session ?? course.sessions[0]?.number ?? 0;
  const [open, setOpen] = useState<number>(firstOpen);
  const [lectureBySession, setLectureBySession] = useState<Record<number, string>>({});
  useEffect(() => setOpen(firstOpen), [course.id]);

  const percent = progress.total ? Math.round((progress.done / progress.total) * 100) : 0;

  return (
    <>
      <section className={styles.hero}>
        <div className={styles.heroText}>
          <p className={styles.eyebrow}>BITS Pilani WILP{course.code ? ` · ${course.code}` : ''}</p>
          <h1>{course.title}</h1>
          <p className={styles.lede}>
            {course.sessions.length} sessions. Each session opens as one list of short parts, with its overview, revision sheet and questions beside it.
          </p>
        </div>
        <div className={styles.progressCard}>
          <div className={styles.progressHead}>
            <strong>Your progress</strong>
            <span>{progress.done} of {progress.total} parts</span>
          </div>
          <div className={styles.bar} role="progressbar" aria-label="Course progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
            <span style={{width: `${percent}%`}} />
          </div>
          <div className={styles.actions}>
            {progress.next ? (
              <Link className={styles.primary} to={progress.next.permalink}>
                {progress.done ? 'Resume' : 'Start'} session {progress.next.session}
              </Link>
            ) : (
              <span className={styles.doneNote}>Every part read</span>
            )}
            {course.permalink && <Link className={styles.secondary} to={course.permalink}>Course map</Link>}
          </div>
          {progress.next && <p className={styles.nextTitle}>Next: {progress.next.title}</p>}
        </div>
      </section>

      <div className={styles.columns}>
        <ol className={styles.sessions}>
          {course.sessions.map((session) => {
            const isOpen = open === session.number;
            const lectureKey = lectureBySession[session.number] ?? session.lectures[0].key;
            const lecture = session.lectures.find((item) => item.key === lectureKey) ?? session.lectures[0];
            const {done, total} = lectureProgress(lecture, read);
            const status = total && done === total ? 'Done' : done ? `${done} of ${total} parts` : 'Not started';
            const totalMinutes = lecture.parts.reduce((sum, part) => sum + (part.minutes ?? 0), 0);
            return (
              <li key={session.number} className={styles.session}>
                <button
                  type="button"
                  className={styles.sessionHead}
                  aria-expanded={isOpen}
                  onClick={() => setOpen(isOpen ? 0 : session.number)}>
                  <span className={styles.number} data-done={total > 0 && done === total}>{session.number}</span>
                  <span className={styles.sessionTitle}>
                    <strong>{session.title}</strong>
                    <span>
                      {lecture.parts.length} parts{totalMinutes ? ` · about ${totalMinutes} min` : ''}
                      {session.lectures.length > 1 ? ` · ${session.lectures.length} lectures, one page` : ''}
                    </span>
                  </span>
                  <span className={styles.status} data-state={total && done === total ? 'done' : done ? 'progress' : 'new'}>{status}</span>
                </button>
                {isOpen && (
                  <div className={styles.sessionBody}>
                    {session.lectures.length > 1 && (
                      <div className={styles.lectures} role="tablist" aria-label={`Session ${session.number} lectures`}>
                        {session.lectures.map((item) => (
                          <button
                            key={item.key}
                            type="button"
                            role="tab"
                            aria-selected={item.key === lecture.key}
                            onClick={() => setLectureBySession((current) => ({...current, [session.number]: item.key}))}>
                            {item.label}
                          </button>
                        ))}
                      </div>
                    )}
                    <ol className={styles.parts}>
                      {lecture.parts.map((part, index) => {
                        const partRead = isRead(read, part.permalink);
                        return (
                          <li key={part.permalink}>
                            <Link to={part.permalink} className={styles.part}>
                              <span className={styles.partNo}>{index + 1}</span>
                              <span className={styles.partTitle}>{part.title}</span>
                              <span className={styles.partMeta}>{partRead ? 'Read' : minutes(part.minutes)}</span>
                            </Link>
                          </li>
                        );
                      })}
                    </ol>
                    <div className={styles.sessionLinks}>
                      {lecture.overview && <Link to={lecture.overview}>Before you start</Link>}
                      {lecture.revision && <Link to={lecture.revision}>Revision sheet</Link>}
                      {lecture.questions && <Link to={lecture.questions}>Practice questions</Link>}
                    </div>
                  </div>
                )}
              </li>
            );
          })}
        </ol>

        <aside className={styles.side}>
          {course.extras.length > 0 && (
            <div className={styles.panel}>
              <h2>Around the sessions</h2>
              {course.extras.map((extra) => (
                <Link key={extra.key} to={extra.permalink} className={styles.sideLink}>
                  <strong>{extra.label}</strong>
                  <span>{extra.count} {extra.count === 1 ? 'page' : 'pages'}</span>
                </Link>
              ))}
            </div>
          )}
          {others.length > 0 && (
            <div className={styles.panelMuted}>
              <h2>Other courses</h2>
              {others.map((other) => (
                <button key={other.id} type="button" className={styles.otherCourse} onClick={() => onPick(other.id)}>
                  {other.title} <span>· {other.sessions.length} sessions</span>
                </button>
              ))}
            </div>
          )}
        </aside>
      </div>
    </>
  );
}

export default function Courses() {
  const courses = useCourses();
  const read = useReadDocs();
  const [selected, setSelected] = useState<string | null>(null);

  useEffect(() => {
    const id = new URLSearchParams(window.location.search).get('course');
    if (id) setSelected(id);
  }, []);

  const course = useMemo(
    () => courses.find((item) => item.id === selected) ?? courses[0],
    [courses, selected],
  );

  const pick = (id: string) => {
    setSelected(id);
    const url = new URL(window.location.href);
    url.searchParams.set('course', id);
    window.history.replaceState(window.history.state, '', url.toString());
    window.scrollTo({top: 0, behavior: 'smooth'});
  };

  return (
    <Layout title="Courses" description="BITS Pilani WILP course notes, session by session, with progress and revision sheets.">
      <main className={styles.page}>
        <nav className={styles.courseTabs} aria-label="Courses">
          {courses.map((item) => (
            <button key={item.id} type="button" aria-current={item.id === course?.id ? 'page' : undefined} onClick={() => pick(item.id)}>
              {item.title}
            </button>
          ))}
        </nav>
        {course ? (
          <CourseView course={course} read={read} others={courses.filter((item) => item.id !== course.id)} onPick={pick} />
        ) : (
          <p className={styles.empty}>No courses are published yet.</p>
        )}
      </main>
    </Layout>
  );
}
