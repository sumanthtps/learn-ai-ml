import Link from '@docusaurus/Link';
import {useState, useEffect, type ReactNode} from 'react';
import {saveNote, updateStudy, useStudy} from '@site/src/lib/study';

export function NoteEditor({path}: {path: string}) {
  const {notes} = useStudy();
  return (
    <label>
      Private chapter note
      <textarea
        aria-label="Private chapter note"
        rows={4}
        value={notes[path] ?? ''}
        placeholder="What would you want to remember next time?"
        onChange={(e) => saveNote(path, e.target.value)}
      />
    </label>
  );
}

export function CardComposer({path}: {path: string}) {
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [message, setMessage] = useState('');
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (!question.trim() || !answer.trim()) return;
        const card = {
          id:
            globalThis.crypto?.randomUUID?.() ??
            `${Date.now()}-${Math.random().toString(36).slice(2)}`,
          path,
          question: question.trim(),
          answer: answer.trim(),
          due: Date.now(),
          interval: 0,
        };
        updateStudy((s) => ({...s, cards: [...s.cards, card]}));
        setQuestion('');
        setAnswer('');
        setMessage('Card added to your review deck.');
      }}
    >
      <label>
        Recall question
        <input
          required
          value={question}
          onChange={(e) => {
            setQuestion(e.target.value);
            setMessage('');
          }}
        />
      </label>
      <label>
        Answer
        <textarea
          required
          value={answer}
          rows={2}
          onChange={(e) => setAnswer(e.target.value)}
        />
      </label>
      <button
        className="study-action"
        disabled={!question.trim() || !answer.trim()}
      >
        Create recall card
      </button>{' '}
      <span role="status">{message}</span>
    </form>
  );
}

function toggleAnswers(answers: HTMLDetailsElement[], open: boolean) {
  for (const el of answers) {
    const isOpen =
      el.dataset.collapsed === undefined
        ? el.open
        : el.dataset.collapsed === 'false';
    if (isOpen !== open) el.querySelector<HTMLElement>('summary')?.click();
  }
}

export default function ChapterTools({
  path,
  children,
}: {
  path: string;
  children: ReactNode;
}) {
  const [answers, setAnswers] = useState<HTMLDetailsElement[]>([]);
  useEffect(() => {
    setAnswers(
      [
        ...document.querySelectorAll<HTMLDetailsElement>(
          'article .markdown details',
        ),
      ].filter((el) =>
        /(?:Q\d|Easy|Medium|Stretch)/i.test(
          el.querySelector('summary')?.textContent || '',
        ),
      ),
    );
  }, [path]);
  return (
    <section
      className="study-panel study-tools reader-tools"
      aria-label="Study tools"
    >
      <h3>Reading settings</h3>
      <div className="study-actions">{children}</div>
      <h3>Notebook</h3>
      <NoteEditor path={path} />
      <details>
        <summary>Make a recall card</summary>
        <CardComposer path={path} />
      </details>
      <div className="study-actions">
        {answers.length > 0 && (
          <>
            <button
              className="study-action"
              onClick={() => toggleAnswers(answers, true)}
            >
              Reveal practice answers
            </button>
            <button
              className="study-action"
              onClick={() => toggleAnswers(answers, false)}
            >
              Hide practice answers
            </button>
          </>
        )}
        <Link to="/desk">Open study desk</Link>
        <button className="study-link" onClick={() => window.print()}>
          Print chapter
        </button>
      </div>
    </section>
  );
}
