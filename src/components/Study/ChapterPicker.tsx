import {useState} from 'react';
import {useDocsIndex} from '@site/src/lib/docsIndex';
import {normalise, searchWords} from '@site/src/lib/catalogue';
import {CardComposer, NoteEditor} from './ChapterTools';

export default function ChapterPicker({kind}: {kind: 'note' | 'card'}) {
  const docs = useDocsIndex();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [path, setPath] = useState('');
  const selected = docs.find((doc) => doc.permalink === path);
  const words = searchWords(query);
  const matches =
    open && words.length && !selected
      ? docs
          .filter((doc) =>
            words.every((word) => normalise(doc.title).includes(word)),
          )
          .slice(0, 8)
      : [];
  const label = kind === 'note' ? 'Write a chapter note' : 'Make a recall card';
  return (
    <div className="desk-compose">
      <button
        type="button"
        className="study-action"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        {label}
      </button>
      {open && (
        <div className="desk-compose-body">
          {selected ? (
            <>
              <div className="study-actions">
                <strong>{selected.title}</strong>
                <button className="study-link" onClick={() => setPath('')}>
                  Change chapter
                </button>
              </div>
              {kind === 'note' ? (
                <NoteEditor path={path} />
              ) : (
                <CardComposer key={path} path={path} />
              )}
            </>
          ) : (
            <>
              <label>
                Find a chapter
                <input
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </label>
              {matches.length > 0 && (
                <ul>
                  {matches.map((doc) => (
                    <li key={doc.id}>
                      <button
                        className="study-link"
                        onClick={() => setPath(doc.permalink)}
                      >
                        {doc.title}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {!!words.length && !matches.length && (
                <p role="status">No matching chapter. Try a shorter title.</p>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
