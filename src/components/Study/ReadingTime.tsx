import type {IndexedDoc} from '@site/src/lib/docsIndex';

export default function ReadingTime({
  doc,
}: {
  doc: Pick<IndexedDoc, 'minutes' | 'timeSource'>;
}) {
  const basis =
    doc.timeSource === 'chapter'
      ? 'Reading time given in the chapter introduction.'
      : 'Estimated from chapter prose at 220 words per minute, excluding code blocks.';
  return (
    <time dateTime={`PT${doc.minutes}M`} title={basis}>
      {doc.minutes} min read
    </time>
  );
}
