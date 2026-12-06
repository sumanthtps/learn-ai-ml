import {toggleQueue, useStudy} from '@site/src/lib/study';

export default function QueueButton({
  path,
  title,
}: {
  path: string;
  title: string;
}) {
  const saved = useStudy().queue.includes(path);
  return (
    <button
      type="button"
      className="study-action"
      aria-pressed={saved}
      aria-label={`${saved ? 'Remove from' : 'Add to'} reading queue: ${title}`}
      onClick={() => toggleQueue(path)}
    >
      {saved ? '✓ Queued' : '+ Queue'}
    </button>
  );
}
