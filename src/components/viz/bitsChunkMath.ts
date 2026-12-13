export const PARAGRAPHS = [
  'Retrieval augmented generation, or RAG, finds the right passages first and then asks a language model to answer from them. The retrieved text is pasted into the prompt as evidence. Good answers depend on both retrieval accuracy and generation quality.',
  'Coffee brewing is a ritual for many people every morning. The water must be hot but never boiling. Freshly ground beans make the cup taste far better. A slow pour lets the grounds bloom evenly first.',
  'Chunking splits a long document into pieces small enough to embed. Choosing the right size, overlap and boundary rule decides what a retriever can find. A chunk that mixes several topics blurs its own vector, so cut with care.',
];

export type Chunk = {start: number; end: number};

export const words = (s: string): string[] => s.split(/\s+/).filter(Boolean);

export function paragraphOwner(): number[] {
  return PARAGRAPHS.flatMap((p, i) => words(p).map(() => i));
}

export function fixedChunks(n: number, size: number, overlap: number): Chunk[] {
  const stride = Math.max(1, size - overlap);
  const out: Chunk[] = [];
  let i = 0;
  while (i < n) {
    out.push({start: i, end: Math.min(i + size, n)});
    if (i + size >= n) break;
    i += stride;
  }
  return out;
}

function sentences(p: string): string[] {
  return p.split(/(?<=[.!?])\s+/).filter(Boolean);
}

export function recursiveChunks(size: number): Chunk[] {
  const pieces: Chunk[] = [];
  let pos = 0;
  PARAGRAPHS.forEach((p) => {
    const n = words(p).length;
    if (n <= size) {
      pieces.push({start: pos, end: pos + n});
    } else {
      let q = pos;
      sentences(p).forEach((s) => {
        const m = words(s).length;
        for (let k = 0; k < m; k += size) pieces.push({start: q + k, end: q + Math.min(k + size, m)});
        q += m;
      });
    }
    pos += n;
  });
  const out: Chunk[] = [];
  let cur: Chunk | null = null;
  pieces.forEach((pc) => {
    if (cur && pc.end - cur.start <= size) {
      cur = {start: cur.start, end: pc.end};
    } else {
      if (cur) out.push(cur);
      cur = {...pc};
    }
  });
  if (cur) out.push(cur);
  return out;
}

export function sentenceChunks(size: number): Chunk[] {
  const out: Chunk[] = [];
  let pos = 0;
  let cur: Chunk | null = null;
  PARAGRAPHS.forEach((p) => {
    sentences(p).forEach((s) => {
      const m = words(s).length;
      if (cur && pos + m - cur.start <= size) cur = {start: cur.start, end: pos + m};
      else {
        if (cur) out.push(cur);
        cur = {start: pos, end: pos + m};
      }
      pos += m;
    });
  });
  if (cur) out.push(cur);
  return out;
}

export function chunkCount(n: number, size: number, overlap: number): number {
  const stride = size - overlap;
  if (n <= size) return 1;
  return Math.ceil((n - size) / stride) + 1;
}
