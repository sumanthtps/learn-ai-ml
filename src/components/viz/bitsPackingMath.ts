export type PackRow = {segments: {doc: number; tokens: number; eos: boolean}[]; padding: number};

export type PackResult = {
  rows: PackRow[];
  slots: number;
  padding: number;
  wasted: number;
  cut: number;
};

export function onePerRow(docs: number[], window: number): PackResult {
  const rows: PackRow[] = docs.map((len, i) => {
    const kept = Math.min(len, window);
    return {segments: [{doc: i, tokens: kept, eos: false}], padding: window - kept};
  });
  const slots = rows.length * window;
  const padding = rows.reduce((a, r) => a + r.padding, 0);
  const cut = docs.reduce((a, len) => a + Math.max(0, len - window), 0);
  return {rows, slots, padding, wasted: slots ? padding / slots : 0, cut};
}

export function packed(docs: number[], window: number): PackResult {
  const stream = docs.reduce((a, len) => a + len + 1, 0);
  const nRows = Math.ceil(stream / window);
  const rows: PackRow[] = [];
  let current: PackRow = {segments: [], padding: 0};
  let room = window;
  docs.forEach((len, doc) => {
    let left = len + 1;
    while (left > 0) {
      const take = Math.min(left, room);
      const eos = take === left;
      current.segments.push({doc, tokens: eos ? take - 1 : take, eos});
      left -= take;
      room -= take;
      if (room === 0) {
        rows.push(current);
        current = {segments: [], padding: 0};
        room = window;
      }
    }
  });
  if (current.segments.length > 0) {
    current.padding = room;
    rows.push(current);
  }
  const slots = nRows * window;
  const padding = slots - stream;
  return {rows, slots, padding, wasted: slots ? padding / slots : 0, cut: 0};
}

export type Seg = {kind: 'doc' | 'eos' | 'pad'; doc: number; start: number; len: number};

export function layoutRows(rows: PackRow[], window: number): Seg[][] {
  return rows.map((row) => {
    const out: Seg[] = [];
    let pos = 0;
    row.segments.forEach((seg) => {
      if (seg.tokens > 0) out.push({kind: 'doc', doc: seg.doc, start: pos, len: seg.tokens});
      pos += seg.tokens;
      if (seg.eos) {
        out.push({kind: 'eos', doc: seg.doc, start: pos, len: 1});
        pos += 1;
      }
    });
    const padding = window - pos;
    if (padding > 0) out.push({kind: 'pad', doc: -1, start: pos, len: padding});
    return out;
  });
}
