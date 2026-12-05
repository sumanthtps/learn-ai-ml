export type Pt = [number, number];

export const POINTS: Record<number, Pt> = {
  1: [1.5, 6.5],
  2: [8.5, 6.0],
  3: [7.5, 2.0],
  4: [6.0, 5.0],
  5: [3.0, 4.5],
  6: [8.5, 0.8],
  7: [5.2, 4.2],
  8: [4.6, 5.2],
  9: [3.5, 2.0],
  10: [1.5, 3.0],
  11: [2.0, 8.5],
  12: [9.0, 8.5],
};

export const LAYERS: Record<number, number[]> = {
  2: [1, 2],
  1: [1, 2, 3, 4, 5],
  0: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
};

export const IDS = Object.keys(POINTS).map(Number);

export type Graph = Record<number, Record<number, Set<number>>>;

export function dist(id: number, q: Pt): number {
  return Math.hypot(POINTS[id][0] - q[0], POINTS[id][1] - q[1]);
}

function buildLayer(nodes: number[], m: number): Record<number, Set<number>> {
  const adj: Record<number, Set<number>> = {};
  nodes.forEach((u) => {
    adj[u] = new Set();
  });
  nodes.forEach((u) => {
    const others = nodes
      .filter((v) => v !== u)
      .sort((a, b) => dist(a, POINTS[u]) - dist(b, POINTS[u]) || a - b);
    others.slice(0, m).forEach((v) => {
      adj[u].add(v);
      adj[v].add(u);
    });
  });
  return adj;
}

export function buildGraph(m: number): Graph {
  return {2: buildLayer(LAYERS[2], m), 1: buildLayer(LAYERS[1], m), 0: buildLayer(LAYERS[0], m)};
}

export function edges(graph: Graph, layer: number): [number, number][] {
  const out: [number, number][] = [];
  Object.entries(graph[layer]).forEach(([u, set]) => {
    set.forEach((v) => {
      if (Number(u) < v) out.push([Number(u), v]);
    });
  });
  return out;
}

export type Step = {layer: number; node: number; examined: number[]; moved: boolean};

export type SearchResult = {
  steps: Step[];
  hops: number;
  computations: number;
  answer: number;
  truth: number;
  seenOrder: number[];
};

export function nearest(q: Pt): number {
  return IDS.slice().sort((a, b) => dist(a, q) - dist(b, q) || a - b)[0];
}

export function search(graph: Graph, q: Pt, topLayer: number): SearchResult {
  const seen = new Map<number, number>();
  const steps: Step[] = [];
  let cur = 1;
  let hops = 0;
  for (let lv = topLayer; lv >= 0; lv--) {
    if (!seen.has(cur)) seen.set(cur, dist(cur, q));
    for (;;) {
      let best = cur;
      const examined: number[] = [];
      Array.from(graph[lv][cur]).sort((a, b) => a - b).forEach((v) => {
        if (!seen.has(v)) {
          seen.set(v, dist(v, q));
          examined.push(v);
        }
        if ((seen.get(v) as number) < (seen.get(best) as number)) best = v;
      });
      steps.push({layer: lv, node: cur, examined, moved: best !== cur});
      if (best === cur) break;
      cur = best;
      hops += 1;
    }
  }
  return {steps, hops, computations: seen.size, answer: cur, truth: nearest(q), seenOrder: Array.from(seen.keys())};
}

export function gridStats(m: number, topLayer: number) {
  const graph = buildGraph(m);
  let exact = 0;
  let hops = 0;
  let comps = 0;
  let count = 0;
  for (let xi = 0; xi < 10; xi++) {
    for (let yi = 0; yi < 10; yi++) {
      const q: Pt = [xi + 0.5, yi + 0.5];
      const r = search(graph, q, topLayer);
      if (r.answer === r.truth) exact += 1;
      hops += r.hops;
      comps += r.computations;
      count += 1;
    }
  }
  return {exact, count, meanHops: hops / count, meanComputations: comps / count};
}
