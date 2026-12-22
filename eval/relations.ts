/**
 * Scores related repositories and groups in a generated graph.json against hand labels.
 *   node eval/relations.ts [graph.json ...]
 * Labels in relations.json come from reading each repository's description, never from the
 * pipeline's own output. Unlabelled repositories are ignored on both sides.
 */
import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

interface Labels {
  topics: { id: string; theme: string; repos: string[] }[];
  related: { a: string; b: string }[];
}
interface Graph {
  nodes: { id: number; full_name: string; cluster_id: number | null }[];
  edges: [source: number, target: number, weight: number, ...rest: unknown[]][];
}

const labels: Labels = JSON.parse(readFileSync(new URL('./relations.json', import.meta.url), 'utf8'));
const round = (v: number) => Math.round(v * 1000) / 1000;
const pairs = (n: number) => (n * (n - 1)) / 2;
const ratio = (hit: number, all: number) => (all ? hit / all : 0);

export const scoreGraph = (graph: Graph) => {
  const topic = new Map(labels.topics.flatMap((t) => t.repos.map((r) => [r, t] as const)));
  const extra = new Set(labels.related.flatMap(({ a, b }) => [`${a}|${b}`, `${b}|${a}`]));
  const name = new Map(graph.nodes.map((n) => [n.id, n.full_name]));
  const isRelated = (a: string, b: string) => topic.get(a)?.id === topic.get(b)?.id || extra.has(`${a}|${b}`);

  const neighbours = new Map<string, [string, number][]>();
  let judged = 0;
  let judgedHits = 0;
  for (const [source, target, weight] of graph.edges) {
    const a = name.get(source);
    const b = name.get(target);
    if (!a || !b || !topic.has(a) || !topic.has(b)) continue;
    judged++;
    if (isRelated(a, b)) judgedHits++;
    for (const [x, y] of [[a, b], [b, a]]) neighbours.set(x, [...(neighbours.get(x) ?? []), [y, weight]]);
  }

  const labelled = graph.nodes.filter((n) => topic.has(n.full_name));
  let top5 = 0;
  let recall = 0;
  let noneRight = 0;
  for (const n of labelled) {
    const truth = labelled.filter((m) => m !== n && isRelated(n.full_name, m.full_name)).length;
    if (!truth) continue;
    const ranked = (neighbours.get(n.full_name) ?? []).sort((x, y) => y[1] - x[1] || (x[0] < y[0] ? -1 : 1));
    const hits = ranked.slice(0, 5).filter(([m]) => isRelated(n.full_name, m)).length;
    top5 += hits / Math.min(5, truth);
    recall += ranked.filter(([m]) => isRelated(n.full_name, m)).length / truth;
    if (!hits) noneRight++;
  }

  /** Pair-counting agreement between groups and one labelling; an unclustered repo is its own group. */
  const agreement = (key: 'id' | 'theme') => {
    const cell = new Map<string, number>();
    const byGroup = new Map<string, number>();
    const byLabel = new Map<string, number>();
    const add = (m: Map<string, number>, k: string) => m.set(k, (m.get(k) ?? 0) + 1);
    for (const n of labelled) {
      const g = n.cluster_id == null ? `solo-${n.id}` : String(n.cluster_id);
      const l = topic.get(n.full_name)![key];
      add(cell, `${g}|${l}`);
      add(byGroup, g);
      add(byLabel, l);
    }
    const sum = (m: Map<string, number>) => [...m.values()].reduce((s, v) => s + pairs(v), 0);
    const both = sum(cell);
    const expected = (sum(byGroup) * sum(byLabel)) / pairs(labelled.length);
    return {
      ari: round((both - expected) / ((sum(byGroup) + sum(byLabel)) / 2 - expected)),
      precision: round(ratio(both, sum(byGroup))),
      recall: round(ratio(both, sum(byLabel))),
    };
  };

  const sizes = new Map<number, number>();
  for (const n of graph.nodes) if (n.cluster_id != null) sizes.set(n.cluster_id, (sizes.get(n.cluster_id) ?? 0) + 1);
  return {
    related: {
      top5: round(top5 / labelled.length),
      recall: round(recall / labelled.length),
      edgePrecision: round(ratio(judgedHits, judged)),
      reposWithNoRightNeighbour: noneRight,
    },
    groups: { topic: agreement('id'), theme: agreement('theme') },
    guard: {
      edges: graph.edges.length,
      groups: sizes.size,
      largest: Math.max(0, ...sizes.values()),
      unclustered: graph.nodes.filter((n) => n.cluster_id == null).length,
    },
  };
};

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const files = process.argv.slice(2);
  for (const file of files.length ? files : ['frontend/public/data/graph.json']) {
    console.log(file, JSON.stringify(scoreGraph(JSON.parse(readFileSync(file, 'utf8'))), null, 2));
  }
}
