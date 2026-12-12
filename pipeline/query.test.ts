import { describe, expect, it } from 'vitest';
import { queryGraph, type GraphPayload } from './query.ts';

const SAMPLE: GraphPayload = {
  clusters: [
    { id: 1, name: 'AI Agents' },
    { id: 2, name: 'Frontend Tooling' },
  ],
  nodes: [
    {
      id: 1,
      full_name: 'Tendo33/to-md-mcp',
      html_url: 'https://github.com/Tendo33/to-md-mcp',
      ai_summary: 'Unified MCP router for Zhihu, arXiv, and academic journals.',
      ai_tags: ['mcp', 'markdown', 'obsidian'],
      language: 'JavaScript',
      stargazers_count: 50,
      starred_at: '2026-12-10T00:00:00Z',
      cluster_id: 1,
    },
    {
      id: 2,
      full_name: 'modelcontextprotocol/servers',
      html_url: 'https://github.com/modelcontextprotocol/servers',
      ai_summary: 'Reference Model Context Protocol servers.',
      ai_tags: ['mcp', 'agents'],
      language: 'TypeScript',
      stargazers_count: 42000,
      starred_at: '2026-06-01T00:00:00Z',
      cluster_id: 1,
    },
    {
      id: 3,
      full_name: 'vitejs/vite',
      html_url: 'https://github.com/vitejs/vite',
      ai_summary: 'Next generation frontend tooling.',
      ai_tags: ['bundler', 'esm'],
      language: 'TypeScript',
      stargazers_count: 70000,
      starred_at: '2025-01-01T00:00:00Z',
      cluster_id: 2,
    },
  ],
  edges: [
    [1, 2, 0.86],
    [2, 3, 0.21],
  ],
};

describe('pipeline queryGraph', () => {
  it('ranks keyword hits and attaches top semantic neighbors', () => {
    const hits = queryGraph(SAMPLE, { query: 'mcp' });
    expect(hits.length).toBe(2);
    expect(hits[0].full_name).toBe('Tendo33/to-md-mcp');
    expect(hits[0].neighbors[0]?.full_name).toBe('modelcontextprotocol/servers');
    expect(hits[0].neighbors[0]?.weight).toBe(0.86);
  });

  it('filters by language, cluster, and recent days window', () => {
    const recent = queryGraph(SAMPLE, {
      recentDays: 30,
      nowMs: Date.parse('2026-12-12T00:00:00Z'),
    });
    expect(recent.map((h) => h.full_name)).toEqual(['Tendo33/to-md-mcp']);

    const tsFrontend = queryGraph(SAMPLE, { language: 'TypeScript', cluster: 'frontend' });
    expect(tsFrontend.map((h) => h.full_name)).toEqual(['vitejs/vite']);
  });
});
