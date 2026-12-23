import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import { isOperatorOnlyQuery, parseQuery } from './search';
import { createRepoSearch } from './searchIndex';
import { readTime, readTimeValue } from './searchTime';
import type { GraphNode } from './types';

// A Wednesday, at noon local time.
const NOW = new Date(2026, 11, 23, 12).getTime();
const read = (q: string) => {
  const r = readTime(q, NOW);
  return r && [r.window.field, r.window.from ?? '', r.window.to ?? '', r.rest].join('|');
};

describe('time in a query', () => {
  it('uses no lookbehind, which stops the whole site from loading on Safari before 16.4', () => {
    expect(readFileSync(new URL('./searchTime.ts', import.meta.url), 'utf8')).not.toMatch(/\(\?<[=!]/);
  });

  it.each([
    ['去年收藏的 agent', 'starred|2025-01-01|2025-12-31|agent'],
    ['去年 6 月收藏的', 'starred|2025-06-01|2025-06-30|'],
    ['我今年 star 的向量数据库', 'starred|2026-01-01|2026-12-31|我 向量数据库'],
    ['2025年6月', 'starred|2025-06-01|2025-06-30|'],
    ['2024年的爬虫', 'starred|2024-01-01|2024-12-31|爬虫'],
    ['上个月', 'starred|2026-11-01|2026-11-30|'],
    ['上周收藏的', 'starred|2026-12-14|2026-12-20|'],
    ['本周', 'starred|2026-12-21|2026-12-27|'],
    ['最近收藏的', 'starred|2026-09-23||'],
    ['最近两周收藏的 rag', 'starred|2026-12-09||rag'],
    ['近 3 个月', 'starred|2026-09-23||'],
    ['近半年的', 'starred|2026-06-23||'],
    ['10月收藏的', 'starred|2026-10-01|2026-10-31|'],
    ['最近更新的 agent', 'updated|2026-09-23||agent'],
    ['很久没更新的', 'updated||2026-06-23|'],
    ['一年没更新的 agent', 'updated||2025-12-23|agent'],
    ['停更的爬虫', 'updated||2026-06-23|爬虫'],
    ['agents i starred last month', 'starred|2026-11-01|2026-11-30|agents'],
    ['last year', 'starred|2025-01-01|2025-12-31|'],
    ['rag in the last 2 weeks', 'starred|2026-12-09||rag'],
    ['starred in june 2025', 'starred|2025-06-01|2025-06-30|'],
    ['llm since 2025', 'starred|2025-01-01||llm'],
    ['recently updated', 'updated|2026-09-23||'],
    ['stale', 'updated||2026-06-23|'],
    ['2025', 'starred|2025-01-01|2025-12-31|'],
    ['2024年以前', 'starred||2023-12-31|'],
    ['2024年之前收藏的 rag', 'starred||2023-12-31|rag'],
    ['2025年6月以前', 'starred||2025-05-31|'],
    ['6月以前收藏的', 'starred||2026-05-31|'],
    ['2025年以后收藏的', 'starred|2025-01-01||'],
    ['before 2024', 'starred||2023-12-31|'],
    ['rag starred before june 2025', 'starred||2025-05-31|rag'],
    ['updated after 2025', 'updated|2026-01-01||'],
    ['三个月前收藏的', 'starred||2026-09-23|'],
    ['starred 2 years ago', 'starred||2024-12-23|'],
    ['去年没更新的', 'updated||2024-12-31|'],
    ['2025年以来没更新', 'updated||2024-12-31|'],
    ['not updated since 2025', 'updated||2024-12-31|'],
    ['since june 2025', 'starred|2025-06-01||'],
    ['not updated since june 2025', 'updated||2025-05-31|'],
    ['上周没更新的', 'updated||2026-12-13|'],
    ['去年12月没更新的', 'updated||2025-11-30|'],
    ['最近三个月没更新的 rag', 'updated||2026-09-23|rag'],
    ['2023年到2024年', 'starred|2023-01-01|2024-12-31|'],
    ['半年前收藏的', 'starred||2026-06-23|'],
    ['2025-06-15', 'starred|2025-06-15|2025-06-15|'],
    ['2025年6月15日', 'starred|2025-06-15|2025-06-15|'],
    ['past year', 'starred|2025-12-23||'],
    ['starred today', 'starred|2026-12-23|2026-12-23|'],
    ['最近几个月收藏的', 'starred|2026-09-23||'],
    ['last few months', 'starred|2026-09-23||'],
    ['2025年度总结', 'starred|2025-01-01|2025-12-31|总结'],
    ['去年下半年', 'starred|2025-07-01|2025-12-31|'],
    ['2025年上半年的 rag', 'starred|2025-01-01|2025-06-30|rag'],
    ['1月到3月收藏的', 'starred|2026-01-01|2026-03-31|'],
    ['去年11月到2月', 'starred|2025-11-01|2026-02-28|'],
    ['去年到今年收藏的 agent', 'starred|2025-01-01|2026-12-31|agent'],
    ['2024年6月到2025年3月', 'starred|2024-06-01|2025-03-31|'],
    ['从去年到今年收藏的', 'starred|2025-01-01|2026-12-31|'],
    ['从2024年以来的 rag', 'starred|2024-01-01||rag'],
    ['好几个月没更新的', 'updated||2026-09-23|'],
    ['a few months ago', 'starred||2026-09-23|'],
    ['去年到今年没更新', 'updated||2024-12-31|'],
    ['端到端 去年到今年', 'starred|2025-01-01|2026-12-31|端到端'],
    ['text to speech 2025年1月到6月', 'starred|2025-01-01|2025-06-30|text to speech'],
    ['2025年6月1日到6月15日', 'starred|2025-06-01|2025-06-15|'],
    ['去年 star', 'starred|2025-01-01|2025-12-31|'],
    ['去年 star agent', 'starred|2025-01-01|2025-12-31|agent'],
    ['去年star过的', 'starred|2025-01-01|2025-12-31|'],
    ['我去年 star 了 agent', 'starred|2025-01-01|2025-12-31|我 agent'],
    ['用户偏好 去年', 'starred|2025-01-01|2025-12-31|用户偏好'],
    ['出自去年', 'starred|2025-01-01|2025-12-31|出自'],
    ['自2024年以来', 'starred|2024-01-01||'],
    ['active directory last year', 'starred|2025-01-01|2025-12-31|active directory'],
    ['star history last year', 'starred|2025-01-01|2025-12-31|star history'],
    ['active last year', 'updated|2025-01-01|2025-12-31|'],
    ['actions/stale last year', 'starred|2025-01-01|2025-12-31|actions/stale'],
    ['2024年前端', 'starred|2024-01-01|2024-12-31|前端'],
  ])('reads "%s"', (query, expected) => {
    expect(read(query)).toBe(expected);
  });

  it.each(['pdf 转 markdown', 'llama 2024', 'agent memory', 'gpt-4', '12 factor agents', 'may the force', '更新日志', 'activepieces', 'calendar', '2048', 'today', '5月天', 'this week in rust', '最近邻', '最近邻搜索', 'stale-while-revalidate', 'actions/stale', 'claude-3-5-sonnet-2024-10', 'gpt-4o-2024-08-06'])('leaves "%s" alone', (query) => {
    expect(readTime(query, NOW)).toBeNull();
  });

  it('reads no time in an excluded word or in the value of an operator', () => {
    expect(parseQuery('agent -stale')).toMatchObject({ times: [], terms: ['agent'], excludes: ['stale'] });
    expect(parseQuery('-去年')).toMatchObject({ times: [], excludes: ['去年'] });
    expect(parseQuery('rag tag:stale')).toMatchObject({ times: [], terms: ['rag'], tags: ['stale'] });
    expect(parseQuery('stars: > 100 last year -rag lang:go')).toMatchObject({ minStars: 100, terms: [], excludes: ['rag'], langs: ['go'], times: [{ field: 'starred' }] });
  });

  it('counts back from a long month to a short one', () => {
    expect(readTime('最近1个月', new Date(2026, 2, 31, 12).getTime())?.window.from).toBe('2026-02-28');
  });

  it('reads operator values', () => {
    expect(readTimeValue('2025')).toEqual({ from: '2025-01-01', to: '2025-12-31' });
    expect(readTimeValue('>2025-06')).toEqual({ from: '2025-07-01' });
    expect(readTimeValue('<=2025-06')).toEqual({ to: '2025-06-30' });
    expect(readTimeValue('2025-01..2025-03')).toEqual({ from: '2025-01-01', to: '2025-03-31' });
    expect(readTimeValue('soon')).toBeNull();
  });

  it('narrows the search and keeps the other words', () => {
    const repo = (id: number, starred_at: string, tag: string): GraphNode => ({
      id, starred_at, ai_tags: [tag], full_name: `o/r${id}`, name: `r${id}`, owner: 'o', html_url: '', stargazers_count: id, cluster_id: 0, star_list_ids: [],
    });
    const search = createRepoSearch([repo(1, '2025-03-01T00:00:00Z', 'agent'), repo(2, '2024-03-01T00:00:00Z', 'agent'), repo(3, '2025-04-01T00:00:00Z', 'database')]);
    expect([...search('2025年收藏的 agent').keys()]).toEqual([1]);
    expect([...search('starred:2025').keys()].sort()).toEqual([1, 3]);
    expect([...search('-starred:2025').keys()]).toEqual([2]);
    expect(isOperatorOnlyQuery('2025年收藏的')).toBe(true);
    expect(parseQuery('starred:2025 agent').terms).toEqual(['agent']);
  });
});
