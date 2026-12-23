import { GraphCanvas } from '../graph/canvas';
import { avatarUrl, html, onAction, qs, type Raw } from '../html';
import { getLang, t } from '../i18n';
import { icon } from '../icons';
import { buildRecap, readPeriod, recapYears, type Period, type Recap } from '../recap';
import { currentRoute, href, mirror, onRoute } from '../router';
import { store } from '../store';
import type { GraphNode } from '../types';
import { avatarMarkup, compactCount, downloadFile, emptyState, errorState, formatDate, loadingState, reducedMotion, stripInlineCode } from './common';
import { drawRecapCard, notYet, showRecap } from './recapCard';

const REPLAY = { perRepo: 45, min: 2500, max: 10_000, lead: 500 };
const TOPIC_ROWS = 12;
const DOT = { min: 6, max: 22 };

const monthLabel = (month: string): string =>
  new Intl.DateTimeFormat(getLang(), { month: 'long', year: 'numeric', timeZone: 'UTC' }).format(new Date(`${month.slice(0, 7)}-01T00:00:00Z`));

/** A translated sentence with markup in its places. */
const sentence = (key: string, parts: Record<string, Raw>): Raw => {
  const template = t(key, Object.fromEntries(Object.keys(parts).map((k) => [k, `\u0001${k}\u0001`])));
  return html`${template.split('\u0001').map((piece, i) => (i % 2 ? parts[piece] : piece))}`;
};

export const mountRecap = (root: HTMLElement): (() => void) => {
  let map: GraphCanvas | null = null;
  let recap: Recap | null = null;
  /** How many of the period's repositories are on the map. */
  let shown = 0;
  let frame = 0;
  let playing = false;
  let saving = false;

  const clusterOf = (id: number) => store.data?.clusters.find((c) => c.id === id);
  const topic = (id: number): Raw => {
    const c = clusterOf(id);
    return html`<a class="recap-topic" href="${href('/', { cluster: String(id) })}"><span class="dot" style="--dot:${c?.color ?? ''}"></span>${c?.name ?? id}</a>`;
  };
  const topicName = (id: number): Raw => html`${clusterOf(id)?.name ?? id}`;

  const period = (): Period => readPeriod(currentRoute().params.get('year'), recapYears(store.nodes));
  const title = (p: Period) => (p === 'all' ? t('recap.title_all') : t('recap.title_year', { year: p }));

  const headline = (r: Recap, name: (id: number) => Raw): Raw => {
    if (r.period === 'all') {
      const [first, last] = [r.repos[0], r.repos[r.repos.length - 1]];
      return html`${t('recap.headline_all', { count: r.repos.length, from: monthLabel(first.starred_at!), to: monthLabel(last.starred_at!) })}`;
    }
    const lead = t('recap.starred', { count: r.repos.length });
    if (!r.focus) return html`${lead}`;
    const { now, was } = r.focus;
    const rest = was != null && was !== now ? sentence('recap.headline_shift', { was: name(was), now: name(now) }) : sentence(was == null ? 'recap.headline_first' : 'recap.headline_same', { now: name(now) });
    return html`${lead}${getLang() === 'zh' ? '，' : '. '}${rest}`;
  };

  /* ---- replay ------------------------------------------------------------ */

  const syncReplay = () => {
    if (!recap) return;
    const at = recap.repos[Math.max(0, shown - 1)];
    const month = at ? monthLabel(at.starred_at!) : '';
    qs(root, '[data-region="month"]').textContent = month;
    qs(root, '[data-region="count"]').textContent = t('search.repo_count', { count: recap.before.length + shown });
    const slider = qs<HTMLInputElement>(root, '[data-scrub]');
    slider.value = String(shown);
    slider.setAttribute('aria-valuetext', month);
  };
  const syncPlay = () => {
    const btn = qs(root, '[data-act="play"]');
    const label = t(playing ? 'recap.pause' : 'recap.play');
    btn.innerHTML = icon(playing ? 'pause' : 'play').value;
    btn.setAttribute('aria-label', label);
    btn.title = label;
  };
  const showUpTo = (count: number, instant = false) => {
    if (!recap || !map) return;
    shown = Math.max(0, Math.min(recap.repos.length, count));
    map.hide(notYet(recap, shown), instant);
    syncReplay();
  };
  const stop = () => {
    cancelAnimationFrame(frame);
    if (!playing) return;
    playing = false;
    syncPlay();
  };
  const play = () => {
    if (!recap?.repos.length) return;
    stop();
    const total = recap.repos.length;
    if (shown >= total) showUpTo(0, true);
    const from = shown;
    const duration = Math.min(REPLAY.max, Math.max(REPLAY.min, total * REPLAY.perRepo));
    const start = performance.now() + (from ? 0 : REPLAY.lead);
    playing = true;
    syncPlay();
    const step = (now: number) => {
      const next = Math.min(total, from + Math.floor((Math.max(0, now - start) / duration) * total));
      if (next !== shown) showUpTo(next);
      if (next >= total) stop();
      else frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
  };

  /* ---- sections ---------------------------------------------------------- */

  const interests = (r: Recap): Raw => {
    const rows = r.topics.slice(0, TOPIC_ROWS);
    const max = Math.max(1, ...rows.flatMap((row) => row.counts));
    const byYear = r.columns.every((c) => c.key.length === 4);
    const head = (key: string) =>
      key.length === 4 ? key : new Intl.DateTimeFormat(getLang(), { month: 'narrow', timeZone: 'UTC' }).format(new Date(`${key}-01T00:00:00Z`)).replace('月', '');
    return html`<section class="recap-section">
      <h2>${t('recap.interests')}</h2>
      <p class="muted small">${t('recap.interests_hint')}</p>
      <div class="recap-scroll"><table class="recap-matrix ${byYear ? 'is-years' : ''}" style="--columns:${r.columns.length}">
        <thead><tr><td></td>${r.columns.map((c) => html`<th scope="col" class="tabular" title="${c.key}">${head(c.key)}</th>`)}</tr></thead>
        <tbody>${rows.map((row) => {
          const c = clusterOf(row.clusterId);
          return html`<tr><th scope="row">${topic(row.clusterId)}</th>${row.counts.map((count, i) => {
            const { key, from, to } = r.columns[i];
            if (!count) return html`<td></td>`;
            const size = DOT.min + Math.sqrt(count / max) * (DOT.max - DOT.min);
            const label = `${c?.name ?? ''} · ${key}: ${t('search.repo_count', { count })}`;
            return html`<td><a href="${href('/', { cluster: String(row.clusterId), from, to })}" title="${label}" aria-label="${label}"><span class="recap-dot" style="--dot:${c?.color ?? ''};--size:${size.toFixed(1)}px"></span>${byYear ? html`<span class="small muted tabular">${count}</span>` : ''}</a></td>`;
          })}</tr>`;
        })}</tbody>
      </table></div>
      ${r.busiest ? html`<p>${sentence('recap.busiest', {
        month: html`${r.busiest.months.map((m, i) => html`${i ? (getLang() === 'zh' ? '、' : ', ') : ''}<a class="link-btn" href="${href('/', { from: m, to: m })}">${monthLabel(m)}</a>`)}`,
        count: html`${r.busiest.count}`,
      })}</p>` : ''}
    </section>`;
  };

  const repoRow = (repo: GraphNode, note: Raw | string): Raw => html`<li><a class="related-item" href="${href('/', { node: String(repo.id) })}">
    ${avatarMarkup(repo.owner, avatarUrl(repo.owner_avatar_url, 48), 'avatar avatar-sm')}
    <span class="related-body">
      <span class="related-title"><span class="truncate strong">${repo.name}</span></span>
      <span class="muted small clamp-2">${stripInlineCode(repo.ai_summary || repo.description || t('common.no_description'))}</span>
      <span class="dim small">${note}</span>
    </span>
    <span class="related-stars dim small tabular">${compactCount(repo.stargazers_count)}</span>
  </a></li>`;

  const sections = (r: Recap): Raw => html`
    ${r.topics.length ? interests(r) : ''}
    ${r.rediscover.length
      ? html`<section class="recap-section">
          <h2>${t('recap.rediscover')}</h2>
          <p class="muted small">${t('recap.rediscover_hint')}</p>
          <ul class="recap-list">${r.rediscover.map(({ repo, because }) => repoRow(repo, t('recap.because', { date: formatDate(repo.starred_at), repo: because.name })))}</ul>
        </section>`
      : ''}
    ${r.opened.length
      ? html`<section class="recap-section">
          <h2>${t(r.period === 'all' ? 'recap.opened_all' : 'recap.opened')}</h2>
          <ul class="recap-list">${r.opened.map(({ clusterId, repo }) => html`<li class="recap-first"><span class="dim tabular">${monthLabel(repo.starred_at!)}</span>${topic(clusterId)}<a class="truncate" href="${href('/', { node: String(repo.id) })}">${repo.full_name}</a></li>`)}</ul>
        </section>`
      : ''}`;

  /* ---- page -------------------------------------------------------------- */

  const renderPeriod = (autoplay: boolean) => {
    stop();
    const years = recapYears(store.nodes);
    recap = buildRecap(store.nodes, period(), store.weightedAdjacency, Date.parse(store.data!.generated_at) || Date.now());
    const r = recap;
    document.title = `${title(r.period)} · ${document.title.split(' · ').pop()}`;
    qs(root, '[data-region="head"]').innerHTML = html`
      <div class="recap-title">
        <h1 class="page-title">${title(r.period)}</h1>
        <div class="toggle-group" role="group" aria-label="${t('recap.period')}">${['all', ...years].map((y) => html`<button type="button" class="toggle-item tabular" data-act="period" data-id="${y}" aria-pressed="${y === r.period}">${y === 'all' ? t('recap.all') : y}</button>`)}</div>
        <button type="button" class="btn btn-primary recap-save" data-act="save">${icon('image')}<span>${t('recap.save')}</span></button>
      </div>
      <p class="recap-headline">${headline(r, topic)}</p>
      ${r.period === 'all' && r.path.length > 1
        ? html`<ol class="recap-path" aria-label="${t('recap.path')}">${r.path.map(({ year, clusterId }) => html`<li><button type="button" class="link-btn tabular" data-act="period" data-id="${year}">${year}</button>${topic(clusterId)}</li>`)}</ol>`
        : ''}
      <p class="recap-status small muted" role="status" data-region="status"></p>`.value;
    qs(root, '[data-region="body"]').innerHTML = sections(r).value;
    const slider = qs<HTMLInputElement>(root, '[data-scrub]');
    slider.max = String(r.repos.length);
    shown = autoplay && !reducedMotion() ? 0 : r.repos.length;
    showRecap(map!, r, shown);
    map!.fitVisible(0);
    syncReplay();
    if (!shown) play();
  };

  const renderFrame = () => {
    stop();
    map?.destroy();
    map = null;
    recap = null;
    if (store.loading) return void (root.innerHTML = loadingState().value);
    if (store.error) return void (root.innerHTML = errorState(store.error).value);
    if (!store.nodes.some((n) => n.starred_at)) return void (root.innerHTML = emptyState('history', t('recap.empty_title'), t('recap.empty')).value);
    const { data } = store;
    root.innerHTML = html`<div class="recap-page"><div class="recap-inner">
      <header class="recap-head" data-region="head"></header>
      <div class="recap-now" aria-hidden="true"><strong data-region="month"></strong><span class="muted tabular" data-region="count"></span></div>
      <div class="recap-stage" data-act="open"><div class="graph-host" data-region="map"></div></div>
      <div class="recap-controls">
        <button type="button" class="btn btn-outline btn-icon" data-act="play">${icon('play')}</button>
        <input type="range" min="0" value="0" data-scrub aria-label="${t('recap.scrub')}" />
      </div>
      <div data-region="body"></div>
    </div></div>`.value;
    map = new GraphCanvas(qs(root, '[data-region="map"]'), { onSelect: () => {}, onHover: () => {} });
    map.canvas.setAttribute('role', 'img');
    map.canvas.setAttribute('aria-label', t('recap.map_label'));
    map.setData(data!.nodes, data!.edges, data!.clusters, data!.cluster_edges);
    syncPlay();
    // Back from the map: the same place on the page, without the replay starting over.
    const top = history.state?.recapTop as number | undefined;
    renderPeriod(top == null);
    if (top) qs(root, '.recap-page').scrollTop = top;
  };
  const keepPlace = (e: Event) => {
    const page = root.querySelector('.recap-page');
    if (page && (e.target as Element).closest('a[href]')) history.replaceState({ ...history.state, recapTop: page.scrollTop }, '');
  };

  const save = async (btn: HTMLElement) => {
    if (!recap || !map || saving) return;
    const r = recap;
    saving = true;
    stop();
    showUpTo(r.repos.length);
    const label = qs(btn, 'span');
    const status = qs(root, '[data-region="status"]');
    label.textContent = t('recap.saving');
    status.textContent = '';
    const plain = document.createElement('p');
    plain.innerHTML = headline(r, topicName).value;
    const blob = await drawRecapCard(r, title(r.period), plain.textContent ?? '', map);
    saving = false;
    if (!label.isConnected) return;
    label.textContent = t('recap.save');
    if (!blob) return void (status.textContent = t('recap.save_failed'));
    const name = `mynebula-recap-${r.period}.png`;
    const file = new File([blob], name, { type: 'image/png' });
    // A phone's share sheet can post the picture or save it to the photo library; a download can do neither.
    if (window.matchMedia('(pointer: coarse)').matches && navigator.canShare?.({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: title(r.period) });
        return;
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
      }
    }
    downloadFile(name, blob, 'image/png');
  };

  /** The repository drawn at a point of the map. */
  const repoAt = (x: number, y: number): GraphNode | undefined =>
    recap && map
      ? [...recap.before, ...recap.repos.slice(0, shown)].reverse().find(({ id }) => {
          const r = map!.avatarRect(id);
          return r && Math.hypot(x - (r.left + r.right) / 2, y - (r.top + r.bottom) / 2) <= Math.max(r.width / 2, 10);
        })
      : undefined;
  const onPoint = (e: PointerEvent) => {
    const stage = (e.target as Element).closest<HTMLElement>('.recap-stage');
    if (!stage || e.pointerType === 'touch') return;
    const repo = repoAt(e.clientX, e.clientY);
    stage.style.cursor = repo ? 'pointer' : '';
    stage.title = repo?.full_name ?? '';
  };

  renderFrame();
  const onInput = (e: Event) => {
    const input = e.target as HTMLInputElement;
    if (!input.matches('[data-scrub]')) return;
    stop();
    showUpTo(Number(input.value));
  };
  root.addEventListener('input', onInput);
  root.addEventListener('click', keepPlace);
  root.addEventListener('pointermove', onPoint);
  const cleanups = [
    store.subscribe(['data'], renderFrame),
    onRoute((route) => {
      if (route.path === '/recap' && recap && period() !== recap.period) renderPeriod(false);
    }),
    onAction(root, 'click', {
      retry: () => void store.load(),
      play: () => (playing ? stop() : play()),
      period: (btn) => {
        const next = btn.dataset.id ?? 'all';
        if (next === recap?.period) return;
        mirror('/recap', next === 'all' ? {} : { year: next }, true);
        renderPeriod(true);
        qs(root, `.toggle-item[data-id="${next}"]`)?.focus({ preventScroll: true });
      },
      open: (_, e) => {
        const { clientX, clientY } = e as MouseEvent;
        const repo = repoAt(clientX, clientY);
        if (!repo) return;
        history.replaceState({ ...history.state, recapTop: qs(root, '.recap-page').scrollTop }, '');
        location.hash = href('/', { node: String(repo.id) });
      },
      save: (btn) => void save(btn),
    }),
  ];
  return () => {
    stop();
    map?.destroy();
    root.removeEventListener('input', onInput);
    root.removeEventListener('click', keepPlace);
    root.removeEventListener('pointermove', onPoint);
    cleanups.forEach((fn) => fn());
  };
};
