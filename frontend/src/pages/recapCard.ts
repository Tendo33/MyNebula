import { GraphCanvas } from '../graph/canvas';
import { canvasTheme, readableInk } from '../graph/style';
import { t } from '../i18n';
import type { Recap } from '../recap';
import { site } from '../site';
import { store } from '../store';
import type { ClusterInfo } from '../types';

const WIDTH = 1080;
const HEIGHT = 1350;
const MARGIN = 72;
const MAP = { top: 324, height: 700 };
const TOPICS = 6;
const FONT = "'Geist', system-ui, -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif";

/** The recap as one portrait picture: title, map, and the leading topics. */
export const drawRecapCard = async (recap: Recap, title: string, headline: string, source: GraphCanvas): Promise<Blob | null> => {
  const { data } = store;
  if (!data) return null;
  const host = document.createElement('div');
  // Laid out for the card, not for the window, so a phone saves the same picture as a desktop.
  host.style.cssText = `position:fixed;left:-9999px;top:0;width:${WIDTH - MARGIN}px;height:${MAP.height}px;pointer-events:none`;
  host.setAttribute('aria-hidden', 'true');
  document.body.appendChild(host);
  const map = new GraphCanvas(host, { onSelect: () => {}, onHover: () => {} });
  try {
    map.borrowAvatars(source);
    map.setData(data.nodes, data.edges, data.clusters, data.cluster_edges);
    showRecap(map, recap);
    map.fitVisible(0);
    await map.settled();
    const out = document.createElement('canvas');
    out.width = WIDTH;
    out.height = HEIGHT;
    const g = out.getContext('2d');
    if (!g) return null;
    const dark = document.documentElement.classList.contains('dark');
    const theme = canvasTheme(dark);
    const fit = (text: string, max: number) => {
      if (g.measureText(text).width <= max) return text;
      let cut = text;
      while (cut && g.measureText(`${cut}…`).width > max) cut = cut.slice(0, -1);
      return `${cut}…`;
    };
    const write = (text: string, x: number, y: number, font: string, color: string, max = WIDTH - MARGIN * 2) => {
      g.font = `${font} ${FONT}`;
      g.fillStyle = color;
      g.fillText(fit(text, max), x, y);
    };
    g.fillStyle = theme.canvas;
    g.fillRect(0, 0, WIDTH, HEIGHT);
    write(site.name, MARGIN, 108, '500 28px', theme.labelMuted);
    write(title, MARGIN, 190, '600 64px', theme.labelText);
    // Two lines at most. The names in it are short, so breaking between characters is enough for Chinese; Latin breaks at a space.
    g.font = `400 32px ${FONT}`;
    let cut = headline.length;
    while (cut > 1 && g.measureText(headline.slice(0, cut)).width > WIDTH - MARGIN * 2) cut -= 1;
    if (cut < headline.length) {
      const stop = headline.slice(0, cut + 1).lastIndexOf(' ');
      if (stop > cut * 0.5) cut = stop;
    }
    write(headline.slice(0, cut).trim(), MARGIN, 250, '400 32px', theme.labelMuted);
    write(headline.slice(cut).trim(), MARGIN, 294, '400 32px', theme.labelMuted);
    g.drawImage(map.canvas, MARGIN / 2, MAP.top, WIDTH - MARGIN, MAP.height);

    const clusters = new Map<number, ClusterInfo>(data.clusters.map((c) => [c.id, c]));
    const half = (WIDTH - MARGIN * 2) / 2;
    write(t('recap.card_topics'), MARGIN, 1096, '400 24px', theme.labelMuted);
    recap.topics.slice(0, TOPICS).forEach(({ clusterId, total }, i) => {
      const cluster = clusters.get(clusterId);
      if (!cluster) return;
      const x = MARGIN + (i % 2) * half;
      const y = 1150 + Math.floor(i / 2) * 52;
      g.fillStyle = cluster.color;
      g.beginPath();
      g.arc(x + 9, y - 10, 9, 0, Math.PI * 2);
      g.fill();
      write(cluster.name, x + 34, y, '500 28px', readableInk(cluster.color, dark), half - 130);
      const at = x + 34 + g.measureText(fit(cluster.name, half - 130)).width + 16;
      write(String(total), at, y, '400 28px', theme.labelMuted);
    });
    if (site.url) write(site.url.replace(/^https?:\/\//, '').replace(/\/+$/, ''), MARGIN, 1310, '400 24px', theme.labelMuted);
    return await new Promise((resolve) => out.toBlob(resolve, 'image/png'));
  } catch {
    return null;
  } finally {
    map.destroy();
    host.remove();
  }
};

/** What the map shows once the period is over: its repositories lit, earlier ones faint, later ones absent. */
export const showRecap = (map: GraphCanvas, recap: Recap, shown = recap.repos.length, instant = true): void => {
  map.hide(notYet(recap, shown), instant);
  map.setView({ visible: new Set(recap.repos.map((n) => n.id)), selectedId: null, showTrajectories: store.settings.showTrajectories, hqRendering: store.settings.hqRendering, showClusterLabels: true });
  if (instant) map.hide(notYet(recap, shown), true);
};

/** Everything starred after the `shown`-th repository of the period. */
export const notYet = (recap: Recap, shown: number): Set<number> => {
  const there = new Set([...recap.before, ...recap.repos.slice(0, shown)].map((n) => n.id));
  return new Set(store.nodes.filter((n) => n.starred_at && !there.has(n.id)).map((n) => n.id));
};
