/**
 * Time in a query: "去年收藏的 agent", "last month", "2025年6月", `starred:2025-06`.
 * People remember when they saved something better than what it was called.
 */
export type TimeField = 'starred' | 'updated';
export interface TimeWindow {
  field: TimeField;
  /** Inclusive ISO days; a missing side is open. */
  from?: string;
  to?: string;
  /** Everything outside it: `-updated:2025`. */
  not?: boolean;
}

const DAY = 86_400_000;
const STALE_MONTHS = 6;
const RECENT_MONTHS = 3;

const iso = (ms: number): string => new Date(ms).toISOString().slice(0, 10);
const pad = (n: number): string => String(n).padStart(2, '0');
const lastDay = (year: number, month: number): number => new Date(Date.UTC(year, month, 0)).getUTCDate();
const year = (y: number): Range => ({ from: `${y}-01-01`, to: `${y}-12-31` });
const day = (y: number, m: number, d: number): Range | null => (d <= lastDay(y, m) ? { from: `${y}-${pad(m)}-${pad(d)}`, to: `${y}-${pad(m)}-${pad(d)}` } : null);
const month = (y: number, m: number): Range => ({ from: `${y}-${pad(m)}-01`, to: `${y}-${pad(m)}-${pad(lastDay(y, m))}` });
/** The same day `months` earlier, or that month's last day when it has no such day. */
const monthsBefore = (now: number, months: number): string => {
  const d = new Date(now);
  const at = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() - months, 1));
  return `${iso(at.getTime()).slice(0, 8)}${pad(Math.min(d.getUTCDate(), lastDay(at.getUTCFullYear(), at.getUTCMonth() + 1)))}`;
};

interface Range {
  from?: string;
  to?: string;
}

const ZH_NUMBERS: Record<string, number> = { 一: 1, 两: 2, 二: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9, 十: 10, 十一: 11, 十二: 12, 几: 3, a: 1, an: 1, one: 1, two: 2, few: 3, three: 3, four: 4, five: 5, six: 6 };
const EN_MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'];
const NUM = '(\\d{1,3}|十[一二]?|[一二两三四五六七八九几]|a|an|one|two|few|three|four|five|six)';
const EN_MONTH = '(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)';
const YEAR = '(20\\d{2})';
const ago = (now: number, n: number, unit: string): string => {
  if (/^(天|日|day)/.test(unit)) return iso(now - n * DAY);
  if (/^(周|星期|week)/.test(unit)) return iso(now - n * 7 * DAY);
  return monthsBefore(now, /^(年|year)/.test(unit) ? n * 12 : n);
};
const amount = (raw: string): number => ZH_NUMBERS[raw] ?? Number.parseInt(raw, 10);
const UNIT = '(天|日|周|个?星期|个?月|年|days?|weeks?|months?|years?)';
const unitOf = (raw: string): string => raw.replace(/^个/, '');

/** "6月" is a calendar month; six months are "6个月". */
const NOT_MONTH = '(?!(?:\\d+|[一二三四五六七八九十]+)\\s*月)';
/** "24年" found inside "2024年", or "6月" after "去年". Checked by hand: Safari before 16.4 cannot parse a lookbehind. */
const insideYear = (m: RegExpMatchArray): boolean => /[\d年]/.test(m.input![m.index! - 1] ?? '');

/** "stale" in "actions/stale", or "2024-10" in "sonnet-2024-10": part of a name, not a time. */
const insideName = (m: RegExpMatchArray): boolean => {
  const [before, after] = [m.input!.slice(0, m.index), m.input!.slice(m.index! + m[0].length)];
  return (/^\w/.test(m[0]) && /[-/_.@#+]$/.test(before)) || (/\w$/.test(m[0]) && /^(?:[-/_@#+]|\.\w)/.test(after));
};

/** Nothing was pushed for a while: "半年没更新", "停更", "unmaintained". */
const STALE: [RegExp, (m: RegExpMatchArray, now: number) => Range | null][] = [
  [/半年(?:多|以上)?(?:都)?(?:没有?|未)(?:更新|维护|提交)(?:过)?/, (_, now) => ({ to: monthsBefore(now, 6) })],
  [new RegExp(`(?:最近|近|过去)?${NOT_MONTH}${NUM}${UNIT}(?:多|以上)?(?:都)?(?:没有?|未)(?:更新|维护|提交)(?:过)?`), (m, now) => insideYear(m) ? null : ({ to: ago(now, amount(m[1]), unitOf(m[2])) })],
  [new RegExp(`(?:not updated|no commits|no updates) (?:in|for) (?:over )?${NUM} ${UNIT}`), (m, now) => ({ to: ago(now, amount(m[1]), m[2]) })],
  [/(?:很久|好久|长期|长时间|已经)(?:都)?(?:没有?|未)(?:人)?(?:更新|维护|提交)(?:过)?|停更|停止维护|没人维护|\b(?:stale|unmaintained|abandoned)\b/, (_, now) => ({ to: monthsBefore(now, STALE_MONTHS) })],
];

const WHEN: [RegExp, (m: RegExpMatchArray, now: number, y: number, mo: number) => Range | null][] = [
  [new RegExp(`${YEAR}\\s*年\\s*(1[0-2]|0?[1-9])\\s*月\\s*(3[01]|[12]\\d|0?[1-9])\\s*[日号]`), (m) => day(+m[1], +m[2], +m[3])],
  [new RegExp(`\\b(?:on )?${YEAR}-(0[1-9]|1[0-2])-(3[01]|[12]\\d|0[1-9])\\b`), (m) => day(+m[1], +m[2], +m[3])],
  [new RegExp(`${YEAR}\\s*年?\\s*(?:到|至|~|—|-|to|through)\\s*${YEAR}(?:\\s*年|\\b(?!-))`), (m) => ({ from: `${m[1]}-01-01`, to: `${m[2]}-12-31` })],
  [new RegExp(`\\b(?:before|after|until|since) ${YEAR}\\b(?!-)`), (m) => {
    const at = year(+m[1]);
    if (m[0].startsWith('since')) return { from: at.from };
    if (m[0].startsWith('after')) return { from: `${+m[1] + 1}-01-01` };
    return { to: m[0].startsWith('until') ? at.to : `${+m[1] - 1}-12-31` };
  }],
  [/半年(?:以前|之前|前)/, (_, now) => ({ to: monthsBefore(now, 6) })],
  // Not "6月以前", which is a calendar month.
  [new RegExp(`${NOT_MONTH}${NUM}\\s*${UNIT}(?:以前|之前|前)(?!端)`), (m, now) => (insideYear(m) ? null : { to: ago(now, amount(m[1]), unitOf(m[2])) })],
  [new RegExp(`\\b(?:over |more than )?${NUM} ${UNIT} ago\\b`), (m, now) => ({ to: ago(now, amount(m[1]), m[2]) })],
  [/\bpast (year|month|week)\b/, (m, now) => ({ from: ago(now, 1, m[1]) })],
  [new RegExp(`${YEAR}\\s*年\\s*(1[0-2]|0?[1-9])\\s*月份?`), (m) => month(+m[1], +m[2])],
  [new RegExp(`(?:${YEAR}\\s*年|(前年|去年|今年))的?\\s*([上下])半年`), (m, _, y) => {
    const at = m[1] ? +m[1] : y - ['今年', '去年', '前年'].indexOf(m[2]);
    return m[3] === '上' ? { from: `${at}-01-01`, to: `${at}-06-30` } : { from: `${at}-07-01`, to: `${at}-12-31` };
  }],
  [new RegExp(`${YEAR}\\s*年度?`), (m) => year(+m[1])],
  [/(前年|去年|今年)(?:的)?\s*(?:(1[0-2]|0?[1-9])\s*月份?)?/, (m, _, y) => {
    const at = y - ['今年', '去年', '前年'].indexOf(m[1]);
    return m[2] ? month(at, +m[2]) : year(at);
  }],
  [/上个?月/, (_, __, y, mo) => (mo === 1 ? month(y - 1, 12) : month(y, mo - 1))],
  [/这个?月|本月|当月/, (_, __, y, mo) => month(y, mo)],
  [/上个?(?:周|星期|礼拜)/, (_, now) => week(now, 1)],
  [/(?:这个?|本)(?:周|星期|礼拜)/, (_, now) => week(now, 0)],
  [/昨天/, (_, now) => ({ from: iso(now - DAY), to: iso(now - DAY) })],
  [/今天/, (_, now) => ({ from: iso(now), to: iso(now) })],
  [/(?:最近|近|过去)半年/, (_, now) => ({ from: monthsBefore(now, 6) })],
  [new RegExp(`(?:最近|近|过去)\\s*${NUM}\\s*${UNIT}(?:内|以内|里)?`), (m, now) => ({ from: ago(now, amount(m[1]), unitOf(m[2])) })],
  [new RegExp(`(?:in|over|within)?\\s*\\b(?:the )?(?:last|past) ${NUM} ${UNIT}`), (m, now) => ({ from: ago(now, amount(m[1]), m[2]) })],
  [/\b(?:in |from |during )?(last|this) (year|month|week)\b(?! in )/, (m, now, y, mo) => {
    const back = m[1] === 'last' ? 1 : 0;
    if (m[2] === 'year') return year(y - back);
    if (m[2] === 'week') return week(now, back);
    return mo - back < 1 ? month(y - 1, 12) : month(y, mo - back);
  }],
  [new RegExp(`\\b(?:in |from |during )?${EN_MONTH} ${YEAR}\\b`), (m) => month(+m[2], EN_MONTHS.indexOf(m[1].slice(0, 3)) + 1)],
  [new RegExp(`\\b(?:in |from |during )?${YEAR}-(0[1-9]|1[0-2])\\b`), (m) => month(+m[1], +m[2])],
  [new RegExp(`\\b(?:in|from|during) ${YEAR}\\b`), (m) => year(+m[1])],
  [new RegExp(`^${YEAR}$`), (m, _, y) => (+m[1] <= y ? year(+m[1]) : null)],
  [/\byesterday\b/, (_, now) => ({ from: iso(now - DAY), to: iso(now - DAY) })],
  // On its own it is a common word in names.
  [/\btoday\b/, (m, now) => (/\b(?:starred|saved|added|updated)\b/.test(m.input!) ? { from: iso(now), to: iso(now) } : null)],
  // A bare month is the latest one that has begun.
  [/(1[0-2]|0?[1-9])\s*月份?(?![\d天])/, (m, _, y, mo) => (insideYear(m) ? null : month(+m[1] > mo ? y - 1 : y, +m[1]))],
  [/最近(?!邻|公共|点(?!星))|近期|\brecent(?:ly)?\b|\blately\b/, (_, now) => ({ from: monthsBefore(now, RECENT_MONTHS) })],
];

/** Monday to Sunday, `back` weeks ago. */
function week(now: number, back: number): Range {
  const monday = now - ((new Date(now).getUTCDay() + 6) % 7) * DAY - back * 7 * DAY;
  return { from: iso(monday), to: iso(monday + 6 * DAY) };
}

/** "2024年以前", "before june 2025": the range named is one end of the one that is meant. */
const BEFORE_ZH = /^\s*(?:以前|之前|前(?!端))/;
const SINCE_ZH = /^\s*(?:以后|之后|以来|至今|起)/;
const SIDE_EN = /\b(before|until|after|since) $/;
/** "上周没更新", "2025年以来没更新": the last commit is from before it. */
const UNTOUCHED = /^\s*(?:以来|以后|之后|起|后)?(?:就|都|一直)?(?:没有?|未)(?:再)?(?:更新|维护|提交)(?:过)?/;
const UNTOUCHED_EN = /\b(?:not updated|no commits|no updates) $/;
const shift = (day: string, by: number) => iso(Date.parse(day) + by * DAY);
const sided = (text: string, m: { 0: string; index?: number }, range: Range): { range: Range; start: number; end: number; updated?: boolean } => {
  const [start, end] = [m.index!, m.index! + m[0].length];
  if (range.from) {
    const untouched = text.slice(end).match(UNTOUCHED);
    const en = text.slice(0, start).match(UNTOUCHED_EN) ?? text.slice(0, start).match(/\b(?:not updated|no commits|no updates) since $/);
    if (untouched || en) return { range: { to: shift(range.from, -1) }, start: en?.index ?? start, end: end + (untouched?.[0].length ?? 0), updated: true };
  }
  if (range.from && range.to) {
    const tail = text.slice(end);
    const en = text.slice(0, start).match(SIDE_EN);
    const before = tail.match(BEFORE_ZH);
    const since = tail.match(SINCE_ZH);
    if (before) return { range: { to: shift(range.from, -1) }, start, end: end + before[0].length };
    if (since) return { range: { from: range.from }, start, end: end + since[0].length };
    if (en) return { range: en[1] === 'since' ? { from: range.from } : en[1] === 'after' ? { from: shift(range.to, 1) } : { to: en[1] === 'until' ? range.to : shift(range.from, -1) }, start: en.index!, end };
  }
  return { range, start, end };
};

const UPDATED = /(?:有|还在)?(?:更新|维护|提交)过?的?|\b(?:updated|maintained)\b|\bactive(?=\s{2}|\s*$)/;
const STARRED = /(?:我)?(?:新)?(?:收藏|加星|标星|星标|点星|关注)\s*(?:过|了)?的?|(?:我)?star\s*(?:过的?|了的?|的)|\b(?:i )?(?:starred|saved|added|bookmarked)\b/;

const BARE_MONTH = /^(1[0-2]|0?[1-9])\s*月份?(?:\s*(3[01]|[12]\d|0?[1-9])\s*[日号])?/;
type Read = (m: RegExpMatchArray, range: (typeof WHEN)[number][1]) => Range | null;
interface Span {
  range: Range;
  start: number;
  end: number;
}
const spanAcross = (text: string, link: RegExpMatchArray, at: Read): Span | null => {
  const [left, right] = [text.slice(0, link.index), text.slice(link.index! + link[0].length)];
  for (const [pattern, range] of WHEN) {
    const m = left.match(pattern);
    const from = m && m.index! + m[0].length === left.length ? at(m, range) : null;
    if (!m || !from?.from || !from.to) continue;
    const until = (to: string | undefined, length: number) => (to && to >= from.from! ? { range: { from: from.from, to }, start: m.index!, end: text.length - right.length + length } : null);
    const bare = right.match(BARE_MONTH);
    if (bare) {
      // "去年11月到2月" ends in the first February after it began.
      const [y, mo] = from.from.split('-').map(Number);
      const ends = +bare[1] < mo ? y + 1 : y;
      return until((bare[2] ? day(ends, +bare[1], +bare[2]) : month(ends, +bare[1]))?.to, bare[0].length);
    }
    for (const [other, otherRange] of WHEN) {
      const n = right.match(other);
      const span = n?.index === 0 && until(at(n, otherRange)?.to, n[0].length);
      if (span) return span;
    }
  }
  return null;
};
/** "1月到3月", "去年到今年": one window from the first to the second, or null when no two times are joined. */
const readSpan = (text: string, at: Read): Span | null => {
  for (const link of text.matchAll(/\s*(?:到|至|~|—| to | through )\s*/g)) {
    const span = spanAcross(text, link, at);
    if (span) return span;
  }
  return null;
};
/** What leads into a time and means nothing without it: "从去年", "好几个月", "a few months". */
const LEAD = /(?:自从|从|(?:^|\s)自|大概|大约|\b(?:a|from))\s*$/;
/** The text before a time that starts at `at`. "好" goes only with "几": in "偏好 去年" it is half a word. */
const before = (text: string, at: number): string => text.slice(0, at).replace(text[at] === '几' ? /好$/ : LEAD, ' ');
/** "去年 star agent": after a Chinese time it is the verb; "star history" is a name. */
const STAR_AFTER = /^\s*star(?![\w-])\s*(?:过|了)?的?/;

/** Take the first time expression out of `text`. `now` is local time; both sides of a window are whole days. */
export const readTime = (text: string, now = Date.now()): { window: TimeWindow; rest: string } | null => {
  // Shift to local time once, so every UTC getter below reads the visitor's calendar.
  const local = now - new Date(now).getTimezoneOffset() * 60_000;
  const cut = (source: string, m: RegExpMatchArray) => `${before(source, m.index!)} ${source.slice(m.index! + m[0].length)}`;
  const tidy = (rest: string) => rest.replace(/(^|\s)的/g, ' ').replace(/\s+/g, ' ').trim();

  for (const [pattern, range] of STALE) {
    const m = text.match(pattern);
    const found = m && !insideName(m) && range(m, local);
    if (found) return { window: { field: 'updated', ...found }, rest: tidy(cut(text, m).replace(STARRED, ' ')) };
  }
  const d = new Date(local);
  const at: Read = (m, range) => (insideName(m) ? null : range(m, local, d.getUTCFullYear(), d.getUTCMonth() + 1));
  const finish = ({ range: meant, start, end, updated }: ReturnType<typeof sided>) => {
    const tail = text.slice(end);
    const rest = `${before(text, start)} ${/[^\x00-\x7f]\s*$/.test(text.slice(0, end)) ? tail.replace(STAR_AFTER, ' ') : tail}`;
    const verb = rest.match(STARRED) ?? rest.match(UPDATED);
    const field: TimeField = updated ? 'updated' : verb && !STARRED.test(rest) ? 'updated' : 'starred';
    return { window: { field, ...meant }, rest: tidy(verb ? cut(rest, verb) : rest) };
  };
  const span = readSpan(text, at);
  if (span) return finish(sided(text, { 0: text.slice(span.start, span.end), index: span.start }, span.range));
  for (const [pattern, range] of WHEN) {
    const m = text.match(pattern);
    const found = m && at(m, range);
    if (found) return finish(sided(text, m, found));
  }
  return null;
};

/** `2025`, `2025-06`, `2025-06-11`, `>2025-06`, `<2025`, or `2025-01..2025-06` as whole days. */
export const readTimeValue = (value: string): Range | null => {
  const span = (v: string): Range | null => {
    const m = v.match(/^(20\d{2})(?:-(0[1-9]|1[0-2])(?:-(0[1-9]|[12]\d|3[01]))?)?$/);
    if (!m) return null;
    if (m[3]) return { from: v, to: v };
    return m[2] ? month(+m[1], +m[2]) : year(+m[1]);
  };
  const [a, b] = value.split('..');
  if (b !== undefined) {
    const [from, to] = [span(a), span(b)];
    return from && to ? { from: from.from, to: to.to } : null;
  }
  const m = value.match(/^(>=?|<=?)?(.+)$/);
  const at = m && span(m[2]);
  if (!at) return null;
  if (!m[1]) return at;
  if (m[1].startsWith('>')) return { from: m[1] === '>=' ? at.from : iso(Date.parse(at.to!) + DAY) };
  return { to: m[1] === '<=' ? at.to : iso(Date.parse(at.from!) - DAY) };
};

/** Compared by the visitor's calendar, which is also how the dates are shown. */
const localDay = (value: string): string => {
  const d = new Date(value);
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
};

export const inWindow = ({ from, to, not }: TimeWindow, value: string | null | undefined): boolean => {
  if (!value) return false;
  const on = localDay(value);
  return ((!from || on >= from) && (!to || on <= to)) !== Boolean(not);
};

export const inTimes = (times: readonly TimeWindow[], repo: { starred_at?: string | null; last_commit_time?: string | null }): boolean =>
  times.every((w) => inWindow(w, w.field === 'starred' ? repo.starred_at : repo.last_commit_time));
