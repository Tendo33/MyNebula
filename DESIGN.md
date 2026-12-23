---
name: MyNebula
description: Geist / Vercel ink-on-canvas for a GitHub Stars graph app
colors:
  primary: "#171717"
  on-primary: "#ffffff"
  canvas: "#fafafa"
  hover: "#f2f2f2"
  elevated: "#ffffff"
  ink: "#171717"
  body: "#4d4d4d"
  mute: "#696969"
  hairline: "#ebebeb"
  link: "#0070f3"
  dark-canvas: "#0a0a0a"
  dark-hover: "#171717"
  dark-elevated: "#111111"
  dark-ink: "#ededed"
  dark-body: "#a1a1a1"
  dark-mute: "#999999"
  dark-hairline: "#2e2e2e"
  dark-link: "#47a8ff"
typography:
  body:
    fontFamily: "Geist"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.5
  small:
    fontFamily: "Geist"
    fontSize: "12px"
    fontWeight: 400
  heading:
    fontFamily: "Geist"
    fontSize: "16px"
    fontWeight: 600
    letterSpacing: "-0.02em"
  title:
    fontFamily: "Geist"
    fontSize: "20px"
    fontWeight: 600
    letterSpacing: "-0.02em"
  mono:
    fontFamily: "ui-monospace"
    fontSize: "14px"
rounded:
  xs: "4px"
  sm: "6px"
  md: "12px"
  full: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "24px"
  xl: "32px"
---

# MyNebula Design Source

The visual language is Vercel's Geist app chrome: near-white canvas, one near-black ink, 1px hairlines, 6px square controls. Tokens live as CSS variables at the top of `frontend/src/styles.css`; `html.dark` swaps them.

This is an **Operate** surface, not a marketing page: no hero mesh, no pill CTAs.

## Product Context

People explore their own or a shared GitHub Stars graph. The shell must stay out of the way: scan, filter, open a repository.

## Type

- Geist Sans, self-hosted Latin subset only (`frontend/src/assets/geist-latin.woff2`); Chinese and other scripts use the system face. Monospace is the system mono and only for code.
- Four sizes: 12px (meta, captions, table headers), 14px (body, controls, table), 16px (section headings), 20px (page title and the open repository's name). Weight 400 / 500 for labels / 600 for headings. The map is the exception: its names are drawn at sizes that follow the zoom level.
- Numbers in counts, tables, and dates use tabular figures.
- `html` is 16px so rem matches the control grid; body text is 14px. Chinese drops the negative tracking used on Latin headings and gets 1.6–1.7 line-height where text runs long.

## Visual Language

- Canvas `#fafafa`, ink `#171717`, hairline `#ebebeb`; elevated white only for floating layers.
- Primary actions fill with ink. Only things that take input or open a menu (search, selects, outline buttons) have a 1px outline; chips, badges, code, and list rows use a quiet fill, and a selected row or chip uses `--selected`.
- In-app controls are 6px squares — buttons, inputs, selects, chips, and badges share `--radius`. Do not use marketing pills in Graph / Data / Settings; `999px` is only for the switch track and avatars.
- Color is reserved for links (`#0070f3`), graph selection, topic hues, and semantic states. A topic's colour appears only on its avatar rings and dots, its name on the map, and its marker in lists; never as an area fill. No ivory, no indigo chrome, no nebula gradients.

## Dark

Same system inverted: canvas `#0a0a0a`, ink `#ededed`, hairline `#2e2e2e`, primary button light-on-dark. Canvas-drawn labels switch to the dark ink too, and topic names are lightened or darkened until they reach 4.6:1.

## Focus and touch

- Every control shows a 2px link-blue outline on keyboard focus; framed inputs show it on the frame, not the inner field.
- On coarse pointers, controls and rail rows grow to 40px.

## Components

In-app chrome is hand-written CSS in `frontend/src/styles.css`, mapped to these tokens:

- `.btn` primary / outline / ghost / icon: 6px squares, 32px tall (primary ink fill, outline hairline)
- Structure comes from alignment and spacing first, then a hairline between major regions. Rows inside a section have no rules, except in the Data table. Floating layers (hover card, node list, palette, menus) are elevated by shadow.
- `.search-input`, `.select` (custom combobox trigger + floating listbox), `.switch`, `.toggle-group`, `.table`, `.chip`. Every export goes through one `exportMenu()` select: picking a format downloads it.
- The shell is one 48px top bar: a 20px site mark beside the wordmark, Graph / Data / Recap / Settings tabs with an ink underline, and the search button. No sidebar, no breadcrumb. Name and mark come from `site.config.json`, so a fork's own identity appears without code changes.
- **One search.** The top-bar button and `⌘K` open the search dialog everywhere; `/` opens it on Graph. Results say why they matched (name, tag, language, summary). Time in plain words is read too (“去年收藏的 agent”, “last month”); a line above the results states the dates it was read as, and dates take the place of stars in the rows. `Enter` opens the selected result; `Shift+Enter` or the first row shows every match on the graph or in the table, where the query becomes a chip that can be reopened or cleared. Data keeps its table search field because it filters as you type; all of them share `searchIndex.ts`.
- **Graph rail.** Topics are the navigation and are always open, up to 12 before "show more". Opening one shows its sub-topics, description, keywords, and a link to the table. My Lists and Languages start collapsed below. The timeline is pinned to the foot of the rail so it is never cut off. Under the bars each year is a button, because one bar is too narrow to tap. A chosen range can be moved a month at a time with the arrows beside it. A closed rail puts the number of active filters on its toggle.
- **Map, by distance.** Far: every repository's avatar with a ring in its topic colour, large topic names, and a few repository names per topic. An avatar's size follows its stars but stops short of its nearest neighbour, so none overlap; with avatars off it is a dot in the topic colour. Middle: more names, by stars. Near (zoom about 2): stars and language, then summaries. Labels are placed in screen space and never overlap each other or cover an avatar; one that does not fit is not drawn. That includes the hovered one, which the hover card names; the card moves to the lower corner when the avatar is under it. No territories, pills, or background pattern.
- **Selection.** The strongest neighbours form a ring around the repository and weaker or second-step ones an outer ring, sized to the free canvas; on a low stage they share one ring. Each is seated with its avatar and name together, strongest first, at the nearest free place, so no avatar or name touches another at any width; one that finds no place is left out. Everything else fades. Closing returns to the exact view from before.
- **Details** (24rem) answer "what is this" first: name, then a row of buttons for GitHub, DeepWiki and zRead (keys `G` `D` `Z`) and the clone command, the full summary with the author's own line under it, and tags; then stars, language, topic, lists, and dates; then related repositories.
- Below 1200px the rail gives way to open details. Below 900px the rail overlays the canvas and starts closed. Below 640px details take the lower half and the map keeps the upper half.
- **Layout** is one force simulation in `shared/layout-forces.ts`, run ahead of time by the pipeline and in the browser only for graphs saved without coordinates. It keeps each topic an island with room for its name. Nothing moves at rest.
- Page edge: the top bar and the graph rail's text start at one `--gutter` (20px, 16px on phones), which is also the least margin anywhere. Data and Settings are pages to read, so their column is centred with wider margins: about 6% a side on Data as long as the table keeps its 64rem, and more once the column reaches `--content-max` (88rem).
- **Data**: one row with the title, count, search, two selects, and the export menu (search and selects drop to a second row when the column is under 68rem), a borderless row of topics, then the table. Header labels, cells, and hairlines share the page edge; the row fill reaches 12px past it. Sort arrows hang outside the label so labels stay on their column. Selecting a row opens the same details panel (kept in the URL as `node`); language and last commit step aside meanwhile. Dates are numeric in zh.
- **Compare** (`#/compare?ids=`): no tab of its own; reached from a repository's related list, from search results, or by link. One column per repository, up to four, one hairline per fact. The single highest star count and the newest commit are bold and say so; ties say nothing. The names stay on top while the facts scroll under them. On a phone each fact's label is a row of its own and the columns scroll sideways.
- **Recap** (`#/recap?year=`): a 72rem column that reads downwards. The map comes first, fixed in place so the page keeps the wheel and the swipe, with a click opening the repository under it: this period's repositories are lit, earlier ones faint, later ones absent until their month comes. Below it, one dot per topic and column whose area is the count, always linked to those repositories on the map. The saved image is 1080×1350 whatever the window.
- **Settings**: a 56rem column. Section headings sit in a 9rem left column on the first baseline of their content; hairlines separate sections only. Site is a form: the write key comes first, is never published, and unlocks the collapsed fields. A field owned by a `SITE_*` variable is locked.

Do not add a UI framework or component library. Topic markers take their hue inline because colours come from the graph.

## Motion

Motion is limited to four things. Each can be interrupted and continues from where it is:

1. **Zoom**: the camera eases, and avatars grow and names and details fade in with the zoom level.
2. **Selection**: neighbours travel to their ring and back with the camera (one duration for both).
3. **Panels**: rail, details, dialogs, menus, and hover card fade with a few pixels of travel (`160–240ms --ease-out`). They use transitions with `@starting-style`, not keyframes, so closing can reverse opening.
4. **Replay**: on Recap, repositories fade in where they belong, in the order they were starred (at most 10 seconds). It plays once on arrival, pauses from the button, and stops when the scrubber is moved.

Hover, press, tabs, switches, theme, and page changes are immediate. The loading spinner is the only loop.

`prefers-reduced-motion` turns all of it off, including on the canvas, and follows the setting live.
