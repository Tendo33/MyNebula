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
  mute: "#737373"
  hairline: "#ebebeb"
  link: "#0070f3"
  dark-canvas: "#0a0a0a"
  dark-hover: "#171717"
  dark-elevated: "#111111"
  dark-ink: "#ededed"
  dark-body: "#a1a1a1"
  dark-mute: "#8f8f8f"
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
- Three sizes: 12px (meta, captions, rail headings, table headers), 14px (body, controls, table), 16px (page and repository names). Weight 400 / 500 for labels / 600 for names.
- Numbers in counts, tables, and dates use tabular figures.
- `html` is 16px so rem matches the control grid; body text is 14px. Chinese drops the negative tracking used on Latin headings and gets 1.6–1.7 line-height where text runs long.

## Visual Language

- Canvas `#fafafa`, ink `#171717`, hairline `#ebebeb`; elevated white only for floating layers.
- Primary actions fill with ink; ghost actions are white + 1px hairline.
- In-app controls are 6px squares — buttons, inputs, selects, chips, and badges share `--radius`. Do not use marketing pills in Graph / Data / Settings; `999px` is only for the switch track and avatars.
- Color is reserved for links (`#0070f3`), graph selection, cluster hues, and semantic error. No ivory, no indigo chrome, no nebula gradients.

## Dark

Same system inverted: canvas `#0a0a0a`, ink `#ededed`, hairline `#2e2e2e`, primary button light-on-dark. Canvas-drawn labels and the hover ring switch to the dark ink too.

## Focus and touch

- Every control shows a 2px link-blue outline on keyboard focus; framed inputs show it on the frame, not the inner field.
- On coarse pointers, controls and rail rows grow to 40px.

## Components

In-app chrome is hand-written CSS in `frontend/src/styles.css`, mapped to these tokens:

- `.btn` primary / outline / ghost / icon: 6px squares, 32px tall (primary ink fill, outline hairline)
- Structure comes from 1px hairlines, not cards. Only floating layers (hover card, node list, palette) are 12px elevated surfaces.
- `.search-input`, `.select`, `.switch`, `.range`, `.toggle-group`, `.table`, `.chip`. Native selects keep the same 6px corners and hairlines.
- The shell is one 48px top bar: a 20px site mark beside the wordmark, Graph / Data / Settings tabs with an ink underline, and the search trigger. No sidebar, no breadcrumb. Name and mark come from `site.config.json`, so a fork's own identity appears without code changes.
- Graph is the home page: a flat collapsible filter rail (Clusters, My Lists, Languages with default 6-item cap, and Timeline as hairline sections, rows without checkboxes) and a full-width subtle dot-grid cartographic canvas with bottom-left zoom/fit controls (`+`, `-`, `Fit` / shortcut `0`). Selecting a repository adds a ~23rem details panel: name, a two-column facts grid, summary, tags, text links, then related repos in one scroll with no tabs.
- Below 900px the rail and details overlay the canvas instead of taking columns; the rail starts closed and gives way while details are open, so the canvas is never fully covered.
- Graph layout is a force simulation on the similarity edges: after avatars start loading, nodes burst out one wedge per cluster and settle into communities. The simulation then stops. A slow drift is drawn on those positions and pauses while the tab is hidden. Dragging writes the drift back into the layout and reheats the simulation; dim and highlight changes fade. Reduced motion computes the resting layout up front with no drift. The overview shows a sparse strongest-edge backbone, while hover and selection reveal related edges.
- Page edge: the top bar, the graph rail's text, and the Data and Settings columns all start at one `--gutter` (20px, 16px on phones). Data centres an `--content-max` (88rem) column, so wide screens add margin instead of stretching the gaps between columns.
- Data is one toolbar row (search, count, clear), cluster chips that wrap (one swipeable row on phones), a hairline table with fixed column widths where the summary takes the remaining space, and a pager holding rows-per-page. Selecting a repository name opens the same details panel as Graph beside the table (kept in the URL as `node`, closed with Esc), leading with an "Open in graph" button; language and last commit step aside while it is open. Table dates are numeric in zh (`2026/10/30`) so the columns line up.
- Settings is a centred column of sections (Appearance, Site, Data, Sync), each with its title in a narrow left column beside its hairline list; the sections stack on phones. Site is a form: the write key comes first and is not part of the published page. The other fields stay collapsed and disabled in a hairline disclosure until that key is filled. The key hint asks for a token that can write only this repository, and says what a broader token can change. The repository field starts empty. A field owned by a `SITE_*` variable is locked and shows the value stored in the file.
- At rest, the graph renders subtle smoothed cluster territories, cluster-tinted avatar rings, and collision-culled centroid pills so communities read at a glance without nebula background gradients. Hover focuses one cluster hull and pill; selection focuses the node and labels both it and non-overlapping visible neighbours with rounded pills, dropping unfocused nodes to about 0.18 opacity. Dark mode switches selection blue, active/default links, ghost nodes, and pill surfaces cleanly.

Do not add a UI framework or component library. Cluster chips take their hue inline because colours come from the graph.

## Motion

150–220ms color/border only, plus panels (rail and details) sliding in 12px with a fade over 200ms as they open, and two product motions: the graph's burst, then a drawn drift that pauses in hidden tabs, and a circular view-transition wipe when the user switches light/dark in Settings (Great UI circular-theme-provider, duration 220ms). No lift-on-hover. Honor `prefers-reduced-motion` by skipping the wipe and without stripping focus rings.
