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
- `.search-input`, `.select` (custom combobox trigger + floating listbox menu), `.switch`, `.range`, `.toggle-group`, `.table`, `.chip`. Select triggers share the 6px control radius and hairlines; open listbox menus use an 8px elevated floating surface with viewport-edge collision flipping.
- The shell is one 48px top bar: a 20px site mark beside the wordmark, Graph / Data / Settings tabs with an ink underline, and the search trigger. No sidebar, no breadcrumb. Name and mark come from `site.config.json`, so a fork's own identity appears without code changes.
- Graph is the home page: a flat collapsible filter rail (Clusters with 6-item cap, My Lists and Languages with 4-item caps so Timeline stays visible on desktop, rows without checkboxes) and a full-width subtle dot-grid cartographic canvas with bottom-left zoom/fit controls (`+`, `-`, `Fit` / shortcuts `+`, `-`, `0`, `[`, `L`). When the rail is closed while filters are active, the toggle button carries an active-filter count badge. Selecting a repository adds a ~23rem details panel: name, copy-link and close buttons, a two-column facts grid (including Starred and Updated dates), summary, tags, text links, then related repos in one scroll with no tabs.
- Below 900px the rail and details overlay the canvas instead of taking columns; the rail starts closed with a dismissible backdrop and gives way while details are open, so the canvas is never fully covered.
- Graph layout is a force simulation on the similarity edges: after avatars start loading, nodes burst out one wedge per cluster and settle into communities. The simulation then stops. A slow drift is drawn on those positions and pauses while the tab is hidden. Dragging writes the drift back into the layout and reheats the simulation; dim and highlight changes fade. Filtering smoothly frames the visible subset, and `Fit` frames visible nodes when filtered. Reduced motion computes the resting layout up front with no drift. The overview shows a sparse strongest-edge backbone, while hover and selection reveal related edges.
- Page edge: the top bar, the graph rail's text, and the Data and Settings columns all start at one `--gutter` (20px, 16px on phones). Data centres an `--content-max` (88rem) column, so wide screens add margin instead of stretching the gaps between columns.
- Data is one toolbar row (search with inline clear, language and star-list selects, count, clear), cluster chips that wrap (one swipeable row on phones), a hairline table with fixed column widths where the summary takes the remaining space, and a pager holding rows-per-page and current page indicator. Selecting a repository name opens the same details panel as Graph beside the table (kept in the URL as `node`, closed with Esc), leading with an "Open in graph" button; language and last commit step aside while it is open so name and cluster columns stay readable. Table dates are numeric in zh (`2026/10/30`) so the columns line up.
- Settings is a full-bleed scroll container (so the scrollbar sits at the viewport edge) centring a 56rem column of sections (Appearance, Site, Data, Sync), each with its title in a narrow left column beside its hairline list; the sections stack on phones. Site is a form: the write key comes first and is not part of the published page. The other fields stay collapsed and disabled in a hairline disclosure until that key is filled. The key hint asks for a token that can write only this repository, and says what a broader token can change. The repository field starts empty. A field owned by a `SITE_*` variable is locked and shows the value stored in the file.
- At rest, the graph renders subtle smoothed cluster territories, cluster-tinted avatar rings, and interactive collision-culled centroid pills (clicking a pill filters to that cluster; pills fade away when zoomed deep into individual nodes) so communities read at a glance without nebula background gradients. Hover focuses one cluster hull and pill; selection focuses the node and labels both it and non-overlapping visible neighbours with crisp screen-sized rounded pills, dropping unfocused nodes to about 0.18 opacity. Dark mode switches selection blue, active/default links, ghost nodes, and pill surfaces cleanly, including under reduced motion.

Do not add a UI framework or component library. Cluster chips take their hue inline because colours come from the graph.

## Motion

One unified state-transition motion language across CSS (`--ease-out: cubic-bezier(0.22, 1, 0.36, 1)`, `--ease-in: cubic-bezier(0.4, 0, 1, 1)`, `--ease-spring: cubic-bezier(0.34, 1.36, 0.64, 1)`, `--dur-micro: 110ms`, `--dur-fast: 160ms`, `--dur-base: 240ms`) and Canvas (`dt`-normalized exponential damping + interruptible `380ms easeOutQuart` camera transitions):

- **Shell & route transitions**: Persistent topbar with a GPU-composited sliding ink tab indicator (`240ms --ease-out`) and subtle `150ms` page crossfade.
- **Dialogs & floating surfaces**: Palette, shortcuts dialog, select listbox menu, hover card (40ms hover-intent debounce), node list, and stage filter chips use matched enter (`160–200ms --ease-out`) and exit (`120–140ms --ease-in`) transitions before DOM removal.
- **Panels & disclosures**: Rail and details panels slide cleanly on both open and close; rail sections collapse smoothly via `grid-template-rows` with rotating chevrons; sort headers rotate a single chevron `180deg`.
- **Tactile micro-feedback**: Press compression (`scale(0.98)`), spring thumb expansion on switches, spring check pop on clipboard copy, `100ms` hover-intent delay on timeline tooltips, `120ms` delayed loading spinner fade-in, and `220ms` micro-shake on form validation errors.
- **Product motions**: Graph burst + refresh-rate-independent focus damping and hover scale-pop + hidden-tab-paused drift, plus circular view-transition theme wipe (`220ms`).
- **Reduced motion**: Dynamic `prefers-reduced-motion: reduce` listener disables camera animations, coasting, transitions, and shakes while keeping focus rings intact and a calm `2.5s` loading spinner rotation.
