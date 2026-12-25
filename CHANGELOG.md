# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.12.0] - 2026-12-25

### Added
- **Recap**: a new tab that replays how the map grew, star by star, with a scrubber to stop at any month. For everything or a single year it shows the leading topic of each year, how interests moved between topics, where each topic began, and old stars worth another look because they sit next to something you starred lately. “Save image” makes a picture to share.
- **Compare**: put up to four repositories side by side — what each is, the tags only it has, stars, last commit, language, topic — from “Compare” beside a repository's related list or “Compare top 3” in search results. The page has its own link to share.
- **Search by time**: “去年收藏的 agent”, “agents starred last month”, “2025年6月”, or “not updated in 6 months” narrow results by when you starred a repository or when it was last updated. The page says which dates it used, the search dialog offers examples, and `starred:2025-06` / `updated:<2025` do the same as operators.
- **Pick a year on the timeline**: the years under the bars are buttons, so one tap narrows the map to a year. Tapping it again clears it.
- **Typo recovery in search**: a misspelled word that matches nothing is read as the closest word in the library, and the page says which word it used.

### Changed
- On the Data page, the first click on Stars, Starred, or Last commit puts the largest or newest first.

### Fixed
- Going back while the search dialog is open closes it instead of changing the page behind it.
- Topic names are no longer cut off after the sidebar is hidden and shown again.
- On a phone, topic names near the edge of the map are moved inwards instead of being cut off.
- Clicking a bar on the timeline selects that month. It used to select a neighbouring month for more than half of the bars.
- On the Graph page, Back undoes one step at a time — a repository, a followed relation, a filter — and returns to the view from before, instead of leaving the page.
- On the Data page, Back closes an open repository, or returns to the one you came from, instead of leaving the page.

## [2.11.0] - 2026-12-23

### Added
- **Topic map**: repositories are drawn as avatars ringed in their topic's colour, on topic islands named on the map. Names, then stars and summaries, appear as you zoom in; labels never cover an avatar or each other.
- **Selection view**: a selected repository's closest neighbours open out around it, and closing returns to the exact view from before.
- **Ranked bilingual search**: one search across the map, table, and `⌘K`, with Chinese–English synonyms, ranking, and the reason each result matched. `Shift+Enter` shows every match in place.
- **Details panel**: GitHub / DeepWiki / zRead buttons with `G` / `D` / `Z` shortcuts, a clone command, the author's own description, and a link to every repository in the same language.
- **Quality evaluation** in `eval/`: labelled queries checked by `pnpm test`, and `node eval/relations.ts` for related repositories and topics.

### Changed
- Topics are named and coloured more distinctly, and related repositories rely less on generic tags. The first sync after upgrading regroups topics once; old `?cluster=` links follow through `cluster_aliases`.
- Layout is computed ahead of time by one shared force model (`shared/layout-forces.ts`), and nothing moves at rest.
- Graph, Data, and Settings share one layout, type scale, and export menu.

### Fixed
- A server error that answers with an HTML page now shows the error and a retry button instead of "no graph yet".
- A drag interrupted by a second finger or by the system no longer leaves the layout running.

## [2.10.1] - 2026-12-21

### Fixed
- **Graceful Pipeline Auth Degradation**: Handle HTTP `401`/`403` responses from LLM and embedding providers gracefully so scheduled syncs degrade cleanly instead of aborting.

## [2.10.0] - 2026-12-14

### Added
- **Offline Persistent Layout & Shared Graph Contract**: Extracted `shared/graph-contract.ts` shared across pipeline and frontend, precomputed `layout_coords` with staged incremental `layout_key` caching (0 drift on unchanged syncs), and deferred `d3-force` hydration until first node drag for instant 0ms cold-start rendering.
- **Macro Zoom-Out LOD & Multi-Signal Graph Intelligence**: Exported `cluster_edges` for filter- and hover-aware inter-cluster highway arcs when zoomed out, explainable edge signals (`sem`/`tag`/`list`/`lang`), Guimera-Amaral participation-weighted bridge repos, Jaccard-stable 2-level subclusters, and binary-heap Dijkstra strongest paths.
- **2-Hop Semantic Discovery (`Discover` Tab)**: Added degree-damped personalized 2-hop recommendations (`discoverSemanticNeighborhood`) with shared-neighbor explanations and one-click 2-hop path tracing on the graph.

### Improved & Fixed
- **Performance, Search & Accessibility**: Added virtualized Graph list rendering, viewport-culled idle drift, static settled spatial index reuse, inverted tag index & locale-safe lazy details cache, per-repo tag deduplication in `buildTagFacets`, WeakMap-cached Command Palette facets, removable subcluster/bridge filter chips, full `?sub=`/`?bridges=1` URL sync, and modal focus trapping for the `?` shortcuts dialog.

## [2.9.0] - 2026-12-12

### Added
- **Obsidian JSON Canvas (`.canvas`) Export**: export filtered repositories, cluster groups, and strongest semantic edges from the Data view, Settings page, and Command Palette (`Cmd/Ctrl+K`) as a standard JSON Canvas 1.0 document (`reposToObsidianCanvas`), plus a quick "Filter recent stars (last 3 months)" palette action.
- **Zero-dependency Local Stars Query CLI (`pnpm query`)**: search local `graph.json` by keyword, language, cluster, or `--recent <days>` window and inspect top 1-hop semantic neighbors directly from the terminal or AI agents (`--json`).

### Improved
- **Pipeline resilience & UI accessibility**: jittered retry backoff with body-stream cleanup (`pipeline/remote.ts`), `SIGINT`/`SIGTERM` cache flush during enrichment (`pipeline/sync.ts`), IME composition guard in the Command Palette, and modal focus management for the `?` shortcuts dialog.

## [2.8.0] - 2026-12-12

### Added
- **Semantic Path Finder**: inspect the shortest weighted semantic connection between any two starred repositories with deep-link URL restoration and highlighted path overlays.
- **Power search & exports**: operator-aware search syntax, Markdown table export in Data view, high-resolution PNG snapshot export in Graph view, and Geist custom listbox selects replacing native `<select>` elements.
- **Screen-reader live region**: visually hidden `aria-live="polite"` announcement when stepping through or selecting repositories on the graph canvas.

### Changed
- **Frontend asset & Canvas 2D performance**:
  - Resized `frontend/public/logo.png` from `1300×1300` (656 KB) to `256×256` (57.5 KB, **91% smaller**), cutting first-load transfer size dramatically.
  - Added a zero-dependency uniform `SpatialGrid` index (`frontend/src/graph/spatial.ts`) for O(1) average-case pointer hit-testing on dense star graphs (`N ≥ 64`).
  - Added a zoom-invariant label width cache (`measureLabelWidth`) so zooming and panning avoid repeated `ctx.measureText` calls.
  - Replaced live `ctx.shadowBlur` on cluster pills with a zero-blur translucent drop layer for smoother frame pacing.

## [2.7.0] - 2026-12-07

### Added
- **Graph workspace upgrades**: interactive cluster territories and click-to-filter centroid pills, active filter chips bar on the stage, single-cluster context card, live zoom percentage readout, random repository discovery (`R`), previous/next repository stepping (`K` / `J`), keyboard shortcuts dialog (`?`), and live canvas preview when hovering rail clusters or repository list items.
- **Data table & export upgrades**: language and star-list dropdown filters, inline search clear, `owner/repo` split typography, hover-revealed GitHub jump link, total stars readout, and RFC-4180 CSV export (UTF-8 BOM + spreadsheet formula neutralization).
- **Command palette `>` actions & match highlighting**: jump across pages, toggle theme/language/connections/avatars/cluster labels directly from `Cmd/Ctrl+K`, with relevance ranking and highlighted matches.
- **Settings insights & presets**: cluster distribution bar, top-language quick links, JSON & CSV snapshot downloads, interactive sync command presets with copy button, live header preview in Site settings, and a `Cluster Labels` toggle.
- **Pipeline CLI diagnostics**: `pnpm stats` inspects cache health without touching network or disk, and `--dry-run` previews pending sync/export work safely.

### Changed
- **Backend architecture acceleration (10×–140× faster)**:
  - Hybrid `MN01` single-file binary cache compresses JSON metadata while storing raw SHA-256-checksummed `Float32Array` embeddings (35× faster save, 12× faster load, backward-compatible with legacy `.json.gz` caches).
  - Incremental `O(Δ·N)` top-K graph index reuses surviving neighbor tables across runs (27×–143× faster on incremental & zero-change runs) with exact `TopKTable` neighbor deduplication, while large graphs (`N > 600`) scale linearly via 64-dim CountSketch Spherical IVF + exact re-ranking.
  - Flat CSR zero-allocation Louvain community detection (10× faster at `N = 2000`).
  - Parallel GitHub star pagination (with `rel="next"` fallback), 1-RTT inlined GraphQL star lists, concurrent README SHA batches, and parallel LLM cluster naming.
- **Unified state-transition motion system & copy polish**:
  - Persistent topbar with GPU-composited sliding ink tab indicator and subtle page crossfade; matched enter/exit transitions on dialogs, hover card (40ms hover-intent debounce), rail, and details panel.
  - Refresh-rate-independent (`dt`-normalized) canvas focus damping, interruptible `380ms easeOutQuart` camera transitions, and live `prefers-reduced-motion` switching.
  - Deduplicated shared synonym/palette/UI helpers across frontend and pipeline, trimmed CSS by 42%, and refined bilingual (`en` / `zh`) terminology.

### Fixed
- Guarded mixed-embedding upper-bound pruning, sparse-embedding IVF metadata candidates, GraphQL partial field errors, strict embedding batch index/dimension validation, and CSV formula injection.
- Improved keyboard accessibility across the command palette (`combobox` ARIA, native button Enter, `inert` during exit), collapsed rail sections (`inert`), closing details panels (focus return), and manual dark/light `theme-color` meta syncing.
- Enforced CI guard against `@ts-ignore`, `@ts-nocheck`, and `eslint-disable` directives in source files.

## [2.6.0] - 2026-11-30

### Added
- Settings › Site edits the published name, icon, description, and related fields. The fields stay closed until a write key is entered, so a visitor cannot change them. Saving commits `site.config.json` with a GitHub token. The form asks for a fine-grained token that can write only this repository. The same token as `STARS_TOKEN` can also save, and the form says that token can change every repository it can reach. The token stays in the browser tab and is never written into the site, so a visitor without it cannot publish a change. After a save, the notice says sync and deploy run again, how long that has taken with the cache in place, and that a failed run leaves the new values in the repository while the published site stays as it is.

### Changed
- The site icon is the original `logo.png` again. The constellation mark and its Apple touch icon are removed.

### Fixed
- Settings › Site applies the publish result to the form that is on the page when the request finishes, so a redraw during the write no longer leaves Save stuck on “Writing…”. A chosen icon survives that redraw, and edits made while the request is in flight stay in the form.
- `repository` in `site.config.json` ships empty. A fork fills in its own `owner/name` once. Saving does not default to the upstream repository.
- Icon uploads are capped at 1 MB. A GitHub 422 is a write failure, and only a 409 is a conflict.
- The site form edits the values stored in `site.config.json`. A field owned by a `SITE_*` variable is locked, and the saved notice says that field still shows the variable after deploy.

## [2.5.0] - 2026-11-28

### Added
- `site.config.json` — and the matching `SITE_*` Actions variables — lets a fork publish under its own name, tagline, description, icon (favicon and home-screen), theme colour, default language, and URL without touching component code. The build writes them into the wordmark, tab title, favicon, social metadata, and first-visit language.
- A constellation mark (`mark.svg`) and its 180px Apple touch icon replace the 672KB square logo as the small-size identity; the README logo is unchanged.
- `pnpm test` now covers the site config resolution: file values, `SITE_*` overrides, blank values, and language normalisation.

### Changed
- Restored the 16px rem baseline the design assumes (`body` stays 14px). Controls, gutters, the rail, the details panel, and the content column had been rendering about 14% small; they now match `DESIGN.md` (32px controls, 20px gutter, 264px rail).
- Chips and badges use the 6px control radius instead of marketing pills, so every in-app control shares one shape.
- The graph camera now settles on the finished layout instead of freezing after 4.5s, and its fit padding scales with the viewport. The map fills the frame at 1440 and 320 instead of sitting small and off-centre. Avatar nodes gained a one-pixel ring that unifies the cloud.
- Table headers drop to 12px so rows lead; settings section labels are muted so row titles lead; the mobile sort direction uses an arrow rather than a second chevron.
- Phones narrower than 360px drop the pager label and the row date instead of wrapping them into two ragged lines.
- Load errors keep a composed icon/title/body layout and no longer print raw parser text; only an HTTP status survives.

### Fixed
- `defaultLanguage` defaults to `auto`; a configured `en` had been overriding the visitor's browser language.

## [2.4.0] - 2026-11-16

### Added
- The pipeline runs with `GITHUB_TOKEN` alone. Without an embedding key, repositories are linked and grouped by topics, star lists, and language, and no API is called beyond GitHub. `LLM_API_KEY` alone still produces summaries and tags. Adding keys later upgrades the next sync in place.

### Changed
- Linking a few thousand repositories no longer evaluates each embedding pair one at a time: four rows advance together so each neighbour vector is read once. Results are unchanged to the last bit, and the edge list is identical.
- The scoring key hashes embedding bytes instead of building a comma-joined string per repository, cutting the reuse check from hundreds of milliseconds to tens at a few thousand repos.

### Fixed
- A repository whose embedding failed no longer disappears from the map; it is drawn and linked from its metadata until the next sync fills in a vector.

## [2.3.0] - 2026-11-16

### Changed
- The force layout stops once it settles. The slow drift is drawn on those positions, pauses while the tab is hidden, and is folded back into the layout when a node is dragged.
- Dragging a settled node reheats the layout immediately, so its neighbours follow the pointer.
- A sync reuses stored edges and groups when languages, lists, tags, and embeddings are unchanged. Star counts and summaries still refresh the site. The edge pass streams each repository's nearest neighbours instead of holding an all-pairs matrix.
- Compact star counts drop a trailing `.0` (`1k`, not `1.0k`).
- Search text is built once per load and shared by the graph list, the table, the facet counts, and the palette.

### Fixed
- Below 900px, the graph's repository list starts closed so it no longer covers the canvas.

## [2.2.0] - 2026-11-12

### Added
- Filter by language on the graph rail and on the Data page.
- Click a language, cluster, list, or starred month in the table or details panel to filter by it. A GitHub topic in the graph's details opens Data filtered by that topic.
- Graph links keep star lists, languages, and the timeline window (stored as months). Data links keep sort, page, and page size. Switching tabs carries the shared search, cluster, language, and open repository.
- Keyboard: arrow keys move through the graph's repository list, the Data rows, the related-repo tabs and list, and the Settings toggles. Focus stays put when filters re-render.
- Settings notes how many repositories are missing from the map; load errors show what went wrong.

### Changed
- A repository can belong to several star lists, and lists keep their GitHub ids. `graph.json` nodes carry `star_list_ids: string[]` instead of `star_list_id`; older caches and `graph.json` files are still read.
- Rail counts and the timeline follow the other active filters, so each row shows what selecting it would leave.
- The graph's repository list shows every match instead of the first 50, with language and stars.
- A README change now re-summarizes and re-embeds the repository. Upgrading keeps existing summaries; the README id is recorded on the next sync.
- Search matches tag synonyms, and the site and the pipeline share one synonym map.
- A palette choice made on Data stays on Data.

### Security
- On GitHub Actions, API keys are only sent over https to hosts listed in `ALLOWED_API_HOSTS` in `.github/workflows/pages.yml` (SiliconFlow and DeepSeek by default). **Forks that point `EMBEDDING_BASE_URL` or `LLM_BASE_URL` elsewhere must add that host there**, or the sync stops with an error. Local runs are not restricted.
- The summary prompt treats repository text as data, not instructions, and model requests no longer follow redirects.

### Fixed
- Filtered-out repositories on the graph no longer catch clicks.
- The timeline brush releases when the pointer is cancelled.
- The palette reopens on the All filter.
- Two local syncs can no longer overwrite each other's temporary cache file.
- On narrow screens the Data details sheet no longer widens the page.
## [2.1.0] - 2026-11-05

### Added
- Read a repository's details on the Data page: clicking a name opens the details panel beside the table (kept in the URL as `node`, closed with Esc), with an "Open in graph" button.

### Changed
- Refine layout across Graph, Data, and Settings: one page edge for the top bar, rail, and page columns; Data centres a capped column with fixed table widths and wrapping cluster chips; Settings sets each section title beside its list.
- Show table dates as `2026/10/30` in Chinese so the columns line up.
- Slide the filter rail and details panel in as they open, and glide the graph back to centre when a panel opens or closes instead of jumping.
- Drop the palette tip that repeated its footer, and count quick filters the same way as Data chips.
- Rewrite the READMEs around forking and deploying first; cloning moves to Local development.

### Fixed
- Show the graph canvas below 900px wide (it was blank on phones and tablets).
- On narrow screens, start with the filter rail closed and let details take its place instead of covering the whole canvas.
- Remove the rail's horizontal scrollbar caused by timeline tooltips.
- Show `Ctrl K` instead of `⌘K` in the palette on non-Apple platforms.
- Align numeric table headers, rail rows, the details close button, and related-repo star counts.

## [2.0.0] - 2026-10-30

### Changed
- Rebuild MyNebula as a static site plus an offline pipeline, one TypeScript package on Node 24. `pnpm sync` replaces the FastAPI server, PostgreSQL/pgvector, Alembic, APScheduler, and the Python code; summaries and embeddings are cached in `data/cache.json.gz`. The pipeline has no runtime dependencies.
- Group repositories as Louvain communities of the similarity graph instead of PCA + Ward. Group ids, colours, and names carry over between syncs; names come from distinctive tags, or the LLM with `--llm-names`. Every repo keeps at least its strongest link.
- Lay the graph out live in the browser from its links: nodes burst out per group, settle, and keep drifting gently; dim and highlight changes fade.
- Rewrite the frontend in vanilla TypeScript (about 34 KB gzipped JS) and simplify it: Graph is the home page, a single top bar replaces the sidebar, the filter rail and details panel are flat, Data fits in one toolbar, Settings is one list.
- Deploy through GitHub Pages with a daily scheduled sync; hash routing so deep links work on any static host. Node ids are now GitHub repository ids, so old `?node=` links do not resolve.
- Without `LLM_API_KEY` the sync makes no chat-model calls (free mode).

### Removed
- Dashboard page (its counts live in Settings → Data).
- Admin login, CSRF, trusted-proxy handling, and `READ_ACCESS_MODE`: a static build has no write surface. Use the hosting layer for private access.
- Semantic (embedding) search fallback in the command palette; keyword search covers repos, groups, languages, and tags.
- Related-repo feedback endpoint, snapshot rollback, Docker image, Docker Compose deployment, and `GRAPH_MIN_CLUSTERS`.

## [1.6.1] - 2026-09-28

### Fixed
- Make repository links on the Data page navigate reliably to the selected Graph node.

## [1.6.0] - 2026-09-28

### Changed
- Move Data filters above the full-width repository table and keep pagination stable while queries load.
- Replace native select menus with themed Base UI Select controls across Data and Settings.
- Keep the Graph canvas full-width until a repository is selected, then mount the details panel on demand.
- Keep snapshot-projected graph nodes static after load to prevent page-wide node movement.

## [1.5.0] - 2026-09-28

### Changed
- Rebuilt the app shell as a collapsible sidebar shared by Dashboard, Graph, Data, and Settings.
- Graph is a resizable filters, canvas, and detail split. Unselected nodes stay neutral and unlabeled.
- Data is a resizable filter and table split. Settings uses Sync, Data, and Appearance tabs after login.
- Pointed `doc/` redirects and the README documentation map at the sections that still exist.

## [1.4.2] - 2026-09-23

### Fixed
- Let projected graph nodes run a short, low-force settling pass on first load
  instead of freezing immediately, while preserving stable snapshot positions
  and reduced-motion behavior.

## [1.4.1] - 2026-09-23

### Fixed
- Cascade related-repository caches and feedback when an unstarred repository
  is removed, preventing scheduled syncs from failing on foreign-key checks.
- Keep server-projected graph positions stable instead of reheating the force
  simulation as snapshot pages arrive.
- Preserve related repositories outside the currently loaded graph page and
  provide metadata-based recommendations while embeddings are unavailable.
- Flush incremental cluster assignments before recomputing cluster counts.
- Simplify the repository details panel to one responsive scroll region.

### Changed
- Moved the build-time `shadcn` CLI out of production dependencies.
- Synchronized version metadata to `1.4.1`.

## [1.4.0] - 2026-09-14

### Added
- Graph nodes now load in snapshot pages (`GET /api/v2/graph/nodes`) the same
  way edges already did, with auto-load halt and a continue control.
- Empty Dashboard / Graph / Data states now lead to Settings sync, with a
  keyboard-first repository list opened by default on mobile and reduced motion.
- `PRODUCT.md` and `DESIGN.md` capture the incumbent research-desk identity.
- GIN trigram indexes on concatenated `topics` / `ai_tags` text, plus an
  explicit internet-facing demo-mode refusal unless `ALLOW_ANONYMOUS_DEMO=true`.
- Dark mode with theme-aware colour tokens.
- In-app chrome rebuilt on shadcn / Base UI.

### Changed
- Frontend visual language switched to Vercel Geist (`npx getdesign@latest add vercel`):
  ink-on-canvas tokens, 6px app chrome, hairline cards, Geist Sans/Mono.
- Data search no longer `unnest`s tag arrays for fragment match; LIKE wildcards
  are escaped; list `limit` max is 200.
- Semantic danger / success / overlay tokens replace raw red/green/slate status
  colors. Reduced-motion no longer strips focus rings.
- Dashboard drops the four icon metric cards for a single collection summary.
- Split `sync_execution_service` into stars / embeddings / clustering modules
  behind the same public import surface.
- Synchronized version metadata to `1.4.0`.

### Fixed
- Internet-facing processes with empty admin credentials or `READ_ACCESS_MODE=demo`
  now fail closed at startup.
- Force graph keeps simulating after node pages load.
- Restored anchor text colours and made cluster chips meet AA.
- Repaired layout defects found by a programmatic audit.

## [1.3.0] - 2026-08-09

### Added
- Added database-backed orchestration leases with unique execution fencing
  tokens, conditional heartbeats, startup/online recovery, and the retryable
  `interrupted` state for pipeline and full-refresh jobs.
- Added immutable graph snapshot retention with bounded bulk persistence,
  consistency validation, safe rollback candidates, and active/latest-history
  protection.
- Added keyboard-accessible graph alternatives, modal focus management,
  timeline/sidebar keyboard controls, skip navigation, and unknown-route
  recovery.

### Changed
- Moved graph, dashboard, timeline, and data reads onto bounded snapshot/error
  contracts and database-native aggregation paths.
- Added concurrent `pg_trgm` search indexes and user-scoped active-job indexes
  through additive Alembic migrations.
- Upgraded compatible Python and frontend dependencies, expanded CI with
  migration/container/audit gates, and synchronized version metadata to
  `1.3.0`.
- Docker Compose now requires an explicit published application image tag or
  digest instead of silently deploying an outdated default image.

### Fixed
- Prevented stale workers from renewing or writing terminal state after losing
  job ownership, and prevented expired jobs from blocking future syncs.
- Prevented snapshot version collisions, historical payload overwrite, live
  rebuild fallback on corrupted reads, and rollback to failed/building
  snapshots.
- Fixed login-throttle races and unscoped stale-attempt cleanup, session
  revocation, scheduler error disclosure, and trusted-proxy cookie handling.
- Reduced repeated graph conversion/render work and fixed focus resets caused
  by changing modal callbacks.

### Security
- Hardened admin login throttling, CSRF/session revocation, CSP defaults,
  container privileges, database exposure, health responses, and dependency
  vulnerability checks.

## [1.2.11] - 2026-06-03

### Fixed
- Restored readable styling for the GitHub quick-action button in the repository details panel so it matches the neighboring external-link buttons.

### Changed
- Synchronized version metadata to `1.2.11` across backend package metadata, frontend package metadata, runtime config, environment template, lockfiles, and verification docs.

## [1.2.10] - 2026-05-15

### Changed
- Synchronized version metadata to `1.2.10` across backend package metadata, frontend package metadata, runtime config, environment template, lockfiles, and verification docs.
- Updated the version utility to keep the current verification version example in sync.

## [1.2.7] - 2026-04-12

### Fixed
- Stopped `/graph` from oscillating between stale and incoming `node` query parameters when navigating in from `/data` or other routes.
- Normalized command palette tag navigation onto the shared `q` query parameter so graph search links no longer rewrite themselves between `tag` and `q`.

### Changed
- Synchronized version metadata to `1.2.7` across backend package metadata, frontend package metadata, runtime config, environment template, lockfiles, and documentation examples.

## [1.2.6] - 2026-04-12

### Added

### Changed
- Converted legacy `doc/` pages into compatibility redirects and updated `README*`, `CONTRIBUTING.md`, `AGENTS.md`, and `CLAUDE.md` to point at the new entrypoints.
- Synchronized version metadata to `1.2.6` across backend package metadata, frontend package metadata, runtime config, environment template, lockfiles, and documentation examples.

## [1.2.4] - 2026-04-09

### Fixed
- Hardened related recommendation feedback writes with atomic upsert semantics, admin-only CSRF protection, and duplicate-row prevention.
- Exposed `partial_failed` job details end-to-end so Settings can show warning summaries instead of masking partial refresh failures.
- Corrected dashboard topic totals to report the full distinct topic count rather than the limited top-topic slice.
- Prevented non-graph routes from fetching heavy graph payloads when opening the command palette.
- Resolved frontend TypeScript regressions uncovered by the CI typecheck/build steps.

### Changed
- Synchronized version metadata to `1.2.4` across backend package metadata, frontend package metadata, runtime config, and changelog.

## [1.2.2] - 2026-04-07

### Changed
- Synchronized version metadata to `1.2.2` across backend package metadata, frontend package metadata, runtime config, environment templates/docs, and Python/frontend lockfiles.

## [1.2.1] - 2026-04-07

### Changed
- Refreshed top-level and `doc/` documentation to match the current `/api/v2` routes, admin auth model, Docker behavior, frontend dev flow, and evaluation workflow.
- Updated `.env.example` comments and runtime guidance to cover `CORS_ORIGINS` plus the requirement that admin auth needs both password and session secret.
- Synchronized version metadata to `1.2.1` across backend package metadata, frontend package metadata, runtime config, environment templates/docs, and Python/frontend lockfiles.

## [1.2.0] - 2026-03-30

### Added
- CI/CD pipeline via GitHub Actions: backend lint (Ruff), frontend lint, typecheck, unit tests, and production build.
- `react-error-boundary` for graceful frontend crash recovery with `ErrorFallback` component.
- Playwright E2E testing infrastructure (`@playwright/test`).
- Centralized React Query key management (`queryKeys.ts`).

### Changed
- Refactored Settings page into modular sub-components (`SettingsLoginForm`, `SettingsSchedule`, `SettingsDataSection`, `SettingsAppearance`).
- Extracted related-repo logic from route handler into dedicated `RelatedRepoService`.
- Tightened ESLint rules: `@typescript-eslint/no-explicit-any` and `no-unused-vars` upgraded from `off` to `warn`.
- Removed hardcoded database credentials from `alembic.ini`.
- Cleaned up frontend data hooks to use shared query key constants.
- Bumped version to `1.2.0` across backend, frontend, runtime config, and environment template.

### Removed
- Deleted unused `useDataCache` hook (258 lines) in favor of React Query built-in caching.

## [1.1.2] - 2026-03-27

### Fixed
- Restored the missing taxonomy Alembic migration so fresh database bootstrap no longer fails on startup.
- Repaired the related-repo cache migration chain so `repo_related_*` tables are created correctly and the Alembic history is continuous again.

### Changed
- Bumped version metadata to `1.1.2` across package, runtime config, and environment template.

## [1.0.10] - 2026-03-13

### Changed
- Refreshed README (EN/中文) and `doc/` documentation to match current behavior and config.
- Synchronized version metadata to `1.0.10` across backend/config/env docs.
- Cleaned up outdated refactor notes under `doc/refactor/`.
- Updated frontend logo asset.
- Normalized import ordering flagged by Ruff.

## [1.0.7] - 2026-03-04

### Fixed
- Fixed Docker/CI frontend build failure caused by ignored frontend source folders (`frontend/src/lib` and `frontend/src/features/data`)

### Changed
- Bumped version to `1.0.7` across backend, frontend, runtime config, and environment docs

## [1.0.5] - 2026-02-25

### Fixed
- Fixed graph page vertical overflow causing double scrollbars
- Preserved selected node when it becomes a ghost node after filtering

### Changed
- Optimized graph layout spacing: increased position scale, cluster distance, and repulsion for better readability
- Improved node hover color detection order to handle null `activeHoverNode` safely
- Refined ghost node opacity from 0.15 to 0.4 for better visibility
- Improved repo details panel layout with flex-based proportional sizing and independent scroll areas
- Bumped version to `1.0.5` across backend, frontend, runtime config, and docs

## [1.0.4] - 2026-02-25

### Fixed
- Fixed first-load deadlock in frontend graph data loader that could keep all pages stuck in loading state and block `/api/graph` requests

### Changed
- Bumped and synchronized project version metadata to `1.0.4` across backend, frontend, runtime config, environment docs, and frontend lockfile

## [1.0.0] - 2026-02-21

### Added
- Related recommendation strictness control in Settings (`relatedMinSemantic`) with persistent user preference
- Explainable Similar recommendations with stronger filtering defaults

### Changed
- Promoted project to major release `1.0.0`
- Unified version fields across backend, frontend, runtime config, and environment docs
- Improved graph details panel scrolling behavior to prevent page-level scroll chaining

## [0.2.6] - 2026-02-19

### Changed
- Version bump: unified version across pyproject, frontend, config, docs

## [0.2.5] - 2026-02-18

### Changed
- Schedule sync, graph/timeline improvements, i18n updates
- Add README.zh.md

## [0.2.4] - 2026-02-18

### Changed
- Version bump release

## [0.2.1] - 2026-02-07

### Fixed
- Fixed Docker build issues (added missing build tools for hdbscan)
- Correctly handle unstarred repositories in sync process

## [0.2.0] - 2026-02-06

### Added
- 3D-to-2D graph visualization transition
- Enhanced clustering with semantic grouping
- Multi-dimensional filtering (language, star count, time range)
- Real-time sync progress tracking
- User-defined Star Lists support

### Changed
- Improved graph node layout and performance
- Refactored backend sync architecture for better reliability

### Removed
- Deprecated 3D graph visualization code
- Unused GitHub API methods (`get_readme`, `get_rate_limit`)
- Debug console logs in production pages

### Added (from previous)
- Async decorators support (`async_timing_decorator`, `async_retry_decorator`, `async_catch_exceptions`)

## [0.1.0] - 2026-01-20

### Added
- Initial release of Python Template
- **Utils Module**
  - `logger_util`: Loguru-based logging configuration and management
  - `json_utils`: JSON read/write and serialization utilities
  - `file_utils`: File system operations (sync and async)
  - `decorator_utils`: Common decorators (timing, retry, catch_exceptions, etc.)
  - `date_utils`: Date and time manipulation utilities
  - `common_utils`: General utility functions (list chunking, dict operations, etc.)
  - `setting`: Pydantic Settings-based configuration management
  - `context`: Thread-safe runtime context storage
- **Models Module**
  - Base Pydantic models for data validation
- **Scripts**
  - `rename_package.py`: Package renaming utility
  - `setup_pre_commit.py`: Git hooks configuration
  - `update_version.py`: Version update utility
  - `run_vulture.py`: Dead code detection
- **Documentation**
  - Settings guide
  - Models guide
  - SDK usage guide
  - Pre-commit guide
- **Configuration**
  - `pyproject.toml` with full project metadata
  - Ruff linting and formatting configuration
  - Pytest and coverage configuration
  - Pre-commit hooks configuration

[Unreleased]: https://github.com/Tendo33/mynebula/compare/v2.2.0...HEAD
[2.2.0]: https://github.com/Tendo33/mynebula/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/Tendo33/mynebula/compare/v1.6.1...v2.1.0
[1.5.0]: https://github.com/Tendo33/mynebula/compare/v1.4.2...v1.5.0
[1.4.2]: https://github.com/Tendo33/mynebula/compare/v1.4.1...v1.4.2
[1.4.1]: https://github.com/Tendo33/mynebula/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/Tendo33/mynebula/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/Tendo33/mynebula/compare/v1.2.11...v1.3.0
[1.2.11]: https://github.com/Tendo33/mynebula/compare/v1.2.10...v1.2.11
[1.2.10]: https://github.com/Tendo33/mynebula/compare/v1.2.9...v1.2.10
[1.2.7]: https://github.com/Tendo33/mynebula/compare/v1.2.6...v1.2.7
[1.2.6]: https://github.com/Tendo33/mynebula/compare/v1.2.5...v1.2.6
[1.2.4]: https://github.com/Tendo33/mynebula/compare/v1.2.3...v1.2.4
[1.2.2]: https://github.com/Tendo33/mynebula/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/Tendo33/mynebula/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/Tendo33/mynebula/compare/v1.1.2...v1.2.0
[1.1.2]: https://github.com/Tendo33/mynebula/compare/v1.1.1...v1.1.2
[1.1.1]: https://github.com/Tendo33/mynebula/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/Tendo33/mynebula/compare/v1.0.10...v1.1.0
[1.0.10]: https://github.com/Tendo33/mynebula/compare/v1.0.9...v1.0.10
[1.0.7]: https://github.com/Tendo33/mynebula/compare/v1.0.5...v1.0.7
[1.0.5]: https://github.com/Tendo33/mynebula/compare/v1.0.4...v1.0.5
[1.0.4]: https://github.com/Tendo33/mynebula/compare/v1.0.3...v1.0.4
[1.0.0]: https://github.com/Tendo33/mynebula/compare/v0.2.10...v1.0.0
[0.2.6]: https://github.com/Tendo33/mynebula/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/Tendo33/mynebula/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/Tendo33/mynebula/compare/v0.2.3...v0.2.4
[0.2.0]: https://github.com/Tendo33/mynebula/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Tendo33/mynebula/releases/tag/v0.1.0
