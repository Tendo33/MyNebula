<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="MyNebula" src="docs/assets/hero-light.svg" width="100%">
</picture>

<br/>

<p><strong>Your GitHub stars as a living semantic graph: related repositories pull together, and you explore by connection instead of scrolling a list.</strong></p>

<p>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v2.6.0-8B5CF6?style=flat-square&labelColor=18181B" alt="Release v2.6.0" /></a>
  <img src="https://img.shields.io/badge/Node-24%2B-27272A?style=flat-square&labelColor=18181B&logo=nodedotjs&logoColor=E4E4E7" alt="Node 24+" />
  <img src="https://img.shields.io/badge/TypeScript-Vite%206-27272A?style=flat-square&labelColor=18181B&logo=typescript&logoColor=E4E4E7" alt="TypeScript & Vite 6" />
  <img src="https://img.shields.io/badge/Graph-d3--force-27272A?style=flat-square&labelColor=18181B&logo=d3dotjs&logoColor=E4E4E7" alt="d3-force" />
  <img src="https://img.shields.io/badge/Deploy-GitHub%20Pages-27272A?style=flat-square&labelColor=18181B&logo=github&logoColor=E4E4E7" alt="GitHub Pages" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3F3F46?style=flat-square&labelColor=18181B" alt="License: MIT" /></a>
</p>

<p>
  <a href="#capabilities">Capabilities</a> &nbsp;&middot;&nbsp;
  <a href="#showcase">Showcase</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;&middot;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#reference">Reference</a>
</p>

<sub><strong>English</strong> &nbsp;·&nbsp; <a href="README_en.md">简体中文</a></sub>

</div>

<br/>

## Capabilities

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>01 · Live Force-Directed Graph</h3>
      Starred repositories burst into topic clusters on load, settle, and drift gently (pausing on hidden tabs and respecting reduced motion). Hover previews a cluster; click highlights direct neighbours.
    </td>
    <td width="50%" valign="top">
      <h3>02 · Shareable Filters &amp; Data Table</h3>
      Filter by cluster, GitHub star list, timeline range, or query syntax such as <code>stars:&gt;1000</code>. Switch to a sortable Data table with inline details; every filter and selection persists in the URL hash.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>03 · Command Palette &amp; Deep Links</h3>
      Search repositories, clusters, languages, and tags with <code>⌘K</code> / <code>Ctrl+K</code>. Every repository panel exposes summary, tags, GitHub / DeepWiki / zRead links, and ranked related repos.
    </td>
    <td width="50%" valign="top">
      <h3>04 · Incremental Zero-Server Pipeline</h3>
      About 1,200 lines of TypeScript run directly by Node 24 with zero runtime dependencies. State lives in <code>data/cache.json.gz</code> so daily GitHub Actions syncs only enrich new or changed stars.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>05 · Graceful Multi-Tier Degradation</h3>
      Only <code>GITHUB_TOKEN</code> is required. Omit <code>LLM_API_KEY</code> to embed descriptions, topics, and READMEs directly; omit <code>EMBEDDING_API_KEY</code> too to link and cluster from GitHub metadata alone at zero cost.
    </td>
    <td width="50%" valign="top">
      <h3>06 · Configurable Site Identity</h3>
      Edit site name, tagline, icon, theme colour, default language, and public URL in <code>site.config.json</code>, override via <code>SITE_*</code> Actions variables, or publish changes from <strong>Settings &rsaquo; Site</strong>.
    </td>
  </tr>
</table>

## Showcase

### Semantic Constellation View

225 starred repositories rendered as logos and clustered automatically by topic, with cluster and GitHub star-list filters along the left rail.

![The graph view: 225 starred repositories as logos, clustered by topic, with the cluster and star-list filters down the left](docs/screenshots/graph.webp)

### Neighbour Inspection & Detail Drawer

Selecting a repository isolates its connected neighbours on the canvas while the right panel displays stars, tags, AI summary, external links, and ranked related repositories.

![A repository selected: its neighbours light up on the canvas, and the panel on the right shows stars, tags, summary and related repositories](docs/screenshots/details.webp)

## Quick Start

### Deploy Your Own Nebula (Fork + GitHub Actions)

No clone required. Fork the repository and GitHub Actions syncs daily at `01:00 UTC`, on every push to `main`, and on manual dispatch.

Prepare your keys:

- **Required** — GitHub token: [create a classic token with `repo` and `user` scopes](https://github.com/settings/tokens/new?scopes=repo,user&description=MyNebula).
- **Optional** — Embedding & LLM key (e.g. [SiliconFlow](https://cloud.siliconflow.cn/account/ak)): one key works for both `EMBEDDING_API_KEY` and `LLM_API_KEY`. Without any model key, the graph builds from GitHub metadata alone.

Setup steps:

1. **Fork** this repository and enable workflows under the **Actions** tab of your fork.
2. Open **Settings › Pages** and set **Source** to **GitHub Actions**.
3. Open **Settings › Secrets and variables › Actions › Secrets** and add `STARS_TOKEN` (your GitHub token), plus optional `EMBEDDING_API_KEY` and `LLM_API_KEY`.
4. Optionally override model or graph settings under **Variables** (see [Environment Variables](#reference)).
5. Run **Actions › Sync and Deploy › Run workflow** (pass optional sync flags such as `--full`).

When the workflow finishes, your site is live at `https://<your-username>.github.io/MyNebula/`.

> [!NOTE]
> **Updating & Scheduling**: Click **Sync fork** on your fork whenever MyNebula ships a new release to redeploy automatically. GitHub pauses scheduled workflows in public repositories after 60 days without activity — re-enable it in **Actions** or click **Sync fork** if daily runs pause. The sync cache persists in Actions cache to stay incremental; if evicted, the next run rebuilds it once.

> [!IMPORTANT]
> **Privacy**: Sites deployed to GitHub Pages are public, including summaries of your starred repositories. To keep your graph private, serve `frontend/dist` behind an access layer such as Cloudflare Access — relative paths and hash routing work on any static host.

### Local Development

Clone only if you want to customize code or run the sync locally (requires **Node 24+** and **pnpm**):

```bash
git clone https://github.com/Tendo33/MyNebula.git
cd MyNebula
pnpm install
cp .env.example .env   # GITHUB_TOKEN is enough; add EMBEDDING_API_KEY and LLM_API_KEY for a richer graph
pnpm sync              # writes frontend/public/data/
pnpm dev               # http://localhost:5173
```

For reference, an initial sync of 225 stars with LLM summaries took about 5 minutes; subsequent reruns reused the cache and finished in seconds with zero paid API calls.

## Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#18181B', 'primaryTextColor': '#F4F4F5', 'primaryBorderColor': '#3F3F46', 'lineColor': '#71717A', 'secondaryColor': '#27272A', 'tertiaryColor': '#09090B', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart LR
    GH["GitHub Stars + Star Lists"] --> S["pnpm sync (Node 24 TS)"]
    E["Embedding API (optional)"] --> S
    L["LLM API (optional)"] --> S
    S -->|incremental state| C[("data/cache.json.gz")]
    S --> J["frontend/public/data/graph.json"]
    J --> W["Static Site (Vite + d3-force)"]

    classDef surface fill:#18181B,stroke:#3F3F46,color:#F4F4F5,stroke-width:1.2px
    classDef accent fill:#8B5CF6,stroke:#8B5CF6,color:#FFFFFF,stroke-width:1.2px
    class GH,E,L,C,J,W surface
    class S accent
```

1. **Fetch** every starred repository along with your GitHub star lists.
2. **Enrich** new or changed repositories only: read the README, optionally generate an LLM summary and tags, and compute a semantic embedding.
3. **Link** each repository to its closest neighbours using fixed blended weights: **65%** embedding similarity, **20%** shared normalized tags, **10%** same star list, and **5%** same language.
4. **Group** the link graph into communities via Louvain community detection, aligning cluster IDs, colours, and names across syncs.
5. **Export** static `graph.json`. The browser runs the `d3-force` layout live on the links, so no static coordinates are stored.

> [!TIP]
> You can start with `GITHUB_TOKEN` alone (zero external model cost) and add `EMBEDDING_API_KEY` or `LLM_API_KEY` later — the next incremental sync upgrades your existing graph in place.

## Reference

<details>
<summary><strong>Environment Variables, Providers &amp; Sync Flags</strong></summary>

On GitHub Actions, store API keys under **Secrets** (with the GitHub token named `STARS_TOKEN`) and tuning overrides under **Variables** (`EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_OUTPUT_LANGUAGE`, `GRAPH_MAX_CLUSTERS`, `GRAPH_LLM_NAMES`, `SYNC_LLM_CONCURRENCY`). Locally, place everything in `.env` (see [.env.example](.env.example)).

### Pipeline Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GITHUB_TOKEN` | required | Reads stars and star lists (stored as `STARS_TOKEN` secret on Actions) |
| `EMBEDDING_API_KEY` | empty | Embedding endpoint key; omit to link &amp; cluster by topics, star lists, and language only |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | Any OpenAI-compatible endpoint (Actions restricts hosts to `ALLOWED_API_HOSTS` in `.github/workflows/pages.yml`) |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Multilingual embedding model suited for mixed Chinese and English repos |
| `LLM_API_KEY` | empty | Enables AI summaries, tags, and optional LLM cluster naming; leave empty to skip |
| `LLM_BASE_URL` | `https://api.siliconflow.cn/v1` | Any OpenAI-compatible chat endpoint (same Actions host allowlist) |
| `LLM_MODEL` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | Chat model for summaries and cluster naming |
| `LLM_OUTPUT_LANGUAGE` | `zh` | Output language for generated text (`zh` or `en`) |
| `GRAPH_LLM_NAMES` | `false` | Name new clusters with the LLM instead of their most distinctive tags |
| `GRAPH_MAX_CLUSTERS` | `12` | Upper bound on sizable clusters |
| `SYNC_BATCH_SIZE` | `100` | Repositories per embedding batch and cache checkpoint |
| `SYNC_LLM_CONCURRENCY` | `4` | Parallel LLM requests (lower if you hit HTTP 429) |
| `SYNC_README_MAX_LENGTH` | `10000` | README character cap for summaries and embeddings |
| `NEBULA_CACHE` / `NEBULA_OUTPUT` | `data/cache.json.gz` / `frontend/public/data` | Incremental cache and static JSON output paths |

### Provider Presets

- **SiliconFlow (default)**: One key covers both embeddings and chat. Account must hold a positive balance or calls return HTTP 402 even for near-zero-priced models.
- **DeepSeek (LLM only)**: Set `LLM_BASE_URL=https://api.deepseek.com` and e.g. `LLM_MODEL=deepseek-chat`; pair with a separate embedding provider.
- **No LLM**: Leave `LLM_API_KEY` empty to embed descriptions, topics, and READMEs directly and name clusters from distinctive tags.
- **No Embedding &amp; No LLM**: Leave both keys empty to cluster solely from GitHub topics, star lists, and language at zero cost.
- **Ollama (local only)**: Point `EMBEDDING_BASE_URL` to `http://localhost:11434/v1` (e.g. `nomic-embed-text`). Not available on GitHub Actions.

### Sync Flags

Pass in the Actions **Run workflow** input field or locally after `--` (e.g. `pnpm sync -- --full`):

| Flag | Effect |
| --- | --- |
| `--full` | Re-summarize and re-embed every repository |
| `--llm-names` | Name new clusters with the LLM for this run |
| `--recluster` | Reset previous cluster IDs and names |
| `--max-clusters N` | Override `GRAPH_MAX_CLUSTERS` for this run |

</details>

<details>
<summary><strong>Customizing Site Identity (site.config.json &amp; Settings)</strong></summary>

[site.config.json](site.config.json) controls the site name, tagline, description, icon, `appleIcon`, `ogImage`, theme colour, default language (`auto`, `en`, or `zh`), public `url`, and `repository` (`owner/name`).

- **In-browser editing (`Settings › Site`)**: `repository` ships empty so forks never write upstream. Fill in your fork (`owner/name`) once and provide a fine-grained GitHub token with **Contents** write permission scoped solely to your fork. The token stays only in the current browser tab — never committed or bundled. Saving commits `site.config.json` to `main` and triggers a fresh sync and deploy.
- **Custom icons &amp; share cards**: Place icons in `frontend/public/` and set `icon`, `appleIcon` (180px), and `ogImage`; set `url` to your deployed URL so social metadata emits absolute links. Uploaded icons in Settings are capped at **1 MB**.
- **Environment variable overrides**: Every field can also be set via Actions Variables (`SITE_NAME`, `SITE_TAGLINE`, `SITE_DESCRIPTION`, `SITE_ICON`, `SITE_APPLE_ICON`, `SITE_OG_IMAGE`, `SITE_THEME_COLOR`, `SITE_DEFAULT_LANGUAGE`, `SITE_URL`, `SITE_REPOSITORY`). Non-empty variables override `site.config.json` at build time and lock the corresponding field in Settings.

</details>

<details>
<summary><strong>Commands, Project Structure &amp; Docs</strong></summary>

### Scripts

| Command | Purpose |
| --- | --- |
| `pnpm sync` | Fetch stars, enrich new/changed repos, link, cluster, and write site data |
| `pnpm export` | Rebuild links, clusters, and `graph.json` from local cache without API calls |
| `pnpm dev` / `pnpm build` | Start Vite dev server or type-check &amp; build static bundle (`frontend/dist`) |
| `pnpm lint` / `pnpm test` | Run TypeScript checks and Vitest test suite across pipeline &amp; frontend |

Before opening a pull request, run `pnpm lint && pnpm test && pnpm build`.

### Repository Layout

```text
pipeline/            sync.ts (CLI, cache), remote.ts (GitHub & model calls),
                     graph.ts (scoring, edges, export), cluster.ts (Louvain, naming)
frontend/src/        main.ts (shell), store, router, palette, pages/, graph/ (canvas, style)
.github/workflows/   ci.yml (lint, test, build), pages.yml (daily sync & Pages deploy)
```

### Additional Documentation

- Design system &amp; visual tokens: [DESIGN.md](DESIGN.md)
- Product scope &amp; decisions: [PRODUCT.md](PRODUCT.md)
- Agent &amp; contributor guidelines: [AGENTS.md](AGENTS.md)

</details>

<details>
<summary><strong>Troubleshooting</strong></summary>

| Symptom | Cause &amp; Fix |
| --- | --- |
| `401` / `Bad credentials` from GitHub | Token expired or revoked — generate a fresh token and update `STARS_TOKEN` / `.env`. |
| `401` / `Token is invalid` from model API | Incorrect or revoked `EMBEDDING_API_KEY` or `LLM_API_KEY`. |
| `402` / `balance is insufficient` | Provider account has zero balance — top up or switch provider. |
| `429` during summaries | Reduce `SYNC_LLM_CONCURRENCY`. |
| Star lists missing | Lists request failed after retries (previous lists are preserved for the next sync), or token lacks scopes; classic tokens with `repo` and `user` scopes are verified to work. |
| Empty graph | No site data generated yet — run the workflow or `pnpm sync` locally and verify the token can read your stars. |

</details>

---

<p align="center">
  <sub>Released under the <a href="LICENSE">MIT License</a> &middot; Built by <a href="https://github.com/Tendo33">Tendo33</a></sub>
</p>
