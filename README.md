<div align="center">
  <a href="https://github.com/Tendo33/MyNebula">
    <img src="docs/screenshots/logo.png" width="96" alt="MyNebula logo" />
  </a>

  <h1>MyNebula</h1>

  <p><strong>Your GitHub stars as a living semantic graph: related repositories pull together, and you explore by connection instead of scrolling a list.</strong></p>

  <p><a href="README_en.md">中文</a> | English</p>

  <p>
    <img src="https://img.shields.io/badge/Node-24%2B-5FA04E?style=flat-square&logo=nodedotjs&logoColor=white" alt="Node 24+" />
    <img src="https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
    <img src="https://img.shields.io/badge/Vite-646CFF?style=flat-square&logo=vite&logoColor=white" alt="Vite" />
    <img src="https://img.shields.io/badge/d3--force-000000?style=flat-square&logo=d3dotjs&logoColor=white" alt="d3-force" />
    <img src="https://img.shields.io/badge/deploy-GitHub%20Pages-222?style=flat-square&logo=github" alt="GitHub Pages" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2EA043?style=flat-square" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#what-it-is">What it is</a> ·
    <a href="#get-your-own-nebula">Get your own</a> ·
    <a href="#how-it-works">How it works</a> ·
    <a href="#configuration">Configuration</a> ·
    <a href="#local-development">Local dev</a>
  </p>
</div>

![The graph view: 225 starred repositories as logos, clustered by topic, with the cluster and star-list filters down the left](docs/screenshots/graph.webp)

## What it is

MyNebula reads your GitHub stars, writes a short summary of each repository, and links every repository to the ones it is most similar to. Those links decide both where things sit on the canvas and which group they belong to, so a cluster like "agent frameworks" or "document parsing" appears on its own, without manual tagging.

It ships as a static site plus an offline sync. There is no server and no database: a daily GitHub Actions run refreshes the data and redeploys to GitHub Pages. Reruns only process new or changed stars, so keeping it current costs close to nothing.

![A repository selected: its neighbours light up on the canvas, and the panel on the right shows stars, tags, summary and related repositories](docs/screenshots/details.webp)

## Features

- **Graph** (home): a live force-directed canvas. Groups burst out on load, settle, and drift gently. Hover a repository to preview its group; select one to light up just the repositories it links to.
- **Filters**: group, GitHub star list, timeline range, and text search (`stars:>1000` works too). Every filter and selection lives in the URL, so views are shareable.
- **Details**: summary, tags, links to GitHub / DeepWiki / zRead, and related repositories: the ones it links to on the graph, strongest first, plus same-tag and same-language lists.
- **Data**: a sortable, filterable table of every repository. Click a name to read its details beside the table.
- **Search** with `⌘K` / `Ctrl+K` across repositories, groups, languages, and tags.
- English and Chinese UI, light / dark / system theme, keyboard and reduced-motion support.

## Get your own nebula

You do not need to clone anything. Fork the repository and GitHub Actions builds and hosts the site for you; it syncs daily at 01:00 UTC, on every push to `main`, and on demand.

Have two keys ready:

- A GitHub token: [create a classic token with `repo` and `user` scopes](https://github.com/settings/tokens/new?scopes=repo,user&description=MyNebula).
- Optional: an embedding API key, for example from [SiliconFlow](https://cloud.siliconflow.cn/account/ak), which makes the graph semantic. The same key works as `LLM_API_KEY`. Without any key the graph is built from GitHub metadata alone.

Then:

1. Fork this repository, then open the **Actions** tab of your fork and enable workflows.
2. **Settings › Pages**: set the source to **GitHub Actions**.
3. **Settings › Secrets and variables › Actions**, under **Secrets**: add `STARS_TOKEN` (your GitHub token). `EMBEDDING_API_KEY` is optional and makes the graph semantic; `LLM_API_KEY` is optional and adds summaries.
4. Optionally, under **Variables**, override the model settings listed in [Configuration](#configuration).
5. **Actions › Sync and Deploy › Run workflow**. The input field accepts sync flags such as `--full` (see [sync flags](#sync-flags)).

When the run finishes, the site is at `https://<your-username>.github.io/MyNebula/`.

**Updating**: when MyNebula gets a new version, click **Sync fork** on your fork's page. That pushes to `main`, which redeploys the site with the new code.

**Keeping it running**: GitHub pauses scheduled workflows in public repositories after 60 days without activity. If the daily sync stops, re-enable it from the **Actions** tab, or click **Sync fork**. The sync cache lives in the Actions cache, so scheduled runs stay incremental; if the cache is evicted, the next run rebuilds it and pays for one full sync.

**Privacy**: the published site is public, including summaries of your starred repositories. Keep it private by serving `frontend/dist` behind an access layer such as Cloudflare Access instead. Any static host works, because the build uses relative paths and hash routing.

**Make it yours**: [site.config.json](site.config.json) holds the site name, tagline, description, icon, theme colour, default language, public URL, and `repository`. On the deployed site, **Settings › Site** edits the values stored in that file. `repository` ships empty: fill in your fork as `owner/name` once, because saving writes to that repository. The site fields stay closed until a write key is entered. Saving asks for a GitHub token that can write only that repository: a fine-grained token with Contents access on this repo. It stays in the browser tab. Without that token the form cannot publish, so a visitor cannot change the site. Pasting the same token as `STARS_TOKEN` can also save, and that token can change every repository it can reach. The save starts another sync and deploy. With the cache in place, that has lately taken a minute or two, and the run waits if one is already going. If it fails, the repository already has the new values and the published site stays as it is until a later sync succeeds. You can also edit the file in the fork; the next build updates the wordmark, tab title, favicon, and social preview. Put your own icon in `frontend/public/` and set `icon` to its file name (plus `appleIcon` for the 180px home-screen icon); set `ogImage` for the share card and `url` to the deployed address so social metadata uses absolute links. Icons uploaded from Settings are limited to 1 MB. Each field can also be set as an Actions variable (`SITE_NAME`, `SITE_TAGLINE`, `SITE_DESCRIPTION`, `SITE_ICON`, `SITE_APPLE_ICON`, `SITE_OG_IMAGE`, `SITE_THEME_COLOR`, `SITE_DEFAULT_LANGUAGE`, `SITE_URL`, `SITE_REPOSITORY`), which overrides the file. A field with a variable set is locked in Settings, and the build keeps the variable. Leave the language as `auto` to follow each visitor's browser, or set `en` / `zh` to force the first visit.

## Configuration

On GitHub Actions, keys go in **Secrets** (the GitHub token is named `STARS_TOKEN` there) and the workflow reads these **Variables**: `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_OUTPUT_LANGUAGE`, `GRAPH_MAX_CLUSTERS`, `GRAPH_LLM_NAMES`, `SYNC_LLM_CONCURRENCY`. For a local run, everything goes in `.env`; `.env.example` lists each setting with comments.

| Variable | Default | Purpose |
| --- | --- | --- |
| `GITHUB_TOKEN` | required | Reads your stars and star lists. Stored as the `STARS_TOKEN` secret on Actions. |
| `EMBEDDING_API_KEY` | empty | Key for the embedding endpoint. Without it repos are linked and grouped by topics, star lists, and language; no API is called beyond GitHub. |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | Any OpenAI-compatible endpoint. Actions only calls hosts named in `ALLOWED_API_HOSTS` in `.github/workflows/pages.yml`; add another provider's host there. |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Multilingual, works well for mixed Chinese and English. |
| `LLM_API_KEY` | empty | Enables summaries, tags, and LLM cluster names. Works with or without an embedding key. Leave empty to skip. |
| `LLM_BASE_URL` | `https://api.siliconflow.cn/v1` | Any OpenAI-compatible chat endpoint. Same Actions host list as the embedding URL. |
| `LLM_MODEL` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | Chat model for summaries and names. |
| `LLM_OUTPUT_LANGUAGE` | `zh` | `zh` or `en` for generated text. |
| `GRAPH_LLM_NAMES` | `false` | Name new clusters with the LLM instead of their top tags. |
| `GRAPH_MAX_CLUSTERS` | `12` | Upper bound on sizable groups. |
| `SYNC_BATCH_SIZE` | `100` | Repositories per embedding request and per saved checkpoint. |
| `SYNC_LLM_CONCURRENCY` | `4` | Parallel LLM requests; lower it if you hit HTTP 429. |
| `SYNC_README_MAX_LENGTH` | `10000` | README characters used for summaries and embeddings. |
| `NEBULA_CACHE`, `NEBULA_OUTPUT` | `data/cache.json.gz`, `frontend/public/data` | Cache and output paths. |

### Providers

- **SiliconFlow** (the default): one key covers both embeddings and the LLM. The account needs a positive balance; calls return HTTP 402 otherwise, even for models priced near zero.
- **DeepSeek** for the LLM: set `LLM_BASE_URL=https://api.deepseek.com` and a DeepSeek model such as `deepseek-chat`. DeepSeek has no embedding API, so keep a separate embedding provider.
- **No LLM**: leave `LLM_API_KEY` empty. Repositories are embedded from their description, topics, and README, and groups are named from their most distinctive tags. Only embedding calls cost anything.
- **No embedding provider either**: leave `EMBEDDING_API_KEY` empty too. The graph is built from topics, star lists, and language alone, so it costs nothing and still clusters; adding a key later upgrades the next sync in place.
- **Ollama** (local only): point `EMBEDDING_BASE_URL` at `http://localhost:11434/v1` with a model such as `nomic-embed-text`. This does not work on GitHub Actions.

### Sync flags

Pass these in the **Run workflow** input on Actions, or after `--` locally (e.g. `pnpm sync -- --full`):

| Flag | Effect |
| --- | --- |
| `--full` | Re-summarize and re-embed every repository. |
| `--llm-names` | Name new clusters with the LLM for this run. |
| `--recluster` | Forget previous cluster ids and names. |
| `--max-clusters N` | Override `GRAPH_MAX_CLUSTERS`. |

## How it works

```mermaid
flowchart LR
    GH["GitHub stars + star lists"] --> S["pnpm sync"]
    E["Embedding API"] --> S
    L["LLM API (optional)"] --> S
    S -->|incremental cache| C[("data/cache.json.gz")]
    S --> J["graph.json"]
    J --> W["Static site"]
```

1. **Fetch** every starred repository and your star lists.
2. **Enrich** new or changed repositories only: read the README, optionally write an LLM summary and tags, then compute an embedding.
3. **Link** each repository to its closest neighbours. The score blends embedding similarity (65%), shared tags (20%), same star list (10%), and same language (5%).
4. **Group** the link graph into communities (Louvain). Group ids, colours, and names carry over between syncs.
5. **Export** static JSON. The browser runs the force layout on the links, so nothing about positions is stored.

The pipeline is about 1,200 lines of TypeScript that Node 24 runs directly, with no runtime dependencies. The site uses only `d3-force`.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `401` / `Bad credentials` from GitHub | The token is expired or revoked. Create a new one. |
| `401` / `Token is invalid` from the embedding or LLM API | Wrong or revoked key. |
| `402` / `balance is insufficient` | The provider account has no balance. Top it up, or switch provider. |
| `429` during summaries | Lower `SYNC_LLM_CONCURRENCY`. |
| Star lists missing | The lists request failed after retries. Previous lists are kept, and the next sync picks them up. A token with limited scopes may not see lists; this was tested with a classic token scoped `repo` and `user`. |
| Empty graph | No site data yet. Run the workflow (or `pnpm sync` locally), or check that the token can read your stars. |

## Local development

Clone only if you want to change MyNebula or run the sync on your own machine. You need Node 24+, pnpm, a GitHub token, and an embedding API key.

```bash
git clone https://github.com/Tendo33/MyNebula.git
cd MyNebula
pnpm install
cp .env.example .env   # GITHUB_TOKEN is enough; add EMBEDDING_API_KEY and LLM_API_KEY for a richer graph
pnpm sync              # writes frontend/public/data/
pnpm dev               # http://localhost:5173
```

For reference, a first sync of 225 stars with LLM summaries took about 5 minutes. The next run reused everything and finished in seconds without any paid calls.

| Command | What it does |
| --- | --- |
| `pnpm sync` | Fetch, enrich new or changed stars, link, group, and write the site data. |
| `pnpm export` | Rebuild links, groups, and site data from the cache without any API calls. |
| `pnpm dev` / `pnpm build` | Run or build the site. |
| `pnpm lint` / `pnpm test` | Type-check and test the pipeline and site. |

Before a pull request, run `pnpm lint && pnpm test && pnpm build`.

```text
pipeline/          sync.ts (CLI, cache), remote.ts (GitHub and model calls),
                   graph.ts (scores, links, output), cluster.ts (Louvain, naming)
frontend/src/      main.ts (shell), store, router, palette, pages/, graph/ (canvas, styles)
.github/workflows/ ci.yml (types, tests, build), pages.yml (sync and deploy)
```

Design rules live in [DESIGN.md](DESIGN.md), product context in [PRODUCT.md](PRODUCT.md), and contributor notes for AI assistants in [AGENTS.md](AGENTS.md).

## License

MIT, see [LICENSE](LICENSE).
