<div align="center">

<img src="docs/assets/hero.webp" alt="MyNebula" width="100%" />

<br />

<h3>把 GitHub 星标变成一张会动的语义图谱——按联系探索，而不是翻列表。</h3>

<p>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v2.11.0-A855F7?style=flat&labelColor=0D1117" alt="Release v2.11.0" /></a>
  <img src="https://img.shields.io/badge/Node-24%2B-1F2937?style=flat&labelColor=0D1117&logo=nodedotjs&logoColor=E5E7EB" alt="Node 24+" />
  <img src="https://img.shields.io/badge/Graph-d3--force-1F2937?style=flat&labelColor=0D1117&logo=d3dotjs&logoColor=E5E7EB" alt="d3-force" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1F2937?style=flat&labelColor=0D1117" alt="License: MIT" /></a>
</p>

<p>
  <a href="#快速部署">快速部署</a> &nbsp;·&nbsp;
  <a href="#核心亮点">核心亮点</a> &nbsp;·&nbsp;
  <a href="#界面预览">界面预览</a> &nbsp;·&nbsp;
  <a href="#工作方式">工作方式</a> &nbsp;·&nbsp;
  <a href="#参考手册">参考手册</a>
</p>

<sub><a href="README.md">English</a> &nbsp;/&nbsp; <strong>简体中文</strong></sub>

<br />

<img src="docs/assets/showcase.webp" alt="MyNebula Showcase" width="100%" />

</div>

## 核心亮点

- **主题地图** — 星标仓库以头像呈现，用主题色描边，聚成带名称的主题岛；放大后依次出现更多仓库名与详细信息。选中仓库时关系最近的邻居围绕它展开，关闭后回到原来的视角。
- **星图回顾** — 重放星图从第一颗星长成现在的样子；看每年最关注的主题、兴趣怎么转移、哪些旧收藏值得回头看，并可保存成一张图片分享。
- **可分享筛选与数据视图** — 支持按主题、GitHub 星标列表、时间区间或 `stars:>1000`、`starred:2025` 语法筛选；可切换至可排序的完整数据表格并侧栏看详情，所有筛选与选中状态均持久化在 URL hash 中。
- **搜索与深度跳转** — 按 `⌘K` / `Ctrl+K`，用中文或英文描述想找的工具；结果按相关度排序，并说明命中原因。详情面板集中展示摘要、标签、GitHub / DeepWiki / zRead 入口，以及按连线强度排序的相关仓库。
- **增量零服务端管线** — 约 3,600 行 TypeScript 由 Node 24 直接运行，无任何运行时依赖。状态保存在 `data/cache.json.gz`，每日 GitHub Actions 同步仅处理新增或发生变化的星标。
- **渐进降级，零额外依赖可用** — 仅 `GITHUB_TOKEN` 为必填。留空 `LLM_API_KEY` 时直接按描述、话题与 README 计算向量；连 `EMBEDDING_API_KEY` 也留空时仍可按 GitHub 元数据零成本连边聚类。
- **可定制站点身份** — 可通过 `site.config.json`、`SITE_*` Actions Variables 或站内 **设置 › 站点** 自定义站点名称、标语、图标、主题色、默认语言与公开 URL。

## 快速部署

### Fork 并托管到 GitHub Pages（无需 Clone）

无需本地拉取代码。Fork 本仓库后，GitHub Actions 会在每天 `UTC 01:00`（北京时间 `09:00`）、每次推送到 `main` 以及手动触发时自动同步并部署。

先准备好密钥：

- **必填** — GitHub token：[创建一个勾选 `repo` 和 `user` 权限的 classic token](https://github.com/settings/tokens/new?scopes=repo,user&description=MyNebula)。
- **可选** — Embedding 与 LLM key（例如在 [SiliconFlow](https://cloud.siliconflow.cn/account/ak) 创建）：同一个 key 可同时用作 `EMBEDDING_API_KEY` 与 `LLM_API_KEY`。不填任何模型 key 时，图谱仅基于 GitHub 元数据构建。

配置步骤：

1. **Fork** 本仓库，打开你 fork 的 **Actions** 页启用 workflows。
2. 打开 **Settings › Pages**，将 **Source** 设为 **GitHub Actions**。
3. 打开 **Settings › Secrets and variables › Actions › Secrets**，添加 `STARS_TOKEN`（你的 GitHub token），并按需添加 `EMBEDDING_API_KEY` 与 `LLM_API_KEY`。
4. 可选：在 **Variables** 中覆盖模型或聚类相关参数（见[参考手册](#参考手册)）。
5. 运行 **Actions › Sync and Deploy › Run workflow**（输入框可填写 `--full` 等同步参数）。

运行完成后，站点即可在 `https://<你的用户名>.github.io/MyNebula/` 访问。

> [!NOTE]
> **版本更新与定时任务**：MyNebula 发布新版本时，在 fork 页面点击 **Sync fork** 即可自动以新代码重新部署。公开仓库连续 60 天无活动时，GitHub 会暂停定时 workflow，届时到 **Actions** 页重新启用或点一次 **Sync fork** 即可恢复。同步缓存保存在 Actions cache 中以保持增量更新；若缓存被清理，下一次运行会重新构建一次缓存。

> [!IMPORTANT]
> **隐私提示**：发布到 GitHub Pages 的站点是公开的，包含你星标仓库的摘要信息。如需私有访问，可将构建产物 `frontend/dist` 部署在 Cloudflare Access 等访问控制层之后 —— 站点采用相对路径与 hash 路由，兼容任意静态托管服务。

### 本地开发

仅当你需要修改代码或在本地运行同步时才需要 clone（需要 **Node 24+** 与 **pnpm**）：

```bash
git clone https://github.com/Tendo33/MyNebula.git
cd MyNebula
pnpm install
cp .env.example .env   # 只填 GITHUB_TOKEN 就能跑；想更准再加 EMBEDDING_API_KEY 和 LLM_API_KEY
pnpm sync              # 生成 frontend/public/data/
pnpm dev               # http://localhost:5173
```

作为参考：225 个星标、开启 LLM 摘要的首次同步大约耗时 5 分钟；后续增量运行复用缓存，几秒完成且零付费调用。

## 界面预览

<p align="center">
  <img src="docs/screenshots/graph.webp" alt="图谱视图：225 个星标仓库以头像呈现，用主题色描边，主题名标在图上，左侧是主题导航" width="100%" />
  <br />
  <sub><strong>主题地图</strong> — 225 个星标仓库以头像呈现，聚成带名称的主题岛，左侧是主题列表与 GitHub 星标列表筛选</sub>
</p>

<p align="center">
  <img src="docs/screenshots/details.webp" alt="选中一个仓库：邻居围绕它展开，右侧面板先讲它是什么，再列标签、信息和相关仓库" width="100%" />
  <br />
  <sub><strong>选中视图与详情面板</strong> — 选中仓库后，关系最近的邻居围绕它展开，右侧依次是 AI 摘要、外部入口、标签、星数及按相关度排序的关联仓库</sub>
</p>

## 工作方式

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#111827', 'primaryTextColor': '#F3F4F6', 'primaryBorderColor': '#374151', 'lineColor': '#6B7280', 'secondaryColor': '#1F2937', 'tertiaryColor': '#0D1117', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart LR
    GH["GitHub 星标 + 星标列表"] --> S["pnpm sync (Node 24 TS)"]
    E["Embedding API (可选)"] --> S
    L["LLM API (可选)"] --> S
    S -->|增量状态| C[("data/cache.json.gz")]
    S --> J["frontend/public/data/graph.json"]
    J --> W["静态站点 (Vite + d3-force)"]

    classDef surface fill:#111827,stroke:#374151,color:#F3F4F6,stroke-width:1.2px
    classDef accent fill:#A855F7,stroke:#A855F7,color:#FFFFFF,stroke-width:1.2px
    class GH,E,L,C,J,W surface
    class S accent
```

1. **拉取**全部星标仓库及你的 GitHub 星标列表。
2. **加工**仅新增或发生变化的仓库：读取 README，可选地调用 LLM 生成摘要与标签，并计算语义向量。
3. **连线**将每个仓库连接到最相近的邻居，固定加权策略为：**65%** 向量相似度、**20%** 归一化共同标签、**10%** 同一星标列表、**5%** 同一编程语言。
4. **分组**在连线图上执行 Louvain 社区发现，并在多次同步之间保持聚类编号、配色与名称稳定。
5. **导出**静态 `graph.json`。节点布局由浏览器端的 `d3-force` 实时计算，不存储静态坐标。

可以先只配置 `GITHUB_TOKEN` 零成本启动，日后再补上 `EMBEDDING_API_KEY` 或 `LLM_API_KEY`，下一次增量同步会自动在原图谱上升级。

### 常用命令与同步参数

| 命令 | 作用 |
| --- | --- |
| `pnpm sync` | 拉取星标、加工新增或变化的仓库、连线聚类并写出站点数据 |
| `pnpm export` | 仅基于本地缓存重算连线、聚类与 `graph.json`，不调用外部 API |
| `pnpm dev` / `pnpm build` | 启动本地开发服务或执行类型检查并构建静态产物（`frontend/dist`） |
| `pnpm lint` / `pnpm test` | 对管线与前端运行 TypeScript 检查与 Vitest 测试 |

在 Actions 的 **Run workflow** 输入框填写，或本地运行在 `--` 之后（例如 `pnpm sync -- --full`）：

| 参数 | 作用 |
| --- | --- |
| `--full` | 重新生成全部仓库的摘要与向量 |
| `--llm-names` | 本次运行使用 LLM 为新聚类命名 |
| `--recluster` | 丢弃历史聚类编号与名称并重新聚类 |
| `--max-clusters N` | 覆盖本次运行的 `GRAPH_MAX_CLUSTERS` |

## 参考手册

<details>
<summary><strong>环境变量、服务商预设与站点身份自定义</strong></summary>

在 GitHub Actions 上，API 密钥存放在 **Secrets**（GitHub token 命名为 `STARS_TOKEN`），可调参数存放在 **Variables**（`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL`、`LLM_BASE_URL`、`LLM_MODEL`、`LLM_OUTPUT_LANGUAGE`、`GRAPH_MAX_CLUSTERS`、`GRAPH_LLM_NAMES`、`SYNC_LLM_CONCURRENCY`）。本地运行时全部配置在 `.env` 中（完整注释见 [.env.example](.env.example)）。

### 管线配置表

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `GITHUB_TOKEN` | 必填 | 读取星标与星标列表（Actions 中存为 `STARS_TOKEN` secret） |
| `EMBEDDING_API_KEY` | 空 | Embedding 服务密钥；留空时仅按话题、星标列表和语言连边聚类 |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | 任意 OpenAI 兼容接口（Actions 仅允许访问 `.github/workflows/pages.yml` 中 `ALLOWED_API_HOSTS` 列出的主机） |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 多语言向量模型，适合中英文混合仓库 |
| `LLM_API_KEY` | 空 | 开启 AI 摘要、标签与可选 LLM 聚类命名；留空则完全不调用对话模型 |
| `LLM_BASE_URL` | `https://api.siliconflow.cn/v1` | 任意 OpenAI 兼容对话接口（与 embedding 共用 Actions 主机白名单） |
| `LLM_MODEL` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 生成摘要与组名的对话模型 |
| `LLM_OUTPUT_LANGUAGE` | `zh` | 生成内容的语言（`zh` 或 `en`） |
| `GRAPH_LLM_NAMES` | `false` | 使用 LLM 为新聚类命名，而非取最有区分度的标签 |
| `GRAPH_MAX_CLUSTERS` | `12` | 较大聚类的数量上限 |
| `SYNC_BATCH_SIZE` | `100` | 每次 embedding 请求及缓存保存处理的仓库数 |
| `SYNC_LLM_CONCURRENCY` | `4` | LLM 并发请求数（遇到 HTTP 429 时调低） |
| `SYNC_README_MAX_LENGTH` | `10000` | 用于摘要与向量计算的 README 字符数上限 |
| `NEBULA_CACHE` / `NEBULA_OUTPUT` | `data/cache.json.gz` / `frontend/public/data` | 增量缓存路径与静态 JSON 输出目录 |

### 常见服务商组合

- **SiliconFlow（默认）**：单个 key 同时覆盖 embedding 与 LLM。账户需保持余额大于零，否则即使是近乎免费的端点也会返回 HTTP 402。
- **DeepSeek（仅 LLM）**：配置 `LLM_BASE_URL=https://api.deepseek.com` 及如 `LLM_MODEL=deepseek-chat`，embedding 需另配服务商。
- **不用 LLM**：`LLM_API_KEY` 留空，直接用描述、话题与 README 计算向量，聚类以高频区分标签命名。
- **零模型零成本**：`EMBEDDING_API_KEY` 与 `LLM_API_KEY` 均留空，仅靠 GitHub 话题、星标列表和语言完成聚类。
- **Ollama（仅本地）**：将 `EMBEDDING_BASE_URL` 设为 `http://localhost:11434/v1`（如 `nomic-embed-text`），不适用于 GitHub Actions。

### 自定义站点身份（`site.config.json` 与设置页）

[site.config.json](site.config.json) 管理站点名称、标语、描述、图标、`appleIcon`、`ogImage`、主题色、默认语言（`auto`、`en` 或 `zh`）、公开地址 `url` 以及 `repository`（`owner/name`）。

- **站内可视化修改（`设置 › 站点`）**：`repository` 默认留空，确保 fork 不会写回上游。先填写自己的 fork 仓库名（`owner/name`），并填入一把仅对该仓库具备 **Contents** 写权限的 fine-grained GitHub token。该 token 仅保存在当前浏览器标签页，不会进入仓库或构建产物；保存后会提交 `site.config.json` 到 `main` 并触发一轮新的同步与部署。
- **自定义图标与分享卡片**：将图标放入 `frontend/public/` 后在配置中填写文件名（`icon`、`appleIcon` 180px、`ogImage`）；填写 `url` 后社交元数据会输出绝对链接。设置页上传图标大小上限为 **1 MB**。
- **环境变量覆盖**：所有字段均可通过 Actions Variables 覆盖（`SITE_NAME`、`SITE_TAGLINE`、`SITE_DESCRIPTION`、`SITE_ICON`、`SITE_APPLE_ICON`、`SITE_OG_IMAGE`、`SITE_THEME_COLOR`、`SITE_DEFAULT_LANGUAGE`、`SITE_URL`、`SITE_REPOSITORY`）。非空变量在构建时优先级高于文件，并在设置页中锁定对应字段。

</details>

<details>
<summary><strong>目录结构、延伸文档与常见问题排查</strong></summary>

### 目录结构

```text
pipeline/            sync.ts（CLI、缓存）、remote.ts（GitHub 与模型调用）、
                     graph.ts（打分、连线、导出）、cluster.ts（Louvain、命名）
frontend/src/        main.ts（外壳）、store、router、palette、pages/、graph/（画布与样式）
.github/workflows/   ci.yml（检查、测试、构建）、pages.yml（每日同步与 Pages 部署）
```

提交 PR 前请运行 `pnpm lint && pnpm test && pnpm build`。

### 延伸文档

- 视觉设计规范：[DESIGN.md](DESIGN.md)
- 产品背景与边界：[PRODUCT.md](PRODUCT.md)
- AI 助手与贡献者说明：[AGENTS.md](AGENTS.md)

### 常见问题排查

| 现象 | 原因与处理 |
| --- | --- |
| GitHub 返回 `401` / `Bad credentials` | token 过期或已撤销，重新生成并更新 `STARS_TOKEN` / `.env`。 |
| Embedding 或 LLM 返回 `401` / `Token is invalid` | `EMBEDDING_API_KEY` 或 `LLM_API_KEY` 填写错误或已作废。 |
| 返回 `402` / `balance is insufficient` | 服务商账户余额不足，充值或更换服务商。 |
| 生成摘要时出现 `429` | 调低 `SYNC_LLM_CONCURRENCY`。 |
| 星标列表缺失 | 列表请求重试后失败（会保留上一次列表待下次同步补齐），或 token 权限不足；实测带 `repo` 与 `user` 权限的 classic token 可正常读取。 |
| 图谱为空 | 尚未生成站点数据；先运行一次 workflow（或本地 `pnpm sync`）并确认 token 可读取你的星标。 |

</details>

---

<p align="center">
  <sub>基于 <a href="LICENSE">MIT License</a> 开源 · 作者 <a href="https://github.com/Tendo33">Tendo33</a></sub>
</p>
