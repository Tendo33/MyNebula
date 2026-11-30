<div align="center">
  <a href="https://github.com/Tendo33/MyNebula">
    <img src="docs/screenshots/logo.png" width="96" alt="MyNebula logo" />
  </a>

  <h1>MyNebula</h1>

  <p><strong>把 GitHub 星标变成一张会动的语义图谱：相关的仓库自然聚在一起，按联系探索，而不是翻列表。</strong></p>

  <p>中文 | <a href="README.md">English</a></p>

  <p>
    <img src="https://img.shields.io/badge/Node-24%2B-5FA04E?style=flat-square&logo=nodedotjs&logoColor=white" alt="Node 24+" />
    <img src="https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript" />
    <img src="https://img.shields.io/badge/Vite-646CFF?style=flat-square&logo=vite&logoColor=white" alt="Vite" />
    <img src="https://img.shields.io/badge/d3--force-000000?style=flat-square&logo=d3dotjs&logoColor=white" alt="d3-force" />
    <img src="https://img.shields.io/badge/deploy-GitHub%20Pages-222?style=flat-square&logo=github" alt="GitHub Pages" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2EA043?style=flat-square" alt="MIT License" /></a>
  </p>

  <p>
    <a href="#这是什么">这是什么</a> ·
    <a href="#部署你自己的星图">部署你自己的</a> ·
    <a href="#工作方式">工作方式</a> ·
    <a href="#配置">配置</a> ·
    <a href="#本地开发">本地开发</a>
  </p>
</div>

![图谱视图：225 个星标仓库以图标呈现，按主题聚成团，左侧是聚类与星标列表筛选](docs/screenshots/graph.webp)

## 这是什么

MyNebula 读取你的 GitHub 星标，为每个仓库写一段简短摘要，并把它和最相似的几个仓库连起来。这些连线同时决定了节点在画布上的位置和它属于哪个聚类，所以「智能体框架」「文档解析」这样的分组会自己浮现出来，不需要手动打标签。

它是一个静态站点加一条离线同步，没有服务端，也没有数据库：GitHub Actions 每天跑一次同步并重新部署到 GitHub Pages。每次只处理新增或有变化的星标，所以保持更新几乎不花钱。

![选中一个仓库：画布上只点亮与它相连的节点，右侧面板显示星数、标签、摘要和相关仓库](docs/screenshots/details.webp)

## 功能

- **图谱**（首页）：实时力导向画布。加载时各个聚类向外展开，随后落定并缓慢漂浮。悬停仓库时预览它所在的聚类，选中仓库时只点亮与它相连的仓库。
- **筛选**：按聚类、GitHub 星标列表、时间区间或文本筛选，也支持 `stars:>1000`。所有筛选和选中状态都写在 URL 里，可以直接分享。
- **详情**：摘要、标签、GitHub / DeepWiki / zRead 链接，以及相关仓库：图上与它相连的仓库（按连线强度排序），以及同标签、同语言的仓库。
- **数据**：可排序、可筛选的完整仓库表格。点仓库名，在表格旁边直接看详情。
- **搜索**：`⌘K` / `Ctrl+K` 搜索仓库、聚类、语言和标签。
- 中英文界面，浅色 / 深色 / 跟随系统主题，支持键盘操作和「减少动态效果」。

## 部署你自己的星图

不需要 clone。Fork 本仓库后，GitHub Actions 会替你构建并托管站点：每天 UTC 01:00（北京时间 09:00）、每次推送到 `main`、以及手动触发时都会同步。

先准备好两个 key：

- GitHub token：[创建一个勾选 `repo` 和 `user` 权限的 classic token](https://github.com/settings/tokens/new?scopes=repo,user&description=MyNebula)。
- 可选：Embedding API key，例如在 [SiliconFlow](https://cloud.siliconflow.cn/account/ak) 创建，填了图谱才是语义近邻。同一个 key 也可以当 `LLM_API_KEY` 用。一个 key 都不填时，图谱只由 GitHub 元数据构建。

然后：

1. Fork 本仓库，然后打开你 fork 的 **Actions** 页启用 workflows。
2. **Settings › Pages**：Source 选 **GitHub Actions**。
3. **Settings › Secrets and variables › Actions** 的 **Secrets** 里添加：`STARS_TOKEN`（你的 GitHub token）。`EMBEDDING_API_KEY` 可选，填了图谱变成语义近邻；`LLM_API_KEY` 可选，填了才有摘要。
4. 可选：在 **Variables** 里覆盖[配置](#配置)中列出的模型相关设置。
5. **Actions › Sync and Deploy › Run workflow**。输入框可以填同步参数，例如 `--full`（见[同步参数](#同步参数)）。

运行完成后，站点地址是 `https://<你的用户名>.github.io/MyNebula/`。

**更新**：MyNebula 有新版本时，在你 fork 的页面点 **Sync fork**。这会推送到 `main`，站点随即用新代码重新部署。

**保持运行**：公开仓库连续 60 天没有活动时，GitHub 会暂停定时 workflow。如果每日同步停了，到 **Actions** 页重新启用，或者点一次 **Sync fork**。同步缓存保存在 Actions cache 里，所以定时运行始终是增量的；如果缓存被清理，下一次运行会重建缓存，相当于付费跑一次全量同步。

**隐私**：发布出去的站点是公开的，包括你星标仓库的摘要。如果要私有，可以把 `frontend/dist` 部署在 Cloudflare Access 之类的访问控制后面。任何静态托管都能用，构建产物使用相对路径和 hash 路由。

**改成你自己的**：[site.config.json](site.config.json) 里是站点名称、标语、描述、图标、主题色、默认语言、公开地址和 `repository`。部署后的站点在**设置 › 站点**里改的是文件里的值。`repository` 留空：先填上你的 fork，写成 `owner/name`，保存会写入这个仓库。写入钥匙空着时，其余字段不能改。保存时要填一把只写这个仓库的 GitHub token：fine-grained，只给这个仓库的 Contents 写权限。它只留在浏览器标签页里。没有这把钥匙，表单发不出去，访客改不了站点。贴上和 `STARS_TOKEN` 相同的那枚也能保存，那枚能改它够得到的所有仓库。这次保存会再跑一遍同步和部署。缓存还在时，最近大约一两分钟；前面有一轮在跑就排在后面。这一轮失败时，仓库里已是新内容，已发布的站点保持原样，直到下一次成功的同步。也可以直接在 fork 里改文件，下次构建就会更新顶栏名称、标签页标题、favicon 和分享卡片。自己的图标放进 `frontend/public/`，把 `icon` 写成文件名（`appleIcon` 是 180px 主屏图标）；`ogImage` 是分享图，`url` 填部署后的地址，社交元数据就会用绝对链接。从设置页上传的图标最大 1 MB。每项也可以用 Actions Variables 覆盖（`SITE_NAME`、`SITE_TAGLINE`、`SITE_DESCRIPTION`、`SITE_ICON`、`SITE_APPLE_ICON`、`SITE_OG_IMAGE`、`SITE_THEME_COLOR`、`SITE_DEFAULT_LANGUAGE`、`SITE_URL`、`SITE_REPOSITORY`），优先级高于文件。设了变量的字段在设置页里锁定，构建仍用变量。语言留 `auto` 时跟随访客浏览器，也可以强制首次访问用 `en` 或 `zh`。

## 配置

在 GitHub Actions 上，key 放在 **Secrets** 里（GitHub token 在那里叫 `STARS_TOKEN`），workflow 会读取这些 **Variables**：`EMBEDDING_BASE_URL`、`EMBEDDING_MODEL`、`LLM_BASE_URL`、`LLM_MODEL`、`LLM_OUTPUT_LANGUAGE`、`GRAPH_MAX_CLUSTERS`、`GRAPH_LLM_NAMES`、`SYNC_LLM_CONCURRENCY`。本地运行时全部写在 `.env` 里，`.env.example` 逐项有注释。

| 变量 | 默认值 | 作用 |
| --- | --- | --- |
| `GITHUB_TOKEN` | 必填 | 读取你的星标和星标列表。在 Actions 上存为 `STARS_TOKEN` secret。 |
| `EMBEDDING_API_KEY` | 空 | Embedding 服务的 key。不填时仓库按话题、星标列表和语言连边聚类，除 GitHub 外不调用任何 API。 |
| `EMBEDDING_BASE_URL` | `https://api.siliconflow.cn/v1` | 任何兼容 OpenAI 接口的服务。Actions 只请求 `.github/workflows/pages.yml` 里 `ALLOWED_API_HOSTS` 列出的主机；换用其他服务时把它的主机加进去。 |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 多语言模型，中英文混合效果好。 |
| `LLM_API_KEY` | 空 | 开启摘要、标签和 LLM 聚类命名。有没有 embedding key 都能用。留空则完全不调用对话模型。 |
| `LLM_BASE_URL` | `https://api.siliconflow.cn/v1` | 任何兼容 OpenAI 接口的对话服务。Actions 上的主机限制与 embedding 相同。 |
| `LLM_MODEL` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 生成摘要和组名的模型。 |
| `LLM_OUTPUT_LANGUAGE` | `zh` | 生成内容的语言：`zh` 或 `en`。 |
| `GRAPH_LLM_NAMES` | `false` | 新聚类用 LLM 命名，而不是取高频标签。 |
| `GRAPH_MAX_CLUSTERS` | `12` | 较大聚类的数量上限。 |
| `SYNC_BATCH_SIZE` | `100` | 每次 embedding 请求、每次保存缓存处理的仓库数。 |
| `SYNC_LLM_CONCURRENCY` | `4` | LLM 并发请求数，遇到 HTTP 429 时调低。 |
| `SYNC_README_MAX_LENGTH` | `10000` | 用于摘要和向量的 README 字符数上限。 |
| `NEBULA_CACHE`、`NEBULA_OUTPUT` | `data/cache.json.gz`、`frontend/public/data` | 缓存和输出路径。 |

### 服务商

- **SiliconFlow**（默认）：一个 key 同时用于 embedding 和 LLM。账户必须有余额，否则即使是价格接近零的模型也会返回 HTTP 402。
- **DeepSeek** 作为 LLM：设置 `LLM_BASE_URL=https://api.deepseek.com`，模型填 DeepSeek 的模型名，例如 `deepseek-chat`。DeepSeek 没有 embedding 接口，embedding 需要另配服务商。
- **不用 LLM**：`LLM_API_KEY` 留空。仓库按描述、话题和 README 计算向量，聚类按最有区分度的标签命名，只有 embedding 产生费用。
- **连 embedding 也没有**：`EMBEDDING_API_KEY` 也留空。图谱只用话题、星标列表和语言构建，零成本，照样聚类；之后补上 key，下次同步会原地升级。
- **Ollama**（仅本地）：把 `EMBEDDING_BASE_URL` 指向 `http://localhost:11434/v1`，模型用 `nomic-embed-text` 等。GitHub Actions 上不可用。

### 同步参数

在 Actions 上填到 **Run workflow** 的输入框里；本地运行时写在 `--` 后面，例如 `pnpm sync -- --full`：

| 参数 | 作用 |
| --- | --- |
| `--full` | 重新生成全部摘要和向量。 |
| `--llm-names` | 本次运行用 LLM 给新聚类命名。 |
| `--recluster` | 丢弃之前的聚类编号和名字。 |
| `--max-clusters N` | 覆盖 `GRAPH_MAX_CLUSTERS`。 |

## 工作方式

```mermaid
flowchart LR
    GH["GitHub 星标 + 星标列表"] --> S["pnpm sync"]
    E["Embedding API"] --> S
    L["LLM API（可选）"] --> S
    S -->|增量缓存| C[("data/cache.json.gz")]
    S --> J["graph.json"]
    J --> W["静态站点"]
```

1. **拉取**全部星标仓库和你的星标列表。
2. **加工**：只处理新增或有变化的仓库。读取 README，可选地用 LLM 生成摘要和标签，再计算向量。
3. **连线**：把每个仓库连向最相关的几个仓库。相关度由向量相似度（65%）、共同标签（20%）、同一星标列表（10%）和同一语言（5%）组成。
4. **分组**：在连线图上做社区发现（Louvain）。聚类编号、颜色和名字在多次同步之间保持稳定。
5. **导出**静态 JSON。布局由浏览器根据连线实时计算，不存储任何坐标。

流水线大约 1,200 行 TypeScript，由 Node 24 直接运行，没有任何运行时依赖。站点只依赖 `d3-force`。

## 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| GitHub 返回 `401` / `Bad credentials` | token 过期或被撤销，重新生成一个。 |
| Embedding 或 LLM 返回 `401` / `Token is invalid` | key 填错或已作废。 |
| 返回 `402` / `balance is insufficient` | 服务商账户没有余额，充值或换服务商。 |
| 生成摘要时出现 `429` | 调低 `SYNC_LLM_CONCURRENCY`。 |
| 星标列表缺失 | 列表请求重试后仍失败，会保留上一次的列表，下次同步自动补上。权限较少的 token 可能读不到列表；实测可用的是带 `repo` 和 `user` 权限的 classic token。 |
| 图谱是空的 | 还没有站点数据。运行一次 workflow（或在本地运行 `pnpm sync`），或检查 token 能否读取你的星标。 |

## 本地开发

只有想修改 MyNebula，或者想在自己机器上跑同步时才需要 clone。需要 Node 24+、pnpm、一个 GitHub token 和一个 embedding API key。

```bash
git clone https://github.com/Tendo33/MyNebula.git
cd MyNebula
pnpm install
cp .env.example .env   # 只填 GITHUB_TOKEN 就能跑；想更准再加 EMBEDDING_API_KEY 和 LLM_API_KEY
pnpm sync              # 生成 frontend/public/data/
pnpm dev               # http://localhost:5173
```

作为参考：225 个星标、带 LLM 摘要的首次同步大约 5 分钟；第二次同步全部复用缓存，几秒完成，没有任何付费调用。

| 命令 | 作用 |
| --- | --- |
| `pnpm sync` | 拉取、加工新增或变化的星标、连线、分组，并写出站点数据。 |
| `pnpm export` | 只用缓存重新计算连线、分组和站点数据，不调用任何 API。 |
| `pnpm dev` / `pnpm build` | 运行或构建站点。 |
| `pnpm lint` / `pnpm test` | 类型检查和测试。 |

提交 PR 前运行 `pnpm lint && pnpm test && pnpm build`。

```text
pipeline/          sync.ts（CLI、缓存）、remote.ts（GitHub 与模型调用）、
                   graph.ts（打分、连线、输出）、cluster.ts（Louvain、命名）
frontend/src/      main.ts（外壳）、store、router、palette、pages/、graph/（画布与样式）
.github/workflows/ ci.yml（类型、测试、构建）、pages.yml（同步与部署）
```

设计规范见 [DESIGN.md](DESIGN.md)，产品背景见 [PRODUCT.md](PRODUCT.md)，给 AI 助手的协作说明见 [AGENTS.md](AGENTS.md)。

## 许可证

MIT，见 [LICENSE](LICENSE)。
