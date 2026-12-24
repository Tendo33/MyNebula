# MyNebula

把 GitHub Stars 变成语义知识星云，发布为静态站点。单包，pnpm，Node 24。

## 形态

- `pipeline/`：离线管线，用 `node` 直接跑类型剥离，不编译、无运行时依赖。`pnpm sync` 拉取 stars，为新仓库或有变化的仓库生成摘要/标签与向量，连接相关仓库，按 Louvain 划分社区（id 与上一轮对齐），写出 `frontend/public/data/graph.json`。
- `data/cache.json.gz` 保存状态，**重跑必须增量**：只有新仓库和内容变化的仓库才能打付费 API。评分输入没变时复用边与分组，但 `graph.json` 仍会重写。
- 只有 `GITHUB_TOKEN` 是必需的。没有 embedding key 时按 topics、star 列表和语言连边；没有 LLM key 时不调用对话模型。拿不到向量的仓库留在图里，不剔除。
- `frontend/`：Vite + 原生 TypeScript + d3-force。Graph（首页）、Data、Settings 与 Cmd/Ctrl+K 面板，hash 路由以便任意静态托管。画布在 `frontend/src/graph/canvas.ts`：静止时不动，只有相机、选中展开和拖拽会动，减弱动效时全部直接到位。名称摆放在 `graph/labels.ts`，选中后的环形布局在 `graph/ego.ts`，配色在 `graph/style.ts`，都是纯函数。名称不得盖住头像或彼此重叠，放不下就不画。
- `shared/layout-forces.ts` 是唯一的布局力模型：管线用它预先算好坐标写进 `graph.json`，浏览器只在旧数据没有坐标或拖拽时运行。
- 回顾页的事实都来自 `frontend/src/recap.ts`（纯函数）；重放靠 `GraphCanvas.hide()` 隐去尚未收藏的仓库，坐标不变。`frontend/src/pages/recapCard.ts` 画分享图。
- `eval/` 是搜索与关联质量的评测集：`search.json` 由 `pnpm test` 断言，`node eval/relations.ts` 对比关联结果。改排序或连边规则后要看它的数字。
- `site.config.json`（仓库根）：fork 可改的站点名称、图标、描述、主题色、默认语言、公开 URL 与 `repository`（`owner/name`）。`repository` 在文件里留空，fork 不会默认写回上游；主人在设置页填上自己的 `owner/name` 再保存。`vite.config.ts` 在构建时把它注入 `index.html` 与 `virtual:site-config`；非空的 `SITE_*` 环境变量优先。设置页改的是文件里的值，被变量盖住的字段会锁定。运行时通过 `frontend/src/site.ts` 读取，不要在组件里硬编码产品名。设置页「站点」在写入钥匙为空时锁住其余字段。钥匙填上之后，用浏览器里的写入 token 把这份文件提交回 `main`。推荐 fine-grained、只给这个仓库 Contents 写权限的 token；和 `STARS_TOKEN` 相同的那枚也能用，但那枚能改它够得到的所有仓库。token 只留在当前标签页，不进仓库、不进构建产物。保存会再触发整条同步和部署。图标上传上限 1 MB。
- `.github/workflows/pages.yml` 每天跑一次 sync 并部署到 Pages。

## 规则

- 管线代码必须是可擦除的 TypeScript（不用 enum、namespace、参数属性），Node 只剥离类型不编译。
- 保持前端轻量：不引入 UI 框架或组件库。
- 模板一律经过 `frontend/src/html.ts` 的 `html`，它会对每个插值做转义。条件标记写成 `cond ? html\`…\` : ''`，不要用 `cond && …`，否则布尔值会渲染成 "true"/"false"。
- Graph、Data 页与面板搜索共用一套实现：`searchIndex.ts` 排序并给出命中原因，`searchLexicon.ts` 是中英同义词，`search.ts` 解析 `stars:>1000` 这类操作符。
- `graph.json` 的字段契约要在 `pipeline/graph.ts` 与 `frontend/src/types.ts` 之间保持同步。主题 id 退役时由 `cluster_aliases` 记下去向，旧的 `cluster=` 链接靠它打开，不要删。
- 前端保留 Graph、Data、Recap、Settings 四个标签页和 Compare（`#/compare?ids=`，没有标签）、Graph 与 Data 的 URL 状态、命令面板、en/zh 双语。
- 视觉沿用 `DESIGN.md` 里的 Vercel Geist：细线优先于卡片，控件 6px（chip、badge、按钮同一套圆角，不用胶囊），一个墨色加若干社区色。
- CSS 里 `html` 的 `font-size` 必须是 16px（rem 的基准）；正文 14px 由 `body` 设置。不要在 `html` 上写 14px，否则全部 rem 尺寸和控件高度会整体缩掉约 14%。

## 命令

```bash
pnpm sync    # 拉取 stars 并重建 graph.json（增量）
pnpm lint    # tsc 检查 pipeline 与 frontend
pnpm test    # vitest
pnpm build
pnpm dev
```
