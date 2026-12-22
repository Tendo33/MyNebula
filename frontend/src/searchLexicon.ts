/**
 * Bilingual vocabulary for search: words in one row mean the same thing here, so a query in one
 * language finds repositories described in the other. Rows hold general terms only. Repository
 * names and whole questions do not belong here; `eval/search.json` measures the effect.
 */
const ROWS = `
转成 转为 转换 转化 转换成 转换为 convert conversion converter
markdown md
文档 document documents docs doc
语音 声音 嗓音 音频 speech voice audio
转文字 转文本 转写 转录 听写 语音识别 transcribe transcription dictation asr stt speech-to-text
语音合成 文字转语音 配音 tts text-to-speech
克隆 复刻 clone cloning
记忆 memory
长期 持久 持久化 long-term persistent
微调 fine-tuning finetuning fine-tune finetune lora qlora sft peft
训练 预训练 training train pretraining
模型 大模型 大语言模型 语言模型 llm llms model models
本地 离线 本地部署 本地运行 local locally offline on-device
自托管 自建 自部署 私有化 私有部署 self-hosted selfhosted self-host self-hosting
运行 部署 run running deploy deployment serve serving
推理 inference
加速 提速 高性能 speed speed-up faster accelerate acceleration
网页 网站 站点 web website websites webpage
抓取 爬虫 爬取 采集 scrape scraping scraper crawl crawler crawling
浏览器 browser chrome
自动化 automation automate automated
操控 控制 操作 control
图数据库 graph-database
知识图谱 knowledge-graph
检索增强 检索增强生成 rag
量化交易 量化投资 算法交易 交易 炒股 股票 trading quant stock stocks
评测 测评 评估 评价 基准测试 evaluation evaluate evaluating benchmark benchmarks eval evals
强化学习 reinforcement-learning rl rlhf grpo
后台 后台管理 管理后台 中后台 admin
模板 脚手架 template templates boilerplate starter scaffold
提示词 提示 prompt prompts
优化 调优 改进 optimize optimization optimizer improve tuning
编码 编程 写代码 代码 coding code
多个 同时 并行 并发 多代理 multiple parallel concurrent concurrently
幻灯片 演示文稿 ppt pptx powerpoint slides slide presentation
微信 公众号 微信公众号 wechat weixin
导出 下载 export download exporter
书签 收藏夹 收藏 bookmark bookmarks
管理 管理器 manage manager management
工作流 流程 workflow workflows
编排 调度 orchestration orchestrate orchestrator
进销存 库存 仓储 inventory erp
翻译 translate translation translator
字幕 subtitle subtitles caption captions
视频 video videos
数据库 database databases sql
自然语言 natural-language
数据分析 问数 text-to-sql text2sql nl2sql
扫描 扫描件 scan scanned ocr
文字识别 光学识别 ocr
修复 修正 fix repair broken
网盘 云盘 云存储 cloud-drive cloud-storage
隐私 privacy private
搜索 搜索引擎 检索 search search-engine
邮箱 邮件 email mail
临时 一次性 temporary temp disposable
令牌 token tokens
节省 节约 压缩 省钱 save saving reduce compress compression
清洗 去重 clean cleaning dedup
数据集 语料 语料库 训练数据 dataset datasets corpus
商业智能 bi business-intelligence
可视化 仪表盘 看板 visualization visualize dashboard dashboards
聊天 对话 chat chatbot conversation
客户端 client
智能体 代理 agent agents agentic
多智能体 multi-agent multiagent
定时任务 定时 cron crontab scheduler scheduled
教程 课程 入门 学习笔记 tutorial tutorials course guide
图片 图像 image images picture
生成 generate generation generator
客服 customer-service customer-support
可观测 可观测性 链路追踪 监控 observability tracing monitoring
向量 嵌入 embedding embeddings vector vectors
前端 frontend front-end
设计 design
容器 docker container containers
博客 blog
沙箱 沙盒 sandbox sandboxed
技能 skill skills
插件 plugin plugins extension
财务 发票 记账 finance invoice invoicing accounting
金融 投资 finance financial investing
论文 研究 research paper papers
笔记 note notes note-taking
`;

/** Words that carry no topic in either language. A query made only of these keeps them. */
export const STOP_WORDS = new Set(
  `怎么 怎样 如何 什么 哪个 哪些 哪里 有没有 有 没有 没 一个 一些 一下 自己 我 你 我们 他 它 把 给 用 的 地 得 了 和 或 与 及 在 是 能 能够 可以 想 想要 需要 要 做 搞 弄 搭 搭建 让 使 使用 进行 实现 支持 来 去 对 从 到 中 上 下 里 转 成 加 跑 找 推荐 请 吗 呢 吧 啊
a an the to for with my your in of on and or how do does i we you can could let me when while using use used is are be that this from into by at as it what which some any there want need make get give`.split(/\s+/),
);

/** Words every other repository here uses; they may break ties but never decide a match. */
export const WEAK_WORDS = new Set('工具 项目 开源 仓库 软件 平台 系统 应用 程序 框架 方案 服务 ai tool tools library open source open-source project app framework platform system'.split(' '));

export const LEXICON: ReadonlyMap<string, readonly string[]> = (() => {
  const map = new Map<string, string[]>();
  for (const row of ROWS.trim().split('\n')) {
    const words = row.trim().split(/\s+/).map((w) => w.replace(/-/g, ' '));
    for (const w of words) map.set(w, [...new Set([...(map.get(w) ?? []), ...words])]);
  }
  return map;
})();
