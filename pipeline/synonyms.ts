/** Canonical tag spellings, tag normalization, and cluster palette shared by pipeline and site. */
export const TAG_SYNONYMS: Record<string, string> = {
  'agent-memory': 'agent-memory',
  agent_memory: 'agent-memory',
  'long-term-memory': 'agent-memory',
  'longterm-memory': 'agent-memory',
  'rag-memory': 'agent-memory',
  'memory-augmented': 'agent-memory',
  mem0: 'agent-memory',
  记忆: 'agent-memory',
  长期记忆: 'agent-memory',
  'retrieval-augmented-generation': 'rag',
  'retrieval-augmented': 'rag',
  检索增强: 'rag',
  检索增强生成: 'rag',
  'ai-agent': 'agent',
  'ai-agents': 'agent',
  agents: 'agent',
  智能体: 'agent',
  agentic: 'agent',
  'large-language-model': 'llm',
  大语言模型: 'llm',
  'distributed-training-framework': 'distributed-training',
  'distributed-systems': 'distributed-training',
  deepspeed: 'distributed-training',
  fsdp: 'distributed-training',
  megatron: 'distributed-training',
  'model-context-protocol': 'mcp',
  'mcp-server': 'mcp',
  'mcp-servers': 'mcp',
  k8s: 'kubernetes',
  'vector-database': 'vector-db',
  vectordb: 'vector-db',
  向量数据库: 'vector-db',
  selfhosted: 'self-hosted',
  自托管: 'self-hosted',
  'cli-tool': 'cli',
  'command-line': 'cli',
  命令行: 'cli',
  'terminal-ui': 'tui',
  devtools: 'developer-tools',
  'dev-tools': 'developer-tools',
  开发工具: 'developer-tools',
  finetuning: 'fine-tuning',
  微调: 'fine-tuning',
  'llm-inference': 'inference',
  模型推理: 'inference',
  nextjs: 'next-js',
  nodejs: 'node-js',
  知识图谱: 'knowledge-graph',
  'code-gen': 'code-generation',
  代码生成: 'code-generation',
};

export const CLUSTER_COLORS = [
  '#E5484D', '#0E9F8E', '#D98200', '#7C4DDB', '#3A9A45', '#D6409F',
  '#F0651A', '#0A93BD', '#7A9A1E', '#A04FC0', '#4F6FD0', '#94704A',
] as const;

export const normalizeTag = (token: string): string => {
  const cleaned = token
    .trim()
    .toLowerCase()
    .replace(/_/g, '-')
    .replace(/[^a-z0-9\-\u4e00-\u9fff]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-+|-+$/g, '');
  return cleaned ? (TAG_SYNONYMS[cleaned] ?? cleaned) : '';
};
