export type SourceUsed =
  | "private_kb"
  | "web_search"
  | "direct"
  | "insufficient_evidence"
  | string;

export interface SourceCitation {
  source_type: "private_kb" | "web_search";
  title?: string | null;
  url?: string | null;
  snippet: string;
}

export interface TraceStep {
  node: string;
  status: "completed" | "skipped" | "failed";
  detail: string;
  metadata: Record<string, unknown>;
}

export interface ChatResponse {
  question: string;
  current_query: string;
  answer: string;
  source_used: SourceUsed;
  kb_grade: string;
  web_grade: string;
  retry_count: number;
  citations: SourceCitation[];
  trace: TraceStep[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: string;
  meta?: {
    source_used: SourceUsed;
    current_query: string;
    kb_grade: string;
    web_grade: string;
    retry_count: number;
    citations: SourceCitation[];
    trace: TraceStep[];
  };
  error?: string;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  groq_configured: boolean;
  tavily_configured: boolean;
  pinecone_configured: boolean;
  missing_keys: string[];
  pinecone_index: string;
  pinecone_namespace: string;
  llm_model: string;
}

export interface GraphNodeInfo {
  id: string;
  label: string;
  description: string;
}

export interface GraphEdgeInfo {
  source: string;
  target: string;
  condition?: string | null;
}

export interface GraphTopologyResponse {
  nodes: GraphNodeInfo[];
  edges: GraphEdgeInfo[];
  mermaid?: string | null;
}

export interface IngestResponse {
  status: string;
  index_name: string;
  namespace: string;
  source: string;
  documents_loaded: number;
  chunks_indexed: number;
}

export interface KBStatsResponse {
  index_name: string;
  default_namespace: string;
  dimension: number;
  total_vector_count: number;
  namespaces: Record<string, { vector_count: number }>;
}
