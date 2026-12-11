import { FormEvent, useCallback, useEffect, useState } from "react";
import { FileText, Globe, Loader2, RefreshCw } from "lucide-react";
import { fetchKBStats, ingestText, ingestUrl } from "../api/client";
import type { KBStatsResponse } from "../types/rag";

const DEFAULT_URL = "https://modelcontextprotocol.io/docs/2026-07-28/getting-started/intro";

export function KnowledgeBasePanel() {
  const [stats, setStats] = useState<KBStatsResponse | null>(null);
  const [statsLoading, setStatsLoading] = useState(false);
  const [statsError, setStatsError] = useState<string | null>(null);

  const [url, setUrl] = useState(DEFAULT_URL);
  const [urlNamespace, setUrlNamespace] = useState("");
  const [urlLoading, setUrlLoading] = useState(false);

  const [title, setTitle] = useState("");
  const [source, setSource] = useState("manual-upload");
  const [content, setContent] = useState("");
  const [textNamespace, setTextNamespace] = useState("");
  const [textLoading, setTextLoading] = useState(false);

  const [feedback, setFeedback] = useState<{
    kind: "success" | "error";
    text: string;
  } | null>(null);

  const loadStats = useCallback(async () => {
    setStatsLoading(true);
    setStatsError(null);
    try {
      const data = await fetchKBStats();
      setStats(data);
    } catch (err) {
      setStatsError(err instanceof Error ? err.message : "Failed to load KB stats");
    } finally {
      setStatsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStats();
  }, [loadStats]);

  const handleIngestUrl = async (e: FormEvent) => {
    e.preventDefault();
    if (!url.trim() || urlLoading) return;
    setUrlLoading(true);
    setFeedback(null);
    try {
      const res = await ingestUrl(url.trim(), urlNamespace);
      setFeedback({
        kind: "success",
        text: `Indexed ${res.chunks_indexed} chunks from ${res.source} into namespace '${res.namespace}'.`,
      });
      await loadStats();
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "URL ingestion failed",
      });
    } finally {
      setUrlLoading(false);
    }
  };

  const handleIngestText = async (e: FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !content.trim() || textLoading) return;
    setTextLoading(true);
    setFeedback(null);
    try {
      const res = await ingestText({
        title: title.trim(),
        content: content.trim(),
        source: source.trim() || "manual-upload",
        namespace: textNamespace,
      });
      setFeedback({
        kind: "success",
        text: `Indexed ${res.chunks_indexed} chunks for '${title.trim()}' into namespace '${res.namespace}'.`,
      });
      setTitle("");
      setContent("");
      await loadStats();
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Text ingestion failed",
      });
    } finally {
      setTextLoading(false);
    }
  };

  return (
    <>
      <div className="panel-card">
        <div className="panel-title">
          <span>Pinecone Index Stats</span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void loadStats()}
            disabled={statsLoading}
          >
            <RefreshCw size={12} />
            Refresh
          </button>
        </div>

        {statsError ? (
          <div className="status-banner error">{statsError}</div>
        ) : stats ? (
          <>
            <div className="stats-row">
              <div className="stat-box">
                <div className="stat-label">Total Vectors</div>
                <div className="stat-value">{stats.total_vector_count}</div>
              </div>
              <div className="stat-box">
                <div className="stat-label">Dimension</div>
                <div className="stat-value">{stats.dimension}</div>
              </div>
            </div>
            <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
              <strong>Namespaces:</strong>{" "}
              {Object.keys(stats.namespaces).length === 0
                ? "None yet"
                : Object.entries(stats.namespaces)
                    .map(([ns, info]) => `${ns} (${info.vector_count})`)
                    .join(", ")}
            </div>
          </>
        ) : (
          <div style={{ fontSize: 12, color: "var(--text-muted)" }}>Loading stats…</div>
        )}
      </div>

      {feedback && <div className={`status-banner ${feedback.kind}`}>{feedback.text}</div>}

      <div className="panel-card">
        <div className="panel-title">
          <span style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
            <Globe size={14} />
            Ingest Web URL
          </span>
        </div>
        <form className="form-stack" onSubmit={handleIngestUrl}>
          <div>
            <label className="field-label" htmlFor="ingest-url">
              Document URL
            </label>
            <input
              id="ingest-url"
              type="url"
              required
              className="input"
              style={{ width: "100%" }}
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://..."
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-url-ns">
              Namespace (optional)
            </label>
            <input
              id="ingest-url-ns"
              type="text"
              className="input"
              style={{ width: "100%" }}
              value={urlNamespace}
              onChange={(e) => setUrlNamespace(e.target.value)}
              placeholder={stats?.default_namespace ?? "langgraph-agentic-rag"}
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={urlLoading}>
            {urlLoading && <Loader2 size={14} />}
            {urlLoading ? "Indexing URL…" : "Ingest URL into KB"}
          </button>
        </form>
      </div>

      <div className="panel-card">
        <div className="panel-title">
          <span style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
            <FileText size={14} />
            Ingest Text / Notes
          </span>
        </div>
        <form className="form-stack" onSubmit={handleIngestText}>
          <div>
            <label className="field-label" htmlFor="ingest-title">
              Title
            </label>
            <input
              id="ingest-title"
              type="text"
              required
              className="input"
              style={{ width: "100%" }}
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Internal Architecture Notes"
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-source">
              Source Label
            </label>
            <input
              id="ingest-source"
              type="text"
              className="input"
              style={{ width: "100%" }}
              value={source}
              onChange={(e) => setSource(e.target.value)}
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-text-ns">
              Namespace (optional)
            </label>
            <input
              id="ingest-text-ns"
              type="text"
              className="input"
              style={{ width: "100%" }}
              value={textNamespace}
              onChange={(e) => setTextNamespace(e.target.value)}
              placeholder={stats?.default_namespace ?? "langgraph-agentic-rag"}
            />
          </div>
          <div>
            <label className="field-label" htmlFor="ingest-content">
              Content
            </label>
            <textarea
              id="ingest-content"
              required
              minLength={10}
              rows={4}
              className="textarea"
              style={{ width: "100%" }}
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="Paste private documentation or markdown here…"
            />
          </div>
          <button type="submit" className="btn btn-primary" disabled={textLoading}>
            {textLoading && <Loader2 size={14} />}
            {textLoading ? "Indexing Text…" : "Ingest Text into KB"}
          </button>
        </form>
      </div>
    </>
  );
}
