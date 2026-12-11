import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from "react";
import {
  Bot,
  ExternalLink,
  GitBranch,
  Loader2,
  Send,
  Trash2,
  User,
} from "lucide-react";
import type { ChatMessage, SourceUsed, TraceStep } from "../types/rag";
import { SamplePrompts } from "./SamplePrompts";

interface ChatPanelProps {
  messages: ChatMessage[];
  isStreaming: boolean;
  defaultNamespace: string;
  onSend: (question: string, namespace?: string) => void;
  onClear: () => void;
  onInspectTrace: (trace: TraceStep[]) => void;
}

function sourceBadge(sourceUsed: SourceUsed): { label: string; className: string } {
  switch (sourceUsed) {
    case "private_kb":
      return { label: "Private KB", className: "pill pill-kb" };
    case "web_search":
      return { label: "Web Search (Tavily)", className: "pill pill-web" };
    case "direct":
      return { label: "Direct Answer", className: "pill pill-direct" };
    case "insufficient_evidence":
      return { label: "Insufficient Evidence", className: "pill pill-insufficient" };
    default:
      return { label: sourceUsed || "Unknown", className: "pill" };
  }
}

export function ChatPanel({
  messages,
  isStreaming,
  defaultNamespace,
  onSend,
  onClear,
  onInspectTrace,
}: ChatPanelProps) {
  const [input, setInput] = useState("");
  const [namespace, setNamespace] = useState("");
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isStreaming]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isStreaming) return;
    onSend(input, namespace);
    setInput("");
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (input.trim() && !isStreaming) {
        onSend(input, namespace);
        setInput("");
      }
    }
  };

  return (
    <section className="chat-panel">
      <div className="chat-toolbar">
        <div className="namespace-input-group">
          <span>Namespace:</span>
          <input
            type="text"
            className="input"
            value={namespace}
            onChange={(e) => setNamespace(e.target.value)}
            placeholder={defaultNamespace || "langgraph-agentic-rag"}
            aria-label="Pinecone namespace override"
          />
        </div>

        <button
          type="button"
          className="btn btn-sm"
          onClick={onClear}
          disabled={messages.length === 0 && !isStreaming}
        >
          <Trash2 size={14} />
          Clear Chat
        </button>
      </div>

      <div className="messages-scroll">
        {messages.length === 0 ? (
          <SamplePrompts onSelect={(q) => onSend(q, namespace)} />
        ) : (
          messages.map((msg) => {
            const badge = msg.meta ? sourceBadge(msg.meta.source_used) : null;
            return (
              <article
                key={msg.id}
                className={`message-card ${
                  msg.role === "user" ? "message-user" : "message-assistant"
                }`}
              >
                <div className="message-header">
                  <div className="message-role">
                    {msg.role === "user" ? <User size={14} /> : <Bot size={14} />}
                    <span>{msg.role === "user" ? "You" : "Agentic RAG"}</span>
                    <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>
                      {msg.timestamp}
                    </span>
                  </div>

                  {msg.meta && badge && (
                    <div className="header-pills">
                      <span className={badge.className}>{badge.label}</span>
                      {msg.meta.kb_grade && (
                        <span className="pill">KB: {msg.meta.kb_grade}</span>
                      )}
                      {msg.meta.web_grade && (
                        <span className="pill">Web: {msg.meta.web_grade}</span>
                      )}
                      {msg.meta.retry_count > 0 && (
                        <span className="pill">Retries: {msg.meta.retry_count}</span>
                      )}
                      {msg.meta.trace.length > 0 && (
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => onInspectTrace(msg.meta!.trace)}
                        >
                          <GitBranch size={12} />
                          Trace ({msg.meta.trace.length})
                        </button>
                      )}
                    </div>
                  )}
                </div>

                <div className="message-body">{msg.content}</div>

                {msg.error && <div className="message-error">{msg.error}</div>}

                {msg.meta && msg.meta.citations.length > 0 && (
                  <div className="citations-section">
                    <div className="citations-title">
                      Sources ({msg.meta.citations.length})
                    </div>
                    <div className="citation-list">
                      {msg.meta.citations.map((cit, idx) => (
                        <div key={`${cit.title}-${idx}`} className="citation-item">
                          {cit.url ? (
                            <a
                              href={cit.url}
                              target="_blank"
                              rel="noreferrer"
                              className="citation-link"
                            >
                              {cit.title || cit.url}
                              <ExternalLink size={12} />
                            </a>
                          ) : (
                            <strong>{cit.title || "Private KB Chunk"}</strong>
                          )}
                          {cit.snippet && (
                            <p className="citation-snippet">{cit.snippet}…</p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </article>
            );
          })
        )}

        {isStreaming && (
          <div className="message-card message-assistant">
            <div className="message-role">
              <Loader2 size={14} className="spin" />
              <span>Running LangGraph workflow… watch live trace on the right.</span>
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      <form className="chat-composer" onSubmit={handleSubmit}>
        <textarea
          className="textarea"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question about your knowledge base or anything else… (Enter to send)"
          rows={2}
          disabled={isStreaming}
        />
        <button
          type="submit"
          className="btn btn-primary"
          disabled={isStreaming || !input.trim()}
        >
          {isStreaming ? <Loader2 size={16} /> : <Send size={16} />}
          Send
        </button>
      </form>
    </section>
  );
}
