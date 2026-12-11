import { Activity, Cpu, Database, Sparkles } from "lucide-react";
import type { HealthResponse } from "../types/rag";

interface HeaderProps {
  health: HealthResponse | null;
  healthError: string | null;
}

export function Header({ health, healthError }: HeaderProps) {
  const isHealthy = health?.status === "ok";

  return (
    <header className="app-header">
      <div className="brand">
        <div className="brand-icon">
          <Sparkles size={18} />
        </div>
        <div>
          <h1 className="brand-title">{health?.app_name ?? "Agentic RAG Studio"}</h1>
          <p className="brand-subtitle">
            LangGraph Router · Private Pinecone KB · Self-Grading · Tavily Web Fallback
          </p>
        </div>
      </div>

      <div className="header-pills">
        {healthError ? (
          <span className="pill pill-warn">
            <Activity size={13} />
            Backend unreachable
          </span>
        ) : health ? (
          <>
            <span className={`pill ${isHealthy ? "pill-ok" : "pill-warn"}`}>
              <Activity size={13} />
              {isHealthy ? "All services ready" : `Missing: ${health.missing_keys.join(", ")}`}
            </span>
            <span className="pill">
              <Cpu size={13} />
              {health.llm_model}
            </span>
            <span className="pill">
              <Database size={13} />
              {health.pinecone_index} ({health.pinecone_namespace})
            </span>
          </>
        ) : (
          <span className="pill">Connecting…</span>
        )}
      </div>
    </header>
  );
}
