import { CheckCircle2, Circle, Loader2 } from "lucide-react";
import type { GraphTopologyResponse, TraceStep } from "../types/rag";

interface ExecutionTraceProps {
  topology: GraphTopologyResponse | null;
  trace: TraceStep[];
  activeNode: string | null;
  isStreaming: boolean;
}

export function ExecutionTrace({
  topology,
  trace,
  activeNode,
  isStreaming,
}: ExecutionTraceProps) {
  const executedNodeIds = new Set(trace.map((step) => step.node));

  return (
    <>
      <div className="panel-card">
        <div className="panel-title">
          <span>LangGraph Nodes</span>
          <span className="pill">{topology?.nodes.length ?? 10} nodes</span>
        </div>

        <div className="node-grid">
          {(topology?.nodes ?? []).map((node) => {
            const isActive = isStreaming && activeNode === node.id;
            const isDone = executedNodeIds.has(node.id);
            const stateClass = isActive ? "active" : isDone ? "executed" : "";

            return (
              <div key={node.id} className={`graph-node ${stateClass}`}>
                <div className="graph-node-label" style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  {isActive ? (
                    <Loader2 size={12} />
                  ) : isDone ? (
                    <CheckCircle2 size={12} color="#10b981" />
                  ) : (
                    <Circle size={12} color="#64748b" />
                  )}
                  <span>{node.label}</span>
                </div>
                <div className="graph-node-desc">{node.description}</div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="panel-card">
        <div className="panel-title">
          <span>Execution Timeline</span>
          <span className="pill">{trace.length} steps</span>
        </div>

        {trace.length === 0 ? (
          <p style={{ margin: 0, fontSize: 12, color: "var(--text-muted)" }}>
            Send a question to watch each LangGraph node execute in real time.
          </p>
        ) : (
          <div className="trace-list">
            {trace.map((step, index) => (
              <div key={`${step.node}-${index}`} className="trace-item">
                <div className="trace-item-head">
                  <span>
                    {index + 1}. {step.node}
                  </span>
                  <span className="pill pill-ok">{step.status}</span>
                </div>
                <div className="trace-item-detail">{step.detail}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </>
  );
}
