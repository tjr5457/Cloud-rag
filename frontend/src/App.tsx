import { useEffect, useState } from "react";
import { Database, GitBranch } from "lucide-react";
import { fetchGraphTopology, fetchHealth } from "./api/client";
import { ChatPanel } from "./components/ChatPanel";
import { ExecutionTrace } from "./components/ExecutionTrace";
import { Header } from "./components/Header";
import { KnowledgeBasePanel } from "./components/KnowledgeBasePanel";
import { useAgentChat } from "./hooks/useAgentChat";
import type { GraphTopologyResponse, HealthResponse } from "./types/rag";

type SidebarTab = "trace" | "kb";

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [topology, setTopology] = useState<GraphTopologyResponse | null>(null);
  const [activeTab, setActiveTab] = useState<SidebarTab>("trace");

  const {
    messages,
    activeTrace,
    activeNode,
    isStreaming,
    sendQuestion,
    clearMessages,
    selectTrace,
  } = useAgentChat();

  useEffect(() => {
    fetchHealth()
      .then((data) => {
        setHealth(data);
        setHealthError(null);
      })
      .catch((err) => {
        setHealthError(err instanceof Error ? err.message : "Health check failed");
      });

    fetchGraphTopology()
      .then(setTopology)
      .catch(() => {
        // Fallback silently if topology endpoint isn't available yet
      });
  }, []);

  return (
    <div className="app-shell">
      <Header health={health} healthError={healthError} />

      <main className="workspace-grid">
        <ChatPanel
          messages={messages}
          isStreaming={isStreaming}
          defaultNamespace={health?.pinecone_namespace ?? "langgraph-agentic-rag"}
          onSend={(question, ns) => {
            setActiveTab("trace");
            void sendQuestion(question, ns);
          }}
          onClear={clearMessages}
          onInspectTrace={(trace) => {
            selectTrace(trace);
            setActiveTab("trace");
          }}
        />

        <aside className="sidebar">
          <div className="sidebar-tabs">
            <button
              type="button"
              className={`tab-btn ${activeTab === "trace" ? "active" : ""}`}
              onClick={() => setActiveTab("trace")}
            >
              <GitBranch size={15} />
              Agent Trace
            </button>
            <button
              type="button"
              className={`tab-btn ${activeTab === "kb" ? "active" : ""}`}
              onClick={() => setActiveTab("kb")}
            >
              <Database size={15} />
              Knowledge Base
            </button>
          </div>

          <div className="sidebar-content">
            {activeTab === "trace" ? (
              <ExecutionTrace
                topology={topology}
                trace={activeTrace}
                activeNode={activeNode}
                isStreaming={isStreaming}
              />
            ) : (
              <KnowledgeBasePanel />
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;
