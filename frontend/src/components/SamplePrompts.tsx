interface SamplePrompt {
  tag: string;
  question: string;
}

const SAMPLE_PROMPTS: SamplePrompt[] = [
  {
    tag: "Private KB",
    question: "Why does MCP matter and how does it work?",
  },
  {
    tag: "Web Fallback",
    question: "What is Tavily Search and why is it useful for MCP workflows?",
  },
  {
    tag: "Direct Route",
    question: "Hi! How can you help me today?",
  },
  {
    tag: "Package Lookup",
    question: "What is the current LangChain Tavily package used for Python web search integration?",
  },
];

interface SamplePromptsProps {
  onSelect: (question: string) => void;
}

export function SamplePrompts({ onSelect }: SamplePromptsProps) {
  return (
    <div className="empty-state">
      <h2>Ask the Agentic RAG Assistant</h2>
      <p>
        Questions are routed through LangGraph: greetings take the direct path, technical
        questions search your private Pinecone knowledge base first, grade evidence quality,
        and fall back to Tavily web search with query rewriting when needed.
      </p>
      <div className="sample-grid">
        {SAMPLE_PROMPTS.map((item) => (
          <button
            key={item.question}
            type="button"
            className="sample-card"
            onClick={() => onSelect(item.question)}
          >
            <span className="sample-tag">{item.tag}</span>
            <div className="sample-text">{item.question}</div>
          </button>
        ))}
      </div>
    </div>
  );
}
