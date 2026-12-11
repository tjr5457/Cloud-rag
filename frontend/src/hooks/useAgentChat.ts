import { useCallback, useRef, useState } from "react";
import { streamChatQuestion } from "../api/client";
import type { ChatMessage, TraceStep } from "../types/rag";

function createMessageId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }

  const randomValues = new Uint32Array(2);
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    crypto.getRandomValues(randomValues);
  } else {
    randomValues[0] = Math.floor(Math.random() * 0x1_0000_0000);
    randomValues[1] = Math.floor(Math.random() * 0x1_0000_0000);
  }
  return [
    Date.now().toString(36),
    randomValues[0].toString(36),
    randomValues[1].toString(36),
  ].join("-");
}

export function useAgentChat() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [activeTrace, setActiveTrace] = useState<TraceStep[]>([]);
  const [activeNode, setActiveNode] = useState<string | null>(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const sendQuestion = useCallback(
    async (question: string, namespace?: string) => {
      const trimmed = question.trim();
      if (!trimmed || isStreaming) return;

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const userMessage: ChatMessage = {
        id: createMessageId(),
        role: "user",
        content: trimmed,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
      };

      setMessages((prev) => [...prev, userMessage]);
      setActiveTrace([]);
      setActiveNode("route_question");
      setIsStreaming(true);
      setError(null);

      try {
        await streamChatQuestion(
          trimmed,
          namespace,
          {
            onNodeUpdate: (node, steps) => {
              setActiveNode(node);
              if (steps.length > 0) {
                setActiveTrace((prev) => [...prev, ...steps]);
              }
            },
            onFinal: (finalResponse) => {
              setActiveNode(null);
              setActiveTrace(finalResponse.trace);
              const assistantMessage: ChatMessage = {
                id: createMessageId(),
                role: "assistant",
                content: finalResponse.answer,
                timestamp: new Date().toLocaleTimeString([], {
                  hour: "2-digit",
                  minute: "2-digit",
                }),
                meta: {
                  source_used: finalResponse.source_used,
                  current_query: finalResponse.current_query,
                  kb_grade: finalResponse.kb_grade,
                  web_grade: finalResponse.web_grade,
                  retry_count: finalResponse.retry_count,
                  citations: finalResponse.citations,
                  trace: finalResponse.trace,
                },
              };
              setMessages((prev) => [...prev, assistantMessage]);
            },
          },
          controller.signal,
        );
      } catch (err) {
        if ((err as Error).name === "AbortError") return;
        const msg = err instanceof Error ? err.message : "Failed to run Agentic RAG";
        setError(msg);
        setActiveNode(null);
        setMessages((prev) => [
          ...prev,
          {
            id: createMessageId(),
            role: "assistant",
            content: "Unable to complete request.",
            timestamp: new Date().toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
            }),
            error: msg,
          },
        ]);
      } finally {
        setIsStreaming(false);
      }
    },
    [isStreaming],
  );

  const clearMessages = useCallback(() => {
    abortRef.current?.abort();
    setMessages([]);
    setActiveTrace([]);
    setActiveNode(null);
    setError(null);
  }, []);

  const selectTrace = useCallback((trace: TraceStep[]) => {
    setActiveTrace(trace);
    setActiveNode(null);
  }, []);

  return {
    messages,
    activeTrace,
    activeNode,
    isStreaming,
    error,
    sendQuestion,
    clearMessages,
    selectTrace,
  };
}
