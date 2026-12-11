import type {
  ChatResponse,
  GraphTopologyResponse,
  HealthResponse,
  IngestResponse,
  KBStatsResponse,
  TraceStep,
} from "../types/rag";

const API_BASE = "/api/v1";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) {
        message = errBody.detail;
      }
    } catch {
      // Fallback to generic HTTP error message
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function fetchGraphTopology(): Promise<GraphTopologyResponse> {
  return requestJson<GraphTopologyResponse>("/graph");
}

export function fetchKBStats(): Promise<KBStatsResponse> {
  return requestJson<KBStatsResponse>("/kb/stats");
}

export function ingestUrl(url: string, namespace?: string): Promise<IngestResponse> {
  return requestJson<IngestResponse>("/ingest/url", {
    method: "POST",
    body: JSON.stringify({
      url,
      namespace: namespace?.trim() ? namespace.trim() : undefined,
    }),
  });
}

export function ingestText(payload: {
  title: string;
  content: string;
  source: string;
  namespace?: string;
}): Promise<IngestResponse> {
  return requestJson<IngestResponse>("/ingest/text", {
    method: "POST",
    body: JSON.stringify({
      ...payload,
      namespace: payload.namespace?.trim() ? payload.namespace.trim() : undefined,
    }),
  });
}

export interface StreamHandlers {
  onNodeUpdate: (node: string, steps: TraceStep[]) => void;
  onFinal: (response: ChatResponse) => void;
}

export async function streamChatQuestion(
  question: string,
  namespace: string | undefined,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE}/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      namespace: namespace?.trim() ? namespace.trim() : undefined,
    }),
    signal,
  });

  if (!response.ok || !response.body) {
    let message = `Stream request failed (${response.status})`;
    try {
      const errBody = (await response.json()) as { detail?: string };
      if (errBody.detail) message = errBody.detail;
    } catch {
      // Ignore parse errors
    }
    throw new Error(message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processBlock = (block: string) => {
    const lines = block.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    const parsed = JSON.parse(rawData) as Record<string, unknown>;

    if (eventName === "node_update") {
      handlers.onNodeUpdate(
        String(parsed.node ?? ""),
        (parsed.trace_steps as TraceStep[]) ?? [],
      );
    } else if (eventName === "final") {
      handlers.onFinal(parsed as unknown as ChatResponse);
    } else if (eventName === "error") {
      throw new Error(String(parsed.detail ?? "Agent streaming error"));
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";

    for (const part of parts) {
      if (part.trim()) {
        processBlock(part);
      }
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }
}
