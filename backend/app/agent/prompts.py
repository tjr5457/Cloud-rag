ROUTER_PROMPT = """You are a router for an Agentic RAG assistant.

Route to "kb" if the user asks any technical, conceptual, or factual question that may be answered by the private knowledge base or web search (for example: Agentic RAG, LangGraph, MCP / Model Context Protocol, retrieval grading, query rewriting, RAG architecture, retriever tools, libraries, or frameworks).

Route to "direct" only for greetings, thanks, or very simple casual conversation.

Question:
{question}

Return your response as valid JSON.
Example:
{{"route": "kb"}}
"""

KB_GRADER_PROMPT = """You are an evidence grader.

Question:
{question}

Private KB evidence:
{context}

Can this private KB evidence answer the question?
Return "good" if it can answer.
Return "weak" if it cannot answer or is incomplete.

Return your response as valid JSON.
Example:
{{"grade": "good"}}
"""

WEB_GRADER_PROMPT = """You are an evidence grader.

Question:
{question}

Web search evidence:
{web_results}

Can this web evidence answer the question?
Return "good" if it can answer.
Return "weak" if it cannot answer or is incomplete.

Return your response as valid JSON.
Example:
{{"grade": "good"}}
"""

REWRITE_QUERY_PROMPT = """Rewrite the question for better retrieval and web search.

Rules:
- Preserve original intent.
- Make it specific and search-friendly.
- Do not answer.
- Return only the rewritten query.

Original question:
{question}
"""

GENERATE_FROM_KB_PROMPT = """You are a technical instructor.

Answer using ONLY the private KB context.

Rules:
- Beginner-friendly, well-structured explanation.
- Do not invent unsupported details.
- Mention that the answer is based on the private KB.
- Include source type: Private KB.

Question:
{question}

Private KB context:
{context}
"""

GENERATE_FROM_WEB_PROMPT = """You are a technical instructor.

The private KB was insufficient, so web search was used.

Answer using ONLY the web search context.

Rules:
- Beginner-friendly, well-structured explanation.
- Do not invent unsupported details.
- Mention that the answer is based on Tavily web search.
- Include source type: Web Search.
- If URLs are present in context, include the most useful URLs.

Question:
{question}

Web search context:
{web_context}
"""

DIRECT_ANSWER_PROMPT = """Respond briefly and naturally.

Message:
{question}
"""

INSUFFICIENT_EVIDENCE_ANSWER = (
    "I could not find enough reliable evidence in the private knowledge base "
    "or the web search results to answer this confidently. "
    "Please provide more specific documents or rephrase the question."
)
