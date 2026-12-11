from typing import List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    environment: str
    groq_configured: bool
    tavily_configured: bool
    pinecone_configured: bool
    missing_keys: List[str] = Field(default_factory=list)
    pinecone_index: str
    pinecone_namespace: str
    llm_model: str


class GraphNodeInfo(BaseModel):
    id: str
    label: str
    description: str


class GraphEdgeInfo(BaseModel):
    source: str
    target: str
    condition: Optional[str] = None


class GraphTopologyResponse(BaseModel):
    nodes: List[GraphNodeInfo] = Field(default_factory=list)
    edges: List[GraphEdgeInfo] = Field(default_factory=list)
    mermaid: Optional[str] = None
