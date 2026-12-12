# api/pydantic_models.py
from pydantic import BaseModel, Field, field_validator, model_validator
from workspace_source_scope import WorkspaceSourceScope
from enum import Enum
from datetime import datetime
from typing import Literal
from assistant_models import Action, AssistantEvent, TaskStatus
from settings import DEFAULT_CHAT_MODEL

class ModelName(str, Enum):
    FAST = "FAST"
    BALANCED = "BALANCED"
    REASONING = "REASONING"

class SearchMode(str, Enum):
    SEMANTIC = "semantic"
    LEXICAL = "lexical"
    HYBRID = "hybrid"

class SearchResult(BaseModel):
    document_id: int | str | None
    chunk_id: str
    text: str
    metadata: dict
    score: float
    found_by: list[str]

class VerificationClaim(BaseModel):
    text: str
    status: str
    source_chunk_ids: list[str] = Field(default_factory=list)
    basis: str | None = None
    evidence_quote: str | None = None
    relevant_to_question: bool = True
    note: str | None = None
    original_text: str | None = None

class ConfidenceComponents(BaseModel):
    retrieval: float = Field(ge=0.0, le=1.0)
    claim_support: float = Field(ge=0.0, le=1.0)
    source_agreement: float = Field(ge=0.0, le=1.0)

class VerificationResult(BaseModel):
    status: str
    claims: list[VerificationClaim] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    conflicting_claims: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    components: ConfidenceComponents | None = None
    warning: str | None = None
    checked_answer: str | None = None
    answer_scope: str | None = None
    review_mode: str | None = None
    review_details: dict | None = None

class GraphSelection(BaseModel):
    workspace_id: str | None = Field(default=None, min_length=1, max_length=128)
    relation_ids: list[int] = Field(min_length=1, max_length=20)

    @field_validator('relation_ids')
    @classmethod
    def positive_unique_relations(cls, values):
        if any(value <= 0 or value > 9223372036854775807 for value in values):
            raise ValueError('relation_ids must be positive SQLite IDs')
        return list(dict.fromkeys(values))


class QueryInput(BaseModel):
    question: str = Field(min_length=1, max_length=32000)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    chat_id: str | None = Field(default=None, min_length=1, max_length=128)
    model: ModelName = Field(default=ModelName(DEFAULT_CHAT_MODEL))
    use_multi_agent: bool = Field(default=False)
    search_mode: SearchMode | None = Field(default=None)
    workspace_id: str | None = Field(default=None, max_length=128)
    workspace_directory: str | None = Field(default=None, max_length=500)
    source_scope: WorkspaceSourceScope | None = None
    rag_answer_mode: Literal['strict', 'context'] = 'strict'
    live_mode: bool = Field(default=False)
    graph_selection: GraphSelection | None = None

    @model_validator(mode='after')
    def source_selection(self):
        if self.source_scope is not None and (not self.workspace_id or self.graph_selection):
            raise ValueError('Область источников требует workspace и не совмещается с выбором графа.')
        return self

    @field_validator('question')
    @classmethod
    def nonblank_question(cls, value):
        if not value.strip():
            raise ValueError('Question must not be blank')
        return value.strip()

class QueryResponse(BaseModel):
    answer: str
    session_id: str
    chat_version: int | None = None
    model: ModelName
    context: str
    draft: str = ""
    edited: str = ""
    enhanced: list[str] = Field(default_factory=list)
    results: list[SearchResult] = Field(default_factory=list)
    strategy: str | None = None
    verification: VerificationResult | None = None
    graph: dict | None = None
    plan_status: str | None = None
    pending_step: dict | None = None
    task_id: str | None = None
    task_status: TaskStatus | None = None
    task_policy: dict | None = None
    context_memory: dict | None = None
    answer_contract: dict | None = None
    interpretation: dict | None = None
    source_scope: WorkspaceSourceScope | None = None
    actions: list[Action] = Field(default_factory=list)
    events: list[AssistantEvent] = Field(default_factory=list)

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=32000)
    mode: SearchMode = Field(default=SearchMode.HYBRID)
    limit: int = Field(default=8, ge=1, le=100)

    @field_validator('query')
    @classmethod
    def nonblank_query(cls, value):
        if not value.strip():
            raise ValueError('Query must not be blank')
        return value.strip()

class DocumentInfo(BaseModel):
    id: int
    filename: str
    upload_timestamp: datetime
    can_reindex: bool = False

class DeleteFileRequest(BaseModel):
    file_id: int = Field(gt=0)

class ReindexRequest(BaseModel):
    file_ids: list[int] = Field(min_length=1, max_length=100)

    @field_validator('file_ids')
    @classmethod
    def valid_unique_ids(cls, values):
        if any(value <= 0 for value in values):
            raise ValueError('file_ids must be positive')
        return list(dict.fromkeys(values))

class UploadGDriveRequest(BaseModel):
    folder_url: str
