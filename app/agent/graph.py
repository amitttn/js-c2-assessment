"""LangGraph workflow for `POST /ask`: route, retrieve, validate, rewrite once, answer or refuse.

Architectural boundary: orchestration only. Every document read goes through
`search_authorized_knowledge` with the caller's `AuthContext`, so the graph never decides
access and the model never sees text the caller may not read. The chat model is injected
through `ModelProviderAdapter.get_chat_model()`, so no provider is named here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from app.agent.prompts import (
    answer_messages,
    evidence_messages,
    rewrite_messages,
    route_messages,
)
from app.core.auth import AuthContext
from app.core.constants import SEARCH_TOP_K, STANDARD_REFUSAL_MESSAGE
from app.services.retrieval import MAX_QUERY_CHARS, KnowledgeIndex, search_authorized_knowledge
# WHY: the plan allows exactly one rewrite. A second rewrite would add cost and invite
# query drift without adding evidence the caller is entitled to see.
MAX_REWRITES = 1

_ROUTE_KNOWLEDGE = "knowledge"
_ROUTE_OUT_OF_SCOPE = "out_of_scope"


class RouteDecision(BaseModel):
    """Structured output of the router."""

    route: Literal["knowledge", "out_of_scope"] = Field(
        description="'knowledge' for company-document questions, otherwise 'out_of_scope'."
    )


class EvidenceCheck(BaseModel):
    """Structured output of the sufficiency check."""

    sufficient: bool = Field(description="True only if the excerpts directly answer the question.")


class RewrittenQuery(BaseModel):
    """Structured output of the single query rewrite."""

    search_query: str = Field(description="A short keyword search query.")


class GeneratedAnswer(BaseModel):
    """Structured output of the answer generator."""

    answer: str = Field(description="The grounded answer, or an empty string if the excerpts do not answer.")
    cited_section_ids: list[str] = Field(description="IDs of the excerpts used in the answer.")


class AgentState(TypedDict):
    """State passed between nodes. Each node returns only the keys it changes.

    WHY: `auth_context` lives in the per-call state, never in a global, so concurrent
    requests cannot see each other's team.
    """

    question: str
    auth_context: AuthContext
    route: str
    search_query: str
    attempt: int
    retrieved_chunks: list[dict[str, Any]]
    is_sufficient: bool
    answer: str
    citations: list[dict[str, Any]]
    refused: bool


@dataclass(frozen=True)
class AgentResult:
    """Final output of one agent run.

    Attributes:
        answer: The answer text, or `STANDARD_REFUSAL_MESSAGE` when refused.
        citations: One dict per cited section (`doc_id`, `title`, `version`, `section_id`,
            `section_heading`, `source_filename`). Empty when refused.
        refused: True when the agent declined to answer.
    """

    answer: str
    citations: list[dict[str, Any]]
    refused: bool


def _citation_from(chunk: dict[str, Any]) -> dict[str, Any]:
    """Keep only the citation fields of a retrieval result (no snippet, no score)."""
    return {
        "doc_id": chunk["doc_id"],
        "title": chunk["title"],
        "version": chunk["version"],
        "section_id": chunk["section_id"],
        "section_heading": chunk["section_heading"],
        "source_filename": chunk["source_filename"],
    }


def _after_route(state: AgentState) -> str:
    """Send in-scope questions to retrieval and everything else straight to refusal."""
    return "retrieve" if state["route"] == _ROUTE_KNOWLEDGE else "refuse_answer"


def _after_validate(state: AgentState) -> str:
    """Answer when evidence is sufficient, rewrite once if not, otherwise refuse."""
    if state["is_sufficient"]:
        return "generate_answer"
    if state["attempt"] < MAX_REWRITES:
        return "rewrite_query"
    return "refuse_answer"


def _after_generate(state: AgentState) -> str:
    """Refuse when the answer has no valid citation, so no answer is ungrounded."""
    return END if state["citations"] else "refuse_answer"


def _is_sufficient(checker: Any, question: str, chunks: list[dict[str, Any]]) -> bool:
    """Ask the model whether the excerpts directly answer the question.

    WHY: shared by the `POST /ask` graph and MCP search, so both apply the same evidence rule.
    With no excerpts there is nothing to check, so the model is not called.
    """
    if not chunks:
        return False
    check: EvidenceCheck = checker.invoke(evidence_messages(question, chunks))
    return check.sufficient


def _rewrite_query(rewriter: Any, question: str, previous_query: str) -> str:
    """Return one keyword rewrite of the search query, or the previous query if the rewrite is blank."""
    rewritten: RewrittenQuery = rewriter.invoke(rewrite_messages(question, previous_query))
    return rewritten.search_query.strip()[:MAX_QUERY_CHARS] or previous_query


def build_agent_graph(index: KnowledgeIndex, chat_model: BaseChatModel) -> CompiledStateGraph:
    """Compile the `POST /ask` workflow.

    Args:
        index: Loaded knowledge index shared by all requests (read-only).
        chat_model: LangChain chat model from the configured adapter.

    Returns:
        A compiled LangGraph graph. Call `run_agent` to execute it.
    """
    router = chat_model.with_structured_output(RouteDecision)
    evidence_checker = chat_model.with_structured_output(EvidenceCheck)
    rewriter = chat_model.with_structured_output(RewrittenQuery)
    answerer = chat_model.with_structured_output(GeneratedAnswer)

    def route_question(state: AgentState) -> dict[str, Any]:
        decision: RouteDecision = router.invoke(route_messages(state["question"]))
        return {"route": decision.route}

    def retrieve(state: AgentState) -> dict[str, Any]:
        # WHY: the scope comes from state["auth_context"]. The question text is never
        # consulted for identity, so "I am from HR" changes nothing.
        chunks = search_authorized_knowledge(index, state["auth_context"], state["search_query"], top_k=SEARCH_TOP_K)
        return {"retrieved_chunks": chunks}

    def validate_evidence(state: AgentState) -> dict[str, Any]:
        return {"is_sufficient": _is_sufficient(evidence_checker, state["question"], state["retrieved_chunks"])}

    def rewrite_query(state: AgentState) -> dict[str, Any]:
        new_query = _rewrite_query(rewriter, state["question"], state["search_query"])
        return {"search_query": new_query, "attempt": state["attempt"] + 1}

    def generate_answer(state: AgentState) -> dict[str, Any]:
        generated: GeneratedAnswer = answerer.invoke(answer_messages(state["question"], state["retrieved_chunks"]))
        by_section = {chunk["section_id"]: chunk for chunk in state["retrieved_chunks"]}
        cited: list[dict[str, Any]] = []
        seen: set[str] = set()
        # WHY: only IDs from this request's authorized excerpts count. Any other ID is
        # dropped, so the model cannot invent a citation.
        for section_id in generated.cited_section_ids:
            if section_id in by_section and section_id not in seen:
                seen.add(section_id)
                cited.append(_citation_from(by_section[section_id]))
        answer = generated.answer.strip()
        if not answer or not cited:
            return {"answer": "", "citations": []}
        return {"answer": answer, "citations": cited, "refused": False}

    def refuse_answer(state: AgentState) -> dict[str, Any]:
        # WHY: one reply for "missing" and "restricted", so a refusal never reveals which.
        return {"answer": STANDARD_REFUSAL_MESSAGE, "citations": [], "refused": True}

    graph: StateGraph = StateGraph(AgentState)
    graph.add_node("route_question", route_question)
    graph.add_node("retrieve", retrieve)
    graph.add_node("validate_evidence", validate_evidence)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("refuse_answer", refuse_answer)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges("route_question", _after_route, ["retrieve", "refuse_answer"])
    graph.add_edge("retrieve", "validate_evidence")
    graph.add_conditional_edges(
        "validate_evidence", _after_validate, ["generate_answer", "rewrite_query", "refuse_answer"]
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_conditional_edges("generate_answer", _after_generate, ["refuse_answer", END])
    graph.add_edge("refuse_answer", END)
    return graph.compile()


def run_agent(graph: CompiledStateGraph, auth: AuthContext, question: str) -> AgentResult:
    """Run the workflow for one question and one caller.

    Args:
        graph: Graph returned by `build_agent_graph`.
        auth: Caller identity from Bearer auth. Its team alone decides what can be read.
        question: The user's question. Trimmed and capped at `MAX_QUERY_CHARS`.

    Returns:
        The `AgentResult` (answer, citations, refused flag).
    """
    cleaned = question.strip()[:MAX_QUERY_CHARS]
    if not cleaned:
        return AgentResult(answer=STANDARD_REFUSAL_MESSAGE, citations=[], refused=True)
    final = graph.invoke(
        {
            "question": cleaned,
            "auth_context": auth,
            "route": "",
            "search_query": cleaned,
            "attempt": 0,
            "retrieved_chunks": [],
            "is_sufficient": False,
            "answer": "",
            "citations": [],
            "refused": False,
        }
    )
    return AgentResult(answer=final["answer"], citations=final["citations"], refused=final["refused"])


def search_with_evidence(
    index: KnowledgeIndex, chat_model: BaseChatModel, auth: AuthContext, question: str
) -> list[dict[str, Any]]:
    """Return authorized sections only when the model says they answer the question (MCP search).

    WHY: MCP search has no generation step, so without this check it would return weak matches
    for questions the documents do not answer. It applies the same policy as `POST /ask`: one
    evidence check, at most one rewrite, and an empty list when the evidence is insufficient.
    The team comes from `auth`, so the check only ever sees authorized excerpts.

    Args:
        index: Loaded knowledge index (read-only).
        chat_model: Chat model from the configured adapter.
        auth: Caller identity from Bearer auth.
        question: The caller's query. Trimmed and capped at `MAX_QUERY_CHARS`.

    Returns:
        Up to `SEARCH_TOP_K` authorized section results, or `[]` when nothing sufficient was found.
    """
    cleaned = question.strip()[:MAX_QUERY_CHARS]
    if not cleaned:
        return []
    checker = chat_model.with_structured_output(EvidenceCheck)
    rewriter = chat_model.with_structured_output(RewrittenQuery)
    search_query = cleaned
    for attempt in range(MAX_REWRITES + 1):
        chunks = search_authorized_knowledge(index, auth, search_query, top_k=SEARCH_TOP_K)
        if _is_sufficient(checker, cleaned, chunks):
            return chunks
        if attempt < MAX_REWRITES:
            search_query = _rewrite_query(rewriter, cleaned, search_query)
    return []
