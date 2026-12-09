"""Offline test doubles: hashing embeddings and a scripted chat model.

WHY: the suite must make no network calls. `ScriptedChatModel` returns predetermined
structured outputs and records every prompt, so tests can prove what the model was shown.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from app.agent.graph import EvidenceCheck, GeneratedAnswer, RewrittenQuery, RouteDecision
from app.llm.base import ModelProviderAdapter

_DIM = 256


class HashingEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings. crc32 is stable across processes, unlike `hash()`."""

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(_DIM, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(token.encode("utf-8")) % _DIM] += 1.0
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class HashingAdapter(ModelProviderAdapter):
    """Adapter that serves `HashingEmbeddings` and a scripted chat model. No network."""

    provider_name = "hashing"
    chat_model_name = "scripted"

    def __init__(self, chat_model: BaseChatModel | None = None, embedding_model_name: str = "hashing-test") -> None:
        self.embedding_model_name = embedding_model_name
        self._embeddings = HashingEmbeddings()
        self._chat_model = chat_model

    def get_chat_model(self) -> BaseChatModel:
        if self._chat_model is None:
            raise NotImplementedError("no chat model configured for this test")
        return self._chat_model

    def get_embeddings(self) -> Embeddings:
        return self._embeddings


Responder = Callable[[type[BaseModel], str], BaseModel]


class ScriptedChatModel(BaseChatModel):
    """Chat model whose structured outputs come from `responder(schema, prompt_text)`.

    Attributes:
        responder: Returns the structured object for each call. May raise to simulate failure.
        calls: `(schema_name, full_prompt_text)` for every structured call, in order.
    """

    responder: Responder
    calls: list[tuple[str, str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None, **kwargs: Any) -> ChatResult:
        # WHY: the app only uses structured output. Plain generation is not expected in tests.
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=""))])

    def with_structured_output(self, schema: type[BaseModel], **kwargs: Any) -> RunnableLambda:  # type: ignore[override]
        def _invoke(messages: list[BaseMessage]) -> BaseModel:
            prompt_text = "\n".join(str(message.content) for message in messages)
            self.calls.append((schema.__name__, prompt_text))
            return self.responder(schema, prompt_text)

        return RunnableLambda(_invoke)

    def prompts_for(self, schema_name: str) -> list[str]:
        """Return every prompt sent for one structured-output schema."""
        return [text for name, text in self.calls if name == schema_name]


def excerpt_ids(prompt: str) -> list[str]:
    """Return the section IDs of the excerpts shown in a prompt, in order."""
    return re.findall(r'<excerpt id="([^"]+)"', prompt)


class ScriptedAnswers:
    """Predetermined structured outputs for one scenario.

    Args:
        route: Router decision.
        evidence: Sufficiency answers in order. The last value repeats.
        rewrite: Rewritten search query.
        answer: Answer text returned by the generator.
        cited: Picks the cited section IDs from the excerpt IDs shown in the prompt.
            Defaults to the first excerpt.
    """

    def __init__(
        self,
        *,
        route: str = "knowledge",
        evidence: Sequence[bool] = (True,),
        rewrite: str = "rewritten query",
        answer: str = "The answer.",
        cited: Callable[[list[str]], list[str]] | None = None,
        judge_correct: bool = True,
    ) -> None:
        self.route = route
        self._evidence = list(evidence)
        self.rewrite = rewrite
        self.answer = answer
        self.cited = cited
        self.judge_correct = judge_correct
        self.judge_prompts: list[str] = []

    def __call__(self, schema: type[BaseModel], prompt: str) -> BaseModel:
        if schema is RouteDecision:
            return RouteDecision(route=self.route)
        if schema is EvidenceCheck:
            value = self._evidence[0] if len(self._evidence) == 1 else self._evidence.pop(0)
            return EvidenceCheck(sufficient=value)
        if schema is RewrittenQuery:
            return RewrittenQuery(search_query=self.rewrite)
        if schema is GeneratedAnswer:
            ids = excerpt_ids(prompt)
            cited_ids = self.cited(ids) if self.cited else ids[:1]
            return GeneratedAnswer(answer=self.answer, cited_section_ids=cited_ids)
        if schema.__name__ == "JudgeVerdict":
            self.judge_prompts.append(prompt)
            return schema(correct=self.judge_correct, reason="scripted verdict")
        raise AssertionError(f"unexpected schema {schema.__name__}")
