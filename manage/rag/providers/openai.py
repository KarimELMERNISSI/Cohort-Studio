"""
OpenAI Provider Connectors.

Integrates OpenAI chat completion models (GPT-4o, GPT-4o-mini) and embeddings
(text-embedding-3-small, text-embedding-3-large) using official OpenAI client.
"""

import logging
from typing import Any

from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from utils.logging_config import exception_said, redact_secrets

from ..base import BaseEmbeddingConnector, BaseLLMConnector
from ..schemas import ProviderConfig
from . import declarations

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None


class OpenAIChatConnector(BaseLLMConnector):
    """
    Chat connector for OpenAI API models (GPT-4o, GPT-4o-mini, o3-mini).
    """
    client: Any = None

    def __init__(self, config: ProviderConfig, **kwargs: Any):
        super().__init__(config=config, **kwargs)
        if OPENAI_AVAILABLE and config.api_key:
            self.client = OpenAI(
                api_key=config.api_key,
                base_url=config.base_url or declarations.OpenAI.api_base,
                timeout=config.timeout_seconds,
            )

    @property
    def _llm_type(self) -> str:
        return "openai-chat"

    def get_available_models(self) -> list[str]:
        if not self.client or not OPENAI_AVAILABLE:
            return ["gpt-4o-mini", "gpt-4o", "o3-mini"]
        try:
            models_data = self.client.models.list()
            chat_models = [
                m.id for m in models_data.data
                if ("gpt" in m.id or "o1" in m.id or "o3" in m.id) and "realtime" not in m.id
            ]
            return sorted(chat_models) or ["gpt-4o-mini", "gpt-4o"]
        except Exception as e:
            logger.warning("Could not list OpenAI models: %s", exception_said(e))
            return ["gpt-4o-mini", "gpt-4o", "o3-mini"]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not OPENAI_AVAILABLE:
            return ChatResult(generations=[ChatGeneration(
                message=AIMessage(content="Error: 'openai' package is not installed.")
            )])
        if not self.client:
            return ChatResult(generations=[ChatGeneration(
                message=AIMessage(content="Error: OpenAI API key is missing.")
            )])

        formatted_messages = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted_messages.append({"role": "system", "content": str(msg.content)})
            elif isinstance(msg, HumanMessage):
                formatted_messages.append({"role": "user", "content": str(msg.content)})
            elif isinstance(msg, AIMessage):
                formatted_messages.append({"role": "assistant", "content": str(msg.content)})
            else:
                formatted_messages.append({"role": "user", "content": str(msg.content)})

        try:
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=formatted_messages,
                temperature=self.config.temperature,
                stop=stop,
            )
            content = response.choices[0].message.content or ""
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
        except Exception as e:
            err = f"OpenAI API Error: {e!s}"  # for the page's own message
            logger.error("OpenAI API Error: %s", exception_said(e))
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"Error: {redact_secrets(err)}"))])


class OpenAIEmbeddingConnector(BaseEmbeddingConnector):
    """
    Embedding connector for OpenAI embeddings (text-embedding-3-small, text-embedding-3-large).
    """

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self.client = None
        if OPENAI_AVAILABLE and config.api_key:
            self.client = OpenAI(
                api_key=config.api_key,
                base_url=config.base_url or declarations.OpenAI.api_base,
                timeout=config.timeout_seconds,
            )

    def get_available_models(self) -> list[str]:
        return ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self.client:
            raise ValueError("OpenAI client not initialized. Check API key.")
        try:
            response = self.client.embeddings.create(
                model=self.config.embedding_model,
                input=texts,
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error("OpenAI embedding error: %s", exception_said(e))
            raise

    def embed_query(self, text: str) -> list[float]:
        results = self.embed_documents([text])
        return results[0] if results else []
