"""
Mistral AI Provider Connectors.

Integrates European sovereign models (Mistral Small, Mistral Large, Codestral)
and Mistral Embeddings via Mistral OpenAI-compatible API.
"""

import logging
from typing import Any

from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from utils.logging_config import exception_said, redact_secrets

from ..base import BaseEmbeddingConnector, BaseLLMConnector
from ..schemas import ProviderConfig
from .declarations import Mistral

logger = logging.getLogger(__name__)

try:
    from openai import OpenAI
    MISTRAL_AVAILABLE = True
except ImportError:
    MISTRAL_AVAILABLE = False
    OpenAI = None


def _client(config: ProviderConfig) -> Any:
    """OpenAI's client on Mistral AI's API, without the organisation and the project that its library reads in the
    server's environment (OPENAI_ORG_ID, OPENAI_PROJECT_ID): those of an account at OpenAI."""
    from openai import omit

    openai_s: dict[str, Any] = {"OpenAI-Organization": omit, "OpenAI-Project": omit}
    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url or Mistral.api_base,
        timeout=config.timeout_seconds,
        default_headers=openai_s,
    )


class MistralChatConnector(BaseLLMConnector):
    """
    Chat connector for Mistral AI sovereign models.
    """
    client: Any = None

    def __init__(self, config: ProviderConfig, **kwargs: Any):
        super().__init__(config=config, **kwargs)
        if MISTRAL_AVAILABLE and config.api_key:
            self.client = _client(config)

    @property
    def _llm_type(self) -> str:
        return "mistral-chat"

    def get_available_models(self) -> list[str]:
        if not self.client or not MISTRAL_AVAILABLE:
            return ["mistral-small-latest", "mistral-large-latest", "codestral-latest"]
        try:
            models_data = self.client.models.list()
            chat_models = [m.id for m in models_data.data if "embed" not in m.id]
            return sorted(chat_models) or ["mistral-small-latest", "mistral-large-latest"]
        except Exception:
            return ["mistral-small-latest", "mistral-large-latest", "codestral-latest"]

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not MISTRAL_AVAILABLE:
            return ChatResult(generations=[ChatGeneration(
                message=AIMessage(content="Error: 'openai' client package required for Mistral API.")
            )])
        if not self.client:
            return ChatResult(generations=[ChatGeneration(
                message=AIMessage(content="Error: Mistral API key is missing.")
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
            err = f"Mistral API Error: {e!s}"  # for the page's own message
            logger.error("Mistral API Error: %s", exception_said(e))
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"Error: {redact_secrets(err)}"))])


class MistralEmbeddingConnector(BaseEmbeddingConnector):
    """
    Embedding connector for Mistral AI embeddings (mistral-embed).
    """

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self.client = None
        if MISTRAL_AVAILABLE and config.api_key:
            self.client = _client(config)

    def get_available_models(self) -> list[str]:
        return ["mistral-embed"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self.client:
            raise ValueError("Mistral client not initialized. Check API key.")
        try:
            response = self.client.embeddings.create(
                model=self.config.embedding_model or "mistral-embed",
                input=texts,
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error("Mistral embedding error: %s", exception_said(e))
            raise

    def embed_query(self, text: str) -> list[float]:
        results = self.embed_documents([text])
        return results[0] if results else []
