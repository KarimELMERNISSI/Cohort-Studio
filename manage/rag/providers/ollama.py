"""
Ollama Local & Open-Source Provider Connectors.

Runs the models an Ollama server hosts, on this machine or your network, using locally hosted
open-source models (Llama 3.2, Mistral, DeepSeek, Qwen) and local embeddings
(Nomic Embed Text, BGE-M3, etc.) via Ollama REST API.
"""

import logging
from http import HTTPStatus
from typing import Any

import httpx
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from utils.logging_config import exception_said, redact_secrets

from ..base import BaseEmbeddingConnector, BaseLLMConnector

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_HOST = "http://localhost:11434"


def _status_said(status: int) -> str:
    """A status code with its standard phrase ("404 Not Found"), for a log line: never the words a server
    wrote beside it, nor its reply."""
    try:
        return f"{status} {HTTPStatus(status).phrase}"
    except ValueError:  # a code outside the standard ones
        return str(status)


class OllamaChatConnector(BaseLLMConnector):
    """
    Chat connector for local Ollama instances via native REST API.
    Its models run on the Ollama server, except a cloud model (tagged cloud, or a copy of one), which Ollama runs
    on ollama.com: a recipient that needs the data-sharing confirmation (manage.ai_payload.recipient).
    """

    @property
    def _llm_type(self) -> str:
        return "ollama-local"

    @property
    def base_url(self) -> str:
        return self.config.base_url or DEFAULT_OLLAMA_HOST

    def get_available_models(self) -> list[str]:
        """
        The models the Ollama server holds, as it lists them; none when it does not answer, or holds none. No list
        is answered in the server's place: Settings then offers the declared Ollama models, and knows that the list
        is not the server's (a saved model may be one only the server lists).
        """
        endpoint = f"{self.base_url}/api/tags"
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(endpoint)
                if resp.status_code == 200:
                    data = resp.json()
                    return [m.get("name") for m in data.get("models", []) if m.get("name")]
        except Exception as e:
            logger.debug("Ollama local ping failed (%s): %s", endpoint, exception_said(e))
        return []

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        endpoint = f"{self.base_url}/api/chat"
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

        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": formatted_messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
            }
        }
        if stop:
            payload["options"]["stop"] = stop

        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                response = client.post(endpoint, json=payload)
                if response.status_code != 200:
                    # the server's reply goes to the user who asked, without API keys, and not to the log:
                    # it can repeat what it was sent, and a prompt holds passages of documents and data
                    logger.error("Ollama answered HTTP %s", _status_said(response.status_code))
                    err_msg = f"Ollama HTTP {response.status_code}: {response.text}"
                    return ChatResult(generations=[ChatGeneration(
                        message=AIMessage(content=f"Error from Ollama: {redact_secrets(err_msg)}")
                    )])

                result = response.json()
                content = result.get("message", {}).get("content", "")
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

        except httpx.ConnectError:
            err = (
                f"Connection Error: Cannot reach Ollama at '{self.base_url}'. "
                "Ensure Ollama is installed and running locally ('ollama serve')."
            )
            logger.warning(err)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"Error: {redact_secrets(err)}"))])

        except httpx.TimeoutException:
            err = f"Timeout Error: Ollama did not respond within {self.config.timeout_seconds} seconds."
            logger.error(err)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"Error: {redact_secrets(err)}"))])

        except Exception as e:
            logger.error("Ollama execution error: %s", exception_said(e))
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"Error: {redact_secrets(str(e))}"))])


class OllamaEmbeddingConnector(BaseEmbeddingConnector):
    """
    Embedding connector for local Ollama embedding models.
    Supports high-performance embeddings like nomic-embed-text, bge-m3, all-minilm.
    """

    @property
    def base_url(self) -> str:
        return self.config.base_url or DEFAULT_OLLAMA_HOST

    def get_available_models(self) -> list[str]:
        return [
            "nomic-embed-text:latest",
            "bge-m3:latest",
            "all-minilm:latest",
            "mxbai-embed-large:latest",
        ]

    def _call_embed(self, input_data: Any) -> Any:
        """Call either /api/embed or fallback to /api/embeddings."""
        # Ollama v0.1.34+ supports /api/embed
        url_embed = f"{self.base_url}/api/embed"
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            resp = client.post(
                url_embed,
                json={"model": self.config.embedding_model, "input": input_data}
            )
            if resp.status_code == 200:
                data = resp.json()
                return data.get("embeddings", [])

            # Fallback to legacy /api/embeddings
            url_legacy = f"{self.base_url}/api/embeddings"
            if isinstance(input_data, str):
                resp_legacy = client.post(
                    url_legacy,
                    json={"model": self.config.embedding_model, "prompt": input_data}
                )
                if resp_legacy.status_code == 200:
                    return [resp_legacy.json().get("embedding", [])]

            # the reply is quoted: the start's message shows it to the user who asked, and every log line that
            # writes this exception (exception_said) hides what is quoted; a reply in plain text or HTML would pass
            # whole, and it can repeat the passages or the question it was sent. Its API keys are hidden before
            # the quoting: the quoting escapes a reply's own quotes, and a key field written in them would then
            # no longer be read as one
            raise RuntimeError(f"Ollama embedding failed ({resp.status_code}): {redact_secrets(resp.text)!r}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            embeddings = self._call_embed(texts)
            if embeddings and len(embeddings) == len(texts):
                return embeddings
            # Individual fallback if batch endpoint returned single
            results = []
            for t in texts:
                res = self._call_embed(t)
                results.append(res[0] if res else [])
            return results
        except Exception as e:
            logger.error("Error computing local Ollama embeddings: %s", exception_said(e))
            raise

    def embed_query(self, text: str) -> list[float]:
        try:
            res = self._call_embed(text)
            return res[0] if res else []
        except Exception as e:
            logger.error("Error computing local Ollama query embedding: %s", exception_said(e))
            raise
