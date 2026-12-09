"""
Google Gemini Provider Connectors.

Utilizes the modern `google-genai` SDK (v2.x) with retry logic,
temperature controls, and embedding integration.
"""

import logging
import mimetypes
import random
import secrets
import time
from collections.abc import Callable
from typing import Any

from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from utils.logging_config import exception_said, redact_secrets

from ..base import BaseEmbeddingConnector, BaseLLMConnector
from ..schemas import ProviderConfig
from .declarations import Gemini

logger = logging.getLogger(__name__)

try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None
    types = None

# The chat models offered in Settings while Google has not given its own list, the default first: declared with the
# provider (declarations.Gemini)
GEMINI_CHAT_MODELS = Gemini.chat_models
# How long Google may take to give one page of its model list, and the models asked for in a page (the SDK's pager
# asks for the pages that follow, each under the same limit)
_LIST_SECONDS, _LIST_PAGE = 10.0, 200
# Models the API lists for generateContent that are not chat models: images, speech, robotics, agents...
NOT_CHAT_MODELS = (
    "image",
    "tts",
    "transcribe",
    "robotics",
    "computer-use",
    "customtools",
    "embedding",
    "imagen",
    "veo",
    "lyria",
    "nano-banana",
    "antigravity",
    "deep-research",
)
# How long Google may take to process an uploaded file before read_document gives up, and how often it is asked
_PROCESSING_SECONDS, _POLL_SECONDS = 300.0, 2.0


def is_chat_model(name: str, actions: list[str] | None) -> bool:
    """A Gemini or Gemma model that answers text (generateContent) and is not one of the specialised models."""
    lowered = name.lower()
    return (
        lowered.startswith(("gemini", "gemma"))
        and (actions is None or "generateContent" in actions)
        and not any(word in lowered for word in NOT_CHAT_MODELS)
    )


class GeminiChatConnector(BaseLLMConnector):
    """
    Chat connector for Google Gemini models via google-genai SDK.
    """
    client: Any = None

    def __init__(self, config: ProviderConfig, **kwargs: Any):
        super().__init__(config=config, **kwargs)
        if GEMINI_AVAILABLE and config.api_key:
            self.client = genai.Client(api_key=config.api_key)

    @property
    def _llm_type(self) -> str:
        return "gemini-genai-v2"

    @property
    def model_name(self) -> str:
        return self.config.model_name

    def listed_models(self) -> list[str] | None:
        """The chat models Google lists for the key, in its order (is_chat_model: no image, speech or embedding
        model); None when it cannot be asked (no key, no SDK), when a page of the list does not come within
        _LIST_SECONDS at its one attempt, or when the list names no chat model. The client's own API version is
        asked: a model listed here is one the same client can call."""
        if not self.client or not GEMINI_AVAILABLE:
            return None
        try:
            # the SDK sets no time limit of its own: a network that does not answer would hold the page that asks.
            # One attempt, said here and not left to the SDK's default: a page asked again would double the wait
            asked = {"timeout": int(_LIST_SECONDS * 1000), "retry_options": {"attempts": 1}}
            listed = self.client.models.list(config={"page_size": _LIST_PAGE, "http_options": asked})
            models = []
            for m in listed:
                clean_name = (m.name or "").removeprefix("models/")
                if is_chat_model(clean_name, getattr(m, "supported_actions", None)):
                    models.append(clean_name)
        except Exception as e:
            logger.warning("Could not fetch Gemini models list: %s", exception_said(e))
            return None
        return list(dict.fromkeys(models)) or None

    def get_available_models(self) -> list[str]:
        """The chat models the key may use (GEMINI_CHAT_MODELS when the API cannot be asked)."""
        return self.listed_models() or list(GEMINI_CHAT_MODELS)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not GEMINI_AVAILABLE or not self.client:
            return ChatResult(generations=[ChatGeneration(
                message=AIMessage(content="Error: Google GenAI SDK not installed or API key missing.")
            )])

        google_contents = []
        system_instruction = None

        for msg in messages:
            if isinstance(msg, SystemMessage):
                system_instruction = msg.content
            elif isinstance(msg, HumanMessage):
                google_contents.append(types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=msg.content)]
                ))
            elif isinstance(msg, AIMessage):
                google_contents.append(types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=msg.content)]
                ))
            else:
                google_contents.append(types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=str(msg.content))]
                ))

        gen_config = types.GenerateContentConfig(
            temperature=self.config.temperature,
            candidate_count=1,
            stop_sequences=stop,
            system_instruction=system_instruction
        )

        clean_model = self.config.model_name
        clean_model = clean_model.removeprefix("models/")

        max_retries = self.config.max_retries
        base_delay = 2.0

        error_str = error_said = "no attempt was made (max_retries is 0)"
        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=clean_model,
                    contents=google_contents,
                    config=gen_config
                )
                generated_text = response.text or ""
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=generated_text))])
            except Exception as e:
                error_str = str(e)  # for the page's own message
                error_said = exception_said(e)  # for the log
                if attempt == max_retries - 1:
                    break
                delay = (base_delay * (2 ** attempt)) + (random.random() * 0.5)
                logger.info("Gemini API retry %s/%s in %.2fs: %s", attempt + 1, max_retries, delay, error_said)
                time.sleep(delay)
        logger.error("Gemini API failure after %s attempts: %s", max_retries, error_said)
        return ChatResult(generations=[ChatGeneration(
            message=AIMessage(content=f"API Error (Gemini): {redact_secrets(error_str)}")
        )])

    def read_document(
        self,
        path: str,
        prompt: str,
        progress: Callable[[int, str], None] | None = None,
        *,
        as_json: bool = False,
        temperature: float | None = None,
    ) -> str:
        """
        The model's answer to ``prompt`` about the document at ``path``, uploaded to Google's file API from an open
        file under a name chosen here (Google is sent neither the file's name nor its path), then Google is asked to
        delete it however the answer ends, a failed upload included (Google also expires uploaded files on its own).
        Raises on any failure; gives up when Google is still processing the file after five minutes.
        """
        if not GEMINI_AVAILABLE or not self.client:
            raise RuntimeError("the Google GenAI SDK is not installed or the API key is missing")
        client = self.client
        # known before the upload, so that the file can be deleted even when the upload fails after Google stored it
        name = secrets.token_hex(16)
        mime_type = mimetypes.guess_type(path)[0] or "application/pdf"
        if progress:
            progress(10, "Uploading the file to Google Gemini...")
        try:
            with open(path, "rb") as stream:  # from a stream, the SDK sends no file name
                uploaded = client.files.upload(
                    file=stream, config=types.UploadFileConfig(name=name, mime_type=mime_type)
                )
            deadline = time.monotonic() + _PROCESSING_SECONDS
            while uploaded.state.name == "PROCESSING":
                if time.monotonic() >= deadline:
                    raise RuntimeError("Google was still processing the file after five minutes.")
                if progress:
                    progress(20, "Google is processing the file...")
                time.sleep(_POLL_SECONDS)
                uploaded = client.files.get(name=uploaded.name)
            if uploaded.state.name == "FAILED":
                raise RuntimeError("File processing failed by Google.")
            if progress:
                progress(40, "Waiting for the model's answer...")
            response = client.models.generate_content(
                model=self.config.model_name.removeprefix("models/"),
                contents=[
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_uri(file_uri=uploaded.uri, mime_type=uploaded.mime_type),
                            types.Part.from_text(text=prompt),
                        ],
                    )
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json" if as_json else None,
                    temperature=self.config.temperature if temperature is None else temperature,
                ),
            )
        finally:
            # the file itself was sent: Google is asked to delete it however the answer ends
            try:
                client.files.delete(name=f"files/{name}")
            except Exception as exc:  # Google also expires uploaded files on its own
                logger.warning(
                    "Google could not be asked to delete the uploaded file files/%s (%s)",
                    name,
                    type(exc).__name__,
                )
        return response.text or ""


class GeminiEmbeddingConnector(BaseEmbeddingConnector):
    """
    Embedding connector for Google Gemini models.
    """

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self.client = None
        if GEMINI_AVAILABLE and config.api_key:
            self.client = genai.Client(api_key=config.api_key)

    def get_available_models(self) -> list[str]:
        fallback = [
            "models/gemini-embedding-2",
            "models/text-embedding-005",
            "models/gemini-embedding-001",
        ]
        if not self.client or not GEMINI_AVAILABLE:
            return fallback
        try:
            embed_models = []
            for m in self.client.models.list():
                if "embedding" in m.name.lower():
                    embed_models.append(m.name)
            return embed_models or fallback
        except Exception:
            return fallback

    def _embed_single(self, text: str) -> list[float]:
        """Embeds single text with automatic fallback across supported Gemini models."""
        models_to_try = [
            self.config.embedding_model,
            "models/gemini-embedding-2",
            "models/text-embedding-005",
        ]
        seen = set()
        deduped = [m for m in models_to_try if not (m in seen or seen.add(m))]

        last_err = None
        last_said = "no model answered"  # the last error as the log writes it
        for m in deduped:
            try:
                response = self.client.models.embed_content(
                    model=m,
                    contents=text
                )
                if hasattr(response, "embeddings") and response.embeddings:
                    return response.embeddings[0].values
            except Exception as e:
                last_err = e
                last_said = exception_said(e)
                logger.warning("Embedding attempt with %s failed: %s. Trying fallback model...", m, last_said)
                continue
        logger.error("All Gemini embedding attempts failed: %s", last_said)
        if last_err:
            raise last_err
        return []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self.client:
            raise ValueError("Google GenAI client not initialized. Check API key.")
        
        return [self._embed_single(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if not self.client:
            raise ValueError("Google GenAI client not initialized. Check API key.")
        
        return self._embed_single(text)
