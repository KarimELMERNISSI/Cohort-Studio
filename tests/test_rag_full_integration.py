import os

import pytest

# the developer's .env read as values: tests/conftest.py turns dotenv.load_dotenv into a no-op, and the real loader
# would leave the file's keys in the environment of every test run after this one
from dotenv import dotenv_values

from manage.rag_manager import RAGManager


@pytest.mark.integration
def test_rag_integration():
    """Integration test verifying RAG functionality against Gemini API if key is present."""
    api_key = os.getenv("GOOGLE_API_KEY") or dotenv_values().get("GOOGLE_API_KEY")
    if not api_key:
        pytest.skip("GOOGLE_API_KEY not configured for integration test")

    rag = RAGManager(api_key=api_key, provider="gemini")  # the server's is local Ollama
    assert rag.is_available()

    # Google's own list for the key: None when it gives none
    models = rag.listed_models("gemini", api_key)
    assert models is None or (
        isinstance(models, list) and all(isinstance(model, str) for model in models)
    )
