"""
A server on this machine or the private network is asked straight, whatever proxy the environment names
(manage.server_addresses.straight_to). The Data sharing card says that an Ollama on this machine keeps every prompt there,
or names the Ollama and the Qdrant server alone: a proxy received the prompts and the documents too, in clear over http.
So did it with the passwords typed for a Better Auth.
"""

from __future__ import annotations

import ast
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

from manage.server_addresses import straight_to

PROVIDERS = Path(__file__).resolve().parents[1] / "manage" / "rag" / "providers"
PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
# how httpx sends a request: by a client, or by a function of its own, which takes no mounts
ASKING = (
    "httpx.Client",
    "httpx.AsyncClient",
    "httpx.get",
    "httpx.post",
    "httpx.request",
    "httpx.stream",
)
ANSWER = {  # what an Ollama, a Qdrant server and a Better Auth answer, each reading its own part
    "message": {"role": "assistant", "content": "an answer"},
    "embeddings": [[0.5, 1.0]],
    "models": [{"name": "llama3.2:latest", "remote_host": "https://ollama.com:443"}],
    "result": {"collections": []},
    "status": "ok",
    "time": 0.0,
    "user": {"username": "someone", "role": "researcher"},
}


@pytest.fixture
def heard(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], list[str]]]:
    """Two servers on this machine, one that is asked and the environment's proxy; what each received."""
    received: dict[str, list[str]] = {"server": [], "proxy": []}
    servers = {}
    for name in received:

        class Handler(BaseHTTPRequestHandler):
            asked = received[name]

            def _answer(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.asked.append(f"{self.command} {self.path}")
                body = json.dumps(ANSWER).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_CONNECT = _answer

            def log_message(self, *args: object) -> None:
                pass

        servers[name] = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=servers[name].serve_forever, args=(0.01,), daemon=True).start()
    address = {name: f"http://127.0.0.1:{server.server_port}" for name, server in servers.items()}
    for variable in (*PROXIES, "NO_PROXY"):
        monkeypatch.delenv(variable, raising=False)
        monkeypatch.delenv(variable.lower(), raising=False)
    for variable in PROXIES:
        monkeypatch.setenv(variable, address["proxy"])
    received["address"] = [address["server"]]
    yield received.__getitem__
    for server in servers.values():
        server.shutdown()
        server.server_close()


def _chat(url: str) -> object:
    from manage.rag import ProviderConfig, ProviderType
    from manage.rag.providers.ollama import OllamaChatConnector

    return OllamaChatConnector(config=ProviderConfig(provider=ProviderType.OLLAMA, base_url=url))


def _question(url: str) -> None:
    assert _chat(url).invoke("a question").content == "an answer"


def _models(url: str) -> None:
    assert _chat(url).get_available_models() == ["llama3.2:latest"]


def _passages(url: str) -> None:
    from manage.rag import ProviderConfig, ProviderType
    from manage.rag.providers.ollama import OllamaEmbeddingConnector

    connector = OllamaEmbeddingConnector(ProviderConfig(provider=ProviderType.OLLAMA, base_url=url))
    assert connector.embed_documents(["a passage"]) == [[0.5, 1.0]]


def _where_it_runs(url: str) -> None:
    from manage.rag.providers.ollama_server import remote_models

    assert remote_models(url) == {"llama3.2:latest": "https://ollama.com:443"}


def _qdrant(url: str) -> None:
    pytest.importorskip("qdrant_client", reason="the Qdrant engine is in the optional 'ai' extra")
    from manage.vectorstores import qdrant_index

    client = qdrant_index._client(url=url, api_key="made-up")
    try:
        assert client.get_collections().collections == []
    finally:
        qdrant_index._CLIENTS.pop(("url", url, "made-up")).close()


@pytest.mark.parametrize("ask", [_question, _models, _passages, _where_it_runs, _qdrant])
def test_a_server_of_the_private_network_is_asked_past_the_proxy(
    heard: Callable[[str], list[str]], ask: Callable[[str], None]
) -> None:
    pytest.importorskip("httpx", reason="the ai extra")
    pytest.importorskip("langchain_core", reason="the ai extra")
    (url,) = heard("address")
    ask(url)
    assert len(heard("server")) == 1
    assert heard("proxy") == []


def test_an_address_in_https_is_asked_past_the_proxy_too(heard: Callable[[str], list[str]]) -> None:
    pytest.importorskip("httpx", reason="the ai extra")
    pytest.importorskip("langchain_core", reason="the ai extra")
    (url,) = heard("address")
    in_https = url.replace("http:", "https:")
    assert _chat(in_https).get_available_models() == []  # the server here speaks no TLS
    assert heard("proxy") == []  # which a tunnel would have been asked of


def test_a_server_outside_the_network_is_reached_as_the_deployment_says(
    heard: Callable[[str], list[str]],
) -> None:
    """It needs the user's confirmation, and may be reachable only through the proxy."""
    pytest.importorskip("httpx", reason="the ai extra")
    pytest.importorskip("langchain_core", reason="the ai extra")
    _question("http://ollama.example.com:11434")
    assert heard("proxy") == ["POST http://ollama.example.com:11434/api/chat"]


def _sign_in(url: str) -> bool:
    from manage.iam import BetterAuthIAMProvider, UserCredentials

    typed = UserCredentials(username="someone", password="made-up-password")
    return BetterAuthIAMProvider(base_url=url, api_key="made-up").authenticate(typed).success


def test_a_sign_in_on_the_private_network_goes_past_the_proxy(
    heard: Callable[[str], list[str]],
) -> None:
    """Each password typed went to the proxy with the service's key, readable over http."""
    (url,) = heard("address")
    assert _sign_in(url)
    assert heard("server") == ["POST /sign-in/username"]
    assert heard("proxy") == []


def test_a_sign_in_elsewhere_is_reached_as_the_deployment_says(
    heard: Callable[[str], list[str]],
) -> None:
    assert _sign_in("http://auth.example.com/api/auth")
    assert heard("proxy") == ["POST http://auth.example.com/api/auth/sign-in/username"]


def test_a_sign_in_past_the_proxy_keeps_the_deployments_certificates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Those of a hospital's own authority, which the environment names too."""
    sent = []

    def send(adapter: object, request: object, **how: object) -> None:
        sent.append((how["verify"], how["proxies"]))
        raise requests.ConnectionError("made up")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "hospital.pem")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example.org:3128")
    assert not _sign_in("https://auth.lan/api/auth")
    assert sent == [("hospital.pem", {})]


def test_every_client_of_an_ollama_server_says_how_to_reach_it() -> None:
    """One made without ``mounts`` would follow the environment's proxy again."""
    says = []
    for file in PROVIDERS.glob("ollama*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and ast.unparse(node.func).startswith(ASKING):
                how = {given.arg: ast.unparse(given.value) for given in node.keywords}
                says.append(how.get("mounts", "").startswith("straight_to("))
    assert says and all(says)


@pytest.mark.parametrize(
    ("url", "straight"),
    [
        ("http://localhost:11434", True),
        ("http://10.0.0.9:11434", True),
        ("http://ollama:11434", True),  # a Docker service
        ("https://qdrant.lan:6333", True),
        ("https://ollama.example.com", False),
        ("http://8.8.8.8:6333", False),
    ],
)
def test_the_proxy_is_passed_where_no_confirmation_is_asked(url: str, straight: bool) -> None:
    from manage.ai_payload import recipient

    assert (straight_to(url) is not None) is straight
    assert (recipient("ollama", url, None) is None) is straight
