"""
RAG Manager - Core Module.

This is the main RAGManager class that composes functionality from mixin classes:
- TaxonomyMixin: Variable taxonomy generation and enrichment
- DocumentsMixin: Document processing and knowledge graph extraction
- ComputedVarsMixin: Computed variable suggestions

The mixin pattern allows splitting a large class into focused modules
while maintaining a single class interface for existing code.
"""
import copy
import json
import logging
import os
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import pandas as pd
from rapidfuzz import process

from core.workspace import UserScope, library_pdfs
from manage.ai_payload import (
    OLLAMA,
    column_profile,
    document_name,
    frequent_values,
    provider_label,
    recipient,
    safe_stats,
    server_recipient,
    store_recipient,
    taxonomy_for_prompt,
)
from manage.rag.providers import (
    AI_PROVIDERS,
    cloud_providers,
    declared,
    default_models,
    default_provider,
    embedding_providers,
    server_key,
)
from manage.server_addresses import ADDRESS_REMOVED

# Import prompt functions
from prompts import (
    anomaly_criteria_prompt,
    context_analysis,
    refine_taxonomy,
    wise_enrichment,
)

# Import LLM utilities for reliable parsing
from utils.llm_utils import (
    ProviderError,
    StructuredOutputHelper,
    clean_json_response,
    parse_json_safe,
    provider_error,
)
from utils.logging_config import audit_logger, redact_secrets, single_line

from .rag_computed_vars import ComputedVarsMixin
from .rag_documents import DocumentsMixin

# Import mixins
from .rag_taxonomy import TaxonomyMixin

logger = logging.getLogger(__name__)


_audit = audit_logger()


def _record(message: str, account: str, recipients: frozenset[str]) -> None:
    """One line of the record of the AI confirmations (``utils.logging_config.audit_logger``): the account and the
    recipients, each on one line, never what is sent; the time is the log's own."""
    _audit.info(message, single_line(account), single_line(" + ".join(sorted(recipients))[:500]))


def _passages(docs) -> str:
    """The passages the chat answers from, each with its document's name (never its path on the server) and page."""
    return "\n\n".join(
        f"Document: {document_name(d.metadata)} | Page: {d.metadata.get('page', 'N/A')}\n"
        f"Content: {d.page_content}\n----------------"
        for d in docs
    )


def _env_api_key(provider: str | None) -> str | None:
    """Server-configured API key for a cloud provider (the setting it declares); used only when the user typed none."""
    return server_key(provider or "")


def _chat_only(provider: str) -> bool:
    """A provider that answers but has no embedding API (Claude): another provider embeds the documents."""
    return provider in AI_PROVIDERS.names() and not declared(provider).embeds()

# Try importing RAG dependencies
try:
    from langchain_core.documents import Document
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from manage.rag import (
        ConnectorFactory,
        PDFDocumentLoader,
        ProviderConfig,
        ProviderType,
    )
    from manage.vectorstores import (
        INDEX_BUSY,
        INDEX_CHANGED,
        INDEX_UNREADABLE,
        DocumentIndex,
        DocumentStamp,
        IndexBusy,
        IndexManifest,
        Mismatch,
        PlaceHold,
        VectorEngine,
        VectorStoreError,
        VectorStoreSettings,
        embedding_label,
        index_mismatch,
        open_index,
        probe_machine,
        recommend,
        select_engine,
    )
    from manage.vectorstores.qdrant_index import explicit_address
    RAG_AVAILABLE = True
except ImportError as e:
    RAG_AVAILABLE = False
    MISSING_LIBS_ERROR = str(e)


def _pdfs_to_read(documents_dir: str | Path, selected_files: Sequence[str] | None) -> list[Path]:
    """
    The PDFs a start reads, from the library's own list (``core.workspace.library_pdfs``: the files of its folder,
    as Settings shows them). A selection: each name the list holds, once, in the selection's order; a name it does
    not hold is left out, and never looked for in a subfolder (a file there of that name is another file), nor read
    as a path (a name holding a separator, ``..`` or a drive is no name of the list). No selection (None): every
    PDF the list holds. A PDF in a subfolder is never read.
    """
    names = library_pdfs(documents_dir)
    if selected_files is not None:
        held = set(names)
        names = [name for name in dict.fromkeys(selected_files) if name in held]
    return [Path(documents_dir, name) for name in names]


def _read_pdfs(loader: PDFDocumentLoader, paths: Iterable[Path]) -> tuple[list[Document], list[DocumentStamp]]:
    """
    The pages of these PDFs that hold text, and each PDF that gave some as it was when it was read (its name, size
    and date): the index is reused only for documents that are still those.

    A file's stamp is taken before the file is read: one replaced while it is read then differs from its stamp at
    the next start, and is read again. A file that can no longer be reached is left out, as one without text is.
    """
    pages: list[Document] = []
    read: list[DocumentStamp] = []
    for path in paths:
        stamp = DocumentStamp.of(path)
        found = loader.load_single_pdf(path) if stamp is not None else []
        if stamp is not None and found:
            pages.extend(found)
            read.append(stamp)
    return pages, read


def _rebuild_said(engine: str, existing: bool, renamed: bool, differs: Mismatch | None) -> str:
    """The step a start reports as it builds the index: for an index that exists, why it is not reused."""
    if not existing:  # none yet, an empty one, or "Reuse the existing index" turned off
        return f"Building the {engine} index..."
    if renamed:
        return "The index on the server was named after your account: rebuilding it under a new name..."
    if differs == Mismatch.UNFINISHED:
        return f"An earlier start left the {engine} index unfinished: rebuilding it..."
    if differs == Mismatch.EARLIER:
        return f"The {engine} index was built before each document's size and date were kept: rebuilding it once..."
    if differs == Mismatch.MISSING:
        return f"Nothing records what the {engine} index holds: rebuilding it..."
    if differs == Mismatch.ALTERED:
        return f"The {engine} index no longer holds the number of chunks its build stored: rebuilding it..."
    return f"The documents changed since the {engine} index was built: rebuilding it..."


def _reuse_or_build(
    index: DocumentIndex,
    hold: PlaceHold,
    texts: Sequence[Document],
    read: Sequence[DocumentStamp],
    *,
    engine: str,
    label: str,
    reuse: bool,
    cloud: bool,
    progress_callback: Callable[[int, str], None] | None,
) -> IndexManifest:
    """
    The index a start answers from, decided and then reused or built from ``texts`` while ``hold`` holds its place
    (refused otherwise, before anything is read or sent). Returns its manifest as the start leaves it, read before
    another start can take the place, and never None: read back, as the looks read it, or as this start found or
    wrote it if the read gives none. The engine answers from that index; each search refuses it once another start
    changes it, and the engine stops at its next look (``RAGManager.stop_if_index_changed``).
    """
    backend = index.backend
    if not hold.holds(backend.manifest_dir):
        raise ValueError("hold: a hold of this index's place, held until the index is decided and built")
    # the chunks the index holds now, counted only where a start may reuse it: None where it may not ("Reuse the
    # existing index" turned off) or where there is no index, and the start then builds
    held = index.count() if reuse and backend.exists() else None
    existing = bool(held)
    # an index an earlier version built on a server under the account's name, with the paths of the PDFs: never
    # reused, and its rebuild deletes it
    renamed = bool(getattr(backend, "named_after_account", False))
    # an index is reused only when it was built, to its end, from the documents of this start as they are now (their
    # names, sizes and dates), and still holds as many chunks as that build stored. Any other is rebuilt: a document
    # added, removed or replaced, another selection, an index that an earlier start left half-way (its chunks may be
    # those of a document set aside since), one built before the sizes and dates were kept, one emptied, cut or added
    # to since
    differs = index_mismatch(index.manifest, read, held=held)
    if existing and not renamed and differs is None:
        if progress_callback:
            progress_callback(60, f"Loading the existing {engine} index...")
        left = index.check_compatible(label)
    else:
        if progress_callback:
            progress_callback(60, _rebuild_said(engine, existing, renamed, differs))

        def _embedding_progress(done: int, total: int) -> None:
            if progress_callback:
                progress_callback(60 + int(30 * done / max(total, 1)), f"Embedding chunks {done}/{total}...")

        left = index.build(
            texts,
            embedding_label=label,
            documents=read,
            batch_size=8 if cloud else 16,  # cloud embedding APIs rate-limit bursts
            pause=0.5 if cloud else 0.0,
            progress=_embedding_progress,
            hold=hold,
        )
    return index.manifest or left


class RAGManager(TaxonomyMixin, DocumentsMixin, ComputedVarsMixin):
    """
    Main RAG Manager class that composes functionality from mixins.
    
    Core Methods (defined here):
        - __init__
        - is_available
        - listed_models
        - _clean_json_response
        - _analyze_global_context
        - initialize_system
        - update_adherence_score
        - _update_internal_state
    
    Taxonomy Methods (from TaxonomyMixin):
        - suggest_column_renaming
        - generate_variable_taxonomy
        - enrich_variable_taxonomy
        - refine_variable_taxonomy
    
    Document Methods (from DocumentsMixin):
        - get_available_documents
        - extract_custom_graph_from_doc
        - extract_merged_graph_from_docs
        - match_columns_to_graph
        - chat_with_specific_doc
    
    Computed Variable Methods (from ComputedVarsMixin):
        - suggest_computed_variables
        - suggest_computed_variables_with_validation
        - suggest_proxy_variable
        - suggest_alternative_formula
    """
    
    def __init__(
        self, documents_dir=None, api_key=None, provider=None, base_url=None, *, scope: UserScope | None = None
    ):
        # the user's workspace, passed by the session (ui.services.ai_engine): their document library, their vector
        # indexes and the account an index is named after; without one (tests, scripts), the shared folders
        self.scope = scope
        if documents_dir is None:
            documents_dir = str(scope.documents_dir()) if scope else "DOCUMENTS"
        self.documents_dir = documents_dir
        self.api_key = api_key
        # the server's provider (CMP_AI_PROVIDER, local Ollama by default) until an engine starts with another; it
        # sends nothing before then
        self.provider = provider or default_provider()
        self.base_url = base_url
        self.client = None
        self.llm = None
        # manage.vectorstores.DocumentIndex once initialised; it keeps the manifest its start left
        # (DocumentIndex.answers_for), which each search and the engine's own look compare with the manifest
        self.vector_store = None
        self.vector_engine: str | None = None  # "lancedb" | "qdrant"
        self.qdrant_url: str | None = None  # the Qdrant server the index is kept on (None: embedded, or LanceDB)
        self.qa_chain = None
        self.initialized = False
        self.global_context = "General Medical Domain"
        self.current_role = "Medical Researcher"
        self.adherence_score = 0.5
        
        # The concepts the chat model drew for the AI suggestions from the library's passages, by search term, mode,
        # adherence, columns and taxonomy setting: kept while one run of the engine lasts, and dropped at its stop
        # and at the next start (_drop_connections), so that the cache sends no chat model what an earlier run drew
        # from its documents, one of which may have been set aside since. What a page still shows of an earlier run
        # (Enrich's cards, the variable map) is the session's, and is sent only at a click of the user.
        self.concept_cache = {}
        
        # Variable Taxonomy: the one open on the Variable map, which opens it here (its formulas are the session's)
        self.variable_taxonomy = {}
        
        self.embedding_provider: str | None = None
        self.embedding_base_url: str | None = None
        # the models the engine runs: an Ollama model tagged "cloud" runs on ollama.com, a recipient of its own
        self.model_name: str | None = None
        self.embedding_model: str | None = None
        self.model_remote_host: str | None = None  # where the Ollama server runs the chat model, when elsewhere
        # The recipients the user confirmed may receive data, in this session (browser tab), as the exact set of one
        # box of Settings > AI engine > Data sharing: a provider confirmed as Claude's embedding provider is not
        # confirmed to answer on its own, which receives more (column summaries, descriptions, criteria)
        self.confirmed: set[frozenset[str]] = set()
        # the account each was confirmed by, for the line written when the session ends it
        self.confirmed_by: dict[frozenset[str], str] = {}
        # why a running engine was stopped (shown by Settings), until a start begins to rebuild one
        self.stop_reason: str | None = None

    @staticmethod
    def recipients_of(
        provider: str | None,
        base_url: str | None = None,
        embedding_provider: str | None = None,
        embedding_base_url: str | None = None,
        qdrant_url: str | None = None,
        *,
        model_name: str | None = None,
        embedding_model: str | None = None,
        model_remote_host: str | None = None,
    ) -> frozenset[str]:
        """
        The recipients of a configuration that need the confirmation: its cloud chat and embedding providers; an
        Ollama model that runs elsewhere through the Ollama server, a cloud model by its tag ("ollama@ollama.com") or by
        the server's answer (``model_remote_host``); an Ollama outside the private network ("ollama@<host>"), which
        receives every prompt also when its model runs elsewhere; and the Qdrant server there that keeps the index
        ("qdrant@<host>").
        """
        found = {
            recipient(provider, base_url, model_name, remote_host=model_remote_host),
            server_recipient(provider, base_url),
            recipient(embedding_provider, embedding_base_url or base_url, embedding_model),
            store_recipient(qdrant_url),
        }
        return frozenset(r for r in found if r)

    def recipients(self) -> frozenset[str]:
        """The recipients the engine sends data to: for answers, for embeddings, and the index's Qdrant server."""
        return self.recipients_of(
            self.provider,
            self.base_url,
            self.embedding_provider,
            self.embedding_base_url,
            self.qdrant_url,
            model_name=getattr(self, "model_name", None),
            embedding_model=getattr(self, "embedding_model", None),
            model_remote_host=getattr(self, "model_remote_host", None),
        )

    def uses_cloud(self) -> bool:
        """Whether data leaves this machine and the private network."""
        return bool(self.recipients())

    def _account(self, account: str | None) -> str:
        """The account a confirmation is recorded under: the signed-in name the page passes, else the workspace's."""
        found = account or (self.scope.username if self.scope is not None else None)
        return str(found or "unknown account")[:200]

    def confirm(self, *recipients: str, account: str | None = None, again: bool = False) -> None:
        """
        The user confirms that data may be sent to these recipients together (one box of Settings). The server log
        keeps a line for each confirmation: the account, the recipients and the time, never what is sent, so that an
        organisation asked whether study data went to a cloud provider on a given day, and by whom, has an answer
        (the confirmation itself lives in one browser tab). ``again``: the box was ticked earlier in the session, and
        its line written then (an engine manager rebuilt since).
        """
        if not recipients:
            return
        confirmed = frozenset(recipients)
        new = confirmed not in self.confirmed
        self.confirmed.add(confirmed)
        self.confirmed_by.setdefault(confirmed, self._account(account))
        if new and not again:
            _record("AI data sharing confirmed by the account %s for: %s", self._account(account), confirmed)

    def is_confirmed(self, recipients: frozenset[str]) -> bool:
        return not recipients or recipients in self.confirmed

    def has_confirmed(self, recipient: str) -> bool:
        """Whether a confirmation of this session names ``recipient``, alone or with others: Settings asks a cloud
        provider which models the server's key may use only then (a provider that is only preselected is asked
        nothing)."""
        return any(recipient in confirmed for confirmed in self.confirmed)

    @property
    def cloud_consent(self) -> bool:
        """Whether the user confirmed the recipients the engine sends data to."""
        return self.is_confirmed(self.recipients())

    def holds_connections(self) -> bool:
        """Whether a connection to a provider is still held (a running engine, or one stopped half-way)."""
        return any(
            getattr(self, name, None) is not None for name in ("llm", "qa_chain", "vector_store", "_output_helper")
        )

    def _drop_connections(self) -> None:
        self.initialized = False
        self.llm = None
        self.qa_chain = None
        self.vector_store = None  # it holds the embedding connection, which embeds every question
        self.client = None
        self._output_helper = None
        # what a chat model drew from this run's passages goes with it: every stop and every start runs this
        self.concept_cache = {}

    def stop(self, reason: str) -> None:
        """
        Stops the engine: its connections to the providers are dropped, so nothing more can be sent to them. The
        document index stays on disk, and the next initialisation reuses it.
        """
        self._drop_connections()
        self.stop_reason = reason

    @staticmethod
    def _off_list(
        provider: str | None, base_url: str | None, embedding_provider: str | None, embedding_base_url: str | None
    ) -> bool:
        """Whether an Ollama address the engine uses (its chat's, or the separate embeddings') is not one the server
        offers now; an engine given no address uses Ollama's default, which must be offered too."""
        # ollama_server's default (the connector's): its module imports httpx only to send, so this runs without the
        # "ai" extra too
        from manage.rag.providers.ollama_server import DEFAULT_HOST
        from manage.server_addresses import OLLAMA_ADDRESSES

        used = [base_url] if provider == OLLAMA else []
        if embedding_provider == OLLAMA and embedding_provider != provider:
            used.append(embedding_base_url)
        return any(not OLLAMA_ADDRESSES.offered(url or DEFAULT_HOST) for url in used)

    @staticmethod
    def _qdrant_off_list(url: str | None) -> bool:
        """Whether a Qdrant server (None: the embedded mode, in the workspace) is not one the server offers now."""
        from manage.server_addresses import QDRANT_ADDRESSES

        return bool(url) and not QDRANT_ADDRESSES.offered(url)

    def stop_if_address_withdrawn(self) -> bool:
        """
        An engine started on an Ollama address or a Qdrant server the server no longer offers (an administrator removed
        it) stops before anything more is sent there; returns whether it stopped. The session's pages call it once per
        run (ui.services).
        """
        if not self.holds_connections():
            return False
        if self._off_list(self.provider, self.base_url, self.embedding_provider, self.embedding_base_url):
            self.stop(f"its Ollama address was {ADDRESS_REMOVED}")
            return True
        if self._qdrant_off_list(getattr(self, "qdrant_url", None)):
            self.stop(f"its Qdrant server was {ADDRESS_REMOVED}")
            return True
        return False

    def stop_if_index_changed(self) -> bool:
        """
        An engine whose index a start in another tab or session has changed since this engine started (rebuilt,
        being rebuilt, or left half-way: one index per place and user) stops before it answers from it, and returns
        whether it stopped. What the index holds is then no longer what this engine was started on: each search
        refuses it meanwhile (``DocumentIndex.changed``, the same comparison). Read in the workspace, from the
        manifest that every start writes before it empties the index: no request is made. The session calls it
        before each page, and before it gives the engine to a dialog or a fragment (ui.services), as it calls
        ``stop_if_address_withdrawn``.

        A look that fails (never expected: a manifest that cannot be read is read as none) stops the engine too, for a
        reason of its own: its index is then not known to be the one it started on.
        """
        # (an engine kept in a session from before a reload of this code has no such method: ui.services skips it)
        index = self.vector_store
        if not self.initialized or index is None:
            return False
        try:
            changed = index.changed()
        except Exception as exc:
            logger.warning("The AI engine's index could not be looked at (%s): the engine stops", type(exc).__name__)
            self.stop(INDEX_UNREADABLE)
            return True
        if not changed:
            return False
        self.stop(INDEX_CHANGED)
        return True

    def withdraw_consent(self, *recipients: str, account: str | None = None) -> bool:
        """
        The user withdraws the confirmation of ``recipients`` (all of them when none is named): every confirmation
        that names one of them goes, and the server log keeps a line for each (the account, the recipients and the
        time). An engine that sends data to one of them stops at once: the confirmation used to be checked only when
        the engine started, so it kept answering. Returns whether it stopped.
        """
        withdrawn = set(recipients) if recipients else {r for confirmed in self.confirmed for r in confirmed}
        gone = sorted((c for c in self.confirmed if c & withdrawn), key=sorted)
        self.confirmed = {c for c in self.confirmed if not c & withdrawn}
        for confirmed in gone:
            self.confirmed_by.pop(confirmed, None)
            _record(
                "AI data sharing confirmation withdrawn by the account %s for: %s", self._account(account), confirmed
            )
        if self.holds_connections() and self.recipients() & withdrawn:
            self.stop("the data-sharing confirmation was withdrawn")
            return True
        return False

    def end_confirmations(self) -> None:
        """
        The session ends (a sign-out, or another user signed in to it): every confirmation it held ends with it,
        and the record keeps a line for each, under the account that gave it. Without it the record said when a
        confirmation began and not when it ended. A closed tab or a server stopped writes nothing: a confirmation
        is read as held until a withdrawal, a sign-out or the end of that session, at the latest.
        """
        for confirmed in sorted(self.confirmed, key=sorted):
            account = self.confirmed_by.get(confirmed) or self._account(None)
            _record("AI data sharing confirmation of the account %s ended with the session for: %s", account, confirmed)
        self.confirmed = set()
        self.confirmed_by = {}

    def is_available(self):
        """Check if RAG dependencies are available."""
        return RAG_AVAILABLE

    def listed_models(self, provider: str, api_key: str | None = None) -> list[str] | None:
        """
        The chat models ``provider`` itself lists for a key, in its order, or None when it was not asked or gave no
        list: Settings offers them in place of the declared models (manage.rag.providers.offered_models). The key is
        ``api_key`` (the one typed in Settings for that provider), else the server's: it goes to the provider's own
        address, never to an engine's (the Ollama address of an earlier engine received a key typed for a cloud
        provider), and nothing of the data goes with it. The caller names both: the engine's own provider and key may
        be another's, and what Settings keeps for a key is then what was asked with that key.
        """
        try:
            cfg = ProviderConfig(provider=ProviderType(provider.lower()), api_key=api_key or _env_api_key(provider))
            listed = ConnectorFactory.get_llm_connector(cfg, for_models=True).listed_models()
        except Exception:
            return None
        return list(listed) if listed else None


    def _clean_json_response(self, text):
        """
        Clean JSON output from LLM using robust parsing utilities.
        
        This method is a wrapper around llm_utils.clean_json_response
        for backward compatibility with existing code.
        """
        return clean_json_response(text)
    
    def _parse_json_safe(self, text, default=None):
        """
        Safely parse JSON with multiple fallback strategies.
        
        Uses llm_utils.parse_json_safe for robust parsing with:
        - Automatic JSON extraction from markdown
        - Trailing comma removal
        - Bracket balancing
        - AST literal_eval fallback
        """
        return parse_json_safe(text, default)
    
    def _get_structured_output_helper(self):
        """Get a StructuredOutputHelper instance for schema-validated LLM calls."""
        if not hasattr(self, '_output_helper') or self._output_helper is None:
            if hasattr(self, 'llm'):
                self._output_helper = StructuredOutputHelper(self.llm, max_retries=2)
            else:
                return None
        return self._output_helper

    def _analyze_global_context(self, texts, dataset_columns=None):
        """Analyzes a sample of the documents and dataset columns to determine the global context."""
        if not texts or not hasattr(self, 'llm'):
            return {
                "domain": "General Medical", 
                "context_description": "General medical context.", 
                "roles": {
                    "strict": "Document Analyst",
                    "balanced": "Medical Researcher",
                    "creative": "Medical Consultant"
                }
            }
        
        sample_text = "\n\n".join([t.page_content for t in texts[:3]])
        
        columns_context = ""
        if dataset_columns:
            columns_str = ", ".join(dataset_columns[:50]) 
            columns_context = f"\nDataset Variables Sample: [{columns_str}]"

        columns_suffix = " and the provided dataset variable names" if dataset_columns else ""
        prompt = context_analysis(
            sample_text=sample_text[:4000],
            columns_context=columns_context,
            columns_suffix=columns_suffix
        )
        
        try:
            response = self.llm.invoke(prompt)
            if failure := provider_error(response.content):
                raise ProviderError(failure)
            content = self._clean_json_response(response.content)
            return json.loads(content)
        except ProviderError:
            raise
        except Exception:
            return {
                "domain": "General Medical", 
                "context_description": "General medical context.", 
                "roles": {
                    "strict": "Document Analyst",
                    "balanced": "Medical Researcher",
                    "creative": "Medical Consultant"
                }
            }

    def _read_library(
        self, selected_files: Sequence[str] | None, progress_callback: Callable[[int, str], None] | None
    ) -> tuple[list[Document], list[DocumentStamp]] | str:
        """
        The pages a start indexes, and each document that gave text as it was when it was read (what the index is
        built from, and reused for); or why the start stops, a sentence for the page. The selection alone, whatever it
        holds; without one, every PDF of the library's folder.
        """
        if progress_callback:
            progress_callback(10, "Loading documents...")
        if not os.path.exists(self.documents_dir):
            os.makedirs(self.documents_dir)
            return f"Documents directory '{self.documents_dir}' created. Please add PDF files."
        loader = PDFDocumentLoader(self.documents_dir)
        documents, read = _read_pdfs(loader, _pdfs_to_read(self.documents_dir, selected_files))
        if documents:
            return documents, read
        if selected_files is not None:  # none of them was found, or none holds text (a scan of its pages)
            return (
                "No text could be read from the selected documents: under Document library, select or add a PDF "
                "that holds text, then Initialise / reindex."
            )
        return (
            "Your document library holds no PDF with text: add one under Document library > Add literature (PDF), "
            "then Initialise / reindex."
        )

    def initialize_system(
        self,
        model_name=None,
        adherence_score=0.5,
        temperature=0.3,
        dataset_columns=None,
        use_existing_db=False,
        progress_callback=None,
        selected_files=None,
        embedding_model=None,
        provider=None,
        base_url=None,
        vector_engine=None,
        qdrant_url=None,
        qdrant_api_key=None,
        embedding_provider=None,
        embedding_api_key=None,
        embedding_base_url=None,
        account=None,
    ):
        """Initialize the RAG system with documents, embeddings, the vector database and the LLM.

        ``embedding_provider`` embeds the documents when it differs from the answering ``provider``; Claude
        (``anthropic``) has no embedding API and uses local Ollama unless another provider is given.

        ``vector_engine`` is "lancedb" or "qdrant" (None: the server default ``CMP_VECTOR_STORE``, else
        the engine recommended for this machine); ``qdrant_url`` selects a Qdrant server instead of
        the embedded mode (default ``CMP_QDRANT_URL``).

        Without a ``provider``, the engine's own (the server's ``CMP_AI_PROVIDER``, local Ollama by default); without
        a model, the first its provider declares. An engine whose recipients need the confirmation writes a line in
        the record as it starts (``account``: the signed-in name, else the workspace's): a confirmation is a
        permission, and the line of the start says that data could then be sent.

        ``selected_files`` names the PDFs of the library that this start indexes: only these are read, split and
        embedded, each from the library's folder itself. ``None`` is no selection: every PDF of the library's folder
        is indexed, as Settings lists them (a PDF in a subfolder never is). A selection that names no document starts
        nothing, and leaves the engine that runs as it is.
        """
        if not self.is_available():
            return False, f"Missing dependencies: {MISSING_LIBS_ERROR}. Please install required packages."
        # a selection that names no document is a choice, never "the whole library" (which None alone means): it
        # starts nothing, said before any server is asked and before the engine that runs is touched
        if selected_files is not None and not selected_files:
            return False, (
                "No document is selected: select at least one under Document library > Documents to index, then "
                "Initialise / reindex."
            )

        provider_clean = (provider or self.provider).lower()
        effective_key = self.api_key or _env_api_key(provider_clean)
        embed_provider = (
            embedding_provider or (embedding_providers()[0] if _chat_only(provider_clean) else provider_clean)
        ).lower()
        if _chat_only(embed_provider):
            return False, f"{embed_provider.capitalize()} has no embedding API: choose another embedding provider."
        separate_embeddings = embed_provider != provider_clean
        # the declared defaults, as the factory takes them: the index is named after the embedding model, so it is
        # known here
        try:
            chat_default, embedding_default = default_models(
                provider_clean, embed_provider if separate_embeddings else None
            )
        except LookupError:  # a provider this version does not offer: the factory refuses it with the valid names
            chat_default = embedding_default = None
        model_name = model_name or chat_default
        embedding_model = embedding_model or embedding_default
        embed_key = embedding_api_key or (_env_api_key(embed_provider) if separate_embeddings else effective_key)
        # every recipient outside this machine and the private network needs the confirmation, as the exact set of
        # one box: the embedding provider receives the documents and every search text (an allow-list of local
        # providers: an unknown provider needs it too, and so does an Ollama outside the private network)
        own_embedding_url = embedding_base_url if separate_embeddings else None
        # the vector database is chosen first: a Qdrant server keeps the text of every indexed PDF and receives the
        # vector of every search, so the one chosen is a recipient too (the recommendation depends on a server being
        # configured, not on the library's size: no document is read for it)
        from utils.data_paths import get_vectors_dir

        scope = self.scope
        base_dir = scope.vectors_dir() if scope else Path(get_vectors_dir())  # per-user indexes
        store_settings = VectorStoreSettings.from_env()
        server = store_settings.server_for(qdrant_url)  # "": embedded; None asked: the server's setting
        advice = recommend(probe_machine(base_dir), chunks=0, qdrant_server=bool(server))
        chosen = select_engine(session=vector_engine, settings=store_settings, advice=advice)
        for warning in chosen.warnings:
            logger.warning("%s", warning)
        if chosen.chosen is None:
            reasons = "; ".join(f"{name}: {found.reason}" for name, found in chosen.alternatives)
            return False, f"No vector database can be used here ({reasons}). Install them with uv sync --extra ai."
        engine = chosen.chosen
        # the server's key goes to its own address only, never to one a user typed; an address written without a
        # scheme is the one the client reads (https with a key)
        store_key = qdrant_api_key or store_settings.key_for(server)
        store_url = explicit_address(server, store_key) if engine == VectorEngine.QDRANT else None
        # only an Ollama address the server offers is asked anything (manage.server_addresses): Settings offers no
        # other, and a value forged around it stops here
        if self._off_list(provider_clean, base_url, embed_provider, own_embedding_url):
            return False, (
                "This Ollama address is not in CohortStudio's list: choose one in Settings > AI engine, or ask a "
                "CohortStudio administrator to add it."
            )
        if self._qdrant_off_list(store_url):
            return False, (
                "This Qdrant server is not in CohortStudio's list: choose one in the Vector database card, or ask "
                "a CohortStudio administrator to add it."
            )
        # an Ollama server says which of its models it runs elsewhere (a copy of a cloud model reads local by name)
        remote = None
        if provider_clean == OLLAMA:
            from manage.rag.providers.ollama_server import NoAnswer, runs_at

            try:  # a silence is never read as "it runs here"
                remote = runs_at(base_url, model_name)
            except NoAnswer:
                return False, (
                    f"The Ollama server did not say where it runs {model_name}: check that it runs and holds this "
                    "model, then start the engine again."
                )
        needed = self.recipients_of(
            provider_clean,
            base_url,
            embed_provider,
            own_embedding_url,
            store_url,
            model_name=model_name,
            embedding_model=embedding_model,
            model_remote_host=remote,
        )
        if not self.is_confirmed(needed):
            names = " and ".join(provider_label(r) for r in sorted(needed))
            return False, (
                f"These recipients need your explicit confirmation that data may leave this server ({names}). "
                "Confirm the data-sharing notice in Settings > AI engine first."
            )
        if provider_clean in cloud_providers() and not effective_key:
            return False, f"{provider_clean.capitalize()} API Key is required."
        if separate_embeddings and embed_provider in cloud_providers() and not embed_key:
            return False, f"{embed_provider.capitalize()} API Key is required for the embeddings."
        # the index's place, opened without a request (no connection is made, no file of the index is read)
        try:
            backend = open_index(
                engine,
                base_dir=base_dir,
                username=scope.username if scope else None,
                qdrant_url=store_url,
                qdrant_api_key=store_key,
            )
        except VectorStoreError as e:
            return False, redact_secrets(str(e))
        except Exception as e:  # a provider's error can quote the key it refused
            return False, redact_secrets(f"Vector database error ({engine}): {e}")
        succeeded = False
        # one start of a place at a time, from its first look at the place to the end of its build: a start of a
        # place that another start holds is refused here, before it touches anything, the engine that runs included
        try:
            hold = PlaceHold(backend.manifest_dir)
        except IndexBusy:
            return False, INDEX_BUSY
        # nothing between the hold and its `with`: a line that raised there would keep the place held until the
        # server restarts
        try:
            # the place is let go however the start ends, a failure or Streamlit stopping the run included; the
            # chat model's first answer (the global context, below) is waited for after it
            with hold:
                # The engine is rebuilt from here. The previous connections go first, and a failure or an
                # interruption keeps none (Streamlit's rerun is a BaseException): connections are held only by an
                # engine that runs, under the providers it was started with, so a withdrawn confirmation always finds
                # and stops them. Why an earlier engine was stopped goes with it: a start that fails from here leaves
                # an engine that is off for the reason that start gives, not for the older one (a refusal, above,
                # changes nothing).
                self._drop_connections()
                self.stop_reason = None
                self.provider, self.base_url, self.embedding_provider = provider_clean, base_url, embed_provider
                self.embedding_base_url = own_embedding_url
                self.model_name, self.embedding_model = model_name, embedding_model
                self.model_remote_host = remote
                self.qdrant_url = store_url

                # 1. Load Documents using native PDFDocumentLoader
                found = self._read_library(selected_files, progress_callback)
                if isinstance(found, str):
                    return False, found
                documents, read = found

                # 2. Split Text
                if progress_callback: progress_callback(30, "Splitting text...")
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                texts = text_splitter.split_documents(documents)

                # 3. Create Connectors (Embeddings & LLM)
                if progress_callback: progress_callback(50, "Initializing connectors & embeddings...")
                if needed:  # from here, data may be sent to them: the documents to embed, then the chat
                    _record(
                        "AI engine starting for the account %s; data may be sent to: %s",
                        self._account(account),
                        needed,
                    )
                self.llm, embeddings = ConnectorFactory.create_connectors(
                    provider=provider_clean,
                    model_name=model_name,
                    embedding_model=embedding_model,
                    api_key=effective_key,
                    base_url=base_url,
                    temperature=temperature,
                    embedding_provider=embed_provider if separate_embeddings else None,
                    embedding_api_key=embed_key if separate_embeddings else None,
                    embedding_base_url=embedding_base_url if separate_embeddings else None,
                )

                # 4. Vector database (engine-agnostic: manage.vectorstores), chosen and opened above
                index = DocumentIndex(backend, embeddings)
                try:
                    started_on = _reuse_or_build(
                        index,
                        hold,
                        texts,
                        read,
                        engine=engine,
                        label=embedding_label(embed_provider, embedding_model),
                        reuse=use_existing_db,
                        cloud=embed_provider in cloud_providers(),
                        progress_callback=progress_callback,
                    )
                except VectorStoreError as e:
                    return False, redact_secrets(str(e))
                except Exception as e:  # a provider's error can quote the key it refused
                    return False, redact_secrets(f"Vector database error ({engine}): {e}")
            index.answers_for = started_on
            self.vector_store = index
            self.vector_engine = engine

            # 4. Analyze Global Context
            if progress_callback: progress_callback(95, "Setting up LLM chains...")
            try:
                self.global_context = self._analyze_global_context(texts, dataset_columns)
            except ProviderError as e:  # the documents are indexed, but the chat model cannot answer
                return False, f"The chat model {model_name} did not answer: {e}"

            # 5. Initialize Roles and QA Chain
            self._update_internal_state(adherence_score)

            message = (
                f"RAG System Initialized Successfully ({provider_clean.upper()}, {engine} index). "
                f"Processed {len(documents)} pages and {len(texts)} chunks; the index holds {started_on.chunks} chunks."
            )
            self.initialized = True
            self.stop_reason = None
            succeeded = True
            return True, message

        except Exception as e:
            return False, redact_secrets(f"Error initializing RAG: {e!s}")
        finally:
            if not succeeded:
                self._drop_connections()


    def update_adherence_score(self, adherence_score):
        """Updates the adherence score and rebuilds the chain without full re-initialization."""
        if not self.initialized or not self.vector_store or not hasattr(self, 'llm'):
            return False, "RAG system not fully initialized."
        
        try:
            self._update_internal_state(adherence_score)
            return True, "Adherence score updated."
        except Exception as e:
            return False, f"Error updating adherence score: {e!s}"

    def _update_internal_state(self, adherence_score):
        """Updates internal state using the Modern LangChain 0.3 Architecture."""
        self.adherence_score = adherence_score
        roles = self.global_context.get('roles', {})
        
        if adherence_score >= 0.7:
            self.current_role = roles.get('strict', 'Document Analyst')
            guidance = (
                f"**Constraint:** HIGH ADHERENCE (Score: {adherence_score}).\n"
                "- You must strictly stick to the provided documents.\n"
                "- Do NOT use outside knowledge.\n"
                "- If the answer is not in the context, state it clearly."
            )
        elif adherence_score <= 0.3:
            self.current_role = roles.get('creative', 'Medical Consultant')
            guidance = (
                f"**Constraint:** LOW ADHERENCE (Score: {adherence_score}).\n"
                "- Use the documents as context, but prioritize your general medical knowledge.\n"
                "- Feel free to suggest standard variables or formulas."
            )
        else:
            self.current_role = roles.get('balanced', 'Medical Researcher')
            guidance = (
                f"**Constraint:** BALANCED ADHERENCE (Score: {adherence_score}).\n"
                "- Use the documents as the primary source of truth.\n"
                "- Use general knowledge to fill gaps, but do not contradict documents."
            )
        
        self.adherence_guidance = guidance

        system_prompt = f"""
        **Global Context:**
        Domain: {self.global_context.get('domain', 'General')}
        Description: {self.global_context.get('context_description', '')}

        **Role:**
        Act as a {self.current_role}.

        **Adherence Instructions:**
        {guidance}

        **Context:**
        {{context}}
        """

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])

        retriever = self.vector_store.as_retriever(
            search_type="mmr", 
            search_kwargs={"k": 8, "fetch_k": 20}
        )

        self.qa_chain = (
            {
                "context": (lambda x: x["input"]) | retriever | _passages,
                "input": lambda x: x["input"]
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

    # =========================================================================
    # ENRICHMENT METHODS (Special handling - needs access to multiple mixins)
    # =========================================================================
    
    def enrich_variable_taxonomy(self, current_taxonomy, columns_info, distance=1, progress_callback=None):
        """
        Enriches an existing taxonomy using 'Wise Enrichment' strategy (Formula-centric).
        Returns (new_candidates, new_formulas, error) where new_candidates is a dict of proposed variables.
        Does NOT merge automatically.

        Afterwards ``library_searched`` says whether the document library was searched for the formulas: False
        when its search raised, and the chat model drew the candidates without passages; None before any search.
        """
        self.library_searched = None
        if not self.initialized:
            return {}, {}, "RAG system not initialized."

        # Build variable context
        vars_desc_list = []
        for k, v in current_taxonomy.items():
            desc = f"{k}: {v.get('standard_name', '')} - {v.get('description', '')[:100]}"
            vars_desc_list.append(desc)
        vars_desc = "\n".join(vars_desc_list[:50])
        
        if progress_callback: progress_callback(10, "Retrieving formula context...")
        
        # a search that raises gives the chat model no passage, and the page says so with the candidates
        context_text = self._library_passages(
            "medical formulas clinical scores calculations", "Enrich Taxonomy"
        ) or ""
        
        prompt = wise_enrichment(
            level=distance,
            rag_context=context_text[:3000],
            vars_context=vars_desc,
            adherence_instruction=self.adherence_guidance,
        )
        
        if progress_callback: progress_callback(50, "Generating enrichment suggestions...")
        
        try:
            response = self.llm.invoke(prompt)
            cleaned = self._clean_json_response(response.content)
            data = json.loads(cleaned)
            
            new_candidates = data.get("new_variables") or data.get("variables", {})
            new_formulas = data.get("new_formulas") or data.get("formulas", {})
            
            # Set node types
            for v in new_candidates.values():
                v['node_type'] = v.get('node_type', 'Derived-Internal')
                v['role'] = v.get('node_type', 'derived-internal').lower()
            
            return new_candidates, new_formulas, None
            
        except Exception as e:
            return {}, {}, str(e)

    def refine_variable_taxonomy(self, current_taxonomy, feedback_dict, columns_info):
        """
        Refines specific variables in the taxonomy based on user feedback.
        Returns (taxonomy, error). The refined taxonomy is another one, which the page opens once the request has
        answered; the one that is open stays as it is, also when the request is interrupted or fails.
        """
        if not self.initialized:
            return current_taxonomy, "RAG system not initialized."
            
        updated_taxonomy = copy.deepcopy(current_taxonomy)
        variables_to_refine = [v for v in feedback_dict.keys() if v in updated_taxonomy]
        
        if not variables_to_refine:
            return updated_taxonomy, "No valid variables to refine."
            
        refinement_context = []
        for var in variables_to_refine:
            current_data = updated_taxonomy[var]
            feedback = feedback_dict[var]
            
            col_info = next((c for c in columns_info if c['name'] == var), {})
            # only what the data-sharing notice lists: percentiles and frequent values, never the extremes
            top_values = frequent_values(col_info.get('top_values', {}))
            stats = safe_stats(col_info.get('stats', {}))

            context_str = f"""
            Variable: {var}
            Current Taxonomy: {json.dumps(taxonomy_for_prompt({var: current_data})[var])}
            Data Stats: {json.dumps(stats)}
            Top Values: {json.dumps(top_values)}
            USER FEEDBACK: "{feedback}"
            """
            refinement_context.append(context_str)
            
        context_block = "\n---\n".join(refinement_context)
        
        prompt = refine_taxonomy(context_block=context_block)
        
        try:
            response = self.llm.invoke(prompt)
            cleaned_response = self._clean_json_response(response.content)
            try:
                refinements = json.loads(cleaned_response)
            except json.JSONDecodeError as e:
                return updated_taxonomy, f"JSON Error in refinement: {e!s}"
            
            for var, new_data in refinements.items():
                if var in updated_taxonomy:
                    updated_taxonomy[var].update(new_data)
                    
            updated_taxonomy = self._merge_stats(updated_taxonomy, columns_info)
            return updated_taxonomy, None
            
        except Exception as e:
            return updated_taxonomy, f"Refinement Error: {e!s}"

    def suggest_anomaly_criteria(self, description, columns, sample_data=None, mode="anomaly"):
        """
        Suggests plausibility rules or inclusion criteria based on natural language description.
        Returns a list of criteria dictionaries.
        """
        if not self.initialized:
            return [], "RAG system not initialized."
            
        columns_info = ", ".join(columns)
        
        # What the model is told about the data: a summary of each column and date-format hints worked out here,
        # never a row (manage.ai_payload; the data-sharing notice of Settings lists it)
        sample_str = ""
        if sample_data is not None:
            try:
                # If it's a dataframe
                if hasattr(sample_data, "to_markdown"):
                    sample_str = "Column summaries:\n" + json.dumps(column_profile(sample_data), default=str)

                    # SMART DATE INFERENCE (on this server: only the hints are sent)
                    # Iterate columns to find date-like strings and guess format
                    date_hints = []
                    for col in sample_data.columns:
                        if sample_data[col].dtype == 'object':
                            # check first non-null
                            head_vals = sample_data[col].dropna().head(5).astype(str).tolist()
                            if not head_vals: continue
                            
                            # Check for DD/MM/YYYY pattern
                            # If we see day > 12 at start, it's definitely DD/MM
                            is_dmy = any(re.match(r'(1[3-9]|2[0-9]|3[01])[-/]\d{2}[-/]\d{4}', v) for v in head_vals)
                            
                            if is_dmy:
                                date_hints.append(f"Column '{col}' appears to be DD/MM/YYYY. Use format='%d/%m/%Y'.")
                            else:
                                # Check generic date
                                try:
                                    pd.to_datetime(head_vals, dayfirst=True)
                                    # If no error and looks like a date, suggest dayfirst=True just in case
                                    if any(re.match(r'\d{2}[-/]\d{2}[-/]\d{4}', v) for v in head_vals):
                                         date_hints.append(f"Column '{col}' might be Day-First. Use dayfirst=True.")
                                except Exception:
                                    pass  # not a date: no hint for this column
                    
                    if date_hints:
                        sample_str += "\n\nDate Parsing Hints:\n" + "\n".join(date_hints)
                        
            except Exception:
                sample_str = ""  # no summary rather than raw values

        prompt = anomaly_criteria_prompt(description, columns_info, sample_str, mode)
        
        try:
            response = self.llm.invoke(prompt)
            cleaned = self._clean_json_response(response.content)
            data = json.loads(cleaned)
            criteria_list = data.get("criteria", [])

            # Enhanced validation: Check for missing variables
            # Simple heuristic: Look for strings inside brackets ['...'] as potential column names
            for item in criteria_list:
                expr = item.get("expression", "")
                
                # Regex to find df['ColName'] or df["ColName"]
                found_cols = re.findall(r"df\[['\"](.*?)['\"]\]", expr)
                
                # Check for missing variables
                missing = [col for col in found_cols if col not in columns]
                
                # AUTO-CORRECTION ATTEMPT using fuzzy matching
                if missing:
                    still_missing = []
                    for m_col in missing:
                        # Find best match in existing columns
                        best_match, score, _ = process.extractOne(m_col, columns)
                        
                        # Threshold for auto-correction (e.g., 90% similarity)
                        if score >= 88:
                            # Auto-replace in expression
                            # Use regex substitutoin to avoid partial matches on other vars
                            # e.g. replacing 'Age' in 'Age_Group' -> risky, but here we replace explicit quoted string
                            # Simpler: string replace with quotes
                            expr = expr.replace(f"'{m_col}'", f"'{best_match}'").replace(f'"{m_col}"', f'"{best_match}"')
                            
                            # Add a note explaining the correction
                            if "explanation" in item:
                                item["explanation"] += f" (Auto-corrected '{m_col}' to '{best_match}')"
                        else:
                            still_missing.append(m_col)
                    
                    # Update expression in item
                    item["expression"] = expr
                    
                    # Only report variables that couldn't be auto-corrected
                    if still_missing:
                        item["missing_variables"] = still_missing
            
            return criteria_list, None
        except Exception as e:
            return [], str(e)
