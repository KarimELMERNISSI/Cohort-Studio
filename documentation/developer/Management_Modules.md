# Backend Management Logic

## __main__.py

_``python -m manage.replay``: the command line of a study package.

- ``inspect PACKAGE`` says what a received package holds, without replaying it (:mod:`manage.replay.inspection`):
  its hash before any password, its files, and with its password what its index says of it.

- ``verify`` (the replay of a package against what it recorded) comes with the package's own replay.

Each command names its arguments here and its module in ``_COMMANDS``; the module is imported when the command runs,
so that reading a package's hash loads nothing a replay needs (the engine, numpy, pandas, pydantic, Streamlit, a
setting or ``.env``): a recipient checks a hash on a computer where only this command has run. What every command
shares is :mod:`manage.replay.commandline`: a command that was not understood exits 64 (not argparse's 2, which a
reader gives a file it did not read), and nothing typed is written back._

**Imports**:
`__future__.annotations`, `argparse`, `importlib`, `json`, `sys`, `collections.abc.Callable`, `typing.TextIO`, `manage.replay.commandline.EXIT_FAILED`, `manage.replay.commandline.EXIT_STOPPED`, `manage.replay.commandline.PROGRAM`, `manage.replay.commandline.Parser`, `manage.replay.commandline.at_a_terminal`, `manage.replay.commandline.wrapped`

### def `_inspect_arguments` (__main__.py)

- **Arguments**: `parser: argparse.ArgumentParser`

- **Returns**: `None`

No description available.

### def `_lists_its_options` (__main__.py)

- **Arguments**: `name: str`

- **Returns**: `str`

No description available.

### def `parser` (__main__.py)

- **Arguments**: ``

- **Returns**: `argparse.ArgumentParser`

No description available.

### def `_as_a_command` (__main__.py)

- **Arguments**: `command: str`

- **Returns**: `None`

What the process is given when it is the command itself, not a call from a test or another program: streams
that write any character on any console, and its log. A command that writes one has it configured here (no
record then holds an exception's text: ``utils.logging_config``), so that no command can forget to; one that
writes none has the process's logging turned off, so that no library's line comes among its report.

### def `main` (__main__.py)

- **Arguments**: `argv: ComplexType`

- **Returns**: `int`

The command's exit code (see :mod:`manage.replay.inspection`); a command that was not understood exits
through ``SystemExit(64)``, as ``--help`` does through ``SystemExit(0)``.

---

## ai_payload.py

_What the AI features may send about a dataset to a cloud provider: a summary of each column, never a row.

The column renaming, the variable taxonomy, the unit hints of Enrich and the suggested criteria of Validate all
describe the columns with :func:`column_profile`, and the data-sharing notice of Settings lists exactly this:
- numeric columns: the 5th, 25th, 50th, 75th and 95th percentiles, rounded to two significant digits of the largest
  (enough to tell a unit); never the minimum or the maximum, which can single out one participant. On visits, a percentile can be one
  person's value: a birth date written as a number (19620115) is read as a date, and a number named as a date (``dob``,
  ``date_of_death``) keeps its name and type only;

- other columns: their most frequent values with their counts, only values shared by at least ``MIN_COUNT`` rows;

- date columns: the first and the last year.

Statistics that reach a prompt by another way (a variable taxonomy imported from a file, edited, or built before
this rule) pass through allow-lists: :func:`safe_stats` keeps the percentiles only, and :func:`taxonomy_for_prompt`
drops the keys of a taxonomy that hold values of the data. A request about some columns, which reads the taxonomy to
understand their names, takes from it only what says what they are (:func:`meaning_of`).

The module also names the recipients of the data (:func:`recipient`, :func:`store_recipient`, :func:`provider_label`):
the cloud providers, and an Ollama or a Qdrant server outside this machine and the private network, which need the
user's confirmation._

**Imports**:
`__future__.annotations`, `logging`, `math`, `os`, `re`, `collections.abc.Iterable`, `collections.abc.Mapping`, `typing.Any`, `pandas`, `core.workspace.file_name_of`, `enrich.recode.free_text`, `enrich.recode.level_counts`, `manage.rag.providers.AI_PROVIDERS`, `manage.rag.providers.declared`, `manage.server_addresses.host_of`, `manage.server_addresses.on_this_machine`, `manage.server_addresses.outside_private_network`

### def `_frequent_values` (ai_payload.py)

- **Arguments**: `series: pd.Series`

- **Returns**: `dict[ComplexType]`

The most frequent values, each held by MIN_COUNT rows or more; none for a column read as free text or as an
identifier (names, codes or dates on visits), as Data > Clean reads it (enrich.recode.free_text): the summary then
keeps the column's name and type only.

### def `_rounded` (ai_payload.py)

- **Arguments**: `stats: Mapping[ComplexType]`

- **Returns**: `dict[ComplexType]`

A column's percentiles rounded to one step, two significant digits of the largest (100.3, 131.6 and 162.1 give 100,
130 and 160): its scale and unit, never a value of one row, which on visits a percentile can be (one person's rows
sit side by side once sorted). One step for all, so that a number near 0 keeps no more digits than the others: in
days since 1960, -10,412 and -140 give -10,000 and 0, not a birth date in 1959.

### def `_named_as_date` (ai_payload.py)

- **Arguments**: `name: object`

- **Returns**: `bool`

Whether a column's name says that it holds dates: one of its words (split at ``_``, spaces, digits and
capitals) is in DATE_WORDS.

### def `_written_dates` (ai_payload.py)

- **Arguments**: `series: pd.Series`

- **Returns**: `ComplexType`

The values of a numeric column read as dates when each is a whole number written yyyymmdd (19620115) that is a
date of the calendar; None otherwise.

### def `column_profile` (ai_payload.py)

- **Arguments**: `df: pd.DataFrame, columns: ComplexType`

- **Returns**: `list[dict[ComplexType]]`

One summary per column (``name``, ``type`` and ``stats``, ``top_values`` or ``range``). ``date_columns`` are read
as dates even when they hold text (only their years are sent); so is a number written yyyymmdd. A number named as a
date (:data:`DATE_WORDS`) keeps its name and type only. Percentiles are rounded to two significant digits of the
largest (:func:`_rounded`).

### def `_two_digits` (ai_payload.py)

- **Arguments**: `value: float`

- **Returns**: `str`

A value to two significant digits, written plainly (120, 0.95, 2,500): enough to tell a unit.

### def `typical_ranges` (ai_payload.py)

- **Arguments**: `df: pd.DataFrame, columns: ComplexType`

- **Returns**: `dict[ComplexType]`

The typical values of each number column, from the summary of :func:`column_profile` (its 5th, 50th and 95th
percentiles, never the minimum or the maximum, and none for a column of fewer than 21 values), to two
significant digits: "52 to 98 (median 75)", a clue to the column's unit. ``date_columns`` (a date kept as a
number) give none.

### def `column_kinds` (ai_payload.py)

- **Arguments**: `df: pd.DataFrame, columns: Iterable[str]`

- **Returns**: `dict[ComplexType]`

How each column is stored, for a prompt that writes formulas on them: ``number``, ``text``, ``date`` or
``yes/no``. ``date_columns`` are dates even when they hold text (formulas compute with them: a subtraction gives
days). Like the column names, it sends no value: a model told that a column holds text compares it with text, not
with a number.

### def `safe_stats` (ai_payload.py)

- **Arguments**: `stats: Any`

- **Returns**: `dict[ComplexType]`

What a prompt may carry of a variable's statistics: the percentiles of :func:`column_profile`, nothing else (an
allow-list), rounded as it rounds them. The minimum, maximum, mean, "0%" or "100%" of an
imported or edited map are dropped, and so is a percentile that is not a number; a map built before percentiles
were rounded is rounded here.

### def `frequent_values` (ai_payload.py)

- **Arguments**: `values: Any`

- **Returns**: `dict[ComplexType]`

The values of :func:`column_profile` that may be sent: each shared by at least ``MIN_COUNT`` rows.

### def `taxonomy_for_prompt` (ai_payload.py)

- **Arguments**: `taxonomy: Mapping[ComplexType]`

- **Returns**: `dict[ComplexType]`

A variable taxonomy as a prompt may carry it (allow-lists): the keys that describe each variable
(``DESCRIPTIVE_KEYS``) and the percentiles of its statistics. An entry that is not a mapping is left out. The
user's map itself is unchanged.

### def `meaning_of` (ai_payload.py)

- **Arguments**: `columns: Iterable[str], taxonomy: ComplexType`

- **Returns**: `dict[ComplexType]`

What a variable taxonomy says of ``columns``, for a request that reads it to understand their names: the keys that
say what each one is (``MEANING_KEYS``). Nothing else of it, neither statistics nor another variable's entry: a
taxonomy belongs to no dataset, so the one that is open can be another study's.

### def `document_name` (ai_payload.py)

- **Arguments**: `metadata: ComplexType`

- **Returns**: `str`

The document a passage comes from, as a prompt names it: the file's name, never its path on the server, which
names the user's account and the server's folders. Both separators are read: an index can move between systems.

### def `cloud_model` (ai_payload.py)

- **Arguments**: `model: ComplexType`

- **Returns**: `bool`

An Ollama model that runs on ollama.com through the local server (Ollama 0.12 and later), as its tag says
("gpt-oss:120b-cloud", "glm-4.6:cloud"), on the whole name. A copy under another name, or a model built on one,
says so only through the server (manage.rag.providers.ollama_server.remote_host).

### def `category_values` (ai_payload.py)

- **Arguments**: `counts: Mapping[ComplexType], provider: ComplexType, base_url: ComplexType, model: ComplexType`

- **Returns**: `tuple[ComplexType]`

The values of a categorical variable that may be sent to the AI engine for it to propose which are one category
(Data > Clean): every value to an Ollama that runs its model on this machine; to any other recipient, an Ollama of
the private network and an Ollama cloud model included (its tag, or the server's ``remote_host``), only those held
by MIN_COUNT rows or more, since a rarer one can single out a participant. Rows, not people: a value repeated on
one person's visits counts each visit, which the preview says. A to Z, so that their order says nothing of their
counts; with how many were held back. No count is ever sent. Never free text, mostly rare values or an
identifier (``enrich.recode.free_text``): nothing.

### def `recipient` (ai_payload.py)

- **Arguments**: `provider: ComplexType, base_url: ComplexType, model: ComplexType`

- **Returns**: `ComplexType`

The recipient that needs the user's confirmation: a cloud provider (any provider not known as local); an Ollama
model that runs elsewhere through the Ollama server, a cloud model by its tag ("ollama@ollama.com") or by the
server's answer ("ollama@<the host that runs it>"); or an Ollama outside the private network ("ollama@<host>");
None for an Ollama that runs its model on this machine or the private network. The model is always given, so
that no caller forgets it (``server_recipient`` names the Ollama server itself).

### def `answered_host` (ai_payload.py)

- **Arguments**: `remote_host: str`

- **Returns**: `str`

The host an Ollama server answers that it runs a model at, as a recipient names it: the host of an address
read as Settings reads one (``utils.settings.server_address``), else :data:`UNREADABLE_ADDRESS`, still a
recipient that needs the confirmation. An answer is no address the server chose: a "[" in it stopped the
AI card with an error, and a line separator or a terminal's escape reached the record's line.

### def `server_recipient` (ai_payload.py)

- **Arguments**: `provider: ComplexType, base_url: ComplexType`

- **Returns**: `ComplexType`

A local provider's server outside the private network ("ollama@<host>"): it receives every prompt, also when
the model runs elsewhere (a cloud model behind an Ollama outside the network has two recipients).

### def `store_recipient` (ai_payload.py)

- **Arguments**: `url: ComplexType`

- **Returns**: `ComplexType`

A Qdrant server outside this machine and the private network ("qdrant@<host>"), which needs the confirmation as
an Ollama there does: it keeps the text of every indexed PDF and receives the vector of every search. None for
embedded Qdrant (no address) and a server on this machine or the private network.

### def `provider_label` (ai_payload.py)

- **Arguments**: `provider: str`

- **Returns**: `str`

The name of a recipient: "Google Gemini", or "Ollama at <host>" and "Qdrant at <host>" outside the network.

### def `local_providers` (ai_payload.py)

- **Arguments**: ``

- **Returns**: `frozenset[str]`

The providers that run on this machine or the user's network, as they declare (manage.rag.providers); every
other one, an unknown one included, needs the confirmation.

### def `disable_remote_tracing` (ai_payload.py)

- **Arguments**: ``

- **Returns**: `list[str]`

Switches off the LangChain tracing service (LangSmith) at start-up: a tracing variable left in ``.env`` or the
environment would send every prompt there, outside the data-sharing confirmation. LangSmith's global switch is
set off too, which wins over any variable it reads later. Returns the variables that were on.

### def `drop_library_variables` (ai_payload.py)

- **Arguments**: ``

- **Returns**: `list[str]`

Takes out of the process, at start-up, the variables that the AI providers' libraries would follow
(``library_variables``, declared by each provider): one set for another program sends the requests to another
address, adds its headers to them, or writes the prompts in the log. Called before any of these libraries is
loaded, which is when they set their own log; and for good, since each client built reads the others again.
Returns the names of those that were set, which the log says too; never a value, which can hold a token.

---

## authz.py

_Authorization and credential-policy helpers shared by the UI and the CLI.

Privileges are derived from the role stored by the IAM provider (``UserProfile.role``), never from
the username string (audit finding E5)._

**Imports**:
`__future__.annotations`, `re`, `utils.settings.get_settings`, `schemas.UserRole`

### def `is_admin_role` (authz.py)

- **Arguments**: `role: ComplexType`

- **Returns**: `bool`

True when the role value denotes an administrator.

### def `validate_username` (authz.py)

- **Arguments**: `username: ComplexType`

- **Returns**: `ComplexType`

Return an error message when the username is unacceptable, else None.

### def `validate_password` (authz.py)

- **Arguments**: `password: ComplexType`

- **Returns**: `ComplexType`

Return an error message when the password is unacceptable, else None: shorter than the minimum (counted in
characters), made of spaces only, or longer than the hash takes. The one rule of every way a password is set:
``IAMManager`` applies it too, so that no caller can forget it. The words never quote the password.

### def `validate_new_credentials` (authz.py)

- **Arguments**: `username: ComplexType, password: ComplexType, confirm: ComplexType`

- **Returns**: `ComplexType`

Validate a sign-up form; returns the first problem found or None.

---

## base.py

_Base Abstract Interface for Identity and Access Management (IAM) Providers.

Defines the contract that all authentication and user management backends
must implement, enabling framework-agnostic switching between local, remote,
or disabled authentication._

**Imports**:
`abc.ABC`, `abc.abstractmethod`, `typing.ClassVar`, `core.registry.Availability`, `schemas.AuthResult`, `schemas.IAMConfig`, `schemas.UserCredentials`, `schemas.UserProfile`, `schemas.UserRole`

### class `BaseIAMProvider` (base.py)

Abstract Base Class for IAM Providers.

Subclasses implement credential verification, user provisioning, role
management, and session token resolution against specific backends.

**Methods:**

- **from_config**(`cls, config: IAMConfig`) -> `BaseIAMProvider`
  > The provider the configuration describes (IAMManager builds the configured one so). A provider not
  > registered in IAM_PROVIDERS is installed with IAMManager.set_provider instead.

- **availability**(`cls`) -> `Availability`
  > Whether it can run here: its libraries are the application's own (a Better Auth service that does not
  > answer is said at sign-in).

- **provider_name**(`self`) -> `str`
  > Return the unique name identifier of the IAM provider.

- **is_enabled**(`self`) -> `bool`
  > Indicates whether authentication is actively enforced.
  > Default is True; disabled/bypass providers override to False.

- **authenticate**(`self, credentials: UserCredentials`) -> `AuthResult`
  > Authenticate user credentials and evaluate account activation status.
  >
  > Args:
  >     credentials: UserCredentials containing username and password.
  >
  > Returns:
  >     AuthResult with success status, user profile, and informative message.

- **create_user**(`self, username: str, password: str, role: UserRole, auto_activate: bool`) -> `tuple[ComplexType]`
  > Provision a new user account.
  >
  > Args:
  >     username: Unique alphanumeric username.
  >     password: Raw password string to be securely hashed.
  >     role: Assigned clinical user role.
  >     auto_activate: Whether account is active immediately without admin review.
  >
  > Returns:
  >     Tuple of (success_flag, status_message).

- **verify_session**(`self, token: str`) -> `AuthResult`
  > Validate an active bearer token or session identifier.
  >
  > Args:
  >     token: Session token or bearer string.
  >
  > Returns:
  >     AuthResult with user details if token is valid.

- **get_user**(`self, username: str`) -> `ComplexType`
  > Retrieve structured user profile by username.
  >
  > Args:
  >     username: Target user account name.
  >
  > Returns:
  >     UserProfile if found, else None.

- **list_users**(`self`) -> `list[UserProfile]`
  > List all registered platform users with activation and role status.
  >
  > Returns:
  >     List of UserProfile instances.

- **activate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Activate a pending user account (administrator authorization).
  >
  > Args:
  >     username: Target user account name.
  >
  > Returns:
  >     Tuple of (success_flag, status_message).

- **deactivate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Suspend an active user account.
  >
  > Args:
  >     username: Target user account name.
  >
  > Returns:
  >     Tuple of (success_flag, status_message).

- **delete_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Permanently remove a user account from the directory.
  >
  > Args:
  >     username: Target user account name.
  >
  > Returns:
  >     Tuple of (success_flag, status_message).

- **update_password**(`self, username: str, new_password: str`) -> `tuple[ComplexType]`
  > Update credentials for an existing account.
  >
  > Args:
  >     username: Target user account name.
  >     new_password: New raw password string.
  >
  > Returns:
  >     Tuple of (success_flag, status_message).

---

## base.py

_Base Connector Interfaces for LLM and Embedding Providers.

Provides abstract and extensible base classes conforming to LangChain Core contracts
(BaseChatModel, Embeddings) for seamless interoperability with LCEL chains, Vector Stores,
and evaluation components._

**Imports**:
`abc.abstractmethod`, `collections.abc.Callable`, `typing.Any`, `langchain_core.callbacks.manager.CallbackManagerForLLMRun`, `langchain_core.embeddings.Embeddings`, `langchain_core.language_models.chat_models.BaseChatModel`, `langchain_core.messages.BaseMessage`, `langchain_core.outputs.ChatResult`, `pydantic.Field`, `schemas.ProviderConfig`

### class `BaseLLMConnector` (base.py)

Abstract base class for all LLM connectors.

Subclasses must implement:
- _generate: LangChain core generation interface.

- _llm_type: String identifier of the LLM provider.

- get_available_models: Query available models for the provider.

**Methods:**

- **_llm_type**(`self`) -> `str`
  > Provider identifier string for LangChain introspection.

- **_generate**(`self, messages: list[BaseMessage], stop: ComplexType, run_manager: ComplexType`) -> `ChatResult`
  > Core execution method converting messages to model completion.

- **get_available_models**(`self`) -> `list[str]`
  > Retrieve available text generation models for this provider.
  > Default fallback returns the configured model.

- **listed_models**(`self`) -> `ComplexType`
  > The chat models the provider itself lists for this connector's key, in its order, or None when it was not
  > asked or gave no list (no key, no SDK, no answer in time, an answer that names no chat model). A cloud
  > provider implements it exactly when it declares ``lists_models`` (manage.rag.providers.declarations): Settings
  > then offers what the provider lists in place of the declared models, and the declared models when this is
  > None. Ollama declares it too and does not implement this: the models pulled on its server are read by
  > ``get_available_models``, from the address chosen, with no key.

- **read_document**(`self, path: str, prompt: str, progress: ComplexType`) -> `str`
  > The model's answer to ``prompt`` about the document at ``path``, sent to the provider as a file. Only a
  > provider that declares ``sends_files`` (manage.rag.providers.declarations) implements it: the others are given
  > the document's text, which the data-sharing notice says. ``progress`` receives a percentage and a message. Raises
  > on any failure: never returns an error as text, as a chat answer does.

### class `BaseEmbeddingConnector` (base.py)

Abstract base class for embedding connectors.

Subclasses must implement:
- embed_documents: Batch embedding generation.

- embed_query: Single query string embedding.

**Methods:**

- **__init__**(`self, config: ProviderConfig`) -> `None`
  > Initialize with provider configuration.

- **embed_documents**(`self, texts: list[str]`) -> `list[list[float]]`
  > Compute embeddings for a batch of text strings.

- **embed_query**(`self, text: str`) -> `list[float]`
  > Compute an embedding for a single search query.

- **get_available_models**(`self`) -> `list[str]`
  > Retrieve available embedding models for this provider.
  > Default fallback returns the configured model.

---

## base.py

_Contract shared by the vector-database engines (LanceDB, Qdrant).

The application never talks to an engine directly: it stores *chunks* (text, vector, source document,
page, metadata) and asks for the nearest chunks of a query vector, optionally restricted to some
source documents. Each engine translates that into its own storage and filter language. No
Streamlit here (service layer)._

**Imports**:
`__future__.annotations`, `json`, `os`, `threading`, `abc.ABC`, `abc.abstractmethod`, `collections.abc.Iterable`, `dataclasses.asdict`, `dataclasses.dataclass`, `dataclasses.field`, `dataclasses.replace`, `datetime.datetime`, `enum.StrEnum`, `pathlib.Path`, `typing.Any`, `typing.ClassVar`, `core.registry.Availability`, `core.workspace.path_lock`, `core.workspace.write_atomic`

### class `VectorEngine` (base.py)

No description available.

### class `VectorStoreError` (base.py)

An engine is unavailable, unreachable or holds an incompatible index.

### class `IndexBusy` (base.py)

Another start is building the index of the same place: this start is refused, and changes nothing.

### class `IndexChanged` (base.py)

The index a search would answer from is no longer the one its engine was started on: a start in another tab
or session rebuilt it, is rebuilding it or left it half-way. The search gives nothing of it.

### class `ChunkRow` (base.py)

One indexed piece of a document.

**Methods:**

- **metadata_json**(`self`) -> `str`
  > No description available.

### class `Hit` (base.py)

A chunk returned by a search; ``score`` is the cosine similarity (1 = identical direction).

### class `DocumentStamp` (base.py)

A document as it was when a start read it: the name of its file, its size in bytes and the time it was last
written (in nanoseconds, as the file system gives it).

An index is reused only for documents whose stamps are those it was built from, so that a file replaced under
the same name is read again. The stamp is not a digest of the content: a file put back with the same size and
the same time is not told from the one before.

**Methods:**

- **of**(`cls, path: Path`) -> `ComplexType`
  > The stamp of the file at ``path`` as it is now; None when the file cannot be reached.

- **from_dict**(`cls, data: dict[ComplexType]`) -> `DocumentStamp`
  > The stamp a stored manifest holds: a name that is a text, a size and a time that are whole numbers.

### class `IndexManifest` (base.py)

What an index holds and how it was built (stored next to it as ``manifest.json``).

A start reuses an index on the word of its manifest (:func:`index_mismatch`). So, for one build of a place at
a time, the manifest never says more than the index holds: it reads unfinished (``complete`` is False, no
document named) from just before a build empties the index until that build has stored every chunk. Two builds
of one place are kept apart within one server process (:func:`build_lock`), where every session of a
Streamlit server runs; two servers over one data root are not, and there the last build to end writes it.

**Methods:**

- **to_dict**(`self`) -> `dict[ComplexType]`
  > No description available.

- **from_dict**(`cls, data: dict[ComplexType]`) -> `IndexManifest`
  > The manifest a stored file holds. A key this version does not know is dropped (a later version's file is
  > read by the keys known here). Each value is read by its kind (a text, a whole number, true or false, a
  > list): one of another kind raises ``TypeError``, and :meth:`load` then takes the file for no manifest,
  > never for one that says something else (the text "false" under ``complete`` is not a build that reached
  > its end, and the text "4" is not a number of chunks).

- **emptied**(`self`) -> `IndexManifest`
  > This manifest as its index is about to be emptied: it names no document and reads unfinished, so that no
  > start reuses the index on its word. Where the index is stays known (a Qdrant server and its collection).
  >
  > It reads as the manifest a build writes once its index is emptied: of the version written now, with no
  > chunk counted, and dated by the start that empties the index, which is the start Settings then speaks of.

- **save**(`self, directory: Path`) -> `Path`
  > Write the manifest in one step: a crash never leaves a manifest half written beside its index.

- **load**(`cls, directory: Path`) -> `ComplexType`
  > The manifest stored in ``directory``; None when there is none, or when it cannot be read as one.

### class `Mismatch` (base.py)

Why an index does not stand for the documents of a start: it is then rebuilt, never reused.

### class `PlaceHold` (base.py)

One start's hold of a place's index (:func:`build_lock`), from its first look at the place to the end of its
build: taken without waiting, and let go once, however the start ends.

What the start decides and builds under it, the index and its manifest, no other start of the place changes
meanwhile, in this process; and a start stops the engine that runs in its own tab only once it holds the place,
so that a refused start leaves that engine as it was. A build is given the hold of its start, and refuses one
that is not of its place or no longer held (``DocumentIndex.build``). A caller that holds the place passes its
hold: a build given none holds its place itself, and is refused while any hold, its caller's own included, holds
it.

**Methods:**

- **__init__**(`self, place: Path`) -> `None`
  > The place held for one start; :class:`IndexBusy`, and nothing held, while another start holds it.

- **holds**(`self, place: Path`) -> `bool`
  > Whether this hold is held now, and of ``place`` (one place however its folder is written).

- **release**(`self`) -> `None`
  > Let the place go; once, a second call does nothing.

- **__enter__**(`self`) -> `PlaceHold`
  > No description available.

- **__exit__**(`self`) -> `None`
  > No description available.

### class `BaseVectorIndex` (base.py)

Storage of chunks in one engine, a connector of :data:`manage.vectorstores.VECTOR_STORES`. Implementations:
:mod:`.lancedb_index`, :mod:`.qdrant_index`.

**Methods:**

- **__init__**(`self, manifest_dir: Path`) -> `None`
  > No description available.

- **availability**(`cls`) -> `Availability`
  > Whether the engine's client library is installed, found without importing it; never raises.

- **open**(`cls, directory: Path`) -> `BaseVectorIndex`
  > The engine's index in ``directory``, or on its server when it has one and ``url`` is given (the user's own
  > collection there).

- **location**(`self`) -> `str`
  > Where the vectors live (folder or server), for display and the manifest.

- **remote**(`self`) -> `bool`
  > Whether the index lives on a server: what it is sent leaves this process (a search's filter included).

- **exists**(`self`) -> `bool`
  > An index (possibly empty) is present.

- **reset**(`self, dim: int`) -> `None`
  > Drop any previous index and create an empty one for vectors of ``dim`` dimensions.

- **add**(`self, rows: list[ChunkRow]`) -> `None`
  > Store ``rows`` (their vectors, text and metadata) in the index.

- **query**(`self, vector: list[float], k: int, sources: ComplexType`) -> `list[Hit]`
  > The ``k`` nearest chunks (cosine), with their vectors, optionally only from ``sources``.

- **count**(`self`) -> `int`
  > The number of chunks the index holds.

- **optimize**(`self`) -> `None`
  > Build an approximate-search index when the engine benefits from it (large collections).

- **close**(`self`) -> `None`
  > Release files or connections.

- **manifest**(`self`) -> `ComplexType`
  > No description available.

- **write_manifest**(`self, manifest: IndexManifest`) -> `None`
  > No description available.

### def `_now` (base.py)

- **Arguments**: ``

- **Returns**: `str`

The moment a manifest is written, to the second, as it is stored.

### def `_whole` (base.py)

- **Arguments**: `value: object`

- **Returns**: `int`

A whole number a stored manifest holds, read by its kind.

A text of digits, a decimal, true or false is another kind of value. Converting one with ``int()`` would make
a manifest of a file that is none, and fails on JSON's ``Infinity`` with an error that no reader of a manifest
expects.

### def `embedding_label` (base.py)

- **Arguments**: `provider: str, model: ComplexType`

- **Returns**: `str`

The embedding model as a manifest names it (``IndexManifest.embedding``): "<provider>:<model>".

The one place that writes it: the engine builds and checks an index under this label, and Settings reads it to
say whether a start would reuse the index, so the two cannot name one model in two ways.

### def `index_mismatch` (base.py)

- **Arguments**: `manifest: ComplexType, documents: Iterable[DocumentStamp]`

- **Returns**: `ComplexType`

Why the index a manifest describes cannot be reused for ``documents`` (each as it is now); None when it can.

An index is reused only when it was built, to its end, from exactly these documents as they are now: the same
names, sizes and dates. A manifest written before the sizes and dates were kept cannot say so, and its index is
rebuilt once.

``held`` is the number of chunks the index holds now, where the caller has counted them (a start has; Settings,
which asks no server, has not). An index that holds another number than its build stored was emptied, cut or
added to since (on its server, or by a build of an earlier version, which keeps this manifest): the manifest
no longer describes it. The number is all that is compared: an index that holds as many chunks, but others,
is not told from the one built.

### def `index_matches` (base.py)

- **Arguments**: `manifest: ComplexType, documents: Iterable[DocumentStamp]`

- **Returns**: `bool`

Whether an index was built, to its end, from exactly these documents as they are now: after a document is
added to the library, removed from it or replaced in it, the index must be rebuilt rather than reused.

### def `build_lock` (base.py)

- **Arguments**: `place: Path`

- **Returns**: `threading.Lock`

The lock of one place's index: its folder, an engine's in the workspace or a Qdrant server's. A start holds it
from its first look at the place to the end of its build (:class:`PlaceHold`).

The lock is shared by the sessions of this process, and Streamlit runs every tab of every user in one process:
two starts of one place at once, from two tabs, are kept apart. Two server processes over one data root are
not; that would need a lock of the file system.

### def `being_built` (base.py)

- **Arguments**: `place: Path`

- **Returns**: `bool`

Whether a start holds the lock of this place's index now; the lock is read, never taken (Settings).

---

## better_auth.py

_Better Auth Remote IAM Provider.

Enables seamless integration with modern authentication frameworks such as
Better Auth (and compatible RESTful identity microservices). Features connection
pooling, short-lived in-memory TTL session caching to eliminate UI latency, and
resilient error handling._

**Imports**:
`logging`, `time`, `typing.Any`, `requests`, `requests.adapters.HTTPAdapter`, `manage.server_addresses.straight_to`, `utils.logging_config.exception_said`, `base.BaseIAMProvider`, `schemas.AuthResult`, `schemas.IAMConfig`, `schemas.UserCredentials`, `schemas.UserProfile`, `schemas.UserRole`

### class `_PastTheProxy` (better_auth.py)

Sends straight to the service, whatever proxy the environment names. Turning off all that a session reads there
(``trust_env``) would also drop the certificates an organisation adds (REQUESTS_CA_BUNDLE).

**Methods:**

- **send**(`self`) -> `requests.Response`
  > No description available.

### class `BetterAuthIAMProvider` (better_auth.py)

Remote IAM Provider integrating with Better Auth or compatible REST IAM services.

Includes an in-memory TTL cache to ensure that Streamlit rerun cycles do not
degrade performance with repeated synchronous network requests.

**Methods:**

- **from_config**(`cls, config: IAMConfig`) -> `BetterAuthIAMProvider`
  > No description available.

- **__init__**(`self, base_url: ComplexType, api_key: ComplexType, cache_ttl_seconds: int, request_timeout: float`) -> `None`
  > Initialize the Better Auth provider.
  >
  > Args:
  >     base_url: Base endpoint URL of the Better Auth service (e.g., "http://localhost:3000/api/auth").
  >     api_key: Optional Bearer or service API key for administrative queries.
  >     cache_ttl_seconds: Duration to cache verified sessions in memory (default 300s).
  >     request_timeout: HTTP request timeout in seconds (default 3.0s).

- **provider_name**(`self`) -> `str`
  > Return provider identifier.

- **_get_cached_auth**(`self, cache_key: str`) -> `ComplexType`
  > Check in-memory TTL cache to avoid redundant network round-trips.

- **_set_cached_auth**(`self, cache_key: str, result: AuthResult`) -> `None`
  > Store verified authentication result in TTL cache.

- **health_check**(`self`) -> `tuple[ComplexType]`
  > Verify connectivity to the Better Auth service.

- **authenticate**(`self, credentials: UserCredentials`) -> `AuthResult`
  > Authenticate credentials via Better Auth sign-in endpoint.

- **create_user**(`self, username: str, password: str, role: UserRole, auto_activate: bool`) -> `tuple[ComplexType]`
  > Provision a new user account through Better Auth sign-up endpoint.

- **verify_session**(`self, token: str`) -> `AuthResult`
  > Verify existing session token using Better Auth get-session endpoint.

- **get_user**(`self, username: str`) -> `ComplexType`
  > Fetch user profile from Better Auth admin endpoint.

- **list_users**(`self`) -> `list[UserProfile]`
  > Fetch user list from Better Auth admin endpoint.

- **activate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Activate user via Better Auth admin API.

- **deactivate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Deactivate user via Better Auth admin API.

- **delete_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Delete user account in Better Auth directory.

- **update_password**(`self, username: str, new_password: str`) -> `tuple[ComplexType]`
  > Reset user password via Better Auth admin API.

---

## claude.py

_Anthropic Claude Provider Connector.

Chat connector for Claude models through the official ``anthropic`` SDK (Messages API). Anthropic has no
embedding API: when Claude answers, documents are embedded by another provider chosen in Settings (local
Ollama by default, so the document library never leaves the server for indexing). See
``ConnectorFactory.create_connectors(embedding_provider=...)``.

Claude models choose their own sampling: the temperature setting of the app is not sent._

**Imports**:
`__future__.annotations`, `logging`, `typing.Any`, `langchain_core.callbacks.manager.CallbackManagerForLLMRun`, `langchain_core.messages.AIMessage`, `langchain_core.messages.BaseMessage`, `langchain_core.messages.SystemMessage`, `langchain_core.outputs.ChatGeneration`, `langchain_core.outputs.ChatResult`, `utils.logging_config.exception_said`, `utils.logging_config.redact_secrets`, `base.BaseLLMConnector`, `schemas.ProviderConfig`, `declarations.Claude`

### class `ClaudeChatConnector` (claude.py)

Chat connector for Anthropic Claude models (cloud; requires an API key and the user's confirmation).

**Methods:**

- **__init__**(`self, config: ProviderConfig`) -> `None`
  > No description available.

- **_llm_type**(`self`) -> `str`
  > No description available.

- **listed_models**(`self`) -> `ComplexType`
  > The models Anthropic lists for the key, in its order (the most recently released first); None when it
  > cannot be asked (no key, no SDK), when a page of the list does not come within _LIST_SECONDS at its one
  > attempt, or when it lists none. Every page is read: half a list would be offered as the whole.

- **get_available_models**(`self`) -> `list[str]`
  > No description available.

- **_generate**(`self, messages: list[BaseMessage], stop: ComplexType, run_manager: ComplexType`) -> `ChatResult`
  > No description available.

- **_error**(`message: str`) -> `ChatResult`
  > No description available.

### def `_text` (claude.py)

- **Arguments**: `content: Any`

- **Returns**: `str`

LangChain message content (string or list of parts) as plain text.

### def `to_anthropic_messages` (claude.py)

- **Arguments**: `messages: list[BaseMessage]`

- **Returns**: `tuple[ComplexType]`

LangChain messages -> (system prompt, Messages API turns).

System messages are joined into the ``system`` parameter. The turns alternate user / assistant and start
with a user turn, as the API requires: consecutive turns of the same role are merged.

---

## commandline.py

_What every command of ``python -m manage.replay`` shares: the exit codes, the parser that never writes back what was
typed, the password read from a file or typed without being shown, and the lines of 78 columns.

Standard library and ``manage.package_zip``'s exit codes only: a command's own module (``manage.replay.inspection``;
later the one that replays a package) is imported when that command runs, so that reading a package's hash never
loads what a replay needs.

**The password is never an argument**, and nothing typed on the command line is written back: a command line is
kept by the shell, and an error message is what a recipient pastes into an e-mail to the sender. argparse's own
messages repeat what they refuse ("invalid choice: '...'", "unrecognized arguments: ..."): only those of a known
form, which name options and never values, are written; any other becomes fixed words._

**Imports**:
`__future__.annotations`, `argparse`, `codecs`, `getpass`, `os`, `re`, `sys`, `unicodedata`, `warnings`, `collections.abc.Sequence`, `typing.Any`, `typing.NoReturn`, `typing.TextIO`, `manage.package_zip`

### class `Parser` (commandline.py)

A parser whose errors exit 64, never repeat what was typed, and end with the command that lists the options
(``listed_by``: its own for a command's parser, every command's for the parser of the command line); its help
is 78 columns wide. No abbreviation: ``--password X`` would read as ``--password-file``.

**Methods:**

- **__init__**(`self`) -> `None`
  > No description available.

- **parse_known_args**(`self, args: ComplexType, namespace: Any`) -> `tuple[ComplexType]`
  > What this parser does not take, it refuses itself. argparse hands what a command did not take back to
  > the parser of the command line, whose usage names none of the command's options: refused here, the usage
  > above the error is the command's own, where a misspelt option is found again.

- **error**(`self, message: str`) -> `NoReturn`
  > No description available.

### class `CannotAsk` (commandline.py)

The terminal cannot hide what is typed, or there is none.

### def `columns` (commandline.py)

- **Arguments**: `text: str`

- **Returns**: `int`

The columns ``text`` takes on a terminal: two for a wide character (an ideograph, a kana).

### def `wrapped` (commandline.py)

- **Arguments**: `text: str, indent: int`

- **Returns**: `list[str]`

``text`` in lines of ``WIDTH`` columns at most, the first indented by ``indent`` and the others by two more.
A word longer than a line stays whole on a line of its own (the hash, a command to copy), unless ``breakable``:
a text someone typed (a recipient's name in a script without spaces, or shown as escapes) then goes on from
the line begun, cut between two characters or two escapes, never inside one.

### def `usage_words` (commandline.py)

- **Arguments**: `message: str`

- **Returns**: `str`

What is written of an argparse error: itself when its form names no value, else fixed words.

### def `way_back` (commandline.py)

- **Arguments**: `listed_by: Sequence[str]`

- **Returns**: `list[str]`

The lines that end a usage error: the command that lists the options, on a line of its own so that a copy keeps
it whole. A misspelt command or option is not written back, and argparse's "(choose from ...)" goes with it:
these lines are the way back to what a command takes.

### def `_help` (commandline.py)

- **Arguments**: `prog: str`

- **Returns**: `argparse.HelpFormatter`

No description available.

### def `at_a_terminal` (commandline.py)

- **Arguments**: `stream: Any`

- **Returns**: `bool`

Whether somebody can type on ``stream`` (the standard input): a terminal, and on Windows a console. There the
null device says it is a terminal too, and ``getpass`` reads the console's keys whatever the input is: asked
without this check, a command run by a script with no input waits for a password nobody types.

### def `no_console_words` (commandline.py)

- **Arguments**: ``

- **Returns**: `str`

What ``--ask-password`` says where nobody can type a password unseen.

### def `typed_unseen` (commandline.py)

- **Arguments**: `prompt: str, err: TextIO`

- **Returns**: `str`

A password typed on the terminal, each key shown as ``*`` (a prompt that shows nothing reads as a window that
froze; the length it shows is the format's own, which is public). ``CannotAsk`` where what is typed would be
shown (``getpass`` then only warns, and echoes).

### def `password_from_file` (commandline.py)

- **Arguments**: `path: str`

- **Returns**: `tuple[ComplexType]`

The password a file's first line holds, or None with why (in words that name no path and quote nothing). The
file is read as its byte order mark says: Notepad's "UTF-8 with BOM" and the UTF-16 that Windows PowerShell's
``>`` writes are a password as much as plain text is, and refusing them would blame the password itself.

### def `password_file_note` (commandline.py)

- **Arguments**: `path: str`

- **Returns**: `str`

What is said of a password file that other users of the computer can read ("" when they cannot, and on a
system without such rights): its path is not named.

---

## compute.py

_The process-wide budget of worker processes for the multiple imputation (M5b).

Each session asked for cpu_count - 1 workers, so two people imputing at once started twice the processor's cores.
The budget is shared by every session of the server process: a lease grants what is free, never waits, and gives
it back when the run ends, however it ends. When fewer than two are free, the run takes place in the session's
own process (one worker), which uses none of the budget.

``CMP_MI_MAX_WORKERS`` (utils.settings) sets the total. The default is the processors of this process minus one; a
container's CPU quota is not visible in that count, so set the variable there.

The cells of an imputation are the same in one process and in several: every chain is drawn on one BLAS thread
(``biostats.mi.engine.one_blas_thread``), and so is everything a replay compares: the server's own process runs
its linear algebra on one thread from its start, and a replay from its first step
(:func:`one_blas_thread_for_this_process`). The budget, and whether several processes pay for their start
(:func:`pays_to_parallel`), decide the time a draw takes, on the page and in a replay alike._

**Imports**:
`__future__.annotations`, `os`, `threading`, `collections.abc.Iterator`, `contextlib.contextmanager`, `utils.settings.get_settings`

### class `WorkerBudget` (compute.py)

Worker processes shared by the sessions of this server process.

**Methods:**

- **__init__**(`self, total: int`) -> `None`
  > No description available.

- **free**(`self`) -> `int`
  > No description available.

- **lease**(`self, wanted: int`) -> `Iterator[int]`
  > Grants ``min(wanted, free)`` worker processes, or 1 (a run in this process, outside the budget) when one or
  > none would be granted; returns them when the run ends.

### def `pays_to_parallel` (compute.py)

- **Arguments**: `rows: int, variables: int, m: int, iterations: int`

- **Returns**: `bool`

Whether an imputation of this size is worth several processes: the page's default for its switch, and what a
replay asks before it leases workers for a draw.

### def `one_blas_thread_for_this_process` (compute.py)

- **Arguments**: ``

- **Returns**: `None`

The linear algebra of this process on one thread, set once and never given back: by the server when it starts
(``main.py``), by a replay as it begins (``manage.replay``), and by the test suite.

The rule is one: what a fingerprint is taken of is computed on one BLAS thread, when it is recorded and when it
is replayed. A BLAS adds a long product up in another order with several threads than with one, and the last
digits follow: an imputation's cells (a ``norm`` variable observed on more than 10,000 rows), the scores of a
PCA or a FAMD of a large table (50,000 rows by 13 columns differed; 20,000 by 6 did not), and the values of a
single imputation by chained equations (MICE; 50,000 by 13 differed).

The setting is the process's, and other code moves it: scikit-learn's KMeans sets one thread for the time of
each of its runs and restores what it found, from whichever session's thread runs it. What another session
computed meanwhile ran partly on one thread and partly on all; and a limit that the imputation set for the time
of a draw, and restored, was undone the same way, then left wrong for good. Set once and kept, nothing moves it:
what a session computes never depends on what another one is doing, nor on the number of cores of the machine.
The sessions of a server are threads of one process and shared one pool of BLAS threads; at a cohort's
sizes one thread costs little (measured on 14 cores: nothing for a PCA, a correlation matrix or K-Means, up to
half as long again for a regression of 50,000 rows and more). The loops other libraries run on OpenMP keep
their threads.

### def `default_total` (compute.py)

- **Arguments**: ``

- **Returns**: `int`

No description available.

### def `mi_workers` (compute.py)

- **Arguments**: ``

- **Returns**: `WorkerBudget`

The budget of this server process, from the ``CMP_MI_MAX_WORKERS`` setting, read once.

---

## connectors.py

_The connector settings at start-up (M5b, step 4): a setting that names no connector of this version stops start-up.

``check_connector_settings(settings)`` runs in ``main.py`` right after ``utils.settings.load_settings``, inside the same
``try``: it raises SettingsError, so the page and the server log say what to correct before any connector is
chosen. The message names each wrong variable and the valid names, never the value: a mistyped value can be a pasted
key or an address, and the page shows it before sign-in. Each family's registry is asked for its names only, so no
connector module is imported. ``manage_users`` does not import this module: the lazy names of ``manage.rag`` and
``manage.vectorstores`` lead to the AI packages, which a command-line entry point never reaches (rule R5,
tests/test_layering.py)._

**Imports**:
`__future__.annotations`, `graph.renderers.GRAPH_RENDERERS`, `manage.iam.providers.IAM_PROVIDERS`, `manage.rag.providers.AI_PROVIDERS`, `manage.vectorstores.VECTOR_STORES`, `utils.settings.Settings`, `utils.settings.SettingsError`

### def `connector_setting_problems` (connectors.py)

- **Arguments**: `settings: Settings`

- **Returns**: `list[str]`

For each connector setting that names nothing this version offers, the variable and the valid names.

### def `check_connector_settings` (connectors.py)

- **Arguments**: `settings: Settings`

- **Returns**: `Settings`

``settings`` when every connector setting names a connector of this version; SettingsError otherwise.

---

## db_manager.py

_The workspace's saved datasets (a Parquet file per version, beside its lineage sidecar) and the cache of the tables of
*Explore > Statistics & correlations*.

**The statistics cache.** The page saves its three tables of a dataset (numerical, categorical, dates) together, so
that a later visit with the same table and the same settings reads them rather than computing them again; it reads
them only when all three are there. A table is saved as ``stats_<type>_<name>.v<format>.<software>.parquet``:

- ``<name>`` is the page's: the dataset's name, a fingerprint of the frame and a hash of the settings that shape the
  tables (``app_pages/home.py``);

- ``<format>`` is ``STATS_FORMAT``. Format 2 keeps each table's index, the names of the variables. The files of format
  1 (``stats_<type>_<name>.parquet``) were written through DuckDB, which drops it, so that a table read back named its
  rows 0, 1, 2: they are never read again;

- ``<software>`` names what computed the table (``utils.environment.environment``: CohortStudio's version, commit and
  code fingerprint, the lock file, Python and the key libraries), so that after an update a table is computed again
  rather than read as the former software computed it.

A table is written whole or not at all, and writing it removes the files of the same name it supersedes (format 1,
another software). *Reset Cache* (on the page) and *Settings > Clear my cached statistics* remove every file of the
cache, with the temporary files of a write that stopped.

The software is named once per process, the first time a table is cached or read. A session open across a change of
the code keeps the store the former code built, and can show the tables the former code computed until the
application is restarted: restart it after a change (with Streamlit's reloading on, a new session also takes it).
Two versions of the application on one workspace (a server of each) compute the tables again at every visit, as each
save removes the other's files._

**Imports**:
`contextlib`, `glob`, `hashlib`, `io`, `json`, `logging`, `os`, `re`, `functools.cache`, `pathlib.Path`, `typing.Any`, `duckdb`, `pandas`, `core.workspace.UserScope`, `core.workspace.write_atomic`, `utils.data_paths.get_datasets_dir`, `utils.data_paths.get_stats_dir`, `utils.environment.environment`, `utils.logging_config.exception_said`

### class `DBManager` (db_manager.py)

Helper class to manage DuckDB connections and data persistence using Parquet with versioning

**Methods:**

- **__init__**(`self, db_path: str, scope: ComplexType`) -> `None`
  > No description available.

- **_get_connection**(`self`) -> `None`
  > Get a new DuckDB connection.

- **_get_next_version**(`self, base_name: str`) -> `int`
  > Determines the next version number for a given base name.

- **save_dataframe**(`self, df: pd.DataFrame, name: str, folder: ComplexType`) -> `tuple[ComplexType]`
  > Persists a pandas DataFrame to a Parquet file via DuckDB (Low level).

- **save_dataset**(`self, df: pd.DataFrame, base_name: str`) -> `tuple[ComplexType]`
  > Persists a pandas DataFrame to a versioned Parquet file (row ids and dtypes are kept), in the workspace.

- **load_dataframe**(`self, name: str, folder: ComplexType`) -> `tuple[ComplexType]`
  > Loads a Parquet file into a pandas DataFrame via DuckDB (Low level).

- **load_dataset**(`self, file_name: str`) -> `tuple[ComplexType]`
  > Loads a Parquet file into a pandas DataFrame via DuckDB.
  >
  >
  > **Parameters**:
  >
  > file_name : str
  >     The name of the file to load (without extension)
  >
  >
  > **Returns**:
  >
  > tuple
  >     (DataFrame, message) - The loaded DataFrame and a success/error message

- **lineage_path**(`self, file_name: str`) -> `str`
  > No description available.

- **save_lineage**(`self, file_name: str, lineage: dict[ComplexType]`) -> `None`
  > The lineage sidecar of a saved version (where it comes from: trace, fingerprint, population).

- **load_lineage**(`self, file_name: str`) -> `ComplexType`
  > No description available.

- **get_available_datasets**(`self`) -> `list[str]`
  > The saved versions of the workspace's datasets, the newest first.

- **_stats_path**(`self, dataset_name: str, stats_type: str`) -> `str`
  > Where a table of statistics is cached: its name holds the format and the software (the module's text).

- **save_stats**(`self, df: pd.DataFrame, dataset_name: str, stats_type: str`) -> `tuple[ComplexType]`
  > Cache a table of statistics with its index, the names of the variables, whole or not at all (another
  > session of the user may be reading it), then remove the files of the same name it supersedes. A table that
  > cannot be written (pyarrow refuses it, or the file stays held) is not cached: the page, which reads the three
  > tables only together, computes them again on the next visit.

- **load_stats**(`self, dataset_name: str, stats_type: str`) -> `tuple[ComplexType]`
  > A cached table of statistics, with its index; None when there is none or it cannot be read.

- **remove_cached_stats**(`self, dataset_name: ComplexType`) -> `int`
  > Delete files of the statistics cache, the temporary files of a write that stopped included: a dataset's,
  > every table under every fingerprint and settings the page named it with, in every format; or, without a
  > name, every one. Returns how many were removed: a file in use or already gone is left out of the count (the
  > cache is rebuilt on demand).
  >
  > A dataset's name also takes the files of a dataset whose name continues it with a dot or a double underscore
  > (``trial_v1.5``, ``trial_v1__sub``) and, on Windows, of one that differs from it only by case: cache files,
  > computed again at the next visit. A stricter match would miss the files named before the settings were part
  > of the page's names (``<dataset>__<fingerprint>``).

- **clear_stats**(`self, dataset_name: str`) -> `tuple[ComplexType]`
  > Delete a dataset's cached statistics (``remove_cached_stats``), to force recalculation.

- **clear_all_stats**(`self`) -> `tuple[ComplexType]`
  > Delete every file of the statistics cache (``remove_cached_stats``).

### def `_sql_literal` (db_manager.py)

- **Arguments**: `value: str`

- **Returns**: `str`

Escape a string for use inside a single-quoted DuckDB literal (COPY ... TO does not bind parameters).

### def `_software_key` (db_manager.py)

- **Arguments**: ``

- **Returns**: `str`

Eight hexadecimal digits naming the software that computes the cached tables (the module's text); the same for
the whole process.

### def `write_parquet` (db_manager.py)

- **Arguments**: `df: pd.DataFrame, path: str`

- **Returns**: `None`

Write a dataset version: pyarrow keeps the dtypes and the row ids (the ``__row_id`` index); DuckDB
is the fallback for the rare column pyarrow refuses (the ids then travel as a ``__row_id`` column).

---

## declarations.py

_The AI providers, declared (M5b connectors on one kit): what Settings, the factory, the data-sharing notices and the settings
need to know about each provider, read without importing langchain or a provider's SDK. The connectors themselves
(manage/rag/providers/<provider>.py) are imported when an engine starts, from ``chat_connector`` and
``embedding_connector``.

The names are stored in the users' preferences: they never change. The first model of each list is the default; in
Settings, once a provider has given its own list of chat models (``lists_models``), the first declared model it lists._

**Imports**:
`__future__.annotations`, `typing.ClassVar`, `core.registry.Availability`

### class `BaseAIProvider` (declarations.py)

One AI provider, a connector of :data:`manage.rag.providers.AI_PROVIDERS`.

**Methods:**

- **availability**(`cls`) -> `Availability`
  > langchain_core and the provider's SDK, found without importing them; every missing one is named.

- **embeds**(`cls`) -> `bool`
  > No description available.

- **takes_temperature**(`cls, model: str`) -> `bool`
  > Whether the chat model is sent the temperature chosen in Settings; its connector and the page both ask here.

### class `Ollama` (declarations.py)

No description available.

### class `Gemini` (declarations.py)

No description available.

### class `OpenAI` (declarations.py)

No description available.

### class `Mistral` (declarations.py)

No description available.

### class `Claude` (declarations.py)

No description available.

---

## disabled.py

_Disabled IAM Provider (Bypass / No-Auth Mode).

Allows seamless operation in single-researcher offline workstations or automated
pipelines where user authentication is explicitly disabled. Automatically provides
a pre-authorized administrator session without gating the application._

**Imports**:
`base.BaseIAMProvider`, `schemas.AuthResult`, `schemas.IAMConfig`, `schemas.UserCredentials`, `schemas.UserProfile`, `schemas.UserRole`

### class `DisabledIAMProvider` (disabled.py)

Bypass provider that allows unrestricted access as a local researcher.

**Methods:**

- **from_config**(`cls, config: IAMConfig`) -> `DisabledIAMProvider`
  > No description available.

- **__init__**(`self, default_username: str`) -> `None`
  > No description available.

- **provider_name**(`self`) -> `str`
  > Return provider identifier.

- **is_enabled**(`self`) -> `bool`
  > Authentication is disabled.

- **authenticate**(`self, credentials: UserCredentials`) -> `AuthResult`
  > Always return active authorized session.

- **create_user**(`self, username: str, password: str, role: UserRole, auto_activate: bool`) -> `tuple[ComplexType]`
  > No-op user provisioning.

- **verify_session**(`self, token: str`) -> `AuthResult`
  > Always validate token.

- **get_user**(`self, username: str`) -> `ComplexType`
  > Return default user profile.

- **list_users**(`self`) -> `list[UserProfile]`
  > Return default user.

- **activate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > No description available.

- **deactivate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > No description available.

- **delete_user**(`self, username: str`) -> `tuple[ComplexType]`
  > No description available.

- **update_password**(`self, username: str, new_password: str`) -> `tuple[ComplexType]`
  > No description available.

---

## document_index.py

_Engine-agnostic document index used by the RAG code.

:class:`DocumentIndex` wraps a :class:`~manage.vectorstores.base.BaseVectorIndex` and the embedding
model. It exposes the LangChain vector-store calls the application uses (``similarity_search``,
``max_marginal_relevance_search``, ``as_retriever``), so the RAG code is identical whatever the
engine. Filtering by document is expressed as a list of sources.

A chunk is stored under its document's name, never its path on the server: a Qdrant server receives the index, and
the path names the user's account and the server's folders. A filter sent to a server names documents only; a local
index built by an earlier version, which stored paths, is matched by path too (the paths stay on this machine)._

**Imports**:
`__future__.annotations`, `hashlib`, `time`, `collections.abc.Callable`, `collections.abc.Iterator`, `collections.abc.Sequence`, `contextlib.contextmanager`, `contextlib.nullcontext`, `typing.Any`, `numpy`, `langchain_core.callbacks.CallbackManagerForRetrieverRun`, `langchain_core.documents.Document`, `langchain_core.embeddings.Embeddings`, `langchain_core.retrievers.BaseRetriever`, `langchain_core.vectorstores.utils.maximal_marginal_relevance`, `pydantic.ConfigDict`, `core.workspace.file_name_of`, `base.SEARCH_REFUSED`, `base.BaseVectorIndex`, `base.ChunkRow`, `base.DocumentStamp`, `base.Hit`, `base.IndexChanged`, `base.IndexManifest`, `base.PlaceHold`, `base.VectorStoreError`

### class `DocumentIndex` (document_index.py)

Chunks of the user's documents in the selected engine, searched with the selected embedding model.

**Methods:**

- **__init__**(`self, backend: BaseVectorIndex, embeddings: Embeddings`) -> `None`
  > No description available.

- **engine**(`self`) -> `str`
  > No description available.

- **location**(`self`) -> `str`
  > No description available.

- **manifest**(`self`) -> `ComplexType`
  > No description available.

- **count**(`self`) -> `int`
  > No description available.

- **changed**(`self`) -> `bool`
  > Whether this index is no longer the one its engine was started on (``answers_for``): a start in another tab
  > or session rebuilt it, is rebuilding it or left it half-way, or its manifest is gone or cannot be read.
  > Read in the workspace, from the manifest that every start writes before it empties the index: no request is
  > made. False for an index no engine answers from.

- **_refuse_if_changed**(`self`) -> `None`
  > Raise :class:`~manage.vectorstores.base.IndexChanged` when the index has changed (:meth:`changed`).

- **building**(`self`) -> `Iterator[PlaceHold]`
  > Hold this place's index for one start (:class:`~manage.vectorstores.base.PlaceHold`), and give the hold.
  > While another start holds it, this one is refused at once with
  > :class:`~manage.vectorstores.base.IndexBusy`, and changes neither the index nor its manifest. The engine
  > takes its hold at its first look at the place instead, before it has made this index.
  >
  > A start's decision to reuse the index is held too: read while another start empties the index, a manifest
  > still whole would be reused. The place is let go however the start ends, a failure or Streamlit stopping the
  > run included.

- **_embed**(`self, texts: list[str], retries: int, first: int`) -> `list[list[float]]`
  > No description available.

- **_start_over**(`self, dim: int, embedding_label: str`) -> `None`
  > An empty index in place of the earlier one, under a manifest that reads unfinished until the build ends.
  >
  > A start reuses an index on the word of its manifest. So the earlier manifest stops naming its documents
  > before the index is emptied, and the new one names them only once every chunk is stored (:meth:`build`): a
  > build that fails or is cut short in between leaves an index that no start reuses, whatever it then holds.
  > This holds for one build of a place at a time, which a hold of the place keeps within one server process: no
  > build runs outside one (:meth:`build`).
  >
  > The manifest is kept, not deleted, because it says where the index is: on a Qdrant server it names the
  > collection, which the next build deletes if this one could not, and Settings reads it to name a server that
  > is no longer offered. None is written before the first index of a place exists: there is none to name.

- **build**(`self, chunks: Sequence[Document]`) -> `IndexManifest`
  > Embed every chunk and replace the index; returns (and stores) the manifest.
  >
  > ``documents`` are the documents the chunks come from, each as it was when it was read: the manifest names
  > them once the last chunk is stored, and reads unfinished until then (:meth:`_start_over`). Without them
  > the manifest names no document, and no start reuses the index for a selection. A build that fails before
  > its first chunks are embedded changes nothing: the earlier index and its manifest stay whole.
  >
  > ``hold`` is the hold of the start that builds, which must hold this place until the build ends: one of
  > another place, or let go, is refused before anything is sent. Without one the build holds its place for its
  > own length, and is refused with IndexBusy while another start holds it. No build runs outside a hold of its
  > place, so two builds of one place never run at once in this process.

- **_fill**(`self, chunks: Sequence[Document], embedding_label: str, stamps: tuple[ComplexType], batch_size: int, pause: float, retries: int, progress: ComplexType`) -> `IndexManifest`
  > The body of :meth:`build`, while its place is held.

- **check_compatible**(`self, embedding_label: str`) -> `IndexManifest`
  > Refuse to reuse an index built with another embedding model (its vectors are not comparable), and one that
  > no manifest describes or that a build left unfinished: nothing says what such an index holds. Returns the
  > manifest of the index it lets a start reuse.

- **_query**(`self, vector: list[float], k: int, sources: ComplexType`) -> `list[Hit]`
  > The query between a search's two looks: what it found, once the index is known not to have changed.

- **similarity_search**(`self, query: str, k: int, sources: ComplexType`) -> `list[Document]`
  > The ``k`` chunks nearest to ``query``; an index that changed since its engine started is refused.

- **max_marginal_relevance_search**(`self, query: str, k: int, fetch_k: int, lambda_mult: float, sources: ComplexType`) -> `list[Document]`
  > Relevant and diverse chunks: the ``k`` best of the ``fetch_k`` nearest, penalising near-duplicates. An index
  > that changed since its engine started is refused.

- **as_retriever**(`self, search_type: str, search_kwargs: ComplexType`) -> `None`
  > No description available.

### class `IndexRetriever` (document_index.py)

LangChain retriever over a :class:`DocumentIndex` (plain similarity or MMR).

**Methods:**

- **_get_relevant_documents**(`self, query: str`) -> `list[Document]`
  > No description available.

### def `_matching` (document_index.py)

- **Arguments**: `sources: ComplexType`

- **Returns**: `ComplexType`

The sources a filter matches: by the document's name, and on this machine also as given (a local index built by
an earlier version stored paths). A server is sent names only: an index there named after the account, the only
kind that held paths, is never reused.

### def `_named` (document_index.py)

- **Arguments**: `document: Document`

- **Returns**: `Document`

The chunk as the index stores it: its source is its document's name, never a path.

### def `_page` (document_index.py)

- **Arguments**: `value: Any`

- **Returns**: `int`

No description available.

### def `chunk_id` (document_index.py)

- **Arguments**: `document: Document, position: int`

- **Returns**: `str`

Stable identifier of a chunk: same document, page, position and text give the same id.

### def `_to_document` (document_index.py)

- **Arguments**: `hit: Hit`

- **Returns**: `Document`

No description available.

---

## document_loader.py

_High-Performance PDF Document Loader.

Replaces deprecated `langchain_community.document_loaders` with native `pypdf` extraction,
improving performance, eliminating deprecation warnings, and resiliently handling errors._

**Imports**:
`logging`, `pathlib.Path`, `langchain_core.documents.Document`, `pypdf.PdfReader`, `utils.logging_config.exception_said`

### class `PDFDocumentLoader` (document_loader.py)

Lightweight, native PDF document loader using pypdf.

Converts PDF pages into standardized `langchain_core.documents.Document`
objects with complete metadata (source, filename, page, total_pages).

**Methods:**

- **__init__**(`self, file_or_dir_path: ComplexType`) -> `None`
  > Initialize the loader with a file or directory path.
  >
  > Args:
  >     file_or_dir_path: Path to a single PDF or a directory containing PDFs.

- **load_single_pdf**(`self, file_path: ComplexType`) -> `list[Document]`
  > Extract text from an individual PDF file page by page.
  >
  > Args:
  >     file_path: Absolute or relative path to the PDF file.
  >
  > Returns:
  >     List of Document objects representing non-empty pages.

- **load**(`self, recursive: bool`) -> `list[Document]`
  > Load all PDF documents from the initialized path.
  >
  > Args:
  >     recursive: If True and path is a directory, searches subdirectories.
  >
  > Returns:
  >     Aggregated list of Document objects from all discovered PDFs.

- **pdf_files**(`self, recursive: bool`) -> `list[Path]`
  > The PDF files of the initialized path, in the order they are read: the file itself, or the PDFs of the
  > directory (and of its subdirectories when ``recursive``), sorted. An empty list when the path does not exist.
  >
  > The one list of what ``load`` reads: a caller that needs each file as it reads it (its size and date, for
  > the index's manifest) walks this list and calls ``load_single_pdf``.

---

## dossier.py

_The study dossier (Word): what a methods section and its appendix need, built from the session's records.

Sections:

1. Provenance: the dataset, its source file and hash, the parse options, the data fingerprint, the trace and
   its integrity, the software versions;
2. Analysis population and participant flow (STROBE item 13): the flow diagram, the exclusions with the
   criteria behind them, and the definition of every criterion;
3. Data handling: the recorded steps that changed the data (merges, derived variables, conversions,
   clipping, imputations);
4. Missing data: missing values per variable, values filled by single imputation, and the multiple imputation
   with its methods paragraph (reporting items of Sterne et al. 2009);
5. Results: each result added to the dossier with what it was computed on;
6. Calculations from numbers typed by hand: each with its numbers and where they come from, apart from the results
   of the dataset (they have no analysis population, and the participant flow does not count them);
7. References.

The input is plain data (:class:`DossierInput`); the app gathers it (app_pages/study_dossier.py). The dossier
supports these reporting guidelines; it does not certify compliance, and it is not an electronically signed record._

**Imports**:
`__future__.annotations`, `dataclasses`, `logging`, `re`, `dataclasses.dataclass`, `dataclasses.field`, `datetime.datetime`, `io.BytesIO`, `typing.Any`, `pandas`, `docx.Document`, `docx.shared.Cm`, `docx.shared.Pt`, `docx.shared.RGBColor`, `core.attrition.MISSING_VALUES_NOTE`, `core.attrition.FlowExit`, `core.attrition.ParticipantFlow`, `manage.report_tables.ResultBlocks`, `manage.report_tables.source_line`

### class `DossierResult` (dossier.py)

No description available.

### class `DossierCalculation` (dossier.py)

A calculation from numbers typed (a calculator's result added to the dossier): its numbers in words, written
afresh from its spec, where they come from (the user's words; "" when not given), its blocks and when it was
added.

### class `DossierInput` (dossier.py)

No description available.

### def `_text` (dossier.py)

- **Arguments**: `value: Any`

- **Returns**: `str`

A text as a Word document can hold it: the characters XML 1.0 refuses (a vertical tab pasted from a word
processor, a NUL of a fixed-width export) become U+FFFD, so that one value of the data cannot stop the dossier.

### def `_writable` (dossier.py)

- **Arguments**: `value: Any`

- **Returns**: `Any`

``value`` with every text it holds as a Word document can hold it (:func:`_text`): the input of the dossier
passes through it once, whatever its section (a title, a settings line, a table's headers and cells, a line, a
warning, a reference).

### def `_small` (dossier.py)

- **Arguments**: `paragraph: Any, text: str`

- **Returns**: `None`

No description available.

### def `_table` (dossier.py)

- **Arguments**: `doc: Any, frame: pd.DataFrame`

- **Returns**: `None`

No description available.

### def `_write_result` (dossier.py)

- **Arguments**: `doc: Any, result: DossierResult, figure: int`

- **Returns**: `int`

One result of section 5: its title, what it was computed on, its tables, lines, figure and notes. Gives back
the number of the last figure written.

### def `_write_calculation` (dossier.py)

- **Arguments**: `doc: Any, calculation: DossierCalculation`

- **Returns**: `None`

One calculation of section 6: its title, the numbers typed, where they come from and when it was added, then
its tables, lines and notes. Never "Computed on", a population or a number analysed: it read no data.

### def `_pairs` (dossier.py)

- **Arguments**: `doc: Any, rows: list[tuple[ComplexType]]`

- **Returns**: `None`

No description available.

### def `_exclusions` (dossier.py)

- **Arguments**: `flow: ParticipantFlow`

- **Returns**: `pd.DataFrame`

No description available.

### def `_frozen_criteria` (dossier.py)

- **Arguments**: `flow: ParticipantFlow`

- **Returns**: `list[str]`

The criteria of a population kept as the dataset, with their roles, one line each under the step that kept it (so
that two are told apart, and a criterion is never read as one more rule of a threshold): the freeze unticks them,
so the table of the ticked criteria no longer gives their definitions. Its exit lists the step's description, then
a line per criterion.

### def `build_dossier` (dossier.py)

- **Arguments**: `inp: DossierInput`

- **Returns**: `BytesIO`

No description available.

### def `exits_text` (dossier.py)

- **Arguments**: `exit_: FlowExit`

- **Returns**: `str`

One exclusion in words, for captions.

---

## engine.py

_The replay engine: replays a transformation trace headlessly (no Streamlit).

One engine for every caller (audit E10): :func:`run_trace` executes the recorded steps against the
source dataset (or a pre-loaded frame) up to an optional step index. It reads the files a trace names
through the resolver it is given (:class:`manage.paths.PathResolver`: the user's workspace and the files
chosen in the UI, or a command line's files); given none, it reads no file. :func:`execute_trace_pipeline`
keeps the historical ``(df, error)`` signature.

Traces recorded since schema 2 carry, for every step, the fingerprint of the table it produced. The
replay checks each replayed step against it and reports the first *divergence*. A step that cannot be
recomputed (an adopted multiple imputation, a table replaced outside the app) is taken from its recorded
table when there is one (``from_snapshot``), else listed as not replayable. A replay is *reproducible*
when every step was recomputed (or only documents) and matched.

:func:`files_needed` lists every file a replay may read and :func:`locate` finds one, in the order the
replay itself looks: the Reproduce page asks for the missing ones, and the study package carries them. The
resolver is asked for each file with the step that reads it (numbered from 1, as the package numbers them), so
that a study package's members, one per step, are told apart; a member that holds the table as its step read it
is read as that table (:meth:`manage.paths.PathResolver.reads_as_table`).

:class:`ReplayOptions` says how a replay redoes what the trace does not hold: the seed a MissForest step recorded
without its own is replayed with, and which multiple imputations to draw again (each by default; a step not drawn
is checked against the counts it recorded), with a draw's progress. :func:`package_paths` builds the resolver of a
study package's members from its index's files._

**Imports**:
`__future__.annotations`, `logging`, `os`, `collections.abc.Callable`, `collections.abc.Iterable`, `collections.abc.Mapping`, `dataclasses.dataclass`, `dataclasses.field`, `pathlib.Path`, `typing.Any`, `typing.Literal`, `numpy`, `pandas`, `enrich.external_data`, `core.criteria.RULES_VERSION`, `core.fingerprint.ensure_row_ids`, `core.fingerprint.frame_fingerprint`, `core.fingerprint.ids_fingerprint`, `core.fingerprint.ranges_to_ids`, `core.package.ROLE_WORDS`, `core.package.DataFile`, `core.package.FileRole`, `core.population.criteria_from_trace`, `core.population.evaluate_population`, `core.registry.UnknownIdError`, `core.session.restrict_cells`, `core.session.sort_filled`, `core.state.ParseOptions`, `core.state.file_checksum`, `core.steps.DOCUMENT`, `core.steps.SNAPSHOT`, `core.steps.ids`, `enrich.derived.APPROACHES`, `enrich.derived.impute_and_derive`, `enrich.formulas.evaluate_formula_safely`, `enrich.formulas.read_formula`, `enrich.imputation_service.describe_formula_fill`, `enrich.imputation_service.describe_imputation`, `enrich.imputation_service.fill_with_formula`, `enrich.imputation_service.impute_rows`, `enrich.imputation_service.left_missing`, `enrich.recode.FOLD`, `enrich.recode.level_counts`, `enrich.recode.recode_column`, `enrich.recode.values_fp`, `enrich.transformation_logic.apply_variable_transformation`, `ingest.dates.METHOD`, `ingest.dates.convert`, `ingest.dates.smart_parse_dates`, `manage.compute.WorkerBudget`, `manage.compute.one_blas_thread_for_this_process`, `manage.paths.PathResolver`, `manage.paths.read_version`, `utils.logging_config.single_line`, `utils.logging_config.without_values`

### class `StepSeen` (engine.py)

What a replay saw of one step it passed, given to ``on_step``: the step, the tables before and after it (the
replay's own: read them, keep only what is computed from them), how it was passed, the fingerprint of the table
after it as computed here, and the one the trace recorded. An exception raised by the hook ends the replay.

### class `ReplayOptions` (engine.py)

How a replay redoes what a trace does not hold.

``process_seed``: the seed a MissForest step recorded without its own is replayed with: a study package's
``software.random_seed``, the exporter's, which its pre-flight replayed with (both from the seed
``biostats._types.RANDOM_STATE`` holds). None: this process's, as before. It matters only for a column fitted on
more than 200,000 rows, and a step recorded before 9 November 2026 may still differ (its learners have changed
since): its recorded fingerprint decides.

``draw``: the steps whose multiple imputation is drawn again, by the hash each step records (no numbering to
convert); None draws every one. A step not drawn is checked without its draw: its population is evaluated (its
rows in ``ReplayResult.mi_rows``) and compared with the counts the step recorded (its rows, the cells it imputed
in each column, its m); a difference lists it in ``mi_divergence``, with the counts. It is listed in
``not_drawn`` and passed in the mode ``not_drawn``: the caller holds the imputation already (the pre-flight of a
study package, from its session). ``progress``: a draw's progress, from 0 to 1.

``workers``: the server's budget of worker processes (``manage.compute.mi_workers()``), from which each draw
large enough to pay for their start (``manage.compute.pays_to_parallel``) leases what is free, for the time of
that draw alone; None, or a draw too small: the draw runs in this process. The cells are the same either way,
every chain being drawn on one BLAS thread (``biostats.mi.engine.one_blas_thread``): a busy budget changes the
time a replay takes, never its verdict. ``scratch``: the folder under which a parallel draw writes its copy of
the table, deleted with the run; the system's temporary folder when none is given. A caller with a private
folder of its own gives it (the check of a study package): a process that is killed deletes nothing, and
nothing sweeps the system's folder.

A step recorded before every chain was drawn on one thread, and drawn then in the session's process, can give
other last digits now for a variable observed on more than 10,000 rows, or on fewer with very many predictor
columns (``norm`` does; ``pmm``, ``logreg`` and ``polyreg`` did not at 18,400 rows): the warning names the BLAS
threads it recorded ("BLAS threads 14 -> 1"), and ``ReplayResult.mi_changes`` holds them as data.

**Methods:**

- **__post_init__**(`self`) -> `None`
  > No description available.

- **draws**(`self, step: Mapping[ComplexType]`) -> `bool`
  > Whether the multiple imputation of ``step`` is drawn again.

### class `StepRecord` (engine.py)

What a recomputed step did on the replayed data, in the trace's terms (its settings and description): an
imputation's counts and rows depend on the data, so a redone Enrich draft step is recorded with these.

### class `ReplayResult` (engine.py)

No description available.

**Methods:**

- **reproducible**(`self`) -> `bool`
  > Every step recomputed (or only documenting), and every recorded fingerprint matched: a step taken from
  > its recorded table was not reproduced.

- **matches**(`self`) -> `bool`
  > Everything the replay checked holds: no error, no missing file, every recorded fingerprint, and every
  > multiple imputation (its cells when drawn, the inputs it recorded when not), and no step skipped or redone
  > in part. A step taken from its recorded table or not drawn is not reproduced here (``reproducible``) but does
  > not fail this: a study package's pre-flight reads it, holding the imputations it did not draw.

### class `_NotReplayable` (engine.py)

A step the engine cannot recompute; carries the frame to continue from and how it was passed.

### class `NeededFile` (engine.py)

A file a replay of a trace may read: what it is to the replay, the step that reads it (numbered from 1, as a
study package's index numbers it; None: the source, read before the first step), the paths the trace records
for it in the order the replay tries them, then the names of
the saved versions it looks up (the source only; :meth:`manage.paths.PathResolver.dataset`), and the checksum the
step recorded for the file, when it did. A snapshot is optional: without it, its step is skipped with a warning.

### def `_resolve` (engine.py)

- **Arguments**: `path: ComplexType, paths: ComplexType, step: ComplexType`

- **Returns**: `ComplexType`

The file a recorded path stands for at ``step`` (from 1; None for what the trace starts from); None without a
resolver (a replay given none reads no file).

### def `_as_table` (engine.py)

- **Arguments**: `path: ComplexType, paths: ComplexType, step: ComplexType`

- **Returns**: `bool`

Whether the file found for ``path`` at ``step`` holds the table as the step read it (a package's member).

### def `_table` (engine.py)

- **Arguments**: `found: str`

- **Returns**: `pd.DataFrame`

A member that holds a table as its step read it: by pandas alone, as it was written.

### def `_package` (engine.py)

- **Arguments**: `paths: ComplexType`

- **Returns**: `bool`

No description available.

### def `_read_version` (engine.py)

- **Arguments**: `found: str, paths: ComplexType`

- **Returns**: `ComplexType`

A saved version's table; a package's member by pandas alone, never by DuckDB.

### def `_version` (engine.py)

- **Arguments**: `name: str, paths: ComplexType`

- **Returns**: `ComplexType`

A saved version a trace names, from the datasets folder only (PathResolver.dataset).

### def `_read_any` (engine.py)

- **Arguments**: `path: str, parse_options: ComplexType, paths: ComplexType`

- **Returns**: `ComplexType`

Read csv/tsv/txt/xlsx/xls/parquet through the import engine; other names are saved versions, but in a study
package: a member is never looked up by a name.

### def `load_source` (engine.py)

- **Arguments**: `trace_data: dict[ComplexType], paths: ComplexType`

- **Returns**: `tuple[ComplexType]`

The source dataset of a trace, as ``files_needed`` names it and ``locate`` finds it: the recorded artifact
(newer traces), else the path it was loaded from, else the saved version the load recorded. A trace is
user-supplied JSON: each recorded path is looked up through ``paths`` only, never read as written.

### def `_given` (engine.py)

- **Arguments**: `value: object`

- **Returns**: `ComplexType`

No description available.

### def `_settings` (engine.py)

- **Arguments**: `step: object`

- **Returns**: `Mapping[ComplexType]`

No description available.

### def `_loaded` (engine.py)

- **Arguments**: `trace: Mapping[ComplexType]`

- **Returns**: `Mapping[ComplexType]`

The settings of the trace's load (its first step, ``initial_load``).

### def `_snapshot_path` (engine.py)

- **Arguments**: `step: Mapping[ComplexType]`

- **Returns**: `ComplexType`

The recorded table read in place of a step the engine cannot recompute (a ``.parquet`` file); None for a step
it recomputes or that only documents, whose recorded table is never read.

### def `_version_names` (engine.py)

- **Arguments**: `parent: Mapping[ComplexType], loaded: Mapping[ComplexType], recorded: tuple[ComplexType]`

- **Returns**: `tuple[ComplexType]`

The saved versions a source is looked up as, from what the load recorded: the version it was loaded from
(``parent.dataset``), else the dataset's name and version, else (a trace that records neither) each recorded name
without an extension that is not the dataset's name.

### def `trace_problems` (engine.py)

- **Arguments**: `trace: object`

- **Returns**: `list[str]`

What keeps ``trace`` from being a trace this engine replays: a JSON object whose steps are a list of objects, each
naming its kind, every record the replay reads an object (the settings, the population, the data, the reading
options), a merged file named by a string. Empty when it is one. The messages quote nothing of the file: a trace
is user-supplied. :func:`run_trace` refuses a trace with a problem, saying the first.

### def `files_needed` (engine.py)

- **Arguments**: `trace: Mapping[ComplexType]`

- **Returns**: `list[NeededFile]`

Every file a replay of ``trace`` may read, in the order it reads them: the source dataset (its recorded copy, then
the path it was loaded from, then the saved version the load recorded; a state replayed from another trace is a
role of its own, which no file of the trace's names), each merge's file (read through its recorded path only), and
the recorded table of each step the engine cannot recompute. The Reproduce page asks for the missing ones; the
study package carries them, and reads nothing else (:meth:`manage.paths.PathResolver.for_package`). It never
raises on a JSON object: what it cannot read, it does not list (``trace_problems`` says why).

### def `_locate` (engine.py)

- **Arguments**: `needed: NeededFile, paths: ComplexType`

- **Returns**: `ComplexType`

The file that stands for ``needed``, in the replay's order: (what the trace names it, the file, whether it is a
saved version); None when none is found.

### def `locate` (engine.py)

- **Arguments**: `needed: NeededFile, paths: ComplexType`

- **Returns**: `ComplexType`

The file of this machine that stands for ``needed``, found as the replay finds it; None when none is.

### def `package_paths` (engine.py)

- **Arguments**: `trace: Mapping[ComplexType], files: Iterable[DataFile], folder: ComplexType`

- **Returns**: `PathResolver`

The resolver of a study package's members for ``trace``: each file :func:`files_needed` lists, matched by its
role and its step with the package's file of that role and step (``files``: its index's ``DataFile``s), found in
``folder`` under the member's name, the format's own. A member that holds the table as its step read it
(``as_read``) is read as that table; a saved version the trace starts from is found by the names its load
recorded, and read as a saved version (its row ids). A file of the trace that the package does not hold is left
out: the replay says it is missing.

### def `_population_rows` (engine.py)

- **Arguments**: `df: pd.DataFrame, block: dict[ComplexType], index: int, warnings: list[str], frames: ComplexType`

- **Returns**: `pd.Index`

Rows of ``df`` kept by the population recorded in a step (criteria re-evaluated as they were), on the table it was
evaluated on when ``frames`` holds it (by its fingerprint), else on ``df``. Every step of an Enrich draft is scoped
to the population of the data before the draft, which a fill of the same draft can change: a weight filled above
a plausibility rule's bound must not take its row out of the next fill. A population recorded under other rules
is taken from the rows the step holds; when it holds none, a step that changes the data on it is refused, and
one that only checks it (``checks_only``) reads its criteria now, with a warning. So is one recorded under these
rules whose criteria keep other rows of the very table it was recorded on (its fingerprint): the same definitions
on the same table, so the rules are read otherwise now, whatever their version says.

### def `_recorded_rows` (engine.py)

- **Arguments**: `block: Mapping[ComplexType], frame: pd.DataFrame`

- **Returns**: `ComplexType`

The rows a recorded population kept, from its step: the rows it kept, or (a large population holds only these)
the table's rows less those its criteria excluded, since a row leaves the population when any ticked criterion
excludes it; None when the step holds neither.

### def `_rules_version` (engine.py)

- **Arguments**: `block: Mapping[ComplexType]`

- **Returns**: `int`

The version of how a recorded population's rules were read: 1 when the block names none (written before the
version was recorded), 0 when it names one that is no number.

### def `_snapshot` (engine.py)

- **Arguments**: `step: dict[ComplexType], index: int, paths: ComplexType`

- **Returns**: `ComplexType`

No description available.

### def `_enrichment` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_with_inputs` (engine.py)

- **Arguments**: `step: dict[ComplexType]`

- **Returns**: `ComplexType`

A targeted imputation's params with the variables of its formula other than its target ("inputs"), which
earlier versions did not record: a value an exact formula computed from a single-imputed one, or from none, is
single-imputed (core.session.sort_filled).

### def `_scoped_rows` (engine.py)

- **Arguments**: `df: pd.DataFrame, step: dict[ComplexType], index: int, warnings: list[str], result: ComplexType`

- **Returns**: `ComplexType`

The rows an imputation is fitted on and fills: the population recorded with the step, as when it was applied;
None (every row) when none was recorded, as by earlier versions, or when no criterion was ticked.

### def `_imputation` (engine.py)

- **Arguments**: `df, step, index, paths, warnings, result, options`

- **Returns**: `None`

No description available.

### def `_targeted_imputation` (engine.py)

- **Arguments**: `df, step, index, paths, warnings, result, options`

- **Returns**: `None`

No description available.

### def `_variable_transformation` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_variable_computation` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_data_type_conversion` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_missing_value_handling` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_rename_columns` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_recode_levels` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

The recode redone: the fold rule recomputed on the values read, the recorded choices over it. A recode recorded
under another rule (another version of Data > Clean, earlier or later) is refused: the column is cleaned again; so
is a record without what the replay checks. Differences are said by their number, never by a value.

### def `_apply_filter` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_population_definition` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_mi_impute` (engine.py)

- **Arguments**: `df, step, index, paths, warnings, result, options`

- **Returns**: `None`

Re-run a multiple imputation on its population and check the imputed cells against the recorded hash; a step
the options do not draw is checked without its draw: its population against the counts it recorded (the table
it leaves is checked by its fingerprint, as every step's).

### def `_inputs_differ` (engine.py)

- **Arguments**: `frame: pd.DataFrame, rows: pd.Index, spec: Any, params: Mapping[ComplexType], block: Mapping[ComplexType]`

- **Returns**: `list[str]`

What a multiple imputation recorded of its inputs that the replayed population does not give, in counts: its
rows (their number, and which they are: the population's fingerprint), the cells it imputed in each column it
imputed (a derived variable, computed in each dataset, aside), and its m against its specification's. Empty when
it gives them all, or when the step recorded none (an early one).

### def `_mi_draw` (engine.py)

- **Arguments**: `df, rows, spec, params, index, warnings, result, options`

- **Returns**: `None`

The draw of a multiple imputation step, its cells checked against the recorded hash; in this process, or in
worker processes leased from ``options.workers`` for this draw alone when it is large enough to pay for their
start: the cells are the same.

### def `_freeze_population` (engine.py)

- **Arguments**: `df, step, index, paths, warnings, result, options`

- **Returns**: `None`

No description available.

### def `_outlier_clipping` (engine.py)

- **Arguments**: `df, step, index, paths, warnings`

- **Returns**: `None`

No description available.

### def `_apply_step` (engine.py)

- **Arguments**: `df: pd.DataFrame, step: dict[ComplexType], index: int, paths: ComplexType, warnings: list[str], result: ComplexType, options: ComplexType`

- **Returns**: `tuple[ComplexType]`

Apply one recorded step; returns (df, missing_path, how it was passed). Raises _NotReplayable for a step it
cannot redo, with the frame to go on from and its mode (in part, or skipped).

### def `apply_steps` (engine.py)

- **Arguments**: `df: pd.DataFrame, steps: list[dict[ComplexType]]`

- **Returns**: `ReplayResult`

Replay ``steps`` on ``df`` (step numbers in messages start at ``start``), checking fingerprints; ``paths`` finds
the files the steps name (none read without it). ``frames``:
tables a step's population may name by fingerprint although the replay does not pass through them (a draft
redone one change at a time names the dataset it was built on). ``on_step(StepSeen)`` is called after each step
the replay passes (not on the one it stops at), so that a caller takes each step's shape, profile or fingerprint
in the same pass (the study package's checks). ``options``: :class:`ReplayOptions`.

A replay leaves the calling process on one BLAS thread, for good: what it compares was recorded so
(``manage.compute.one_blas_thread_for_this_process``).

### def `run_trace` (engine.py)

- **Arguments**: `trace_data: dict[ComplexType]`

- **Returns**: `ReplayResult`

Replay ``trace_data`` (all steps, or up to and including ``upto``) and return the resulting frame; ``on_step``
and ``options`` as for :func:`apply_steps`, which also leaves the calling process on one BLAS thread. A file
that is not a trace this version replays (``trace_problems``) is refused, with the first reason as the
error.

### def `execute_trace_pipeline` (engine.py)

- **Arguments**: `trace_data: dict[ComplexType], progress_callback: ComplexType`

- **Returns**: `tuple[ComplexType]`

Historical signature: ``(result_dataframe, error_message)``.

---

## factory.py

_Connector Factory for RAG LLMs and Embeddings.

Instantiates provider-specific connectors from a :class:`ProviderConfig` through the providers' registry
(:data:`manage.rag.providers.AI_PROVIDERS`): each provider declares its chat and embedding connectors, imported when an
engine starts, and its default models. A provider this version does not offer is refused with the valid names, never
replaced by another (an unknown name used to become Gemini, a cloud provider nobody chose)._

**Imports**:
`importlib`, `logging`, `typing.Any`, `base.BaseEmbeddingConnector`, `base.BaseLLMConnector`, `providers.declared_for`, `providers.default_models`, `providers.embedder_for`, `providers.declarations.BaseAIProvider`, `schemas.ProviderConfig`, `schemas.ProviderType`

### class `ConnectorFactory` (factory.py)

Factory for creating LLM and Embedding connectors.

**Methods:**

- **get_llm_connector**(`cls, config: ProviderConfig`) -> `BaseLLMConnector`
  > The chat connector of ``config.provider``. ``for_models``: built only to ask the provider which models it
  > lists (Settings, at most once a minute for a key): the log then does not read as an engine being set up, with
  > a model that is only the provider's first.

- **get_embedding_connector**(`cls, config: ProviderConfig`) -> `BaseEmbeddingConnector`
  > The embedding connector of ``config.provider``; ValueError for a provider without an embedding API.

- **create_connectors**(`cls, provider: str, model_name: ComplexType, embedding_model: ComplexType, api_key: ComplexType, base_url: ComplexType, temperature: float, embedding_provider: ComplexType, embedding_api_key: ComplexType, embedding_base_url: ComplexType`) -> `tuple[ComplexType]`
  > Convenience factory method constructing both connectors from keyword arguments.
  >
  > ``embedding_provider`` lets the documents be embedded by another provider than the one that answers; a provider
  > without an embedding API (Claude) is embedded by the first provider that has one (local Ollama) unless another
  > is given. ``embedding_api_key`` / ``embedding_base_url`` configure that provider. The default models are the
  > first each provider declares.

### def `_declared` (factory.py)

- **Arguments**: `provider: ComplexType`

- **Returns**: `type[BaseAIProvider]`

No description available.

### def `_connector` (factory.py)

- **Arguments**: `target: str`

- **Returns**: `Any`

No description available.

---

## flow_figure.py

_The participant flow as a static picture (PNG) for the Word dossier: the same boxes and geometry as the app's
diagram (core.attrition.flow_layout), drawn with matplotlib's object API (no pyplot state, safe in a server)._

**Imports**:
`__future__.annotations`, `io.BytesIO`, `textwrap.wrap`, `matplotlib.figure.Figure`, `matplotlib.patches.FancyBboxPatch`, `core.attrition.ANALYSIS`, `core.attrition.POPULATION`, `core.attrition.FlowExit`, `core.attrition.ParticipantFlow`, `core.attrition.flow_layout`

### def `flow_png` (flow_figure.py)

- **Arguments**: `flow: ParticipantFlow`

- **Returns**: `bytes`

No description available.

---

## gemini.py

_Google Gemini Provider Connectors.

Utilizes the modern `google-genai` SDK with retry logic,
temperature controls, and embedding integration._

**Imports**:
`logging`, `mimetypes`, `random`, `secrets`, `time`, `collections.abc.Callable`, `typing.Any`, `langchain_core.callbacks.manager.CallbackManagerForLLMRun`, `langchain_core.messages.AIMessage`, `langchain_core.messages.BaseMessage`, `langchain_core.messages.HumanMessage`, `langchain_core.messages.SystemMessage`, `langchain_core.outputs.ChatGeneration`, `langchain_core.outputs.ChatResult`, `utils.logging_config.exception_said`, `utils.logging_config.redact_secrets`, `base.BaseEmbeddingConnector`, `base.BaseLLMConnector`, `schemas.ProviderConfig`, `declarations.Gemini`

### class `GeminiChatConnector` (gemini.py)

Chat connector for Google Gemini models via google-genai SDK.

**Methods:**

- **__init__**(`self, config: ProviderConfig`) -> `None`
  > No description available.

- **_llm_type**(`self`) -> `str`
  > No description available.

- **model_name**(`self`) -> `str`
  > No description available.

- **listed_models**(`self`) -> `ComplexType`
  > The chat models Google lists for the key, in its order (is_chat_model: no image, speech or embedding
  > model); None when it cannot be asked (no key, no SDK), when a page of the list does not come within
  > _LIST_SECONDS at its one attempt, or when the list names no chat model. The client's own API version is
  > asked: a model listed here is one the same client can call.

- **get_available_models**(`self`) -> `list[str]`
  > The chat models the key may use (GEMINI_CHAT_MODELS when the API cannot be asked).

- **_temperature**(`self, asked: float`) -> `ComplexType`
  > The temperature to send: none to a model that chooses its own sampling (declarations.Gemini).

- **_generate**(`self, messages: list[BaseMessage], stop: ComplexType, run_manager: ComplexType`) -> `ChatResult`
  > No description available.

- **read_document**(`self, path: str, prompt: str, progress: ComplexType`) -> `str`
  > The model's answer to ``prompt`` about the document at ``path``, uploaded to Google's file API from an open
  > file under a name chosen here (Google is sent neither the file's name nor its path), then Google is asked to
  > delete it however the answer ends, a failed upload included (Google also expires uploaded files on its own).
  > Raises on any failure; gives up when Google is still processing the file after five minutes.

### class `GeminiEmbeddingConnector` (gemini.py)

Embedding connector for Google Gemini models.

**Methods:**

- **__init__**(`self, config: ProviderConfig`) -> `None`
  > No description available.

- **get_available_models**(`self`) -> `list[str]`
  > No description available.

- **_embed_single**(`self, text: str`) -> `list[float]`
  > The vector of a text by the chosen model, or its error: the build of an index asks again. Never another model's:
  > the vectors of two models are not comparable, so a search finds such a passage at random, while the index names
  > the chosen model.

- **embed_documents**(`self, texts: list[str]`) -> `list[list[float]]`
  > No description available.

- **embed_query**(`self, text: str`) -> `list[float]`
  > No description available.

### def `google_client` (gemini.py)

- **Arguments**: `api_key: str`

- **Returns**: `Any`

Google's client for a key, on the Gemini API and its stable version. The address, the service and the version are
named: left out, the SDK takes them from its own defaults (its version 3 changed the API's version) and from the
server's environment, where a variable set for another program moves every request to another host
(GOOGLE_GEMINI_BASE_URL), to Google Cloud's service (GOOGLE_GENAI_USE_VERTEXAI) or to another version
(GOOGLE_GENAI_API_VERSION).

### def `is_chat_model` (gemini.py)

- **Arguments**: `name: str, actions: ComplexType`

- **Returns**: `bool`

A Gemini or Gemma model that answers text (generateContent) and is not one of the specialised models.

---

## inspection.py

_``python -m manage.replay inspect PACKAGE``: what a received study package holds, without replaying it. (The module
is not named ``inspect``: a file run from this folder would then import it in place of the standard library's.)

It reads the file with the safe reader (``manage.package_zip``) and writes, for a terminal of 80 columns and of any
code page: the file, the kind of package, **the package's hash before any password**, and its files with their
sizes; then, with the password of a package that holds the data, that each file is the sender's, and what the
package's index says of it: the software that made it, the study, to whom and under what it was sent, the data by
role, the trace and the privacy rules. Nothing of a file that holds the study's own texts is shown: the numbers and
the closed values of the index only, and the two texts the exporter typed for the export, through
``core.package.shown``, as the file's name is. It writes nothing to disk.

Its exit code says what happened:

- ``0``: read, and nothing failed: the clear part when no password is given, every file with it, and the hash given,
  if any, is the package's;

- ``1``: read, but not the package its sender made: a file does not match its checksum, or the package's hash is not
  the one given;

- ``2``: not read: not a package, a later version's, a zip that is not laid out as the writer's, the wrong password,
  a password file that cannot be read;

- ``64``: the command was not understood (an option, or the value given to one), or cannot run here (a password
  asked for where nobody can type one unseen);

- ``70``: an error of the program itself (``manage.replay.__main__`` names it by its kind).

The password is never an argument (a command line is kept by the shell and shown to every user of the computer):
``--password-file FILE`` reads it from a file's first line, ``--ask-password`` asks for it on a terminal that can
hide what is typed, three times at most. Without either, the clear part is all it reads, and it says so: it never
waits for an input nobody is there to give. Nothing typed on the command line is written back: a file that is not
found is not named.

Standard library, ``core.package`` (with ``core.privacy``), ``manage.package_zip``, ``manage.replay.commandline``
and ``utils.environment`` only: never numpy, pandas, pydantic, Streamlit or the replay's engine; no ``.env`` and no
setting; pyzipper only once a password is given (a test reads the modules a run has loaded). It configures no log
and writes none: its report is its output._

**Imports**:
`__future__.annotations`, `argparse`, `json`, `os`, `collections.abc.Callable`, `pathlib.Path`, `typing.Any`, `typing.BinaryIO`, `typing.TextIO`, `core.package`, `manage.package_zip`, `manage.replay.commandline.EXIT_NOT_READ`, `manage.replay.commandline.EXIT_NOT_WHAT_WAS_SENT`, `manage.replay.commandline.EXIT_OK`, `manage.replay.commandline.EXIT_USAGE`, `manage.replay.commandline.PROMPT`, `manage.replay.commandline.CannotAsk`, `manage.replay.commandline.no_console_words`, `manage.replay.commandline.password_file_note`, `manage.replay.commandline.password_from_file`, `manage.replay.commandline.typed_unseen`, `manage.replay.commandline.wrapped`, `utils.environment.app_version`, `utils.environment.git_commit`

### class `_Report` (inspection.py)

Where the report goes: lines as they come, or one JSON object at the end.

**Methods:**

- **__init__**(`self, out: TextIO, err: TextIO, as_json: bool`) -> `None`
  > No description available.

- **say**(`self, lines: list[str]`) -> `None`
  > No description available.

- **note**(`self, text: str`) -> `None`
  > Words for whoever runs the command, on the error stream, wrapped.

- **refuse**(`self, text: str`) -> `None`
  > A refusal: on the error stream, and kept among the facts.

- **end**(`self, code: int`) -> `int`
  > No description available.

### def `hash_given` (inspection.py)

- **Arguments**: `text: str`

- **Returns**: `ComplexType`

The package hash a sender gave, as it is compared: its 16 to 64 hexadecimal characters in lower case, the
hyphens and the spaces between them dropped; None for anything else.

### def `differs_at` (inspection.py)

- **Arguments**: `given: str, package_hash: str`

- **Returns**: `ComplexType`

The first character (counted from 1) at which the hash given is not the package's; None when it is.

### def `_grouped` (inspection.py)

- **Arguments**: `digits: str`

- **Returns**: `str`

No description available.

### def `_size` (inspection.py)

- **Arguments**: `count: int`

- **Returns**: `str`

No description available.

### def `_plural` (inspection.py)

- **Arguments**: `count: int, one: str, many: ComplexType`

- **Returns**: `str`

No description available.

### def `refusal_words` (inspection.py)

- **Arguments**: `refused: pz.Refused, name: str, size: int`

- **Returns**: `str`

Why a file was refused, for whoever received it: what happened, what was not done, what to do. Nothing of the
file is quoted: a member is named only by the format's own name (``Refused.member``, set once the names passed
the format's list), ``core.package``'s reason quotes nothing, and ``name`` is the file's name as shown.
``from_file``: the password came from ``--password-file``; ``opened``: the clear part was read and shown.

### def `not_matching_words` (inspection.py)

- **Arguments**: `members: list[str]`

- **Returns**: `list[str]`

What is said of members whose bytes are not those the manifest lists (their names are the format's own).

### def `_member_line` (inspection.py)

- **Arguments**: `entry: pz.Entry, tier: str`

- **Returns**: `str`

No description available.

### def `clear_part` (inspection.py)

- **Arguments**: `opened: pz.Opened, name: str, given: ComplexType, this_version: tuple[ComplexType]`

- **Returns**: `list[str]`

What is read before any password: the file, the kind of package, its hash and its files.

### def `_file_line` (inspection.py)

- **Arguments**: `entry: pk.DataFile`

- **Returns**: `str`

No description available.

### def `opened_part` (inspection.py)

- **Arguments**: `read: pz.Opened, utf8: bool`

- **Returns**: `list[str]`

What the index of a package that holds the data says of it, once every file was read with the password.

### def `_policy_words` (inspection.py)

- **Arguments**: `policy: pk.Policy`

- **Returns**: `str`

No description available.

### def `without_data_part` (inspection.py)

- **Arguments**: `read: pz.Opened`

- **Returns**: `list[str]`

A package without the data, read whole: it is not encrypted.

### def `_is_utf8` (inspection.py)

- **Arguments**: `stream: TextIO`

- **Returns**: `bool`

No description available.

### def `run` (inspection.py)

- **Arguments**: `options: argparse.Namespace`

- **Returns**: `int`

``inspect`` for the options ``manage.replay.__main__`` defines: the report on ``out``, the refusals and the prompts on
``err``, and the exit code. ``is_terminal``: whether a person is there to type a password; ``typed``: how one
is read without being shown (``CannotAsk`` when it cannot be).

### def `_inspected` (inspection.py)

- **Arguments**: `file: BinaryIO, report: _Report, given: ComplexType, options: argparse.Namespace, typed: Callable[ComplexType]`

- **Returns**: `int`

No description available.

### def `_read` (inspection.py)

- **Arguments**: `report: _Report, read: ComplexType, name: str, size: int, utf8: bool`

- **Returns**: `int`

The end of the report once every file was read, or the reading refused.

---

## lancedb_index.py

_LanceDB engine: embedded, serverless, columnar storage on disk (Lance format).

Vectors live in files under the user's workspace, so memory use stays low and nothing has to run
beside the application. Search is exact (brute force, cosine) up to :data:`ANN_THRESHOLD` chunks;
beyond that :meth:`LanceDBIndex.optimize` builds an IVF index for approximate search._

**Imports**:
`__future__.annotations`, `logging`, `pathlib.Path`, `typing.Any`, `core.registry.Availability`, `utils.logging_config.exception_said`, `base.BaseVectorIndex`, `base.ChunkRow`, `base.Hit`, `base.VectorEngine`, `base.VectorStoreError`

### class `LanceDBIndex` (lancedb_index.py)

No description available.

**Methods:**

- **__init__**(`self, directory: Path`) -> `None`
  > No description available.

- **availability**(`cls`) -> `Availability`
  > No description available.

- **open**(`cls, directory: Path`) -> `LanceDBIndex`
  > No description available.

- **location**(`self`) -> `str`
  > No description available.

- **_connect**(`self`) -> `None`
  > No description available.

- **_tables**(`self`) -> `list[str]`
  > No description available.

- **exists**(`self`) -> `bool`
  > No description available.

- **_table**(`self`) -> `None`
  > No description available.

- **reset**(`self, dim: int`) -> `None`
  > No description available.

- **add**(`self, rows: list[ChunkRow]`) -> `None`
  > No description available.

- **query**(`self, vector: list[float], k: int, sources: ComplexType`) -> `list[Hit]`
  > No description available.

- **count**(`self`) -> `int`
  > No description available.

- **optimize**(`self`) -> `None`
  > No description available.

- **close**(`self`) -> `None`
  > No description available.

### def `_sql_literal` (lancedb_index.py)

- **Arguments**: `value: str`

- **Returns**: `str`

No description available.

---

## limits.py

_The limits of a worker process, on each platform.

- **Windows:** one Job Object per worker, made with ``ctypes`` (pywin32 is no dependency of the application): a memory
  limit per process (an allocation beyond it raises MemoryError inside the worker, which lives on), one active process
  (the worker cannot start another), kill on close (the worker ends with the server, a crash of the server included),
  and death on an unhandled exception (no error dialog waits).

- **Linux:** the worker limits itself before numpy loads (:func:`limit_self`): its data (``RLIMIT_DATA``, since Linux
  4.7 its private writable memory, mapped memory included), no core file (it would hold data), and the system's
  out-of-memory killer taking it first (``oom_score_adj`` 1000). Before each job its CPU time is limited too
  (:func:`cpu_deadline`): a worker whose parent can no longer end it stops by itself.

- **macOS:** the time limit only (and the CPU's): the system does not hold a data limit on mapped memory.

**No lower priority:** the time limit is the server's clock, so a worker the system starves of processor time would
miss it. With every core busy, a worker below normal priority did not start within 30 s three times out of three,
and ordinary criteria reached the time limit; at normal priority it started. A runaway expression is bounded by the
time limit, on at most ``CMP_FORMULA_WORKERS`` processes.

This module imports the standard library only: the worker's bootstrap calls it before anything else loads._

**Imports**:
`__future__.annotations`, `sys`, `typing.Any`

### def `mechanism` (limits.py)

- **Arguments**: ``

- **Returns**: `str`

How a worker's memory is limited here, for the server's log.

### def `memory_limited` (limits.py)

- **Arguments**: ``

- **Returns**: `bool`

No description available.

### def `limit_self` (limits.py)

- **Arguments**: `memory_mb: int`

- **Returns**: `None`

In the worker, before numpy loads: its data limited to ``memory_mb`` (Linux), no core file, the out-of-memory
killer's first choice. Nothing on Windows: its Job Object holds it.

### def `cpu_deadline` (limits.py)

- **Arguments**: `seconds: float`

- **Returns**: `None`

In the worker, before each job (POSIX): its CPU time limited to what it used, the job's time limit and 5 s more,
so that a worker its parent can no longer end stops by itself (SIGXCPU ends a process).

### def `machine_memory_mb` (limits.py)

- **Arguments**: ``

- **Returns**: `ComplexType`

The memory this server may use, in megabytes: its container's (cgroup ``memory.max``) or its machine's; None
when it cannot be read.

---

## local_duckdb.py

_Local DuckDB IAM Provider.

Default, zero-dependency embedded authentication backend utilizing DuckDB
and bcrypt password hashing. Designed for single-node deployments, air-gapped
clinical environments, and full backward compatibility._

**Imports**:
`logging`, `os`, `collections.abc.Iterable`, `datetime.datetime`, `datetime.timedelta`, `typing.Any`, `typing.cast`, `bcrypt`, `duckdb`, `utils.data_paths`, `core.workspace.safe_dirname`, `utils.logging_config.exception_said`, `utils.logging_config.single_line`, `utils.settings.get_settings`, `base.BaseIAMProvider`, `schemas.AuthResult`, `schemas.IAMConfig`, `schemas.UserCredentials`, `schemas.UserProfile`, `schemas.UserRole`

### class `LocalDuckDBIAMProvider` (local_duckdb.py)

Local embedded IAM backend using DuckDB and bcrypt.

**Methods:**

- **from_config**(`cls, config: IAMConfig`) -> `LocalDuckDBIAMProvider`
  > No description available.

- **__init__**(`self, db_path: ComplexType`) -> `None`
  > Initialize the local DuckDB IAM provider.
  >
  > Args:
  >     db_path: Optional custom path to users.duckdb file. If None,
  >              resolves via standard data paths.

- **provider_name**(`self`) -> `str`
  > Return provider identifier.

- **_get_connection**(`self`) -> `ComplexType`
  > Acquire an on-demand DuckDB connection.
  > Closes explicitly per operation to prevent Windows file lock conflicts.

- **_init_database**(`self`) -> `None`
  > Initialize user directory table and apply schema migrations.

- **authenticate**(`self, credentials: UserCredentials`) -> `AuthResult`
  > Authenticate local credentials against bcrypt password hashes.

- **create_user**(`self, username: str, password: str, role: UserRole, auto_activate: bool`) -> `tuple[ComplexType]`
  > Provision a new local user with bcrypt password hashing.

- **verify_session**(`self, token: str`) -> `AuthResult`
  > Validate local session token.

- **_row_padded**(`raw: Any`) -> `tuple[ComplexType]`
  > username, is_active, role, created_at (missing trailing columns become None).

- **get_user**(`self, username: str`) -> `ComplexType`
  > Retrieve user profile from local database.

- **list_users**(`self`) -> `list[UserProfile]`
  > List all users in local database.

- **activate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Activate a user account.

- **_is_admin_account**(`self, username: str`) -> `bool`
  > True when the account exists and holds the administrator role.

- **deactivate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Deactivate a user account (administrator accounts are protected).

- **delete_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Delete a user account (administrator accounts are protected).

- **update_password**(`self, username: str, new_password: str`) -> `tuple[ComplexType]`
  > Update password for an existing user.

### def `_folder` (local_duckdb.py)

- **Arguments**: `username: str`

- **Returns**: `ComplexType`

No description available.

### def `_shares_a_folder` (local_duckdb.py)

- **Arguments**: `username: str, existing: Iterable[str]`

- **Returns**: `bool`

Whether ``username`` would have the workspace folder of an existing account (core.workspace.safe_dirname).

---

## manager.py

_IAM Manager and Factory.

Provides a unified, framework-agnostic facade for identity and access management.
Dynamically resolves and instantiates the active IAM provider (Local DuckDB,
Better Auth, or Disabled) based on environment configuration or runtime parameters._

**Imports**:
`logging`, `typing.Any`, `core.workspace.workspace_exists`, `utils.logging_config.exception_kind`, `utils.logging_config.exception_said`, `utils.logging_config.single_line`, `utils.settings.Settings`, `utils.settings.get_settings`, `.authz`, `.setup_token`, `base.BaseIAMProvider`, `providers.IAM_PROVIDERS`, `schemas.AuthResult`, `schemas.IAMConfig`, `schemas.IAMProviderType`, `schemas.UserCredentials`, `schemas.UserProfile`, `schemas.UserRole`

### class `IAMConfigurationError` (manager.py)

The accounts are misconfigured, and the app must not start as if they were not: an identity provider that is
not the one configured, or a first administrator's password that is set and cannot be used. Its words name
settings, never their values.

### class `IAMManager` (manager.py)

Central facade managing IAM operations and provider lifecycle.

**Methods:**

- **__init__**(`self, config: ComplexType`) -> `None`
  > Initialize IAM Manager with configuration or environment variables.

- **_resolve_config_from_env**(`cls, settings: ComplexType`) -> `IAMConfig`
  > The IAM configuration of the settings (utils.settings; the current ones by default). An unknown
  > CMP_IAM_PROVIDER raises IAMConfigurationError: a misspelt provider used to give local accounts without a word,
  > so a server meant to sign users in elsewhere ran with its own accounts instead.

- **_build_provider**(`cls, config: IAMConfig`) -> `BaseIAMProvider`
  > Construct the designated provider instance.

- **provider**(`self`) -> `BaseIAMProvider`
  > Get the active IAM provider instance.

- **is_enabled**(`self`) -> `bool`
  > Whether authentication gating is active.

- **provider_name**(`self`) -> `str`
  > Name of the active provider.

- **provider_type**(`self`) -> `IAMProviderType`
  > The configured provider (CMP_IAM_PROVIDER, or the configuration given).

- **set_provider**(`self, provider: BaseIAMProvider`) -> `None`
  > Manually inject a custom or mock IAM provider.

- **reset_provider**(`self`) -> `None`
  > Reset provider to default environment configuration.

- **authenticate**(`self, credentials: UserCredentials`) -> `AuthResult`
  > Authenticate user credentials.

- **create_user**(`self, username: str, password: str, role: UserRole, auto_activate: bool`) -> `tuple[ComplexType]`
  > Provision a new user account. A name whose workspace folder exists is refused, with the message of a name taken
  > (core.workspace.workspace_exists): the folder may hold another account's files, such as the folder an earlier
  > version gave an account that has not signed in since. The server's operator may reuse it (``reuse_folder``,
  > manage_users.py create-admin). A password the rule refuses (``authz.validate_password``) creates no account:
  > held here, whatever the caller checked.

- **verify_session**(`self, token: str`) -> `AuthResult`
  > Verify an existing session token.

- **get_user**(`self, username: str`) -> `ComplexType`
  > Fetch user profile.

- **list_users**(`self`) -> `list[UserProfile]`
  > List registered user profiles.

- **get_all_users**(`self`) -> `list[str]`
  > Return list of all registered usernames.

- **get_all_users_with_status**(`self`) -> `list[dict[ComplexType]]`
  > Every account with its status, as the Users page lists them.

- **activate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Activate user account.

- **deactivate_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Deactivate user account.

- **delete_user**(`self, username: str`) -> `tuple[ComplexType]`
  > Delete user account.

- **update_user_password**(`self, username: str, new_password: str`) -> `tuple[ComplexType]`
  > Update user credentials; a password the rule refuses (``authz.validate_password``) changes nothing.

- **_setup_dir**(``) -> `str`
  > No description available.

- **_has_active_admin**(`self`) -> `bool`
  > No description available.

- **setup_pending**(`self`) -> `bool`
  > True when the first administrator must be created with the setup token of the server log.

- **issue_setup_token**(`self`) -> `ComplexType`
  > A new first-run setup token (the previous one stops working); None when no setup is needed.

- **create_first_admin**(`self, token: str, username: str, password: str`) -> `tuple[ComplexType]`
  > Create the first administrator with the one-time setup token (follow-up programme M4).

- **ensure_bootstrap_admin**(`self`) -> `tuple[ComplexType]`
  > Create the initial administrator when no active administrator exists.
  >
  > Credentials come from CMP_ADMIN_USERNAME (default 'admin') and CMP_ADMIN_PASSWORD or
  > CMP_ADMIN_PASSWORD_FILE. Without them, a one-time setup token is written to the server log and the
  > login page creates the first administrator with it (manage/iam/setup_token.py). A password that is set
  > and cannot be used (shorter than CMP_MIN_PASSWORD_LENGTH or refused by ``authz.validate_password``
  > otherwise; a file that is missing, empty or not UTF-8 text) raises IAMConfigurationError, which stops the
  > start: no administrator, and no setup token in its place. Nothing happens when the IAM provider is
  > disabled or when an active administrator already exists.

### def `_configured_password` (manager.py)

- **Arguments**: `iam: Any`

- **Returns**: `tuple[ComplexType]`

The first administrator's password as the installation gives it: ``(password, setting, problem)``.

- No password configured: ``(None, "", "")``.

- One that can be used: the password, the setting it was read from, ``""``.

- One that is set and cannot be used: ``(None, setting, why)``, a sentence that holds nothing of the password.

CMP_ADMIN_PASSWORD comes before CMP_ADMIN_PASSWORD_FILE, which is then not read. The file is read as UTF-8, a
byte order mark aside (Notepad's "UTF-8 with BOM": the mark is no character of the password); an error of
reading it is named by its kind, since a decoding error's own text quotes a byte of the password.

### def `get_iam_manager` (manager.py)

- **Arguments**: `config: ComplexType`

- **Returns**: `IAMManager`

Retrieve or initialize the global IAMManager instance.

---

## mi_store.py

_Files of a multiple imputation saved with a dataset version (in the ``mi/`` folder of the datasets).

``<version>.cells.parquet``  the imputed cells: row id, column, imputation number, value (number or text)
``<version>.rows.parquet``   row id, hash of the model columns at fitting time, stratum (binding)
``<version>.json``           the binding (spec, methods, population), the engine information, diagnostics

The observed data are the saved version itself; together they rebuild the ``MIData`` and its status
against the current analysis population. Writes are atomic (temporary file, then replace)._

**Imports**:
`__future__.annotations`, `json`, `os`, `pathlib.Path`, `typing.Any`, `numpy`, `pandas`, `biostats.mi.binding.MIBinding`, `biostats.mi.binding.StoredMI`, `biostats.mi.data.MIData`

### def `mi_dir` (mi_store.py)

- **Arguments**: `dataset_dir: ComplexType`

- **Returns**: `Path`

No description available.

### def `_paths` (mi_store.py)

- **Arguments**: `dataset_dir: ComplexType, name: str`

- **Returns**: `dict[ComplexType]`

No description available.

### def `_atomic` (mi_store.py)

- **Arguments**: `path: Path, write`

- **Returns**: `None`

No description available.

### def `_jsonable` (mi_store.py)

- **Arguments**: `value: Any`

- **Returns**: `Any`

No description available.

### def `save_mi` (mi_store.py)

- **Arguments**: `stored: StoredMI, dataset_dir: ComplexType, name: str`

- **Returns**: `list[Path]`

Write the three files of ``stored`` for the saved version ``name``.

### def `has_mi` (mi_store.py)

- **Arguments**: `dataset_dir: ComplexType, name: str`

- **Returns**: `bool`

No description available.

### def `load_mi` (mi_store.py)

- **Arguments**: `dataset_dir: ComplexType, name: str, base: pd.DataFrame`

- **Returns**: `ComplexType`

Rebuild the imputation saved with version ``name`` on its observed data ``base`` (None if absent).

### def `delete_mi` (mi_store.py)

- **Arguments**: `dataset_dir: ComplexType, name: str`

- **Returns**: `None`

No description available.

---

## mistral.py

_Mistral AI Provider Connectors.

Integrates European sovereign models (Mistral Small, Mistral Large, Codestral)
and Mistral Embeddings via Mistral OpenAI-compatible API._

**Imports**:
`logging`, `typing.Any`, `langchain_core.callbacks.manager.CallbackManagerForLLMRun`, `langchain_core.messages.AIMessage`, `langchain_core.messages.BaseMessage`, `langchain_core.messages.HumanMessage`, `langchain_core.messages.SystemMessage`, `langchain_core.outputs.ChatGeneration`, `langchain_core.outputs.ChatResult`, `utils.logging_config.exception_said`, `utils.logging_config.redact_secrets`, `base.BaseEmbeddingConnector`, `base.BaseLLMConnector`, `schemas.ProviderConfig`, `declarations.Mistral`

### class `MistralChatConnector` (mistral.py)

Chat connector for Mistral AI sovereign models.

**Methods:**

- **__init__**(`self, config: ProviderConfig`) -> `None`
  > No description available.

- **_llm_type**(`self`) -> `str`
  > No description available.

- **get_available_models**(`self`) -> `list[str]`
  > No description available.

- **_generate**(`self, messages: list[BaseMessage], stop: ComplexType, run_manager: ComplexType`) -> `ChatResult`
  > No description available.

### class `MistralEmbeddingConnector` (mistral.py)

Embedding connector for Mistral AI embeddings (mistral-embed).

**Methods:**

- **__init__**(`self, config: ProviderConfig`) -> `None`
  > No description available.

- **get_available_models**(`self`) -> `list[str]`
  > No description available.

- **embed_documents**(`self, texts: list[str]`) -> `list[list[float]]`
  > No description available.

- **embed_query**(`self, text: str`) -> `list[float]`
  > No description available.

### def `_client` (mistral.py)

- **Arguments**: `config: ProviderConfig`

- **Returns**: `Any`

OpenAI's client on Mistral AI's API, without the organisation and the project that its library reads in the
server's environment (OPENAI_ORG_ID, OPENAI_PROJECT_ID): those of an account at OpenAI.

---

## ollama.py

_Ollama Local & Open-Source Provider Connectors.

Runs the models an Ollama server hosts, on this machine or your network, using locally hosted
open-source models (Llama 3.2, Mistral, DeepSeek, Qwen) and local embeddings
(Nomic Embed Text, BGE-M3, etc.) via Ollama REST API._

**Imports**:
`logging`, `typing.Any`, `httpx`, `langchain_core.callbacks.manager.CallbackManagerForLLMRun`, `langchain_core.messages.AIMessage`, `langchain_core.messages.BaseMessage`, `langchain_core.messages.HumanMessage`, `langchain_core.messages.SystemMessage`, `langchain_core.outputs.ChatGeneration`, `langchain_core.outputs.ChatResult`, `manage.server_addresses.straight_to`, `utils.logging_config.exception_said`, `utils.logging_config.redact_secrets`, `utils.logging_config.status_said`, `base.BaseEmbeddingConnector`, `base.BaseLLMConnector`

### class `OllamaChatConnector` (ollama.py)

Chat connector for local Ollama instances via native REST API.
Its models run on the Ollama server, except a cloud model (tagged cloud, or a copy of one), which Ollama runs
on ollama.com: a recipient that needs the data-sharing confirmation (manage.ai_payload.recipient).

**Methods:**

- **_llm_type**(`self`) -> `str`
  > No description available.

- **base_url**(`self`) -> `str`
  > No description available.

- **get_available_models**(`self`) -> `list[str]`
  > The models the Ollama server holds, as it lists them; none when it does not answer, or holds none. No list
  > is answered in the server's place: Settings then offers the declared Ollama models, and knows that the list
  > is not the server's (a saved model may be one only the server lists).

- **_generate**(`self, messages: list[BaseMessage], stop: ComplexType, run_manager: ComplexType`) -> `ChatResult`
  > No description available.

### class `OllamaEmbeddingConnector` (ollama.py)

Embedding connector for local Ollama embedding models.
Supports high-performance embeddings like nomic-embed-text, bge-m3, all-minilm.

**Methods:**

- **base_url**(`self`) -> `str`
  > No description available.

- **get_available_models**(`self`) -> `list[str]`
  > No description available.

- **_call_embed**(`self, input_data: Any`) -> `Any`
  > Call either /api/embed or fallback to /api/embeddings.

- **embed_documents**(`self, texts: list[str]`) -> `list[list[float]]`
  > No description available.

- **embed_query**(`self, text: str`) -> `list[float]`
  > No description available.

---

## ollama_server.py

_What an Ollama server says of its models, asked without the chat connector: which of them it runs elsewhere. Ollama
0.12 and later run a cloud model on ollama.com through the local server, and so any copy of one (``ollama cp``) or
model built on one (``FROM``), whatever its name; the server's ``/api/show`` and ``/api/tags`` answer ``remote_host``
for them. A name's tag (":cloud", "-cloud") says so only for the models pulled under it (manage.ai_payload.cloud_model).
An older Ollama, or a server that cannot be reached, answers nothing: no model is then known to run elsewhere by this
route._

**Imports**:
`__future__.annotations`, `logging`, `typing.Any`, `manage.server_addresses.straight_to`

### class `NoAnswer` (ollama_server.py)

The Ollama server did not say where it runs a model: ``reason`` UNREACHABLE (nothing listens at the address),
LATE (no answer in time) or NO_ANSWER (an answer that says nothing).

**Methods:**

- **__init__**(`self, model: str, reason: str`) -> `None`
  > No description available.

### def `_asked` (ollama_server.py)

- **Arguments**: `base_url: ComplexType, method: str, path: str, body: ComplexType`

- **Returns**: `tuple[ComplexType]`

The server's answer, else None and why (UNREACHABLE, LATE or NO_ANSWER).

### def `_ask` (ollama_server.py)

- **Arguments**: `base_url: ComplexType, method: str, path: str, body: ComplexType`

- **Returns**: `Any`

No description available.

### def `_remote` (ollama_server.py)

- **Arguments**: `entry: Any`

- **Returns**: `ComplexType`

No description available.

### def `remote_host` (ollama_server.py)

- **Arguments**: `base_url: ComplexType, model: ComplexType`

- **Returns**: `ComplexType`

The address that runs ``model`` for this Ollama server when the server does not run it itself (a cloud model,
or a copy of one), as ``/api/show`` answers; None when the server runs it, or cannot say (for what Settings
shows: a decision on what is sent reads :func:`runs_at`).

### def `runs_at` (ollama_server.py)

- **Arguments**: `base_url: ComplexType, model: ComplexType`

- **Returns**: `ComplexType`

Where the server runs ``model``: the address that runs it when the server does not run it itself, None when it
does (an Ollama older than the cloud models answers without saying: it runs every model itself). Raises
:class:`NoAnswer` when the server does not answer in time, so that "it runs here" is never read in a silence: a
copy of a cloud model would then be sent every value, as to a model on this machine.

### def `remote_models` (ollama_server.py)

- **Arguments**: `base_url: ComplexType`

- **Returns**: `dict[ComplexType]`

The models the server lists that it runs elsewhere, by name, with the address that runs each (``/api/tags``).

---

## openai.py

_OpenAI Provider Connectors.

Integrates OpenAI chat completion models (GPT-4o, GPT-4o-mini) and embeddings
(text-embedding-3-small, text-embedding-3-large) using official OpenAI client._

**Imports**:
`logging`, `typing.Any`, `langchain_core.callbacks.manager.CallbackManagerForLLMRun`, `langchain_core.messages.AIMessage`, `langchain_core.messages.BaseMessage`, `langchain_core.messages.HumanMessage`, `langchain_core.messages.SystemMessage`, `langchain_core.outputs.ChatGeneration`, `langchain_core.outputs.ChatResult`, `utils.logging_config.exception_said`, `utils.logging_config.redact_secrets`, `base.BaseEmbeddingConnector`, `base.BaseLLMConnector`, `schemas.ProviderConfig`, `.declarations`

### class `OpenAIChatConnector` (openai.py)

Chat connector for OpenAI API models (GPT-4o, GPT-4o-mini, o3-mini).

**Methods:**

- **__init__**(`self, config: ProviderConfig`) -> `None`
  > No description available.

- **_llm_type**(`self`) -> `str`
  > No description available.

- **get_available_models**(`self`) -> `list[str]`
  > No description available.

- **_generate**(`self, messages: list[BaseMessage], stop: ComplexType, run_manager: ComplexType`) -> `ChatResult`
  > No description available.

### class `OpenAIEmbeddingConnector` (openai.py)

Embedding connector for OpenAI embeddings (text-embedding-3-small, text-embedding-3-large).

**Methods:**

- **__init__**(`self, config: ProviderConfig`) -> `None`
  > No description available.

- **get_available_models**(`self`) -> `list[str]`
  > No description available.

- **embed_documents**(`self, texts: list[str]`) -> `list[list[float]]`
  > No description available.

- **embed_query**(`self, text: str`) -> `list[float]`
  > No description available.

---

## package_zip.py

_The zip of a study package (M8): one writer, and the safe reader of a received file. The formats are
``core.package``'s: this module puts them in a zip, and takes them out of one.

**The writer** (:func:`write`) puts a package's members in the format's order, one after the other, with fixed
fields only (the date 1980-01-01, the system, the version, the mode of its tier; no comment, no extra field but
AES's), and makes the manifest itself from the members' checksums, taken as it streams them: the package's hash is
the SHA-256 of that manifest. A package without the data is stored, clear. One that holds the data is encrypted
member by member (WinZip AES-256, AE-2, deflate inside), except its notice and its manifest, which stay clear and
stored, so that its hash is read before any password; its notice must be one of the fixed texts and say what its
index's policy says, and its index's anchor must be that of the member the trace starts from. The finished zip is
read back by the reader's own clear part before :func:`write` returns. The password is made here
(:func:`new_password`): 20 symbols of Crockford's base32, 100 bits, in 5 groups of 4 joined by hyphens; the string
shown, hyphens included, is the password, and :func:`password_of` reads any spelling of it a person types.

**The reader** (:func:`open_package`, then :func:`read_package`) never gives a received file to a zip library before
it has read the file's directory itself, and stops at the first refusal (:class:`Refused`, a closed id whose words
are the caller's):

1. its size, against the caller's limit (``MOST_FILE_BYTES`` by default);
2. its end record, the file's last 22 bytes (no comment), and its directory, bounded before a byte of it is read (at
   most ``MOST_ENTRIES`` entries of names in ASCII of at most ``NAME_MOST`` characters), each record walked in turn
   until they fill the directory exactly: no folder, no name twice (case folded);
3. its layout, which must be the writer's: the members one after the other from the file's first byte, in the
   directory's order, each local header saying what the directory says of its entry, the directory right after the
   last member. No byte lies before, between or after the members (no ZIP64 record, no comment), and a tool that
   reads the local headers in turn finds what the directory lists;
4. whether a later version made it: the notice of a package that holds the data, the envelope of the clear
   ``package.json`` of one that does not, read first, whatever else the file holds;
5. the names: exactly the format's, in their case; the encryption, the compression, the extra field, the version
   and the fixed fields each member's tier says; the declared sizes within their caps, and their ratio;
6. the clear members: the manifest, strictly, listing exactly the zip's members, which are in the format's order
   (``layout`` otherwise); **the package's hash is known here, before any password**; each clear member's checksum
   against its line.

Steps 1 to 4 are the container, frozen across the format's schemas (``core.package`` says so): a later version may
change the members and what they hold, never these, nor the member that tells a later version beyond this version's
cap of it (and, for ``package.json``, beyond JSON this version's strict reader reads).

Then every member is read (:func:`read_package`, which leaves what :func:`open_package` gave as it was, so that a
password can be typed again). The file must still be the one opened (its size and its directory), and pyzipper's
reading of the directory the one checked. Each member is streamed in the zip's order through a counter and a
SHA-256 compared with its line of the manifest, ``package.json`` first. The password is wrong when two members fail
its check before any member decrypted: a wrong password passes a member's two-byte check once in 65,536 tries (that
member then fails as altered bytes do), and one member's altered check is not taken for a wrong password. A member
whose bytes are not those the manifest lists does not stop the reading: it is named (``Opened.not_matching``, exit
1, "read, but not what the sender made"). Only what altered bytes raise counts so: an error of the computer (a
full disk, a file that cannot be read) is raised to the caller. The JSON members are read by
``core.package.read_member`` and the index by its closed reader; a data member is hashed and dropped, or, once the
index is read, written into a folder the caller made (``into``: ``verify`` only), each file created there
exclusively under the format's own name. Each is deleted again when its bytes are not the sender's, when the
reading is refused or when anything stops it; a file the system will not delete is said (an ``OSError``, or a note
on the error that stopped the reading), never left in silence.

pyzipper is imported inside the functions that encrypt or decrypt: start-up, and a package read without its
password, never load it._

**Imports**:
`__future__.annotations`, `hashlib`, `io`, `os`, `secrets`, `shutil`, `struct`, `zipfile`, `zlib`, `collections.abc.Callable`, `collections.abc.Iterator`, `collections.abc.Mapping`, `dataclasses.dataclass`, `dataclasses.field`, `dataclasses.replace`, `pathlib.Path`, `typing.Any`, `typing.BinaryIO`, `core.package`

### class `Refused` (package_zip.py)

A received file refused: why (a closed id), the member concerned (its name, the format's own, once the names
passed the list; "" before), and ``core.package``'s reason when it gave one (words that quote nothing).

### class `Entry` (package_zip.py)

No description available.

### class `_Record` (package_zip.py)

A record of a received file's directory, as its bytes say.

**Methods:**

- **data_at**(`self`) -> `int`
  > Where its bytes start: after its local header, which holds its name and its extra field again.

### class `Opened` (package_zip.py)

What a received package holds, as far as it was read: its tier (``shareable`` for a package without the
data until :func:`read_package` reads in its index whether it was made with the rules or without them), its
file's size, its members in the zip's order, the checksums its manifest lists and the package's hash; after
:func:`read_package`, the JSON members and the README by name, the index of a package that holds the data, and
the data members written into ``into``. A member whose bytes are not those its manifest lists is in
``not_matching``. Its representation holds nothing a member holds, nor where the data were written.

**Methods:**

- **exit_code**(`self`) -> `int`
  > No description available.

### class `_TooLong` (package_zip.py)

A member's stream longer than its entry declares.

### def `_grouped` (package_zip.py)

- **Arguments**: `bare: str`

- **Returns**: `str`

No description available.

### def `new_password` (package_zip.py)

- **Arguments**: ``

- **Returns**: `str`

A package's password: 20 symbols drawn with ``secrets`` from Crockford's base32 (100 bits), in 5 groups of 4
joined by hyphens. The string, hyphens included, is the password: what is shown opens the package.

### def `password_of` (package_zip.py)

- **Arguments**: `typed: str`

- **Returns**: `ComplexType`

The password a person typed or pasted, in the one form it was made in: spaces and hyphens dropped, upper case,
O read as 0, I and L as 1, then the hyphens put back. None when what is left is not 20 symbols of the alphabet:
the caller says what a password looks like (the format is public, so that hints nothing), and nothing is tried.

### def `_size` (package_zip.py)

- **Arguments**: `source: Member`

- **Returns**: `int`

No description available.

### def `_chunks` (package_zip.py)

- **Arguments**: `source: Member`

- **Returns**: `Iterator[bytes]`

No description available.

### def `_info` (package_zip.py)

- **Arguments**: `cls: Callable[ComplexType], name: str, compress: int, size: int, mode: int`

- **Returns**: `zipfile.ZipInfo`

No description available.

### def `_manifest_size` (package_zip.py)

- **Arguments**: `names: tuple[ComplexType]`

- **Returns**: `int`

The manifest's bytes: a line of 64 hexadecimal characters, two spaces, the name and a line feed per member.

### def `_tier_said` (package_zip.py)

- **Arguments**: `value: Any`

- **Returns**: `ComplexType`

The tier a package without the data says in its index: its ``tier`` when it is one of the two, ``shareable``
when it says none (the index's closed reader comes with the package without the data); None for another.

### def `_index_given` (package_zip.py)

- **Arguments**: `members: Mapping[ComplexType], tier: str`

- **Returns**: `ComplexType`

The index read from the members given, as its reader will read it: of a package that holds the data, with its
notice; None for a package without the data, whose index must say the tier it is written in. ValueError for an
index its reader refuses, or that says another tier; with the data, for a notice that is not one of the fixed
texts (no other bytes go in clear), data members that are not those the index names, or a notice that does not
say what its policy says.

### def `write` (package_zip.py)

- **Arguments**: `out: BinaryIO, members: Mapping[ComplexType], tier: str`

- **Returns**: `str`

Write a package of ``tier`` into ``out``, an empty binary file that can be read and sought (an in-memory buffer,
or a file opened for writing and reading): ``members`` (every member but the manifest, which the writer makes),
each given as its bytes or as a file whose bytes are streamed. A package that holds the data is encrypted with
``password`` (one :func:`new_password` made), and only it. ``expected`` gives the SHA-256 a member was found to
have when it was checked (the pre-flight's): a member streamed with other bytes stops the writing. Returns the
package's hash.

ValueError, before a byte is written, for a name that is no member of the tier, a member given otherwise or
over its cap, a whole over the package's, a password that is missing, not needed or not one this module makes,
an ``out`` that is not empty or cannot be read and sought, an index its reader would refuse or that says another
tier, or (with the data) a notice that is not the format's; and while writing, for a file that grew past a cap,
a member that is not what ``expected`` says,
or an anchor that is not that of the member the trace starts from. RuntimeError when the finished zip is not one
its reader opens: a defect of this writer, never of the data. After any of these while writing, ``out`` holds a
zip to discard.

### def `_aes` (package_zip.py)

- **Arguments**: ``

- **Returns**: `Any`

pyzipper, imported where a package that holds the data is written or read: nowhere else.

### def `_check_written` (package_zip.py)

- **Arguments**: `out: BinaryIO, names: tuple[ComplexType], manifest: bytes`

- **Returns**: `None`

The finished zip, read back by the reader's own clear part (steps 1 to 6): opened, with its members in their
order, each as its manifest lists it, and the package's hash the manifest's.

### def `_later` (package_zip.py)

- **Arguments**: `reasons: list[str]`

- **Returns**: `bool`

No description available.

### def `_dos` (package_zip.py)

- **Arguments**: `date_time: tuple[ComplexType]`

- **Returns**: `tuple[ComplexType]`

A date as a header writes it: its time, then its date (MS-DOS).

### def `_directory` (package_zip.py)

- **Arguments**: `file: BinaryIO, size: int`

- **Returns**: `ComplexType`

The directory of a file of ``size`` bytes, read by this module, and where it starts; or why the file is
refused (an id). Its end record must end the file without a comment, on one disk, for at most ``MOST_ENTRIES``
entries and a directory of the size so many records can have, ending where the end record starts; then each
record is walked in turn (no comment, on the first disk, a name in ASCII of at most ``NAME_MOST`` characters, an
extra field no longer than AES's), and the records fill the directory exactly. Nothing else of the file is read
before these bounds hold.

### def `_layout_problem` (package_zip.py)

- **Arguments**: `file: BinaryIO, records: tuple[ComplexType], start: int`

- **Returns**: `bool`

Whether the members are not laid out as the writer lays them out: one after the other from the file's first
byte, in the directory's order, each local header saying what the directory's record says (its version, flags,
method, date, CRC, sizes, name and extra field), the last one ending where the directory starts.

### def `_member_problem` (package_zip.py)

- **Arguments**: `record: _Record, tier: str, clear: set[str]`

- **Returns**: `str`

Why a member's entry is not the format's ("" when it is): its encryption, its fixed fields, its compression
and its extra field, its declared size, its ratio.

### def `_clear` (package_zip.py)

- **Arguments**: `file: BinaryIO, record: ComplexType, tier: str`

- **Returns**: `bytes`

A clear member's bytes, read where its record says; b"" when it has no record, is not stored clear, is over
its cap, or its bytes do not have the CRC-32 its record gives (its checksum then names it).

### def `_stream` (package_zip.py)

- **Arguments**: `source: BinaryIO, declared: int, keep: bool, sink: ComplexType, anchor: Any`

- **Returns**: `tuple[ComplexType]`

A member's stream read through a counter that stops one byte past what its entry declares: its SHA-256, and
its bytes when ``keep`` (written to ``sink`` instead when one is given); ``anchor``, a digest begun with
``core.package.ANCHOR_PREFIX``, is fed the same bytes (one pass over the member the trace starts from).

### def `open_package` (package_zip.py)

- **Arguments**: `file: BinaryIO`

- **Returns**: `ComplexType`

The clear part of a received file (a binary file that can be sought; see the module's words, steps 1 to 6): the
package's tier, its members, the checksums its manifest lists and its hash, or why it is refused. Nothing is
decrypted, no zip library reads the file, and pyzipper is not loaded. A clear member whose bytes are not those
the manifest lists is named in ``not_matching``; a notice so named gives no kind.

### def `_opened` (package_zip.py)

- **Arguments**: `file: BinaryIO, size: int`

- **Returns**: `ComplexType`

No description available.

### def `read_package` (package_zip.py)

- **Arguments**: `file: BinaryIO, opened: Opened, password: ComplexType`

- **Returns**: `ComplexType`

Every member of a package :func:`open_package` opened from ``file``, streamed in the zip's order (see the
module's words): a copy of ``opened`` completed with the members' values, the index of a package that holds the
data and the data written into ``into``, or why it is refused. ``opened`` is left as it was.

A package that holds the data needs its ``password``, in any spelling :func:`password_of` reads (none, or one of
another shape, is ``not_a_password``: nothing is tried). ``into`` is a folder the caller made for the data
(``verify`` only): it must exist and be empty, and on a system with modes belong to this user and give the group
and others nothing (``tempfile.mkdtemp`` makes such a folder; on Windows the files take the folder's access
list, and ``mkdtemp`` makes it the user's only from Python 3.13). The data are written there once the index is
read, each file only if it does not exist, with the mode 0600 where modes apply. An error of the computer
(``OSError``: a full disk, a file that cannot be read) is raised, after every file written was deleted. A file
the system will not delete is said: on a refusal, an ``OSError`` that counts the files left (it names no path)
instead of the refusal; on an error, a note added to it.

### def `_folder_problem` (package_zip.py)

- **Arguments**: `into: Path`

- **Returns**: `bool`

Whether ``into`` is not a folder the data may be written into: an existing, empty folder, which on a system
with modes belongs to this process's user and gives the group and others nothing.

### def `_same_file` (package_zip.py)

- **Arguments**: `file: BinaryIO, opened: Opened`

- **Returns**: `bool`

Whether ``file`` is still the one :func:`open_package` opened: its size, and its directory record by record.

### def `_decrypted` (package_zip.py)

- **Arguments**: `file: BinaryIO, read: Opened, password: str, into: ComplexType, created: list[Path]`

- **Returns**: `ComplexType`

The encrypted members streamed into ``read``, ``package.json`` first, then in the zip's order; each file
created in ``into`` is added to ``created``, which the caller deletes on a refusal or an exception.

### def `_created` (package_zip.py)

- **Arguments**: `path: Path`

- **Returns**: `BinaryIO`

A data member's file, created only if it does not exist, readable by its owner only where modes apply.

### def `_drop` (package_zip.py)

- **Arguments**: `path: ComplexType`

- **Returns**: `None`

A data member's file whose bytes are not the sender's: deleted at once.

### def `_drop_all` (package_zip.py)

- **Arguments**: `paths: list[Path]`

- **Returns**: `int`

Every file a reading wrote, deleted, each tried whatever another one does: how many the system would not
delete (a file another program holds open).

### def `_left_behind` (package_zip.py)

- **Arguments**: `left: int`

- **Returns**: `str`

What a reader says of decrypted files it could not delete: their count, never their path.

### def `_value_of` (package_zip.py)

- **Arguments**: `read: Opened, name: str, data: bytes`

- **Returns**: `ComplexType`

A member's value read by its one reader (``core.package.read_member``); for ``package.json``, the index's
checks of a package that holds the data, or the tier a package without the data says it is.

### def `_index_of` (package_zip.py)

- **Arguments**: `read: Opened, value: Any`

- **Returns**: `ComplexType`

The index of a package that holds the data, read and checked against what the zip holds: its data members,
and the notice against its policy (a notice whose bytes are not the sender's is named, not compared).

---

## paths.py

_The files a replay may read (M5b step 5): where the paths a trace records are looked for.

A trace is user-supplied JSON, so in a session a path it records is never read as written. :class:`PathResolver`
finds each file in the places the session may read:

- the files the user chose for recorded paths on the Reproduce page (``named``), first, in the same places;

- the user's workspace (``scope``): the recorded path when it lies inside it, else the file's name in its folders;

- for a command line (M8), only the files named on it, found by their names (:meth:`PathResolver.for_files`);

- for a study package (M8), only its members, each found by the step that reads it and the very string the trace
  records for it, never by a name: a received trace must not reach the recipient's own files, and two steps that
  record one string (two sheets of one workbook) read their own members (:meth:`PathResolver.for_package`). A member
  that holds the table as its step read it (a merged file cut to the rows its merge took, a workbook's table) is read
  as that table, and every member by pandas alone, never by DuckDB;

- for tests and scripts (:meth:`PathResolver.unconfined`): the recorded path when it exists, else the file's name in
  the shared folders of the data root.

A resolver given none of these reads no file, as a replay given no resolver: a session without a signed-in user
reads nothing (every signed-in user has a workspace, :func:`core.workspace.safe_dirname`). A saved version a trace
names is looked up in the datasets folder only (:meth:`PathResolver.dataset`): a name such as
``../../bob/datasets/x`` finds nothing. A path on a network share is never opened
(:func:`core.workspace.network_share`)._

**Imports**:
`__future__.annotations`, `logging`, `os`, `collections.abc.Iterable`, `collections.abc.Mapping`, `dataclasses.dataclass`, `dataclasses.field`, `dataclasses.replace`, `pathlib.Path`, `pandas`, `core.workspace.UserScope`, `core.workspace.network_share`, `core.workspace.resolve_within`, `utils.logging_config.single_line`

### class `PathResolver` (paths.py)

Where the files a trace names are looked for (see the module docstring). ``PathResolver()`` reads none.

**Methods:**

- **for_files**(`cls, files: Iterable[ComplexType]`) -> `PathResolver`
  > Only these files, found by their names (a command line's): nothing else is read.

- **for_package**(`cls, files: Mapping[ComplexType], versions: ComplexType`) -> `PathResolver`
  > A study package's files: each (step, string the trace records) to the member extracted for it, the step as
  > ``manage.replay.engine.files_needed`` numbers it (from 1; None for what the trace starts from), and each saved
  > version's name to its member (only a trace that names a version without recording its path needs one).
  > ``tables``: the (step, string) whose member holds the table as its step read it (``as_read`` in the package's
  > index: a merged file cut to the rows its merge took, a workbook's table), read as that table. Nothing else is
  > read, and nothing is found by a name, so that a received trace never reaches the recipient's own files. A
  > member keeps its file's extension, by which the replay reads it (a snapshot or a saved version:
  > ``.parquet``). ValueError for a table that is no member. :func:`manage.replay.engine.package_paths` builds
  > these from a package's index.

- **unconfined**(`cls`) -> `PathResolver`
  > Tests and scripts, without a user: the recorded path when it exists, else its name in the shared folders of
  > the data root. Never for a session: a trace could name any file of the server.

- **with_named**(`self, named: Mapping[ComplexType]`) -> `PathResolver`
  > The same places, and the files the user chose for recorded paths (Reproduce).

- **package**(`self`) -> `bool`
  > Whether this resolver reads a study package's members (each by pandas alone, never by DuckDB).

- **reads_as_table**(`self, recorded: object, step: ComplexType`) -> `bool`
  > Whether the file found for ``recorded`` at ``step`` holds the table as that step read it (a package's
  > member so marked), to be read as that table: not with the step's reading options, and not compared with the
  > checksum the step recorded of the original file.

- **resolve**(`self, recorded: object, step: ComplexType`) -> `ComplexType`
  > The file to read for a path a trace records at ``step`` (from 1; None for what the trace starts from), or
  > None when the session may read none. Only a study package's resolver tells the steps apart.

- **dataset**(`self, name: object`) -> `ComplexType`
  > The saved version ``name`` (``<datasets>/<name>.parquet``), never a file outside that folder: the name comes
  > from a trace.

- **_chosen**(`self, recorded: str`) -> `ComplexType`
  > The file the user chose for ``recorded``, in the places this resolver reads.

- **_named_file**(`self, name: str`) -> `ComplexType`
  > No description available.

- **_search_dirs**(`self`) -> `list[str]`
  > No description available.

### def `normalize_path` (paths.py)

- **Arguments**: `path_str: str`

- **Returns**: `str`

A path with forward slashes: one recorded on Windows keeps its backslashes, which are no separators on Linux.

### def `read_version` (paths.py)

- **Arguments**: `path: str`

- **Returns**: `ComplexType`

A saved version's table: read by pandas, or (``duckdb_fallback``) by DuckDB for a file pandas cannot read.
None when it is missing. Each caller says which: a study package's member is never given to DuckDB (a received
file is read by one reader only), a version of the user's own workspace may be.

### def `_member` (paths.py)

- **Arguments**: `path: ComplexType`

- **Returns**: `ComplexType`

A package's member, when it was extracted: never another file.

---

## pool.py

_The pool of workers that compute expressions, shared by every session of a server process (:class:`ExpressionWorkers`,
a runner of :mod:`core.expressions.runner`). Each expression leases a warm worker, which computes it under the time
limit and the memory limit, and gives it back.

- **A worker** is the real interpreter (``biostats.processes.interpreter``), started isolated (``-I``), writing no
  bytecode (``-B``), in an empty folder of its own, with no setting or key in its environment and one thread for the
  linear algebra (its memory: about 70 MB rather than 480). It imports ``core.expressions`` only.

- **The limits:** the memory's is the worker's own (:mod:`manage.workers.limits`); the time's is the pool's, which ends
  the worker at the limit (the only way to stop Python's pattern engine, which holds its interpreter while it
  searches). A worker is replaced after a stop, after a MemoryError, and after 500 jobs.

- **Waiting:** a call that waits more than a second calls the run's hook (:func:`waiting`) every tenth of a second, so
  that a page can say why it waits, and a rerun can interrupt it: the worker computing is then ended. When that call
  ends, the hook is told once, so that the page's line goes with it.

- **A stop is remembered:** the same job (its bytes' digest, no data) is refused at once, with the same sentence.

- **Fail closed:** when no worker can start, an expression is not computed (:class:`WorkerUnavailable`); it is never
  computed in the server's process instead._

**Imports**:
`__future__.annotations`, `ast`, `atexit`, `contextlib`, `contextvars`, `hashlib`, `logging`, `os`, `queue`, `shutil`, `subprocess`, `sys`, `tempfile`, `threading`, `time`, `collections.OrderedDict`, `collections.abc.Callable`, `collections.abc.Iterator`, `collections.abc.Mapping`, `pathlib.Path`, `typing.Any`, `pandas`, `biostats.processes.interpreter`, `core.expressions.errors.ExpressionStopped`, `core.expressions.errors.WorkerUnavailable`, `core.expressions.runner.columns_read`, `core.expressions.safe_eval.validate_tree`, `manage.workers.limits`, `manage.workers.wire.answer_limit`, `manage.workers.wire.job_for`, `manage.workers.wire.pack`, `manage.workers.wire.read_answer`, `manage.workers.wire.read_exactly`, `manage.workers.wire.read_length`, `manage.workers.wire.rows_of`, `manage.workers.wire.stopped`, `manage.workers.wire.value_of`, `manage.workers.wire.write_message`

### class `_NotReady` (pool.py)

A worker that did not say it was ready: why, in fixed words and numbers (for the log).

### class `_Wait` (pool.py)

The run's hook for one call: called while the call has waited a second or more, told once when it ends.

**Methods:**

- **__init__**(`self`) -> `None`
  > No description available.

- **tick**(`self`) -> `None`
  > No description available.

- **end**(`self`) -> `None`
  > No description available.

### class `_Worker` (pool.py)

One worker process, its job (Windows), its folder, and the thread that reads its answers.

**Methods:**

- **__init__**(`self, process: subprocess.Popen[bytes], job: ComplexType, folder: str`) -> `None`
  > No description available.

- **_read**(`self`) -> `None`
  > No description available.

- **alive**(`self`) -> `bool`
  > No description available.

- **end**(`self`) -> `None`
  > Ends the process now, and gives back what it held.

- **close**(`self`) -> `None`
  > Closes its input: an idle worker returns; one that does not is ended.

- **_finish**(`self`) -> `None`
  > No description available.

### class `ExpressionWorkers` (pool.py)

The runner that computes each expression in a warm worker, under ``seconds`` and ``memory_mb``; at most
``workers`` of them at once, shared by every session of the process. Validated here first, so that an expression
the evaluator refuses costs no round trip; validated again in the worker.

**Methods:**

- **__init__**(`self`) -> `None`
  > No description available.

- **__call__**(`self, tree: ast.Expression, df: ComplexType`) -> `Any`
  > No description available.

- **_compute**(`self, worker: _Worker, payload: bytes, rows: int, wait: _Wait`) -> `dict[ComplexType]`
  > Sends a job and waits for its answer, up to the time limit; ends the worker on a stop or an interruption
  > (the caller then does not give it back healthy).

- **_remember**(`self, digest: bytes, reason: str, limit: ComplexType, pattern: bool`) -> `None`
  > No description available.

- **_lease**(`self, wait: ComplexType`) -> `_Worker`
  > A worker for one job: an idle one, else a new one while fewer than ``workers`` run; else waits, up to the
  > time limit and the start limit, for one to be given back.

- **_give_back**(`self, worker: _Worker`) -> `None`
  > No description available.

- **_retire_idle**(`self`) -> `None`
  > Ends the workers idle for more than ten minutes, one staying warm (called under the lock).

- **_start**(`self, wait: ComplexType`) -> `_Worker`
  > No description available.

- **_environment**(`needs: Mapping[ComplexType]`) -> `dict[ComplexType]`
  > What a worker's environment holds: what the interpreter needs, one thread for the linear algebra, the system
  > memory pool for pyarrow; never a setting or a key of the server's.

- **warm**(`self`) -> `None`
  > Starts one worker in the background, so that the first expression does not wait for it.

- **processes**(`self`) -> `list[int]`
  > The ids of the workers running (for the tests).

- **close**(`self`) -> `None`
  > Ends every worker: the idle ones return at the end of their input; any still running after 5 s is ended.

### def `waiting` (pool.py)

- **Arguments**: `hook: ComplexType`

- **Returns**: `Iterator[None]`

Inside the block, a call that waits more than a second calls ``hook(True)`` every tenth of a second (where a
page says why it waits, and where Streamlit can stop the run), then ``hook(False)`` once when it ends.

### def `_holds_pattern` (pool.py)

- **Arguments**: `tree: ast.AST`

- **Returns**: `bool`

Whether an expression searches a text by a pattern (``.str.contains`` and its kind).

---

## preferences.py

_The user's preferences: the choices made in Settings, kept for the next session (M5b, step 3).

A preference is not a setting. A setting is the server's (utils.settings, read from the environment); a preference is
the user's choice among what the server allows: the day-first reading of dates on import, the AI engine and its
models, the graph renderer, the vector database, the Ollama address and the Qdrant server chosen among those the
server offers (manage.server_addresses: never one a user typed), and the documents of the user's library set aside
under "Documents to index" (their file names, nothing of their content). No key, password or confirmation is ever
stored: a cloud provider saved here starts nothing until the user confirms again in the session (audit E6), and a kept
address that the server no longer offers is named and not used.

The file is ``<workspace>/preferences.json``, read whole and written whole, atomically, under a lock. A missing or
unreadable file gives no preference; a field that is not valid is left out, and the others are kept. A file too large
to be read back is not written: the file kept before stays._

**Imports**:
`__future__.annotations`, `json`, `logging`, `pathlib.Path`, `typing.Annotated`, `typing.Any`, `pydantic.AfterValidator`, `pydantic.BaseModel`, `pydantic.ConfigDict`, `pydantic.Field`, `pydantic.StringConstraints`, `pydantic.ValidationError`, `core.workspace.UserScope`, `core.workspace.path_lock`, `core.workspace.write_atomic`, `utils.settings.server_address`

### class `Preferences` (preferences.py)

The choices kept for the next session. Every field is optional: unset, the setting or the default applies.

### def `_listed_form` (preferences.py)

- **Arguments**: `value: str`

- **Returns**: `str`

An address as Settings offers it ("" for the embedded Qdrant): a hand-edited one with credentials, a query or
another spelling is not read (the field's name is logged, never its value).

### def `preferences_path` (preferences.py)

- **Arguments**: `scope: UserScope`

- **Returns**: `Path`

No description available.

### def `_valid_fields` (preferences.py)

- **Arguments**: `raw: dict[ComplexType]`

- **Returns**: `dict[ComplexType]`

The fields of ``raw`` that are valid on their own: one wrong field does not lose the others.

### def `read_preferences` (preferences.py)

- **Arguments**: `scope: UserScope`

- **Returns**: `tuple[ComplexType]`

The user's preferences, and the names of the fields that the file may hold and that were not read: every
field when the file is there and cannot be read (too large, not JSON, no map of preferences), a field that is
not valid otherwise, none for a missing file. A page whose default would undo a choice the file may hold
(a document set aside, selected again) can then say so. Logged without the file's content.

### def `load_preferences` (preferences.py)

- **Arguments**: `scope: UserScope`

- **Returns**: `Preferences`

The user's preferences; none when the file is missing or unreadable (logged without its content).

### def `update_preferences` (preferences.py)

- **Arguments**: `scope: UserScope`

- **Returns**: `ComplexType`

Keep these choices for the next session. ``None`` forgets a choice; for the models, a mapping changes the
providers it names (``None`` for a provider forgets its model). A function is a change to what the file holds:
it is given the value the file holds now, under the file's lock, and answers the value to keep, so that two
sessions of one user each change a list and neither replaces the other's. Never raises for the file: a
preference that cannot be saved is logged, the session goes on, and None is returned (the file kept before
stays: also when the new one would be too large to be read back). An unknown name is a programming error.

---

## protocol_store.py

_The study definitions of a user's workspace (M6): a working copy saved as the user works, and numbered revisions that
are never rewritten.

    <workspace>/protocols/<study_id>/
        working.json                                replaced in one step at each save
        revisions/r0001.number                      the number taken, before its revision is written; never deleted
        revisions/r0001-<checksum12>.json           written once; read back with its checksum checked
        history/working-<YYYYmmddTHHMMSS>-NNN.json  copies another session had saved: the last 10, none over 30 days

There is one store, with no setting and no selector: a Git or a database store would be a second class of
:class:`ProtocolStore`. A store needs the user's workspace, or a folder given explicitly (the tests, a command line):
there is no shared folder of study definitions. A file is read up to 5 MB, and none larger is written; one that cannot
be read gives none, logged with the study and the reason, never with its content. A file that cannot be written or
deleted raises ProtocolFileError, whose message names no path. Files keep the order of the families and of their rules,
which the fingerprint covers. A revision's number is taken by creating its ``.number`` file, which only one save can
do, in any process, and which stays when the revision is deleted: a number is never given twice. The working copy's tag
and its history are kept in one process (the application's).

A copy in the history holds what the working copy held when another session replaced it: a text corrected since (a
name typed into a rule) stays there until :meth:`ProtocolStore.discard_history` deletes the copies, or for 30 days. A
revision holds its rules' descriptions and its notes as written: a correction is saved as the next revision (it
differs in its labels only), and :meth:`ProtocolStore.delete_revision` removes the revision that held the text._

**Imports**:
`__future__.annotations`, `contextlib`, `hashlib`, `itertools`, `json`, `logging`, `os`, `re`, `time`, `abc.ABC`, `abc.abstractmethod`, `dataclasses.dataclass`, `dataclasses.replace`, `datetime.datetime`, `pathlib.Path`, `core.protocol.StudyProtocol`, `core.protocol.is_study_id`, `core.protocol.next_revision`, `core.workspace.UserScope`, `core.workspace.path_lock`, `core.workspace.resolve_within`, `core.workspace.write_atomic`, `utils.environment.app_version`

### class `ProtocolUnchanged` (protocol_store.py)

A revision would repeat the latest one.

### class `ProtocolFileError` (protocol_store.py)

A file of a study definition could not be written or deleted. The message names no path.

### class `Stored` (protocol_store.py)

A working copy and the tag of its file, given back on the next save.

### class `Saved` (protocol_store.py)

A saved working copy: its new tag, and the history file of the copy it replaced when another session had saved
one since the tag given (None otherwise).

### class `StudyInfo` (protocol_store.py)

No description available.

### class `RevisionInfo` (protocol_store.py)

No description available.

### class `ProtocolStore` (protocol_store.py)

Where the study definitions are kept.

**Methods:**

- **studies**(`self`) -> `list[StudyInfo]`
  > The studies, by id.

- **working**(`self, study_id: str`) -> `ComplexType`
  > The study's working copy, none when there is none or it cannot be read.

- **save_working**(`self, protocol: StudyProtocol`) -> `Saved`
  > Save the working copy. ``expected`` is the tag of the copy this session read or saved last (None for none):
  > a copy another session saved since is kept in the history, and named in the result.

- **history**(`self, study_id: str`) -> `list[str]`
  > The copies kept from other sessions, oldest first.

- **discard_history**(`self, study_id: str`) -> `int`
  > Delete the kept copies, so that a text corrected in the working copy is gone from them too; how many.

- **revisions**(`self, study_id: str`) -> `list[RevisionInfo]`
  > The study's readable revisions, by number.

- **revision**(`self, study_id: str, number: int`) -> `ComplexType`
  > One revision, none when it does not exist or cannot be read.

- **save_revision**(`self, protocol: StudyProtocol`) -> `StudyProtocol`
  > Save the body as the next revision and return it; ProtocolUnchanged when it repeats the latest as written
  > (a corrected label is a revision).

- **next_number**(`self, study_id: str`) -> `int`
  > The number the next revision will take.

- **unreadable**(`self, study_id: str`) -> `list[int]`
  > The numbers of revisions that exist and cannot be read.

- **delete_revision**(`self, study_id: str, number: int`) -> `bool`
  > Delete one revision, its number never given again; False when there is none.

### class `WorkspaceProtocolStore` (protocol_store.py)

The study definitions as JSON files in the user's workspace (``protocols``).

**Methods:**

- **__init__**(`self, scope: ComplexType`) -> `None`
  > No description available.

- **_folder**(`self, study_id: str`) -> `Path`
  > No description available.

- **_read**(`self, path: Path, study_id: str`) -> `ComplexType`
  > No description available.

- **_parse**(`self, data: bytes, name: str, study_id: str`) -> `ComplexType`
  > No description available.

- **_load**(`self, path: Path, study_id: str`) -> `ComplexType`
  > No description available.

- **_sized**(`self, text: str, study_id: str, name: str`) -> `str`
  > ``text``, unless it is larger than a file the store reads back.

- **studies**(`self`) -> `list[StudyInfo]`
  > No description available.

- **working**(`self, study_id: str`) -> `ComplexType`
  > No description available.

- **save_working**(`self, protocol: StudyProtocol`) -> `Saved`
  > No description available.

- **_keep**(`self, folder: Path, data: bytes`) -> `str`
  > Keep a working copy another session saved in the history, and name its file.

- **_prune**(`self, folder: Path`) -> `None`
  > The history's copies beyond the last HISTORY or older than HISTORY_DAYS, and the temporary files of writes
  > that never ended, are deleted at each save.

- **history**(`self, study_id: str`) -> `list[str]`
  > No description available.

- **discard_history**(`self, study_id: str`) -> `int`
  > No description available.

- **_numbers**(`self, folder: Path, study_id: str`) -> `list[int]`
  > The numbers taken: by a revision's file, readable or not, or by its ``.number`` file. ProtocolFileError,
  > naming no path, when the folder cannot be listed.

- **_take_number**(`self, folder: Path, first: int`) -> `int`
  > The first number from ``first`` that no save has taken, taken by creating its ``.number`` file: only one
  > save can, in any process.

- **_revision_file**(`self, folder: Path, number: int`) -> `ComplexType`
  > No description available.

- **revision**(`self, study_id: str, number: int`) -> `ComplexType`
  > No description available.

- **revisions**(`self, study_id: str`) -> `list[RevisionInfo]`
  > No description available.

- **next_number**(`self, study_id: str`) -> `int`
  > The number the next revision of the study will take: one after every number taken, a revision that cannot
  > be read and a save that failed after taking its number included.

- **unreadable**(`self, study_id: str`) -> `list[int]`
  > The numbers whose revision file exists but cannot be read (changed outside CohortStudio, or damaged).

- **delete_revision**(`self, study_id: str, number: int`) -> `bool`
  > Delete revision ``number`` of the study: its file goes, its ``.number`` file stays, so that the number is never
  > given again. False when there is no such revision. ProtocolFileError, naming no path, when it cannot be
  > deleted. A revision is never changed; deleting one is how a text typed in it is removed.

- **save_revision**(`self, protocol: StudyProtocol`) -> `StudyProtocol`
  > No description available.

### def `_etag` (protocol_store.py)

- **Arguments**: `data: bytes`

- **Returns**: `str`

No description available.

### def `_now` (protocol_store.py)

- **Arguments**: ``

- **Returns**: `str`

No description available.

### def `_text` (protocol_store.py)

- **Arguments**: `protocol: StudyProtocol`

- **Returns**: `str`

No description available.

### def `_file_error` (protocol_store.py)

- **Arguments**: `study_id: str, name: str, exc: OSError, done: str`

- **Returns**: `ProtocolFileError`

The error to raise for a file that could not be written or deleted: logged and told without its path.

---

## qdrant_index.py

_Qdrant engine, in two modes.

- **Server** (``CMP_QDRANT_URL``, optional ``CMP_QDRANT_API_KEY``): a Qdrant service shared by every
  session, with HNSW approximate search, payload indexes and concurrent access. One collection
  per user, named at random (``cmp_<32 hexadecimal digits>``), never after the account: the server
  may belong to someone else (Qdrant Cloud). Best for several users or very large libraries.

- **Embedded** (no URL): Qdrant's local mode in the user's workspace. Every vector is held in
  memory and a folder can be opened by one client only, so the client is shared per folder in this
  process. Suited to small and medium libraries (tens of thousands of chunks).

Every rebuild deletes the earlier collection and then makes a new one; the active name is kept in
the user's workspace, in ``collection.txt`` next to the index's manifest. The order is what keeps a
server free of collections that nothing names: the earlier one goes while the workspace still names
it, so a delete that fails is tried again by the next start, and the new name is written before its
collection is made. Each place has its own folder for both files: the embedded index the engine's
folder, each server ``servers/<key>`` (the key is a hash of its address as the client reads it), so
that building in one place never loses, nor is taken for, the index of another.

A rebuild of the embedded index closes its client, removes the files of every collection, and opens the
folder again. On Windows the client leaves a deleted collection's files, which it has open: the passages
of documents taken away since would stay on the disk (and the files are read again when the same name is
made again, so names are never reused). Files that another program has open then go with a later start.
Those that cannot be read any more, as a power cut can leave them, hold no index, and are removed too.

Earlier versions kept one manifest and one pointer for every place, and named a server collection
after the account (``cmp_<user>_chunks_<id>``). Opening the engine moves such an index's manifest to
its server's folder (the manifest names the server and the collection); it is never reused there,
and the next rebuild on its server deletes it. A collection that the old pointer alone named, so
without its server, is kept by name (:func:`unplaced_collections`), and the next rebuild on the
server that holds it deletes it too._

**Imports**:
`__future__.annotations`, `gc`, `hashlib`, `json`, `logging`, `re`, `shutil`, `sqlite3`, `ssl`, `threading`, `time`, `uuid`, `collections.abc.Collection`, `contextlib.contextmanager`, `contextlib.suppress`, `pathlib.Path`, `typing.Any`, `urllib.parse.urlparse`, `core.registry.Availability`, `core.workspace.earlier_dirname`, `core.workspace.path_lock`, `core.workspace.write_atomic`, `manage.server_addresses.straight_to`, `base.MANIFEST_NAME`, `base.BaseVectorIndex`, `base.ChunkRow`, `base.Hit`, `base.IndexManifest`, `base.VectorEngine`, `base.VectorStoreError`

### class `QdrantIndex` (qdrant_index.py)

No description available.

**Methods:**

- **__init__**(`self, manifest_dir: Path`) -> `None`
  > No description available.

- **availability**(`cls`) -> `Availability`
  > No description available.

- **open**(`cls, directory: Path`) -> `QdrantIndex`
  > No description available.

- **mode**(`self`) -> `str`
  > No description available.

- **_generation_name**(`self`) -> `str`
  > The name of a new collection: at random on a server (never the account), ``chunks_<id>`` embedded.

- **remote**(`self`) -> `bool`
  > No description available.

- **_pointer**(`self`) -> `Path`
  > The file naming the collection in use, in this place's folder.

- **_pointed**(`self`) -> `str`
  > The collection the pointer names ("" when none). A name of the other kind of place is none: embedded, a
  > server's, as an earlier version wrote; on a server, one that no version gives a collection there.

- **_recorded**(`self`) -> `str`
  > The collection on this server that the manifest names ("" when none, and for an embedded index).

- **named_after_account**(`self`) -> `bool`
  > Whether the index in use on a server was built by an earlier version, under the account's name: any name
  > that is not of this version's form (read from the workspace: no request is made). It is never reused: its
  > rebuild deletes it.

- **_asking**(`self`) -> `None`
  > A request to the store: a failure is said in words (:func:`_said`), never by the reply.

- **_place**(`self`) -> `str`
  > No description available.

- **location**(`self`) -> `str`
  > No description available.

- **_client**(`self`) -> `None`
  > No description available.

- **_readable**(`self`) -> `bool`
  > Whether the embedded index's files can be read: not once a power cut damaged them, and they are then no
  > index. A folder that cannot be read for now (another program has it open, the memory is short) raises: it
  > is not damaged, and a build would remove a good index.

- **ping**(`self`) -> `tuple[ComplexType]`
  > Whether the server answers as Qdrant with this key, and otherwise what failed, in words (the caller names
  > the address): it is asked for its list of collections, not counted (with the server's key, every user's).

- **active_collection**(`self`) -> `str`
  > Collection holding the current index: the one the pointer names. Without a pointer that can be read, on a
  > server the one the manifest names (an earlier version's index is moved to its server's folder without its
  > pointer), else ``NO_INDEX``: a name is never worked out from the account, since two installations can share a
  > server and a user name. Embedded, a name no build gives: there is no index.

- **exists**(`self`) -> `bool`
  > No description available.

- **_remove_unlisted**(`self, folder: Path`) -> `None`
  > Remove the files of the collections that the client does not list: a rebuild that found them open in
  > another program had to leave them. A start alone looks at an index, while it holds its place: no collection
  > is being made then.

- **reset**(`self, dim: int`) -> `None`
  > No description available.

- **_reset**(`self, dim: int`) -> `None`
  > No description available.

- **_delete_earlier**(`self, client`) -> `None`
  > Delete what the earlier builds left on this server: the collection in use (one named after the account
  > included), the manifest's where the two differ (an earlier version wrote the new pointer before it deleted the
  > earlier collection, and could stop between the two), and the unplaced ones that the server holds. A delete
  > that fails ends the start, while the workspace still names what the server holds: the next start tries again.

- **add**(`self, rows: list[ChunkRow]`) -> `None`
  > No description available.

- **_upsert**(`self, rows: list[ChunkRow]`) -> `None`
  > No description available.

- **query**(`self, vector: list[float], k: int, sources: ComplexType`) -> `list[Hit]`
  > No description available.

- **_query**(`self, vector: list[float], k: int, sources: ComplexType`) -> `list[Hit]`
  > No description available.

- **count**(`self`) -> `int`
  > No description available.

### def `_client` (qdrant_index.py)

- **Arguments**: ``

- **Returns**: `None`

One client per folder (local mode allows a single client) or per server and key.

### def `_empty` (qdrant_index.py)

- **Arguments**: `folder: Path`

- **Returns**: `None`

Remove the files of an embedded index, whose client is closed first: Windows does not remove an open file. One
that another program has open for more than a moment stays until a start finds it closed
(:meth:`QdrantIndex.exists`). The folder and the client's lock file stay: the folder can be a link to another
disk, and without the lock file a second program could open it beside this one.

### def `_read` (qdrant_index.py)

- **Arguments**: `pointer: Path`

- **Returns**: `str`

The collection a pointer file names ("" for none: no file, or one that is empty, damaged or unreadable).

### def `_said` (qdrant_index.py)

- **Arguments**: `exc: BaseException`

- **Returns**: `str`

What went wrong, in words, never what the server answered (qdrant-client quotes the first bytes of a reply in its
error, whatever service answered at the address): a refused key, a refusal, an error status, a reply that is not
Qdrant's, no answer, a failed https connection. The exception's class goes to the log only.

### def `explicit_address` (qdrant_index.py)

- **Arguments**: `url: ComplexType, api_key: ComplexType`

- **Returns**: `ComplexType`

An address with the scheme the client gives one written without (https with an API key, http without), so that
the address badge, the server's folder and the recipient read the server the client connects to.

### def `_server_key` (qdrant_index.py)

- **Arguments**: `url: str`

- **Returns**: `str`

An address as the client reads it (http when no scheme is given, the host in lower case, port 6333 when none
is given, the path without a final slash): two spellings of one server share one folder.

### def `server_folder` (qdrant_index.py)

- **Arguments**: `directory: Path, url: str`

- **Returns**: `Path`

The folder that keeps the manifest and the collection's name of one server's index, in the engine's folder.

### def `_built_on_server` (qdrant_index.py)

- **Arguments**: `manifest: ComplexType`

- **Returns**: `ComplexType`

The server and the collection a manifest's index was built on, read from its location ("<url> (<name>)"); None
for an embedded index.

### def `unplaced_collections` (qdrant_index.py)

- **Arguments**: `directory: Path`

- **Returns**: `dict[ComplexType]`

The server collections an earlier version left that no server's folder can hold, each with the address that version
built it at ("" where it kept none): one that its pointer alone named (a build that stopped half-way, on the
server of its manifest's index or on another); one at an address without ``https://`` or ``http://``, which can
be either; its index on a server where this version has one. A rebuild on the server that holds one deletes it.

### def `unplaced_folder` (qdrant_index.py)

- **Arguments**: `directory: Path, name: str`

- **Returns**: `Path`

The folder of one of :func:`unplaced_collections`, like a server's: the pointer and, where the build reached its
end, the manifest, the only record of the documents it holds and of its day. A folder each, so that none is read
to keep one more. Its own name is short: the collection's holds the account's, which can be long, and a path has a
limit on Windows.

### def `adopt_earlier_index` (qdrant_index.py)

- **Arguments**: `directory: Path`

- **Returns**: `None`

An earlier version kept one manifest and one pointer for every place, in ``directory``: the manifest of the last
build that reached its end, the pointer of the last one begun. The manifest of an index on a server moves to that
server's folder, so that a build elsewhere neither loses it nor is taken for it. A server collection that no
server's folder can hold has one of its own (:func:`unplaced_collections`). Reads and writes the workspace only,
and each name and manifest is in its new place before it leaves the old one.

One session at a time: at the first start after an upgrade, a second tab that had read the old files removed those
that the first one's build had just written in their place, and the index had to be built again.

### def `server_indexes` (qdrant_index.py)

- **Arguments**: `directory: Path`

- **Returns**: `list[tuple[ComplexType]]`

The indexes this workspace built on Qdrant servers, as (the server, the collection, the manifest), read from the
servers' folders in the workspace only: no request is made.

### def `_listed` (qdrant_index.py)

- **Arguments**: `client`

- **Returns**: `set[str]`

The names of the collections a client lists.

### def `_held` (qdrant_index.py)

- **Arguments**: `client, names: Collection[str]`

- **Returns**: `list[str]`

Those of ``names`` that a server holds, looked up in its own list of collections: each names the account, and a
server that does not hold it is not told it. A key that may not list the collections finds none.

### def `release_clients` (qdrant_index.py)

- **Arguments**: ``

- **Returns**: `None`

Close every shared client (tests, shutdown).

### def `user_collection` (qdrant_index.py)

- **Arguments**: `account: ComplexType`

- **Returns**: `str`

How 2.4.0 and 2.4.1 named the collections of an account on a server, before ``_`` and eight characters: after the
folder they gave the name it signs in with (``shared`` where they gave none), which for an e-mail address is not
its folder now. Kept so that Settings can say which names to look for: this version makes none from an account.

---

## rag_computed_vars.py

_Computed Variables Mixin for RAGManager.

Contains all computed variable suggestion and validation methods.
This is part of the RAGManager class composition pattern._

**Imports**:
`hashlib`, `json`, `logging`, `unicodedata`, `core.derived.KINDS`, `core.derived.DerivedVariable`, `enrich.formulas.MAX_FORMULA_LENGTH`, `enrich.formulas.formula_from_model`, `enrich.formulas.read_formula`, `manage.ai_payload.document_name`, `manage.ai_payload.meaning_of`, `utils.llm_utils.ProviderError`, `utils.llm_utils.parse_json_safe`, `utils.llm_utils.provider_error`, `utils.llm_utils.validate_and_parse`, `utils.logging_config.exception_said`, `utils.logging_config.redact_secrets`, `rag_library.LibrarySearchMixin`, `rag_schemas.AlternativeFormula`, `rag_schemas.ProxyVariable`

### class `ComputedVarsMixin` (rag_computed_vars.py)

Mixin class containing computed variable functionality for RAGManager.

Methods:
    - _expand_search_hint

    - suggest_computed_variables (and _suggest_variables, the pipeline it guards)

    - _get_theoretical_formulas

    - _map_formulas_to_data

    - suggest_computed_variables_with_validation

    - suggest_proxy_variable

    - suggest_alternative_formula

**Methods:**

- **_expand_search_hint**(`self, search_hint`) -> `None`
  > Pre-processing: Expand acronyms or ambiguous terms to standard medical concepts.

- **suggest_computed_variables**(`self, columns, search_hint, num_suggestions, suggestion_mode, allow_missing_variables, use_taxonomy, existing_categories, progress_callback`) -> `None`
  > Suggests computed variables based on dataset columns and medical knowledge.
  >
  > Afterwards ``library_searched`` says whether the document library was searched for these suggestions: False
  > when its search raised (refused, as the index changed since the engine started, or failed: the embedding
  > provider, the vector database), and the chat model drew them without passages; None before any search.

- **_suggest_variables**(`self, columns, search_hint, num_suggestions, suggestion_mode, allow_missing_variables, use_taxonomy, existing_categories, progress_callback`) -> `None`
  > The suggestions as JSON; raises ProviderError when the model answers with an error.

- **_get_theoretical_formulas**(`self, search_hint, suggestion_mode, context_text, count, available_columns, use_taxonomy`) -> `None`
  > Step 1: Identify WHAT to calculate (Standard Medical Knowledge).

- **_map_formulas_to_data**(`self, concepts, columns, allow_missing, limit, use_taxonomy, existing_categories`) -> `None`
  > Step 2: Map theoretical inputs to actual dataset columns.

- **suggest_computed_variables_with_validation**(`self, columns, search_hint, num_suggestions, suggestion_mode, allow_missing_variables, use_taxonomy, existing_categories, progress_callback`) -> `None`
  > Wrapper that calls the pipeline and performs final AST validation with Auto-Correction.

- **suggest_proxy_variable**(`self, target_variable, available_columns`) -> `None`
  > Suggests a proxy variable when the target is missing.

- **suggest_alternative_formula**(`self, target_concept, missing_variable, available_columns`) -> `None`
  > Suggests an alternative formula avoiding a missing variable.

- **suggest_imputation_formulas**(`self, target_variable, available_columns, search_hint, context_columns, context_stats, num_suggestions, column_kinds`) -> `None`
  > Suggests formulas to impute missing values for a specific target variable
  > based on relationships with other available columns.
  >
  > Parameters:
  > - target_variable (str): Name of the variable to impute.
  > - available_columns (list): List of all available column names.
  > - search_hint (str): Optional user-provided hint (e.g. "Reverse BMI").
  > - context_columns (list): Optional list of specific columns selected by the user.
  > - context_stats (dict): Optional dictionary of statistics for the context columns.
  > - num_suggestions (int): Number of suggestions to generate.
  > - column_kinds (dict): Optional, how each column is stored (manage.ai_payload.column_kinds; no value).
  >
  > The formulas come back in the application's notation (enrich.formulas.formula_from_model); the page tries
  > them on the data before it offers them.

- **suggest_derived_variables**(`self, columns: list[str], column_kinds: ComplexType, units: ComplexType, ranges: ComplexType, max_candidates: int`) -> `tuple[ComplexType]`
  > The derived variables the model recognises among ``columns``: definitions that compute one column from others
  > of the same row, with their inverses (core.derived, origin "ai"), in the application's notation. Sent: the
  > column names, how each is stored, the variable map's units and, when given, each number column's typical
  > values (manage.ai_payload.typical_ranges); never a row. A proposal that cannot be read, names a column the
  > data do not have or uses the column it computes is dropped here; the page checks the others against the data
  > before it offers them, and adds none by itself.

- **suggest_category_groups**(`self, column: str, values: list[str], max_proposals: int`) -> `tuple[ComplexType]`
  > Which values of a categorical variable are one category written another way (a synonym, a translation, an
  > abbreviation): proposals {"value", "clean", "reason"}, read here as text and nothing else; enrich.recode
  > keeps those that name a value sent and never join two categories, and the page offers them, never applies
  > them. Sent: the column's name and ``values`` (manage.ai_payload.category_values decides which); no count, no
  > row. Nothing about the values is logged; an error is named by its type.

### def `_passages` (rag_computed_vars.py)

- **Arguments**: `docs`

- **Returns**: `str`

The passages a formula search reads, each with its document's name (never its path on the server).

### def `_in_app_notation` (rag_computed_vars.py)

- **Arguments**: `suggestion: dict, formula: str`

- **Returns**: `str`

The model's formula in the application's notation (enrich.formulas.formula_from_model; a leading "name =" goes
when it names the suggestion or one of ``targets``), kept on the suggestion with what the model wrote, so that its
diagram and "Apply to Editor" compute exactly what was checked.

### def `_unwrapped` (rag_computed_vars.py)

- **Arguments**: `answer: object`

- **Returns**: `str`

A formula a model answered, without the code fence or the one pair of quotes it may be wrapped in (never the
``""a name""`` quotes of a column at either end). An answer too long to be a formula gives nothing, before any
reading of it: a model's text has no bound.

### def `_model_text` (rag_computed_vars.py)

- **Arguments**: `value: object, limit: int`

- **Returns**: `str`

A model's words kept with a definition (its source, its units): one line, no control or bidirectional
character, cut. They are shown as text (ui.components.text.plain), never applied.

### def `_derived_formula` (rag_computed_vars.py)

- **Arguments**: `answer: object, target: str, columns: set[str]`

- **Returns**: `ComplexType`

A formula of the model for ``target``, in the application's notation, kept only when it reads, names columns
the data have, and does not use ``target`` itself.

### def `_derived_candidate` (rag_computed_vars.py)

- **Arguments**: `entry: object, columns: set[str]`

- **Returns**: `ComplexType`

One proposal of the model as a definition (only the keys asked for), or None when it is not one.

---

## rag_documents.py

_Documents Mixin for RAGManager.

Contains all document processing, knowledge graph extraction and chat methods.
This is part of the RAGManager class composition pattern._

**Imports**:
`os`, `manage.ai_payload.document_name`, `manage.rag.providers.file_readers`, `manage.vectorstores.base.SEARCH_REFUSED`, `manage.vectorstores.base.IndexChanged`, `utils.logging_config.exception_said`, `utils.logging_config.redact_secrets`

### class `DocumentsMixin` (rag_documents.py)

Mixin class containing document processing functionality for RAGManager.

Methods:
    - get_available_documents

    - extract_custom_graph_from_doc

    - extract_merged_graph_from_docs

    - match_columns_to_graph

    - chat_with_specific_doc

**Methods:**

- **get_available_documents**(`self`) -> `None`
  > Returns a list of PDF files in the documents directory.

- **extract_custom_graph_from_doc**(`self, file_name, progress_callback`) -> `None`
  > Extract a Knowledge Graph of key entities and relationships from a specific document: sent as a file to a
  > provider that declares ``sends_files`` (its connector's read_document), as its text to the others.

- **extract_merged_graph_from_docs**(`self, doc_list, progress_callback, skipped`) -> `None`
  > Extracts and merges graphs from multiple documents.
  > Entities are unified across documents and relation endpoints are remapped to the merged
  > entities (graph.builders.document.merge_document_graphs). Returns (merged_json, error): an error when no
  > document gave a graph. ``skipped``, a list, receives each document left out of the graph with the reason.

- **match_columns_to_graph**(`self, columns, graph_json`) -> `None`
  > Matches dataset columns to Knowledge Graph nodes using fuzzy string matching.
  > Returns dict: {column_name: {match_found: bool, node: data, confidence: float}}

- **chat_with_specific_doc**(`self, doc_names, query`) -> `None`
  > Chat with specific document(s) using the vector store.
  > doc_names: string or list of strings.

### def `_passages` (rag_documents.py)

- **Arguments**: `docs`

- **Returns**: `str`

The passages a question about chosen documents is answered from, each with its document's name (never its
path on the server).

---

## rag_evaluator.py

_RAG Evaluator Module

Provides comprehensive evaluation metrics for the RAG system including:
- Retrieval quality (context relevance, semantic similarity)

- Generation quality (faithfulness, answer relevance, hallucination detection)

- Embedding quality assessment

- Logging and tracking of evaluation results_

**Imports**:
`hashlib`, `json`, `datetime.datetime`, `pathlib.Path`, `typing.Any`, `prompts.evaluation.detect_hallucination`, `prompts.evaluation.evaluate_answer_relevance`, `prompts.evaluation.evaluate_context_relevance`, `prompts.evaluation.evaluate_faithfulness`, `utils.data_paths.get_rag_eval_logs_dir`

### class `RAGEvaluator` (rag_evaluator.py)

Evaluates RAG system outputs for quality monitoring.

Uses LLM-as-judge approach for semantic evaluation metrics
and direct validation for structural metrics.

**Methods:**

- **__init__**(`self, llm, log_dir: str`) -> `None`
  > Initialize the RAG Evaluator.
  >
  > Args:
  >     llm: The LLM instance to use for evaluation (same as RAG system)
  >     log_dir: Directory to store evaluation logs (defaults to DATA_ROOT/rag_eval_logs)

- **_init_summary**(`self`) -> `None`
  > Initialize the metrics summary file.

- **_save_summary**(`self, summary: dict`) -> `None`
  > Save the metrics summary to file.

- **_load_summary**(`self`) -> `dict`
  > Load the metrics summary from file.

- **_generate_eval_id**(`self, query: str, timestamp: str`) -> `str`
  > Generate a unique evaluation ID.

- **evaluate_retrieval_quality**(`self, query: str, retrieved_chunks: list[str], k: int`) -> `dict[ComplexType]`
  > Evaluate the quality of retrieved context.
  >
  > Args:
  >     query: The original query
  >     retrieved_chunks: List of retrieved text chunks
  >     k: Number of top chunks to consider
  >
  > Returns:
  >     Dictionary with relevance scores and analysis

- **calculate_semantic_similarity**(`self, query_embedding: list[float], chunk_embeddings: list[list[float]]`) -> `dict[ComplexType]`
  > Calculate semantic similarity between query and chunks.
  >
  > Args:
  >     query_embedding: The query's embedding vector
  >     chunk_embeddings: List of chunk embedding vectors
  >
  > Returns:
  >     Dictionary with similarity metrics

- **evaluate_generation_quality**(`self, query: str, context: str, response: str, function_name: str`) -> `dict[ComplexType]`
  > Evaluate the quality of generated response.
  >
  > Args:
  >     query: The original query
  >     context: The retrieved context used
  >     response: The generated response
  >     function_name: Name of the RAG function being evaluated
  >
  > Returns:
  >     Dictionary with quality scores

- **validate_json_output**(`self, response: str`) -> `dict[ComplexType]`
  > Validate if the response contains valid JSON.
  >
  > Args:
  >     response: The generated response
  >
  > Returns:
  >     Dictionary with validation results

- **evaluate**(`self, query: str, context: str, response: str, function_name: str, retrieved_chunks: ComplexType`) -> `dict[ComplexType]`
  > Run full evaluation on a RAG query-response pair.
  >
  > Args:
  >     query: The original query
  >     context: The retrieved context
  >     response: The generated response
  >     function_name: Name of the RAG function
  >     retrieved_chunks: Optional list of individual chunks
  >
  > Returns:
  >     Complete evaluation results

- **log_result**(`self, result: dict[ComplexType]`) -> `None`
  > Log evaluation result to file and update summary.
  >
  > Args:
  >     result: Evaluation result dictionary

- **_parse_evaluation_response**(`self, response: str, metric_type: str`) -> `dict[ComplexType]`
  > Parse LLM evaluation response into structured format.

- **load_test_suite**(`self`) -> `list[dict[ComplexType]]`
  > Load the test suite from file.

- **save_test_suite**(`self, test_cases: list[dict[ComplexType]]`) -> `None`
  > Save test cases to file.

- **add_test_case**(`self, query: str, expected_concepts: list[str], ground_truth: ComplexType, expected_sources: ComplexType`) -> `None`
  > Add a new test case to the suite.

- **run_test_suite**(`self, rag_manager`) -> `dict[ComplexType]`
  > Run all test cases against the RAG system.
  >
  > Args:
  >     rag_manager: The RAGManager instance to test
  >
  > Returns:
  >     Test suite results with pass/fail for each case

- **get_summary**(`self`) -> `dict[ComplexType]`
  > Get the current metrics summary.

- **get_recent_evaluations**(`self, limit: int`) -> `list[dict[ComplexType]]`
  > Get recent evaluation results.

- **get_metrics_by_date**(`self, days: int`) -> `dict[ComplexType]`
  > Get metrics aggregated by date for the last N days.

---

## rag_library.py

_Library Search Mixin for RAGManager.

The search of the document library that a request of the AI engine makes before it asks the chat model, and
whether that search answered. This is part of the RAGManager class composition pattern: the mixins whose requests
search the library (taxonomy, computed variables) and RAGManager itself share it._

**Imports**:
`logging`, `threading`, `collections.abc.Callable`, `typing.Any`, `utils.logging_config.exception_said`

### class `LibrarySearchMixin` (rag_library.py)

What the engine's requests share when they search the document library.

A search that is refused (the index changed since the engine started) or that fails (the embedding provider, the
vector database) does not stop a request: the chat model is asked without passages. The engine records it in
``library_searched``, which the page reads right after its request to say so under what it shows.

Methods:
    - _library_passages

**Methods:**

- **library_searched**(`self`) -> `ComplexType`
  > Whether the search of the document library that this thread's last request made answered; None before any
  > search, and after a request that was stopped before its search.
  >
  > It is kept for each thread. When the user touches a page while a request runs, Streamlit runs the page again
  > at once, in a thread of its own; the first request goes on beside it, on the same engine, until its next look
  > at the page, and what its search did must not be read as the next request's.

- **library_searched**(`self, answered: ComplexType`) -> `None`
  > No description available.

- **_library_passages**(`self, query: str, request: str, joined: Callable[ComplexType], k: int`) -> `ComplexType`
  > The library's ``k`` passages for ``query`` as ``joined`` writes them for a prompt, or None when the
  > search was refused or failed.
  >
  > ``library_searched`` is False from the search's start and True once it has answered, so a request that is
  > cut short in between never reads as searched. A search that raises is named in the server's log by
  > ``request`` (the request in a few words: "the AI suggestions") and by the exception's kind, with the status of
  > the reply it stands for or its words, what they quote hidden. The query is not written (it holds column names).
  > When the engine was stopped meanwhile, the line says that instead: nothing is wrong with the library.

### def `passage_texts` (rag_library.py)

- **Arguments**: `docs: list[Any]`

- **Returns**: `str`

The passages of a search one after the other, without their documents' names: what the requests about the
dataset's variables put in their prompt.

---

## rag_manager.py

_RAG Manager - Core Module.

This is the main RAGManager class that composes functionality from mixin classes:
- TaxonomyMixin: Variable taxonomy generation and enrichment

- DocumentsMixin: Document processing and knowledge graph extraction

- ComputedVarsMixin: Computed variable suggestions

The mixin pattern allows splitting a large class into focused modules
while maintaining a single class interface for existing code._

**Imports**:
`copy`, `json`, `logging`, `os`, `re`, `collections.abc.Callable`, `collections.abc.Iterable`, `collections.abc.Sequence`, `pathlib.Path`, `pandas`, `rapidfuzz.process`, `core.workspace.UserScope`, `core.workspace.library_pdfs`, `manage.ai_payload.OLLAMA`, `manage.ai_payload.column_profile`, `manage.ai_payload.document_name`, `manage.ai_payload.frequent_values`, `manage.ai_payload.provider_label`, `manage.ai_payload.recipient`, `manage.ai_payload.safe_stats`, `manage.ai_payload.server_recipient`, `manage.ai_payload.store_recipient`, `manage.ai_payload.taxonomy_for_prompt`, `manage.rag.providers.AI_PROVIDERS`, `manage.rag.providers.cloud_providers`, `manage.rag.providers.declared`, `manage.rag.providers.default_models`, `manage.rag.providers.default_provider`, `manage.rag.providers.embedding_providers`, `manage.rag.providers.server_key`, `manage.server_addresses.ADDRESS_REMOVED`, `prompts.anomaly_criteria_prompt`, `prompts.context_analysis`, `prompts.refine_taxonomy`, `prompts.wise_enrichment`, `utils.llm_utils.ProviderError`, `utils.llm_utils.StructuredOutputHelper`, `utils.llm_utils.clean_json_response`, `utils.llm_utils.parse_json_safe`, `utils.llm_utils.provider_error`, `utils.logging_config.audit_logger`, `utils.logging_config.redact_secrets`, `utils.logging_config.single_line`, `rag_computed_vars.ComputedVarsMixin`, `rag_documents.DocumentsMixin`, `rag_taxonomy.TaxonomyMixin`

### class `RAGManager` (rag_manager.py)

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

**Methods:**

- **__init__**(`self, documents_dir, api_key, provider, base_url`) -> `None`
  > No description available.

- **recipients_of**(`provider: ComplexType, base_url: ComplexType, embedding_provider: ComplexType, embedding_base_url: ComplexType, qdrant_url: ComplexType`) -> `frozenset[str]`
  > The recipients of a configuration that need the confirmation: its cloud chat and embedding providers; an
  > Ollama model that runs elsewhere through the Ollama server, a cloud model by its tag ("ollama@ollama.com") or by
  > the server's answer (``model_remote_host``); an Ollama outside the private network ("ollama@<host>"), which
  > receives every prompt also when its model runs elsewhere; and the Qdrant server there that keeps the index
  > ("qdrant@<host>").

- **recipients**(`self`) -> `frozenset[str]`
  > The recipients the engine sends data to: for answers, for embeddings, and the index's Qdrant server.

- **uses_cloud**(`self`) -> `bool`
  > Whether data leaves this machine and the private network.

- **_account**(`self, account: ComplexType`) -> `str`
  > The account a confirmation is recorded under: the signed-in name the page passes, else the workspace's.

- **confirm**(`self`) -> `None`
  > The user confirms that data may be sent to these recipients together (one box of Settings). The server log
  > keeps a line for each confirmation: the account, the recipients and the time, never what is sent, so that an
  > organisation asked whether study data went to a cloud provider on a given day, and by whom, has an answer
  > (the confirmation itself lives in one browser tab). ``again``: the box was ticked earlier in the session, and
  > its line written then (an engine manager rebuilt since).

- **is_confirmed**(`self, recipients: frozenset[str]`) -> `bool`
  > No description available.

- **has_confirmed**(`self, recipient: str`) -> `bool`
  > Whether a confirmation of this session names ``recipient``, alone or with others: Settings asks a cloud
  > provider which models the server's key may use only then (a provider that is only preselected is asked
  > nothing).

- **cloud_consent**(`self`) -> `bool`
  > Whether the user confirmed the recipients the engine sends data to.

- **holds_connections**(`self`) -> `bool`
  > Whether a connection to a provider is still held (a running engine, or one stopped half-way).

- **_drop_connections**(`self`) -> `None`
  > No description available.

- **stop**(`self, reason: str`) -> `None`
  > Stops the engine: its connections to the providers are dropped, so nothing more can be sent to them. The
  > document index stays on disk, and the next initialisation reuses it.

- **_off_list**(`provider: ComplexType, base_url: ComplexType, embedding_provider: ComplexType, embedding_base_url: ComplexType`) -> `bool`
  > Whether an Ollama address the engine uses (its chat's, or the separate embeddings') is not one the server
  > offers now; an engine given no address uses Ollama's default, which must be offered too.

- **_qdrant_off_list**(`url: ComplexType`) -> `bool`
  > Whether a Qdrant server (None: the embedded mode, in the workspace) is not one the server offers now.

- **stop_if_address_withdrawn**(`self`) -> `bool`
  > An engine started on an Ollama address or a Qdrant server the server no longer offers (an administrator removed
  > it) stops before anything more is sent there; returns whether it stopped. The session's pages call it once per
  > run (ui.services).

- **stop_if_index_changed**(`self`) -> `bool`
  > An engine whose index a start in another tab or session has changed since this engine started (rebuilt,
  > being rebuilt, or left half-way: one index per place and user) stops before it answers from it, and returns
  > whether it stopped. What the index holds is then no longer what this engine was started on: each search
  > refuses it meanwhile (``DocumentIndex.changed``, the same comparison). Read in the workspace, from the
  > manifest that every start writes before it empties the index: no request is made. The session calls it
  > before each page, and before it gives the engine to a dialog or a fragment (ui.services), as it calls
  > ``stop_if_address_withdrawn``.
  >
  > A look that fails (never expected: a manifest that cannot be read is read as none) stops the engine too, for a
  > reason of its own: its index is then not known to be the one it started on.

- **withdraw_consent**(`self`) -> `bool`
  > The user withdraws the confirmation of ``recipients`` (all of them when none is named): every confirmation
  > that names one of them goes, and the server log keeps a line for each (the account, the recipients and the
  > time). An engine that sends data to one of them stops at once: the confirmation used to be checked only when
  > the engine started, so it kept answering. Returns whether it stopped.

- **end_confirmations**(`self`) -> `None`
  > The session ends (a sign-out, or another user signed in to it): every confirmation it held ends with it,
  > and the record keeps a line for each, under the account that gave it. Without it the record said when a
  > confirmation began and not when it ended. A closed tab or a server stopped writes nothing: a confirmation
  > is read as held until a withdrawal, a sign-out or the end of that session, at the latest.

- **is_available**(`self`) -> `None`
  > Check if RAG dependencies are available.

- **listed_models**(`self, provider: str, api_key: ComplexType`) -> `ComplexType`
  > The chat models ``provider`` itself lists for a key, in its order, or None when it was not asked or gave no
  > list: Settings offers them in place of the declared models (manage.rag.providers.offered_models). The key is
  > ``api_key`` (the one typed in Settings for that provider), else the server's: it goes to the provider's own
  > address, never to an engine's (the Ollama address of an earlier engine received a key typed for a cloud
  > provider), and nothing of the data goes with it. The caller names both: the engine's own provider and key may
  > be another's, and what Settings keeps for a key is then what was asked with that key.

- **_clean_json_response**(`self, text`) -> `None`
  > Clean JSON output from LLM using robust parsing utilities.
  >
  > This method is a wrapper around llm_utils.clean_json_response
  > for backward compatibility with existing code.

- **_parse_json_safe**(`self, text, default`) -> `None`
  > Safely parse JSON with multiple fallback strategies.
  >
  > Uses llm_utils.parse_json_safe for robust parsing with:
  > - Automatic JSON extraction from markdown
  > - Trailing comma removal
  > - Bracket balancing
  > - AST literal_eval fallback

- **_get_structured_output_helper**(`self`) -> `None`
  > Get a StructuredOutputHelper instance for schema-validated LLM calls.

- **_analyze_global_context**(`self, texts, dataset_columns`) -> `None`
  > Analyzes a sample of the documents and dataset columns to determine the global context.

- **_read_library**(`self, selected_files: ComplexType, progress_callback: ComplexType`) -> `ComplexType`
  > The pages a start indexes, and each document that gave text as it was when it was read (what the index is
  > built from, and reused for); or why the start stops, a sentence for the page. The selection alone, whatever it
  > holds; without one, every PDF of the library's folder.

- **initialize_system**(`self, model_name, adherence_score, temperature, dataset_columns, use_existing_db, progress_callback, selected_files, embedding_model, provider, base_url, vector_engine, qdrant_url, qdrant_api_key, embedding_provider, embedding_api_key, embedding_base_url, account`) -> `None`
  > Initialize the RAG system with documents, embeddings, the vector database and the LLM.
  >
  > ``embedding_provider`` embeds the documents when it differs from the answering ``provider``; Claude
  > (``anthropic``) has no embedding API and uses local Ollama unless another provider is given.
  >
  > ``vector_engine`` is "lancedb" or "qdrant" (None: the server default ``CMP_VECTOR_STORE``, else
  > the engine recommended for this machine); ``qdrant_url`` selects a Qdrant server instead of
  > the embedded mode (default ``CMP_QDRANT_URL``).
  >
  > Without a ``provider``, the engine's own (the server's ``CMP_AI_PROVIDER``, local Ollama by default); without
  > a model, the first its provider declares. An engine whose recipients need the confirmation writes a line in
  > the record as it starts (``account``: the signed-in name, else the workspace's): a confirmation is a
  > permission, and the line of the start says that data could then be sent.
  >
  > ``selected_files`` names the PDFs of the library that this start indexes: only these are read, split and
  > embedded, each from the library's folder itself. ``None`` is no selection: every PDF of the library's folder
  > is indexed, as Settings lists them (a PDF in a subfolder never is). A selection that names no document starts
  > nothing, and leaves the engine that runs as it is.

- **update_adherence_score**(`self, adherence_score`) -> `None`
  > Updates the adherence score and rebuilds the chain without full re-initialization.

- **_update_internal_state**(`self, adherence_score`) -> `None`
  > Updates internal state using the Modern LangChain 0.3 Architecture.

- **enrich_variable_taxonomy**(`self, current_taxonomy, columns_info, distance, progress_callback`) -> `None`
  > Enriches an existing taxonomy using 'Wise Enrichment' strategy (Formula-centric).
  > Returns (new_candidates, new_formulas, error) where new_candidates is a dict of proposed variables.
  > Does NOT merge automatically.
  >
  > Afterwards ``library_searched`` says whether the document library was searched for the formulas: False
  > when its search raised, and the chat model drew the candidates without passages; None before any search.

- **refine_variable_taxonomy**(`self, current_taxonomy, feedback_dict, columns_info`) -> `None`
  > Refines specific variables in the taxonomy based on user feedback.
  > Returns (taxonomy, error). The refined taxonomy is another one, which the page opens once the request has
  > answered; the one that is open stays as it is, also when the request is interrupted or fails.

- **suggest_anomaly_criteria**(`self, description, columns, sample_data, mode`) -> `None`
  > Suggests plausibility rules or inclusion criteria based on natural language description.
  > Returns a list of criteria dictionaries.

### def `_record` (rag_manager.py)

- **Arguments**: `message: str, account: str, recipients: frozenset[str]`

- **Returns**: `None`

One line of the record of the AI confirmations (``utils.logging_config.audit_logger``): the account and the
recipients, each on one line, never what is sent; the time is the log's own.

### def `_passages` (rag_manager.py)

- **Arguments**: `docs`

- **Returns**: `str`

The passages the chat answers from, each with its document's name (never its path on the server) and page.

### def `_env_api_key` (rag_manager.py)

- **Arguments**: `provider: ComplexType`

- **Returns**: `ComplexType`

Server-configured API key for a cloud provider (the setting it declares); used only when the user typed none.

### def `_chat_only` (rag_manager.py)

- **Arguments**: `provider: str`

- **Returns**: `bool`

A provider that answers but has no embedding API (Claude): another provider embeds the documents.

### def `_pdfs_to_read` (rag_manager.py)

- **Arguments**: `documents_dir: ComplexType, selected_files: ComplexType`

- **Returns**: `list[Path]`

The PDFs a start reads, from the library's own list (``core.workspace.library_pdfs``: the files of its folder,
as Settings shows them). A selection: each name the list holds, once, in the selection's order; a name it does
not hold is left out, and never looked for in a subfolder (a file there of that name is another file), nor read
as a path (a name holding a separator, ``..`` or a drive is no name of the list). No selection (None): every
PDF the list holds. A PDF in a subfolder is never read.

### def `_read_pdfs` (rag_manager.py)

- **Arguments**: `loader: PDFDocumentLoader, paths: Iterable[Path]`

- **Returns**: `tuple[ComplexType]`

The pages of these PDFs that hold text, and each PDF that gave some as it was when it was read (its name, size
and date): the index is reused only for documents that are still those.

A file's stamp is taken before the file is read: one replaced while it is read then differs from its stamp at
the next start, and is read again. A file that can no longer be reached is left out, as one without text is.

### def `_rebuild_said` (rag_manager.py)

- **Arguments**: `engine: str, existing: bool, renamed: bool, differs: ComplexType`

- **Returns**: `str`

The step a start reports as it builds the index: for an index that exists, why it is not reused.

### def `_reuse_or_build` (rag_manager.py)

- **Arguments**: `index: DocumentIndex, hold: PlaceHold, texts: Sequence[Document], read: Sequence[DocumentStamp]`

- **Returns**: `IndexManifest`

The index a start answers from, decided and then reused or built from ``texts`` while ``hold`` holds its place
(refused otherwise, before anything is read or sent). Returns its manifest as the start leaves it, read before
another start can take the place, and never None: read back, as the looks read it, or as this start found or
wrote it if the read gives none. The engine answers from that index; each search refuses it once another start
changes it, and the engine stops at its next look (``RAGManager.stop_if_index_changed``).

---

## rag_schemas.py

_RAG Response Schemas.

Pydantic models for structured LLM outputs, enabling type-safe parsing
and Gemini's native response_schema enforcement._

**Imports**:
`pydantic.BaseModel`, `pydantic.Field`

### class `TheoreticalConcept` (rag_schemas.py)

Schema for a theoretical medical concept/formula.

### class `TheoreticalConceptList` (rag_schemas.py)

Container for multiple theoretical concepts.

### class `ComputedVariableSuggestion` (rag_schemas.py)

Schema for a computed variable suggestion mapped to dataset columns.

### class `SuggestionResponse` (rag_schemas.py)

Container for computed variable suggestions.

### class `ProxyVariable` (rag_schemas.py)

Schema for proxy variable suggestion.

### class `AlternativeFormula` (rag_schemas.py)

Schema for alternative formula suggestion.

### class `ExpandedTerm` (rag_schemas.py)

Schema for expanded medical term.

### class `FormulaCorrection` (rag_schemas.py)

Schema for corrected formula.

### class `MarkdownFormulas` (rag_schemas.py)

Schema for LaTeX formula conversions.

---

## rag_taxonomy.py

_Taxonomy Mixin for RAGManager.

Contains all variable taxonomy generation and enrichment methods.
This is part of the RAGManager class composition pattern._

**Imports**:
`json`, `manage.ai_payload.frequent_values`, `manage.ai_payload.safe_stats`, `rag_library.LibrarySearchMixin`

### class `TaxonomyMixin` (rag_taxonomy.py)

Mixin class containing taxonomy-related functionality for RAGManager.

Methods:
    - suggest_column_renaming

    - generate_variable_taxonomy

    - _generate_simple_taxonomy

    - _generate_advanced_taxonomy

    - _merge_stats

    - _identify_standard_concepts

    - _enrich_with_formulas

    - _contextualize_variables

    - _resolve_formula_links

    - _unify_synonyms

    - _enrich_graph_metadata

    - enrich_variable_taxonomy

    - refine_variable_taxonomy

**Methods:**

- **suggest_column_renaming**(`self, columns, strategy, progress_callback`) -> `None`
  > Suggests standardized column names based on medical literature.
  >
  > Afterwards ``library_searched`` says whether the document library was searched for these names: False
  > when its search raised, and the chat model drew them without passages; None before any search.

- **generate_variable_taxonomy**(`self, columns_info, existing_mapping, deep_analysis, progress_callback`) -> `None`
  > Generates a taxonomy mapping for the provided columns.
  > If deep_analysis is True, uses a multi-step pipeline for richer results.
  > Returns (taxonomy, formulas, error): the formulas, by their id, are those the deep analysis found.
  >
  > Either way the document library is searched once, for the variables' definitions. Afterwards
  > ``library_searched`` says whether that search answered: False when it raised, and the chat model drew the
  > taxonomy without passages; None before any search.
  >
  > Both are returned, not opened (``variable_taxonomy`` stays as it was): the page opens them together, once the
  > request has answered. A touch of the page stops the request, but only at its next look at the page: until
  > then it goes on beside the page's next run, on the same engine. What it wrote there would stand in place of
  > the taxonomy that is open, or mix with one opened meanwhile.

- **_merge_stats**(`self, taxonomy, columns_info`) -> `None`
  > Merges statistical info from columns_info into the taxonomy, only what may be sent (manage.ai_payload):
  > later prompts carry the taxonomy.

- **_generate_simple_taxonomy**(`self, columns_info, existing_mapping, deep_analysis, progress_callback`) -> `None`
  > Generates a taxonomy mapping for the provided columns.
  > columns_info: List of dicts with 'name', 'type', 'stats', etc.
  > existing_mapping: Dict of manual renames (original -> new) to use as ground truth.

- **_generate_advanced_taxonomy**(`self, columns_info, existing_mapping, progress_callback`) -> `None`
  > Orchestrates the multi-step taxonomy generation pipeline. Returns (taxonomy, formulas, error).

- **_enrich_graph_metadata**(`self, taxonomy, columns_info, formulas`) -> `None`
  > Step 4: Identify node types and relationships for graph visualization.

- **_identify_standard_concepts**(`self, columns_info, existing_mapping`) -> `None`
  > Step 1: Map variables to standard medical concepts.

- **_enrich_with_formulas**(`self, taxonomy, columns_info`) -> `None`
  > Step 2: Identify formula relationships (Structured). Returns the taxonomy and the formulas by their id.

- **_contextualize_variables**(`self, taxonomy, columns_info`) -> `None`
  > Step 3: Add clinical usage and interpretation context.

- **_resolve_formula_links**(`self, taxonomy, formulas`) -> `None`
  > Step 4: Resolve 'External' formula inputs to internal keys via LLM.

- **_unify_synonyms**(`self, new_candidates, existing_keys`) -> `None`
  > Uses LLM to identify and merge synonyms within the new candidates
  > and against existing taxonomy keys.
  > Returns a mapping { 'alias_id': 'canonical_id' }.

---

## report_tables.py

_The results of the study dossier as report blocks: tables, lines of text, references and, for survival
analyses, a Kaplan-Meier figure. One function, :func:`result_blocks`, reads every type of result the analysis
pages store (biostats results, pooled results over imputed datasets, the dictionaries of a few pages) and
returns plain data that the Word builder (:mod:`manage.dossier`) lays out._

**Imports**:
`__future__.annotations`, `math`, `collections.abc.Callable`, `collections.abc.Collection`, `collections.abc.Mapping`, `dataclasses.dataclass`, `dataclasses.field`, `decimal.Decimal`, `io.BytesIO`, `types.SimpleNamespace`, `typing.Any`, `pandas`, `utils.numbers.area_parts`, `utils.numbers.decimals`, `utils.numbers.fixed`, `utils.numbers.number`, `utils.numbers.p_text`, `utils.numbers.percent`, `utils.numbers.prevalence_text`, `utils.numbers.ratio_parts`, `utils.numbers.share_decimals`, `utils.numbers.share_parts`, `utils.numbers.with_interval`

### class `ResultBlocks` (report_tables.py)

No description available.

### def `_num` (report_tables.py)

- **Arguments**: `value: Any, digits: int`

- **Returns**: `str`

No description available.

### def `_points` (report_tables.py)

- **Arguments**: `share: float`

- **Returns**: `str`

A difference of two shares in percentage points, one decimal, a half rounded away from zero, as the page
writes it: "-10.6", never "-0.0".

### def `_p` (report_tables.py)

- **Arguments**: `value: Any`

- **Returns**: `str`

No description available.

### def `_peq` (report_tables.py)

- **Arguments**: `value: Any`

- **Returns**: `str`

'p = 0.251' or 'p < 0.001', for sentences.

### def `_ci` (report_tables.py)

- **Arguments**: `ci: Any`

- **Returns**: `str`

'low to high' from a CI object, a pair or a mapping.

### def `_test_line` (report_tables.py)

- **Arguments**: `test: Any`

- **Returns**: `str`

One line for a TestResult: estimate with CI, statistic, df, p and n.

### def `_test_blocks` (report_tables.py)

- **Arguments**: `test: Any`

- **Returns**: `ResultBlocks`

No description available.

### def `_model_table` (report_tables.py)

- **Arguments**: `table: pd.DataFrame`

- **Returns**: `tuple[ComplexType]`

Term, ratio (or coefficient) with its 95% CI and p, from a model's coefficient table.

### def `km_png` (report_tables.py)

- **Arguments**: `curves: list[tuple[ComplexType]]`

- **Returns**: `bytes`

Kaplan-Meier curves (label, times, survival) as a step plot.

### def `_median` (report_tables.py)

- **Arguments**: `value: Any`

- **Returns**: `str`

A median time: "not reached", or the time in its unit, without an exponent, to two decimals at most (a
midpoint ends in .5: 1,119.5, which three figures rounded to 1,120).

### def `_median_ci` (report_tables.py)

- **Arguments**: `lower: Any, upper: Any`

- **Returns**: `str`

The median's interval: "not reached" alone when neither end is reached (the lower one is reached first).

### def `dossier_min_n` (report_tables.py)

- **Arguments**: ``

- **Returns**: `int`

The fewest participants whose values the dossier writes: a group's median, its interval and its curve; a cut-off
found on the data, its range and the measures at it. One number for every rule of the dossier, so that it can be
the study's own (the privacy rules set in one place) where it is ``DOSSIER_MIN_N`` today.

### def `_shown` (report_tables.py)

- **Arguments**: `n: Any`

- **Returns**: `bool`

Whether a group's median goes into the dossier (a result pooled before the sizes were kept: as it was).

### def `_survival_blocks` (report_tables.py)

- **Arguments**: `res: Any`

- **Returns**: `ResultBlocks`

No description available.

### def `_not_drawn` (report_tables.py)

- **Arguments**: `count: int`

- **Returns**: `str`

No description available.

### def `settings_written` (report_tables.py)

- **Arguments**: `settings: str, blocks: ResultBlocks`

- **Returns**: `str`

A result's settings line as the dossier writes it: the words its block holds back replaced by "not written"
(a cut-off whose value the block does not write stood in the settings line, as "3987" beside a title without
"3,987").

### def `_few_called` (report_tables.py)

- **Arguments**: `acc: Any, least: int`

- **Returns**: `str`

The side a cut-off calls fewer than ``least`` participants to ("positive", "negative"; "" when it calls enough to
each). Found on the data, such a cut-off is the score of the participant who holds it, or of a few: at the largest
score, the score of the one called positive, and every measure at it (sensitivity, the predictive values, the
likelihood ratios) reads the small row of the 2x2 table, so that with the outcome's two totals it gives whether
they had the condition.

### def `_thin_side` (report_tables.py)

- **Arguments**: `auc: dict, least: int`

- **Returns**: `str`

The side of the reference standard that holds fewer than ``least`` participants ("have the condition", "are
without the condition"; "" when both hold enough, or for a result kept before its sizes). The AUC ranks each of
them among the others, and the measures at any cut-off read them one by one: with one participant with the
condition among 400, "AUC 1 (1 to 1)" said that the largest score was theirs.

### def `_youden_range` (report_tables.py)

- **Arguments**: `youden: dict, least: int`

- **Returns**: `str`

The sentence of the range of a cut-off found on the data: the middle 95% of the cut-offs found in resamples. Each
end is a score found in a resample, a participant's own when few lie beyond it: it is written only when ``least``
participants or more lie on each side of it, and otherwise named by where it lies.

### def `_pooled_frame` (report_tables.py)

- **Arguments**: `result: Any`

- **Returns**: `pd.DataFrame`

No description available.

### def `_pooled_blocks` (report_tables.py)

- **Arguments**: `res: Any`

- **Returns**: `ResultBlocks`

No description available.

### def `_by_group` (report_tables.py)

- **Arguments**: `counts: Any`

- **Returns**: `str`

The rows of each group, in the groups' order: "Control 390, Intervention 388".

### def `_univariate_blocks` (report_tables.py)

- **Arguments**: `value: dict`

- **Returns**: `ResultBlocks`

No description available.

### def `_pooled_comparison_blocks` (report_tables.py)

- **Arguments**: `value: dict`

- **Returns**: `ResultBlocks`

No description available.

### def `sampling_line` (report_tables.py)

- **Arguments**: `sampling: str, prevalence: Any`

- **Returns**: `str`

How the participants entered the study, and where the predictive values of the block are read: said by what
was written (a line that sent the reader to "a prevalence given" stood over a table without one). ``read``:
whether the predictive values at the prevalence given have a value (a test that calls everyone, or no one,
positive has none). ``unequal``: the reference standard was done unequally by test result; a series' share with
the condition is then that of those who had it, and no prevalence.

### def `_small_side` (report_tables.py)

- **Arguments**: `acc: Any, auc: Any, least: int`

- **Returns**: `str`

The side of the reference standard that holds fewer than ``least`` participants ("have the condition", "are
without the condition"; "" when both hold enough). Read on the 2x2 table whenever there is one, whatever the
index test: a yes/no test has no AUC, and a result without the AUC's counts was read as "enough". Without a
table, on the AUC's counts (:func:`_thin_side`).

### def `auc_row` (report_tables.py)

- **Arguments**: `auc: Mapping[ComplexType]`

- **Returns**: `tuple[ComplexType]`

The area under the ROC curve, as the page's headline and the dossier's block write it: its name, the area, and
the bounds of its interval with the method ("0.897 to 0.946 (DeLong)"), the three with the same decimals
(``utils.numbers.area_parts``). No interval where DeLong's is not one to write
(``biostats.diagnostic.auc_interval_missing``, the rule the plan of the analysis reads too): "1.000 (95% CI 1.000
to 1.000)" stood for two groups that do not overlap, as if the area were known exactly; the result's caution
says why.

### def `measure_rows` (report_tables.py)

- **Arguments**: `acc: Any, prevalence: Any`

- **Returns**: `list[tuple[ComplexType]]`

The measures of a 2x2 table, each with its estimate and the bounds of its interval: the rows of the page's
table of every measure and of the dossier's block, from one list, so that a measure has one name and one number
on the screen and in the document. The block read "Sensitivity | 0.861 | 0.781 to 0.916", "NPV, ..." and "LR- |
0.164 | 0.1 to 0.266" under a page that read 86.1% (78.1% to 91.6%), "Negative predictive value, ..." and 0.100
to 0.266. A share is a percentage (``utils.numbers.share_parts``), a ratio has the decimals of its bounds
(``ratio_parts``).

The rows are those the sampling supports: the predictive values at the share with the condition for a series
only (sampled apart, that share is the sampling's), those at a prevalence given whatever the sampling.
``unequal``: the reference standard was done unequally by test result, and the rows name that share as the
page's caption does. ``typed``: a table typed into the calculator, whose share is the table's. ``every``: the
page's table, with Youden's J, the share classified correctly (a series), and the diagnostic odds ratio's row
when it has no value; the dossier's block writes the others (a ratio without a value has its warning there).

### def `_accuracy_blocks` (report_tables.py)

- **Arguments**: `value: dict`

- **Returns**: `ResultBlocks`

The accuracy of a test against a reference standard: a score (its AUC; at a cut-off, the 2x2 table and its
measures) or a yes/no test (the table and its measures; no AUC).

One rule for a side of the reference standard, whatever the index test: with fewer than the dossier's threshold
on a side, neither the table nor a measure is written (they read those participants one by one), and one line
says so. A yes/no test is read as a cut-off typed beforehand: the side it calls does not count, its positive
value being a code of the data, not a score found on them. The table goes with the measures: sensitivity,
specificity and the predictive values give its cells back, so writing it adds nothing, and holding it back
alone would protect nothing.

### def `_table_held` (report_tables.py)

- **Arguments**: `value: Mapping[ComplexType], least: int`

- **Returns**: `tuple[ComplexType]`

Why the dossier holds back the 2x2 table of an accuracy result and its measures, as two words ("" when it does
not): the side of the reference standard that holds fewer than ``least`` participants (the AUC and the measures
rank them one by one, and stay on the page), and, for a cut-off found on these data, the side it calls fewer
than ``least`` participants to (its value, its range and the measures at it stay on the page; a cut-off typed
beforehand is no participant's value). One test for the block and for what a table typed is compared with.

### def `table_held_back` (report_tables.py)

- **Arguments**: `value: Any`

- **Returns**: `ComplexType`

The four counts, sorted, of an accuracy result of the dataset whose 2x2 table the dossier does not write; None
when it writes the table, or for a result without one. Counts only: a table typed that holds the same four, in
any order (its rows or its columns swapped), is not written either (:func:`calculation_blocks`).

### def `table_cautions` (report_tables.py)

- **Arguments**: `acc: Any`

- **Returns**: `list[str]`

What to know of a 2x2 table typed, beyond its measures' own warnings: said under the calculator's result and
written with its block, from this one place. A test positive more often without the condition than with it
points the other way: its two rows, or its two columns, may be exchanged. (A table typed with the condition in
its rows is not caught here: it reads predictive values as sensitivity and specificity, and only its margins,
written under the grid, show it.)

### def `source_line` (report_tables.py)

- **Arguments**: `note: str`

- **Returns**: `str`

Where the numbers of a calculation come from, as a sentence: the user's words, closed with a full stop only
when they have none (a reference ends with one more often than not: "1-10.." was written).

### def `_as_typed` (report_tables.py)

- **Arguments**: `value: Any`

- **Returns**: `str`

A number as it was typed: its whole part grouped, every decimal kept, no exponent (18.4; 1,200;
1,234,567.891234).

### def `_counted` (report_tables.py)

- **Arguments**: `count: int, one: str, many: str`

- **Returns**: `str`

No description available.

### def `typed_title` (report_tables.py)

- **Arguments**: `spec: Any`

- **Returns**: `str`

The title of a calculation from numbers typed, by what its numbers give: one rate or a ratio of two, a
mortality or an incidence ratio.

### def `typed_numbers` (report_tables.py)

- **Arguments**: `spec: Any`

- **Returns**: `str`

The numbers of a calculation in words, each with its name, written afresh from its spec: what the page writes
under the result after "From the numbers typed", and the dossier after "Numbers typed" (never bare values, and
never a string the page made). Every kind computed from numbers typed has its words here (a test).

### def `_named` (report_tables.py)

- **Arguments**: `part: Any`

- **Returns**: `dict[ComplexType]`

No description available.

### def `_level` (report_tables.py)

- **Arguments**: `numbers: dict[ComplexType]`

- **Returns**: `str`

"95% CI", from the level the interval's record holds: no writer assumes it.

### def `_share_block` (report_tables.py)

- **Arguments**: `record: Any`

- **Returns**: `ResultBlocks`

A share against a reference, from its record: one sentence for a share counted in the dataset and for one of
numbers typed, so that the two read alike. The share, its bounds and its reference take the decimals that tell
a share from 0% and from 100% (``utils.numbers.share_decimals``).

### def `_rates_block` (report_tables.py)

- **Arguments**: `record: Any`

- **Returns**: `ResultBlocks`

One rate, or two and their ratio, from their record: the rates per the multiplier and the unit the record
holds, the ratio with the one bound it has when the reference group has no event, and the intervals' methods.

### def `_standardised_block` (report_tables.py)

- **Arguments**: `record: Any`

- **Returns**: `ResultBlocks`

Observed against expected, from its record: a mortality or an incidence ratio by what the record says the
events are, the test named by its rule (R's ``poisson.test`` computes its p-value another way).

### def `record_blocks` (report_tables.py)

- **Arguments**: `record: Any`

- **Returns**: `ResultBlocks`

The report blocks of a result from its record (``biostats.plan.ResultRecord``), for the kinds of
``RECORD_BLOCKS``.

### def `result_title` (report_tables.py)

- **Arguments**: `key: str, value: Any, title: str`

- **Returns**: `str`

The title of a result of the dataset in the dossier's list and in the Word file: its kind's ``title``, and for
the accuracy of a test the form of its index test with it ("Diagnostic accuracy of a score", "... of a yes/no
test"). A score and a yes/no test of the same columns are two items of the dossier, and read as one under one
title; a table typed is named as the yes/no test it is ("... of a yes/no test (numbers typed)").

### def `calculation_blocks` (report_tables.py)

- **Arguments**: `spec: Any, result: Any, record: Any`

- **Returns**: `ResultBlocks`

The report blocks of a calculation from numbers typed, computed again from its spec: from its record for a
share, rates and a standardised ratio, which the dossier writes as typed.

A 2x2 table typed is counted as people's, under the rule of a table of the dataset: with fewer than the
dossier's threshold on a side of the reference standard, neither the table nor a measure is written. Nor are
they when the table holds the four counts, in any order, of a table the dossier does not write (``held``: the
sorted counts of each, an accuracy result of the dataset or another table typed): the plain copy of what is
held back. A block that holds its table back says so (``held_numbers``), and the line of the numbers typed is
not written either.

For the full dossier only: the table is written from its result, through the accuracy block of the dataset's
results. A document written from disclosed records (the package's sharing mode) must not call this: the kind
stays out of ``RECORD_BLOCKS``, so that ``record_blocks`` refuses it, until the accuracy block reads records.

### def `result_blocks` (report_tables.py)

- **Arguments**: `value: Any`

- **Returns**: `ResultBlocks`

The report blocks of one stored result (unknown types give a short text).

---

## schemas.py

_Identity and Access Management (IAM) Schemas and Data Models.

Defines strict Pydantic models for user profiles, credentials, authentication
results, and IAM provider configurations._

**Imports**:
`enum.Enum`, `typing.Any`, `pydantic.BaseModel`, `pydantic.Field`

### class `IAMProviderType` (schemas.py)

Supported IAM provider backends.

### class `UserRole` (schemas.py)

Clinical user authorization roles.

### class `UserProfile` (schemas.py)

Structured representation of a registered platform user.

### class `UserCredentials` (schemas.py)

User authentication credentials for sign-in.

### class `AuthResult` (schemas.py)

Result of an authentication or verification attempt.

### class `IAMConfig` (schemas.py)

Configuration specification for the IAM subsystem.

---

## schemas.py

_RAG Provider and Model Configuration Schemas.

Defines strongly-typed Pydantic schemas for LLM and Embedding provider settings,
ensuring validation, serialization, and support for multi-provider configurations._

**Imports**:
`enum.Enum`, `typing.Any`, `pydantic.BaseModel`, `pydantic.Field`, `pydantic.field_validator`, `pydantic.model_validator`, `providers.default_models`, `providers.declarations.Ollama`

### class `ProviderType` (schemas.py)

Supported LLM and Embedding providers.

### class `ProviderConfig` (schemas.py)

Configuration specification for a specific LLM and Embedding provider.

Attributes:
    provider: Provider identifier (gemini, ollama, openai, mistral, anthropic, custom).
    model_name: Name of the chat/completion model (e.g., 'gemini-2.5-flash', 'gemini-2.5-pro', 'gemini-3.8-flash', 'llama3.2', 'gpt-4o-mini').
    embedding_model: Name of the embedding model (e.g., 'models/gemini-embedding-2', 'nomic-embed-text').
    api_key: Optional API key for commercial cloud endpoints.
    base_url: Optional custom endpoint URL (crucial for Ollama or local inference servers).
    temperature: Sampling temperature for generation (0.0 to 1.0); not sent to a model that chooses its own.
    timeout_seconds: Request timeout in seconds.
    max_retries: Maximum number of retry attempts upon transient network failures.
    extra_headers: Optional HTTP headers for custom gateways.

**Methods:**

- **_declared_models**(`cls, data: Any`) -> `Any`
  > A provider's configuration without models takes those it declares first (manage.rag.providers.default_models;
  > a custom endpoint, OpenAI's): a Gemini configuration never holds the fields' defaults, Ollama's names.

- **sanitize_base_url**(`cls, v: ComplexType`) -> `ComplexType`
  > Strip trailing slashes for consistent endpoint path appending.

### class `RAGConfig` (schemas.py)

Global configuration for the RAG engine and retrieval pipelines.

Attributes:
    provider_config: Underlying provider configuration.
    documents_dir: Directory path storing source PDF documents.
    chunk_size: Number of characters per text chunk during ingestion.
    chunk_overlap: Character overlap between consecutive chunks.
    top_k: Number of most relevant documents to retrieve per query.
    fetch_k: Candidate pool size for Maximum Marginal Relevance (MMR) retrieval.
    search_type: Retrieval strategy ('mmr' or 'similarity').
    adherence_score: Degree of adherence to document context (0.0=creative, 1.0=strict).

---

## selection.py

_Choosing and opening a vector database for the user's machine and needs.

- :class:`VectorStoreSettings` reads the server defaults (``CMP_VECTOR_STORE``, ``CMP_QDRANT_URL``,
  ``CMP_QDRANT_API_KEY``); the Settings page lets each user override the engine for the session.

- :func:`probe_machine` measures CPU cores, memory and free disk without extra dependencies.

- :func:`recommend` turns the machine, the size of the document library and the presence of a
  Qdrant server into a recommendation with its reasons and warnings (pure, unit-tested).

- :func:`select_engine` chooses the engine: the session's choice, the saved preference, the server's setting, then
  the recommendation (through the registry, :data:`manage.vectorstores.VECTOR_STORES`).

- :func:`open_index` opens the selected engine in the user's workspace._

**Imports**:
`__future__.annotations`, `ctypes`, `os`, `platform`, `shutil`, `sys`, `dataclasses.dataclass`, `dataclasses.field`, `pathlib.Path`, `core.registry.AUTO`, `core.registry.Selection`, `manage.vectorstores.VECTOR_STORES`, `utils.settings.Settings`, `utils.settings.SettingsError`, `utils.settings.get_settings`, `utils.settings.qdrant_address`, `base.BaseVectorIndex`, `base.VectorEngine`, `base.VectorStoreError`, `lancedb_index.ANN_THRESHOLD`

### class `VectorStoreSettings` (selection.py)

No description available.

**Methods:**

- **from_env**(`cls, settings: ComplexType`) -> `VectorStoreSettings`
  > The vector store's settings (utils.settings; the current ones by default).

- **server_for**(`self, asked: ComplexType`) -> `ComplexType`
  > The Qdrant server to use: the address asked for, None for embedded (an empty one), or the server's
  > (CMP_QDRANT_URL) when none is asked for.

- **key_for**(`self, url: ComplexType`) -> `ComplexType`
  > The server's API key (CMP_QDRANT_API_KEY), for its own address (CMP_QDRANT_URL) only, however it is written:
  > it is never sent to an address an administrator added.

### class `MachineProfile` (selection.py)

No description available.

### class `Recommendation` (selection.py)

No description available.

### def `_same_address` (selection.py)

- **Arguments**: `first: str, second: str, api_key: ComplexType`

- **Returns**: `bool`

One server, written two ways: as offered in Settings (utils.settings.qdrant_address, each read as the client
reads it with the server's key), else as written.

### def `_memory_bytes` (selection.py)

- **Arguments**: ``

- **Returns**: `tuple[ComplexType]`

Total and available physical memory, without psutil.

### def `probe_machine` (selection.py)

- **Arguments**: `storage: ComplexType`

- **Returns**: `MachineProfile`

No description available.

### def `estimate_chunks` (selection.py)

- **Arguments**: `pdf_sizes: list[int]`

- **Returns**: `int`

Rough number of chunks a set of PDFs will produce (from their file sizes).

### def `estimate_index_mb` (selection.py)

- **Arguments**: `chunks: int, dim: int`

- **Returns**: `float`

Approximate size of an index: float32 vectors plus text and metadata.

### def `recommend` (selection.py)

- **Arguments**: `machine: MachineProfile`

- **Returns**: `Recommendation`

The engine that suits this machine and library best, with the reasons.

### def `qdrant_embedded_warnings` (selection.py)

- **Arguments**: `machine: MachineProfile`

- **Returns**: `list[str]`

Why embedded Qdrant may not suit this library or machine.

### def `select_engine` (selection.py)

- **Arguments**: ``

- **Returns**: `Selection`

The engine to use: the session's choice, then the saved preference, then the server's setting, then the engine
recommended for this machine (with its reasons), then the family's order. A choice that cannot run here falls
through, and the selection says why.

### def `open_index` (selection.py)

- **Arguments**: `engine: str`

- **Returns**: `BaseVectorIndex`

Open the engine's index in ``base_dir/<engine>`` (on a server when the engine has one and a URL is given).

---

## serve.py

_A worker's loop: the jobs of :mod:`manage.workers.wire`, computed one at a time with the same evaluator as the server
(:func:`manage.workers.wire.compute_job`). A worker imports ``core.expressions`` only, never ``enrich``, the AI packages
or Streamlit._

**Imports**:
`__future__.annotations`, `gc`, `os`, `pickle`, `sys`, `typing.IO`, `manage.workers.limits.cpu_deadline`, `manage.workers.wire.compute_job`, `manage.workers.wire.pack`, `manage.workers.wire.read_exactly`, `manage.workers.wire.read_length`, `manage.workers.wire.write_message`

### def `main` (serve.py)

- **Arguments**: `seconds: float`

- **Returns**: `None`

The worker's loop: one job at a time, read from its input, computed, answered, until its input closes (the pool
closed it, or the server ended). Its standard output is moved aside first, so that a library that prints cannot
break the channel: the answers go to the handle saved before. Before each job its CPU time is limited (POSIX);
after a large one it gives its memory back (the collector, and pyarrow's pool).

### def `_serve` (serve.py)

- **Arguments**: `channel: IO[bytes], seconds: float`

- **Returns**: `None`

The jobs, one at a time, until the worker's input closes.

---

## server_addresses.py

_The addresses of the servers a user may choose in Settings, by kind (``OLLAMA_ADDRESSES``, the Ollama services;
``QDRANT_ADDRESSES``, the Qdrant servers): the
deployment's and those an administrator added in Settings, kept for the whole server in
``<DATA_ROOT>/server/<kind>_addresses.json``.

A user chooses among them and never types one: the server then sends no request to an address someone wrote, which on
a shared server could reach a machine of its network (CodeQL ``py/full-ssrf``). An administrator adds and removes
addresses; the deployment's are changed in the deployment. Every address follows
:func:`utils.settings.server_address` (http or https, ASCII, a host, no user name or password, no query), and a request
goes only to an address :meth:`AddressList.offered` holds (an engine checks it again before it starts, and stops when
its address is removed).

Each file holds the addresses added, the account that added each one and when, and its optional name (free text every
user sees: no "@" nor "://", and no two alike); it is read whole and written whole,
atomically, under a lock. A missing, unreadable or oversized file, or an entry that is not an address, adds nothing:
the deployment's addresses are still offered. Who added, renamed or removed an address is logged too (never a name's
text), since the file forgets an address once removed. The file outlives a deleted account: it is one of the server's stores of account names.

The module also says where any address is: on this machine (:func:`on_this_machine`), on the private network, or anywhere
(:func:`outside_private_network`). It loads no AI package, so the sign-in and the command line may ask it._

**Imports**:
`__future__.annotations`, `ipaddress`, `json`, `logging`, `socket`, `collections.abc.Callable`, `dataclasses.asdict`, `dataclasses.dataclass`, `dataclasses.replace`, `datetime.UTC`, `datetime.datetime`, `pathlib.Path`, `urllib.parse.urlparse`, `core.workspace.UserScope`, `core.workspace.data_root`, `core.workspace.path_lock`, `core.workspace.write_atomic`, `utils.logging_config.single_line`, `utils.settings.get_settings`, `utils.settings.server_address`

### class `NotAllowed` (server_addresses.py)

Only an administrator changes a list.

### class `Added` (server_addresses.py)

An address an administrator added: the address as offered, the account that added it, when (UTC), and the
short name it may be given ("GPU server, Biostatistics").

### class `AddressList` (server_addresses.py)

The addresses offered for one kind of server: the deployment's (``deployment_addresses``), then those added.

**Methods:**

- **path**(`self`) -> `Path`
  > No description available.

- **deployment**(`self`) -> `list[str]`
  > The deployment's addresses, each once, in their order.

- **added**(`self`) -> `list[Added]`
  > The addresses administrators added, in the order they were added; none when the file is missing or cannot
  > be read (logged without its content).

- **unreadable**(`self`) -> `bool`
  > Whether the file exists and cannot be read as a list: Settings says so, and nothing is added until it is
  > repaired or removed (an Add would otherwise write a list holding that address alone).

- **_read**(`self`) -> `tuple[ComplexType]`
  > The addresses added, and whether the file could be read (a missing file holds none, and can).

- **listed**(`self`) -> `list[str]`
  > Every address offered, each once: the deployment's first, then those administrators added.

- **names**(`self`) -> `dict[ComplexType]`
  > The names administrators gave the addresses they added, by address.

- **offered**(`self, address: ComplexType`) -> `bool`
  > Whether ``address`` (as offered, or written otherwise) is one of the addresses offered now.

- **add**(`self, address: str`) -> `str`
  > Add ``address`` to the addresses offered, for every user of the server, with an optional short ``name``;
  > returns it as offered. An address already added is not added twice: a name given then becomes its name (one
  > the deployment sets takes none, and keeps none). ``account`` is the administrator's sign-in name (``by``'s
  > folder name otherwise). Raises NotAllowed when ``by`` is not an administrator, and ValueError, whose message
  > never holds the address, when it is not an address, the list is full, or the name may not be one
  > (``_checked_name``).

- **rename**(`self, address: str, name: ComplexType`) -> `bool`
  > Give an address an administrator added a new ``name``, for every user ("" removes its name); False when the
  > list holds no such address (one the deployment sets takes no name). Raises NotAllowed when ``by`` is not an
  > administrator, and ValueError when the name may not be one (``_checked_name``) or the list cannot be read.

- **_log_rename**(`self, who: str, address: str`) -> `None`
  > No description available.

- **remove**(`self, address: str`) -> `bool`
  > Remove an address an administrator added; False when the list holds no such address (one the deployment
  > sets is changed in the deployment). Raises NotAllowed when ``by`` is not an administrator.

- **_write**(`self, items: list[Added]`) -> `None`
  > No description available.

### def `address_name` (server_addresses.py)

- **Arguments**: `value: ComplexType`

- **Returns**: `str`

A name for an address, on one line: its white space collapsed, its invisible and blank characters dropped, at
most ``NAME_MAX_LENGTH`` characters (it is shown as text, never as a format); "" when no letter or digit is
left.

### def `_names_a_place` (server_addresses.py)

- **Arguments**: `name: str`

- **Returns**: `bool`

A name that reads as another address ("://"), or names a person's e-mail ("@"): every user sees it.

### def `_shown_name` (server_addresses.py)

- **Arguments**: `value: object`

- **Returns**: `str`

A name read back from the file: cleaned again, and dropped when it reads as an address or a person's e-mail.

### def `_checked_name` (server_addresses.py)

- **Arguments**: `name: ComplexType, items: list[Added], address: str`

- **Returns**: `str`

``name`` as an address takes it ("" for none). ValueError when it reads as another address or names a person,
or when another address of the list already has it (whatever its case): a user tells the addresses apart by it.

### def `_ollama_deployment` (server_addresses.py)

- **Arguments**: ``

- **Returns**: `list[str]`

No description available.

### def `_qdrant_deployment` (server_addresses.py)

- **Arguments**: ``

- **Returns**: `list[str]`

No description available.

### def `host_of` (server_addresses.py)

- **Arguments**: `url: ComplexType`

- **Returns**: `str`

The host of a service address ("" when there is none), as an HTTP client reads it: a backslash counts as a
slash, so a name and an "@" before it cannot hide the host the client connects to.

### def `_numeric_address` (server_addresses.py)

- **Arguments**: `host: str`

- **Returns**: `ComplexType`

The address a numeric host stands for, as the system's resolver reads it without a lookup (134744072 and
0x08.0x08.0x08.0x08 are 8.8.8.8), or None for a name.

### def `on_this_machine` (server_addresses.py)

- **Arguments**: `url: ComplexType`

- **Returns**: `bool`

No description available.

### def `outside_private_network` (server_addresses.py)

- **Arguments**: `url: ComplexType`

- **Returns**: `bool`

Whether an address may be anywhere: neither this machine nor a private network (the private and link-local
address ranges, a single-label name such as a Docker service, a .local, .lan or .internal name). Data sent
there may leave the user's organisation.

### def `straight_to` (server_addresses.py)

- **Arguments**: `url: ComplexType`

- **Returns**: `ComplexType`

How an HTTP client reaches the server at an address (httpx's ``mounts``; the sign-in reads its schemes). On this
machine or the private network: straight, whatever proxy the environment names (HTTP_PROXY, HTTPS_PROXY,
ALL_PROXY). The Data sharing card then says that the server alone receives the prompts and the documents, or that
they stay on this one, and asks no confirmation: a proxy would receive them too. Elsewhere: as the deployment says
(None).

---

## services.py

_The services of the application, built in one place (M5b step 5, the composition root).

- :class:`Shared`, one per server process, holds nothing of a user's: the settings, the identity provider, the graph
  renderers and the multiple-imputation worker budget, each read from its process-wide instance at each access (a
  test that installs another finds it; a copy kept here would be stale). A command line passes the settings it
  loaded instead.

- :class:`Services`, one per session (a user in a browser tab, or one command-line run): the user's scope, the
  resolver of the files a trace names, and the dataset store, the trace and the study definitions, built on first use
  with that scope, so that a command line that saves nothing creates no folder.

The module is headless (rule R5): it reaches neither Streamlit nor the AI packages. The session builds the AI engine
(``ui.services.ai_engine``), which needs them, and ``main.py`` checks the connector settings._

**Imports**:
`__future__.annotations`, `dataclasses.dataclass`, `functools.cached_property`, `typing.TYPE_CHECKING`, `core.workspace.UserScope`, `manage.paths.PathResolver`, `utils.settings.Settings`

### class `Shared` (services.py)

One per server process; never a user's data.

**Methods:**

- **settings**(`self`) -> `Settings`
  > No description available.

- **iam**(`self`) -> `IAMManager`
  > No description available.

- **graphs**(`self`) -> `GraphRendererManager`
  > No description available.

- **mi_workers**(`self`) -> `WorkerBudget`
  > No description available.

### class `Services` (services.py)

One session's services. ``scope`` is the signed-in user's workspace; None for no user (tests, scripts, the command
line), whose stores use the shared folders. Never passed to a worker process: the budget holds a lock.

**Methods:**

- **datasets**(`self`) -> `DBManager`
  > The dataset store (saved versions and statistics), in the user's workspace.

- **trace**(`self`) -> `TransformationManager`
  > The session's trace, in the user's workspace.

- **protocols**(`self`) -> `ProtocolStore`
  > The study definitions, in the user's workspace. There is no shared folder of them: without a user (a test, a
  > command line) this raises ValueError, and the caller builds a store on a folder of its own.

### def `build_shared` (services.py)

- **Arguments**: `settings: ComplexType`

- **Returns**: `Shared`

The process's shared services. Builds nothing: each one is built on its first use, as before. ``settings``: those
a command line loaded (``utils.settings.load_settings``); without them, the process's current ones.

### def `build_services` (services.py)

- **Arguments**: `shared: Shared, scope: ComplexType, paths: PathResolver`

- **Returns**: `Services`

One session's services. ``datasets`` and ``trace`` are stores the session already holds for the same user, kept
rather than built again: a session that outlives a code change keeps its trace.

### def `same_user` (services.py)

- **Arguments**: `first: ComplexType, second: ComplexType`

- **Returns**: `bool`

Whether two scopes are the same user's workspace: compared by folder, which survives a reload of
``core.workspace`` (a reloaded class makes two equal scopes unequal) and a change of role.

### def `_folder` (services.py)

- **Arguments**: `scope: ComplexType`

- **Returns**: `ComplexType`

No description available.

---

## setup_token.py

_First-run administrator (follow-up programme M4).

A fresh installation (a new Docker container) has no administrator. When no bootstrap password is configured
(``CMP_ADMIN_PASSWORD`` / ``CMP_ADMIN_PASSWORD_FILE``), the server issues a one-time setup token and writes it to
its log; the login page then offers to create the first administrator with it. Whoever can read the server log
operates the server, which is the trust this relies on (as Jupyter's token does).

Only a SHA-256 hash of the token is stored, in the data root. The token is valid until it is used, until an
administrator exists, or until a new one is asked for (``python manage_users.py setup-token``); a restart without
an administrator keeps it. A bootstrap password that is set and cannot be used issues no token: the start stops
(``IAMManager.ensure_bootstrap_admin``)._

**Imports**:
`__future__.annotations`, `contextlib`, `hashlib`, `hmac`, `json`, `os`, `secrets`, `datetime.UTC`, `datetime.datetime`, `pathlib.Path`

### def `_path` (setup_token.py)

- **Arguments**: `directory: ComplexType`

- **Returns**: `Path`

No description available.

### def `_digest` (setup_token.py)

- **Arguments**: `token: str`

- **Returns**: `str`

No description available.

### def `issue` (setup_token.py)

- **Arguments**: `directory: ComplexType`

- **Returns**: `str`

A new token (the previous one, if any, stops working); only its hash is written.

### def `pending` (setup_token.py)

- **Arguments**: `directory: ComplexType`

- **Returns**: `bool`

No description available.

### def `check` (setup_token.py)

- **Arguments**: `directory: ComplexType, token: str`

- **Returns**: `bool`

True when ``token`` is the current setup token (constant-time comparison).

### def `clear` (setup_token.py)

- **Arguments**: `directory: ComplexType`

- **Returns**: `None`

No description available.

---

## snapshots.py

_The snapshots of the Enrich draft (M5b).

Each change prepared on the Enrich page writes a copy of the table to the snapshots folder of the workspace
(``traces/snapshots``) before it joins the draft. Applying the draft writes the snapshot's path into the trace: the
replay uses it for a step it cannot recompute, and Reproduce loads it in its fast mode. A change that never reaches
the trace left its copy behind: a draft discarded, redone on newer data or dropped when another dataset is loaded,
and a change that changed nothing. :func:`delete_unreferenced` deletes those copies.

A file is deleted only when it is a ``.parquet`` file directly in the snapshots folder and no trace of the workspace
names it. The replay also finds a file by its name alone (:class:`manage.paths.PathResolver`), so a trace that names a
file of the same name in any folder keeps it. When a trace cannot be read, nothing is deleted._

**Imports**:
`__future__.annotations`, `contextlib`, `json`, `logging`, `os`, `uuid`, `collections.abc.Iterable`, `collections.abc.Iterator`, `collections.abc.Mapping`, `datetime.datetime`, `pathlib.Path`, `typing.Any`, `pandas`, `core.workspace.UserScope`, `core.workspace.resolve_within`, `utils.data_paths.get_data_root`, `utils.data_paths.get_traces_dir`, `utils.logging_config.exception_kind`, `utils.logging_config.single_line`

### def `folders` (snapshots.py)

- **Arguments**: `scope: ComplexType`

- **Returns**: `tuple[ComplexType]`

The folder that recorded paths are relative to, the traces folder and the snapshots folder of ``scope``; outside
a session, those of the data folder (as ``AppState.recorded_path`` and the Enrich page use them).

### def `_name` (snapshots.py)

- **Arguments**: `value: str`

- **Returns**: `str`

The file name of a recorded path, whatever its separators (a trace recorded on Windows keeps backslashes).

### def `_parquet_names` (snapshots.py)

- **Arguments**: `value: Any`

- **Returns**: `Iterator[str]`

The names of the .parquet files mentioned anywhere in a trace.

### def `referenced` (snapshots.py)

- **Arguments**: `traces: Path, steps: Iterable[Mapping[ComplexType]]`

- **Returns**: `ComplexType`

The names (case-folded) of the .parquet files named by the traces saved in ``traces`` and by ``steps`` (the
session's own trace); ``None`` when a trace cannot be read.

### def `snapshot_file` (snapshots.py)

- **Arguments**: `value: ComplexType, root: Path, snapshots: Path`

- **Returns**: `ComplexType`

The file a recorded path names when it is a .parquet file directly in ``snapshots``, otherwise ``None``.

### def `save` (snapshots.py)

- **Arguments**: `frame: pd.DataFrame, step_name: str, folder: Path`

- **Returns**: `ComplexType`

Write a copy of ``frame`` to ``folder`` (a snapshots folder, :func:`folders`) for a change of the Enrich draft;
returns its path, or ``None`` when it cannot be written (a copy written part-way is removed: it holds data).

### def `delete_unreferenced` (snapshots.py)

- **Arguments**: `paths: Iterable[ComplexType], scope: ComplexType, steps: Iterable[Mapping[ComplexType]]`

- **Returns**: `list[str]`

Delete the snapshots among ``paths`` (recorded paths of changes that will never reach the trace) that no trace
names, ``steps`` included; returns the names deleted. Best effort: a file that cannot be deleted is logged and
kept.

---

## trace_documenter.py

_No module description._

**Imports**:
`json`, `os`, `datetime.datetime`, `docx.Document`, `docx.enum.text.WD_ALIGN_PARAGRAPH`, `docx.shared.Pt`, `docx.shared.RGBColor`, `core.lineage.verify_trace`, `core.population.family_words`, `core.steps.step_title`, `enrich.recode.report_params`, `enrich.transformation_logic.added_columns`, `enrich.transformation_logic.report_params`

### class `TraceDocumenter` (trace_documenter.py)

No description available.

**Methods:**

- **__init__**(`self, trace_source`) -> `None`
  > Initialize with either a dictionary trace or a path to a json trace file.

- **generate_report**(`self`) -> `None`
  > Generates a Word document report of the transformation trace.
  > Returns the BytesIO object of the document.

- **_add_title**(`self, doc`) -> `None`
  > No description available.

- **_add_session_info**(`self, doc`) -> `None`
  > No description available.

- **_add_step**(`self, doc, index, step`) -> `None`
  > No description available.

- **_add_mi_methods**(`self, doc, params`) -> `None`
  > The methods paragraph of a multiple imputation, written from its recorded specification.

- **_render_params**(`self, doc, params, indent`) -> `None`
  > No description available.

- **_add_row**(`self, table, label, value`) -> `None`
  > No description available.

- **_get_readable_function_name**(`self, func_name`) -> `None`
  > No description available.

- **_add_footer**(`self, doc`) -> `None`
  > No description available.

### def `revision_params` (trace_documenter.py)

- **Arguments**: `params: dict`

- **Returns**: `dict`

What the report says of a saved revision of the study definition: its study and number, and the one it
follows; never its fingerprints, which stay in the trace (a document names a revision by its number).

---

## transformation_manager.py

_No module description._

**Imports**:
`contextlib`, `json`, `logging`, `os`, `datetime.datetime`, `typing.Any`, `pandas`, `core.lineage.TRACE_SCHEMA`, `core.lineage.genesis_hash`, `core.lineage.seal_step`, `core.lineage.verify_trace`, `core.steps.STEPS`, `core.workspace.UserScope`, `utils.data_paths.get_traces_dir`, `utils.settings.get_settings`

### class `TransformationManager` (transformation_manager.py)

No description available.

**Methods:**

- **__init__**(`self, trace_dir: ComplexType, scope: ComplexType`) -> `None`
  > Initialize the TransformationManager.
  >
  >
  > **Parameters**:
  >
  > trace_dir : str, optional
  >      Directory where transformation traces will be stored.
  >      Defaults to the traces folder of ``scope``, else DATA_ROOT/traces via data_paths utility.
  > scope : UserScope, optional
  >      The user's workspace, passed by the session's services (manage.services); None outside a
  >      session.

- **initialize_session**(`self, dataset_name: str`) -> `None`
  > Initializes a new session trace (``parent`` links it to the trace of a saved version it starts from).

- **get_trace_path**(`self`) -> `ComplexType`
  > Generates the trace file path based on the session ID.

- **add_step**(`self, function_name, params, description, output_dataset_path, stats_cat_path, stats_num_path, corr_matrix_path`) -> `None`
  > Records a transformation step with optional references to intermediate data.
  >
  >
  > **Parameters**:
  >
  > function_name : str
  >     Name of the function/transformation applied.
  > params : dict
  >      Dictionary of parameters used in the transformation.
  > description : str
  >      Human-readable description of the step.
  > output_dataset_path : str, optional
  >      Path to the output dataset (snapshot).
  > stats_cat_path : str, optional
  >      Path to categorical statistics file.
  > stats_num_path : str, optional
  >      Path to numerical statistics file.
  > corr_matrix_path : str, optional
  >      Path to correlation matrix file.
  > data : dict, optional
  >      What the step did to the table (rows/columns in and out, fingerprints): core.lineage.Change.
  > population : dict, optional
  >      The analysis population the step used (criteria, counts, rows kept).
  > replayable : bool, optional
  >      False when the replay engine cannot redo the step.
  > recorded_at : str, optional
  >      When the change was made, if it was applied later (an Enrich draft); the step then also records
  >      ``applied_at``.

- **_make_serializable**(`self, obj`) -> `None`
  > Recursively converts objects to JSON-serializable formats.

- **get_trace**(`self`) -> `None`
  > Returns the current transformation trace.

- **verify**(`self`) -> `None`
  > Integrity of the hash chain (core.lineage.TraceVerification).

- **save_trace**(`self, filepath`) -> `None`
  > Saves the trace to a JSON file (UTF-8, atomic replace).
  >
  > A relative ``filepath`` is reduced to its file name and placed in ``trace_dir``, so a trace never
  > lands outside the user's workspace (for example in the process working directory).

- **load_trace**(`self, filepath`) -> `None`
  > Loads a trace from a JSON file.

- **get_available_datasets_from_traces**(`self`) -> `None`
  > Scans all trace files in the trace directory (the workspace's) and returns a list of available datasets.
  > Each entry contains: session_id, timestamp, step_description, file_path.

---

## wire.py

_What a worker that computes an expression is sent, and what it gives back.

- **A message** is a pickle (protocol 5) after its length in 8 bytes.

- **A job:** the tree, the table cut to the columns the expression reads (whole when it reads the table in another
  way), the policy as its fields (never its class: see :func:`policy_values`), the values among the expression's
  names, and the helpers by their names: a callable that is not a registered helper
  (:data:`core.expressions.runner.HELPERS`) cannot be sent.

- **An answer:** the value, or the expression's error, with the warnings it raised. It is read by a reader that knows
  the names values and errors need and nothing else (an answer that names ``os.system`` is refused), its size capped
  before it is read: code that got past the evaluator in a worker cannot run in the server through its answer.

:func:`round_trip` passes a job and its answer through the wire in memory, without a process: the test suite computes
every expression through it, so that what a worker computes is shown to be what this process computes._

**Imports**:
`__future__.annotations`, `ast`, `dataclasses`, `logging`, `pickle`, `re`, `struct`, `sys`, `warnings`, `collections.abc.Mapping`, `typing.IO`, `typing.Any`, `numpy`, `pandas`, `core.expressions.errors.ExpressionError`, `core.expressions.errors.ExpressionStopped`, `core.expressions.errors.WorkerUnavailable`, `core.expressions.runner.HELPERS`, `core.expressions.runner.columns_read`, `core.expressions.safe_eval.ExpressionPolicy`, `core.expressions.safe_eval.compute_here`

### class `_Refused` (wire.py)

No description available.

### class `_AnswerReader` (wire.py)

Reads an answer, knowing the names its values and errors need and nothing else.

**Methods:**

- **find_class**(`self, module: str, name: str`) -> `Any`
  > No description available.

### def `pack` (wire.py)

- **Arguments**: `obj: Any`

- **Returns**: `bytes`

No description available.

### def `write_message` (wire.py)

- **Arguments**: `stream: IO[bytes], payload: bytes`

- **Returns**: `None`

No description available.

### def `read_length` (wire.py)

- **Arguments**: `stream: IO[bytes]`

- **Returns**: `int`

No description available.

### def `read_exactly` (wire.py)

- **Arguments**: `stream: IO[bytes], size: int`

- **Returns**: `bytes`

No description available.

### def `policy_values` (wire.py)

- **Arguments**: `policy: Any`

- **Returns**: `dict[ComplexType]`

A policy as its fields by name, which is how a job holds it. A policy object is pickled by the name of its
class, and refused when the module no longer names that very class: the case of a session that holds a policy
made before the application's code was loaded again under it (a source file changed while the server ran).
Its fields are sets, numbers and Python's own functions, which are sent whatever code made them.

### def `policy_of` (wire.py)

- **Arguments**: `values: Mapping[ComplexType]`

- **Returns**: `ExpressionPolicy`

The policy of this process from the fields a job holds (:func:`policy_values`). The names must be this
process's own, no more and no fewer: a worker started after the code changed on disk can know a field the server
does not, would fill it with its own default, and would compute under other rules than the server's. Such a job
is refused, with what ends the difference; so is one that holds a policy object in the place of its fields,
as a server sends that runs the code from before the fields were sent.

### def `job_for` (wire.py)

- **Arguments**: `tree: ast.Expression, df: ComplexType`

- **Returns**: `dict[ComplexType]`

The job of an expression: its table cut to the columns it reads (the index kept, so the rows it counts and its
result's labels are the same), its values, and its helpers by name.

### def `rows_of` (wire.py)

- **Arguments**: `job: Mapping[ComplexType]`

- **Returns**: `int`

No description available.

### def `compute_job` (wire.py)

- **Arguments**: `job: Mapping[ComplexType]`

- **Returns**: `dict[ComplexType]`

The answer to a job, computed with the same evaluator as the server: the value and the warnings raised on the
way, or the expression's error (whole when it can travel, else its message). A MemoryError is the memory limit,
the answer ``stopped``.

### def `_portable` (wire.py)

- **Arguments**: `exc: Exception`

- **Returns**: `Any`

The error itself when it can be sent and read back; its message otherwise (read as the expression's own
error, :class:`core.expressions.errors.ExpressionError`).

### def `answer_limit` (wire.py)

- **Arguments**: `sent: int, rows: int`

- **Returns**: `int`

The largest answer read for a job of ``sent`` bytes over ``rows`` rows.

### def `_refused` (wire.py)

- **Arguments**: `written: str`

- **Returns**: `_Refused`

What was refused, for the log: a name a worker could fill with anything is not written.

### def `_read_by_name` (wire.py)

- **Arguments**: `owner: Any, attribute: Any`

- **Returns**: `Any`

getattr, as an answer may use it: only the attributes of :data:`READ_BY_NAME`.

### def `read_answer` (wire.py)

- **Arguments**: `payload: bytes`

- **Returns**: `dict[ComplexType]`

An answer, read with the restricted reader. One that names anything else, or cannot be read, means the worker
cannot be trusted: :class:`WorkerUnavailable`, the name refused in the log (a name, never data).

### def `value_of` (wire.py)

- **Arguments**: `answer: Mapping[ComplexType]`

- **Returns**: `Any`

The value of an answer, its warnings raised again here (the caller's filters apply), or its error raised.

### def `stopped` (wire.py)

- **Arguments**: `reason: str, limit: ComplexType`

- **Returns**: `ExpressionStopped`

The sentence a page shows when a worker stopped an expression at one of its limits; ``again``: the same job,
stopped earlier, refused now without being computed; ``whole``: the job held the whole table (``input``).

### def `round_trip` (wire.py)

- **Arguments**: `tree: ast.Expression, df: ComplexType`

- **Returns**: `Any`

A runner that passes the job and its answer through the wire in memory, as a worker would: the job pickled and
read back, computed by :func:`compute_job`, the answer pickled and read by the restricted reader under its cap. No
process: the test suite computes every expression through it.

---
