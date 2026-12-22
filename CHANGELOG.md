# Changelog

All notable changes to CohortStudio (named Cohort Monitoring Package until 2.3) are documented here.

---

## [Unreleased]

### A Qdrant server: what a start replaces there is deleted, or stays named

- **What was so.** On a Qdrant server, a start that rebuilt your index made the new collection, then deleted the
  earlier one. When that delete failed (the server did not answer in time, say), the start failed, and the next
  one deleted the new collection, which was empty: the earlier one stayed on the server with the passages of its
  documents, and no page named it (2.4.0 and 2.4.1, the first versions with Qdrant).
- **Now** a start deletes the earlier collection first, while your workspace still names it. One that cannot
  delete it fails, and the next start with that server tries again.
- The file of your workspace that names the collection in use is written in one step. Left empty by a power cut,
  it made the next rebuild forget the collection, which stayed on the server.
- **After an upgrade from 2.4.0 or 2.4.1.** These versions kept one description of an index and one name of a
  collection for every server and for the embedded index. A start of theirs that stopped half-way on a server
  left a collection there that only that name pointed to, and the upgrade dropped the name. The Vector database
  card now names such a collection, and an index whose server's address was typed without `https://` or `http://`,
  with how much it holds and since when. A start that builds your index on the server that holds one of them,
  without reusing an index, deletes it. That start looks for it in the server's own list of collections: its name
  holds your account's, and a server that does not hold it is not told it.
- **What no file names.** Those versions also lost the name of a collection for good: on a server that you left for
  another place after a whole build; when a start stopped half-way on a server before they built your index
  elsewhere; when they could not delete it. Where a Qdrant server is chosen, or your workspace knows one, the card
  gives the beginning of the names they used for your account, so that whoever runs the server can find these
  collections and delete them (see "Your index is rebuilt once", below). Where the deployment has a Qdrant server
  (`CMP_QDRANT_URL`), these versions used it even when you had emptied the address.
- **The embedded Qdrant, in your workspace.** A rebuild now removes the files of the earlier index before it makes
  the new one. On Windows they stayed in your workspace, on the machine that runs CohortStudio, with the passages
  of documents you had removed since; your next **Initialise / reindex** with that engine removes those that are
  left. A file that another program has open at that moment goes with the next start that finds it closed.
- An embedded index whose files a power cut had damaged could not be built again: each start failed, with a sentence
  about an address and a port. Such files now count as no index, and the start builds it.
- For developers: on a server, `QdrantIndex.reset` deletes the earlier collection, writes the new one's name, then
  makes it; embedded, it removes the files of every collection first. Without a pointer, `active_collection` is
  the collection the manifest names, never a name worked out from the account's.
  `unplaced_collections(directory)` gives the server collections that no server's folder can hold, each with its
  address where one is known, and `unplaced_folder(directory, name)` the folder that keeps one.
  `QdrantIndex` takes no `collection` any more, and `user_collection` the name an account signs in with.

### AI engine: with Google Gemini, the documents are embedded by the model you chose, and by no other

- **What was wrong, since 2.3.0.** When Google refused the request for a passage (a limit reached, for example), the
  passage was embedded by another Gemini model, and only the server's log said so. The vectors of two models are not
  comparable: a search found such a passage at random, for as long as the index was kept, and the Vector database
  card named the model you had chosen. A question could be embedded so too. With `text-embedding-005`, or
  `text-embedding-004` (offered up to version 2.4.1), which the Gemini API does not serve, every passage was embedded
  by `gemini-embedding-2`.
- **Now** the chosen model embeds, or the start stops after three attempts with Google's own error, such as a limit
  reached: it could name a model that nobody had chosen ("not found") instead. `text-embedding-005` is no longer
  offered: Settings names it under the list, and selects the default in its place.
- **What to do.** Nothing for an index built by version 2.4.1 or earlier: the first **Initialise / reindex** with this
  release builds it again (see "Your index is rebuilt once", below), with the chosen model alone. An index built since
  by a version under development, with another Gemini embedding model than the default, is to be built again by hand:
  turn off **Reuse the existing index** first. Nothing in an index says which passages another model embedded.

### AI engine: each cloud provider is asked at its own address, whatever the server's environment says

- **What was wrong, since 2.3.0 at least.** A provider's library reads in the server's environment which address to ask,
  and Google's which of its services too. With one of these variables set, for another program say, what CohortStudio
  sends to the provider went elsewhere, with the key, and the Data sharing card did not say so:
  - `OPENAI_BASE_URL`, with OpenAI: to the address it holds (up to 2.4.1, only where the `openai` package had been
    installed by hand);
  - `ANTHROPIC_BASE_URL`, with Claude, since 2.4.0: to the address it holds;
  - `GOOGLE_GEMINI_BASE_URL`, with Google Gemini: to the address it holds; the PDF file itself went where that address
    said, to it or to Google;
  - `GOOGLE_GENAI_USE_VERTEXAI` or `GOOGLE_GENAI_USE_ENTERPRISE`, at `true` or `1`, with Google Gemini: to Google Cloud's
    service (Vertex AI), except the PDF file itself, for which Document insight gave an empty graph and no error.
- **Now** CohortStudio names each provider's address, `api.openai.com`, `api.anthropic.com` and
  `generativelanguage.googleapis.com`, as it did Mistral AI's; and for Google, the service and its stable version, `v1`
  (2.3.0 to 2.4.1 asked `v1beta`). None of these variables counts, nor `GOOGLE_GENAI_API_VERSION`.
- **What to do.** Look for them where the server takes its environment: `.env`, the service, the container. The log has a
  line with "connector for provider:" and the provider's name (`openai`, `anthropic`, `gemini`) for each start. That of
  2.3.0 to 2.4.1 shows the two variables of Google's services only when a Google Cloud project or location was set too,
  by the line "The user provided Vertex AI API key will take precedence". If one was set while its provider was used,
  tell whoever answers for data protection: the confirmations did not name that recipient. An address other than the
  provider's own received the provider's key too: have that key replaced. If the variable was set on purpose (a contract
  with Google Cloud, OpenAI's European address, a gateway), the requests now go straight to the provider's own address:
  choose another provider if that is not allowed.

### AI engine: what else the providers' libraries read in the server's environment is no longer followed

- **What was wrong.** These libraries have switches of their own, read in the server's environment. Set for another
  program, one of them went round what CohortStudio says of your data:
  - `ANTHROPIC_LOG`, at `debug` (since 2.4.0): each prompt sent to Claude was written whole in the server's log,
    whatever `CMP_LOG_LEVEL` says;
  - `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE`, at `content` (only in versions under development since 2.4.1): the
    prompt was in the traces, where the server has an OpenTelemetry agent;
  - `GOOGLE_GENAI_CLIENT_MODE`, at `record`, with `GOOGLE_GENAI_REPLAY_ID` (switches of Google's own tests): each request
    to Gemini was printed with its key, and its text kept in a file;
  - `ANTHROPIC_CUSTOM_HEADERS` and `OPENAI_CUSTOM_HEADERS`: the other program's headers, its token among them, went with
    each request, to Mistral AI too, which is asked through OpenAI's library;
  - `LANGCHAIN_HANDLER`, a switch of LangChain's first tracing service: every question failed.
- **Now** none of them counts: CohortStudio switches them off as it starts, and the log names those that were set, never
  their values. `OPENAI_ORG_ID` and `OPENAI_PROJECT_ID` go to OpenAI as before, and no longer to Mistral AI.
- **What to do.** After the update, look in the log for "The AI engine does not follow these variables of the
  environment", which names those of this entry and of the one above (`LANGCHAIN_HANDLER` is named by "Remote tracing of
  the AI prompts switched off"). Neither line is written when `CMP_LOG_LEVEL` is `ERROR`. `OPENAI_LOG` wrote no prompt.
  If one of these is named:
  - `ANTHROPIC_LOG`: look in the logs kept until then for the lines that hold "Request options:", which quote what was
    sent to Claude;
  - `ANTHROPIC_CUSTOM_HEADERS` or `OPENAI_CUSTOM_HEADERS`: have the token it holds replaced, since the provider received
    it;
  - `GOOGLE_GENAI_CLIENT_MODE`: have the Gemini key replaced, which the server's output may hold, and delete the file it
    kept, at the path that `GOOGLE_GENAI_REPLAY_ID` gives.

### AI engine: an Ollama or a Qdrant server of your network is no longer asked through a proxy

- **What was wrong, since 2.3.0 for Ollama and 2.4.0 for a Qdrant server.** On a server with a proxy in its environment
  (`HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY`; on Windows and macOS, in the system's settings too), the requests to an
  Ollama or a Qdrant server went through that proxy, on this machine too, unless `NO_PROXY` held `*`, the address itself,
  its name or the end of its name: a range such as `10.0.0.0/8`, a `*.lan` and the exceptions of Windows' own settings
  did not count. For an address in http, the proxy could read them: the questions, the column summaries, the text of the
  indexed documents and the Qdrant key. The Data sharing card said that they stayed on the server, or named the Ollama or
  Qdrant server alone.
- **Now** a server on this machine or on your network (a private address, a Docker service name, a .local, .lan or
  .internal name) is asked straight. One outside your network, which needs your confirmation, and the cloud providers are
  reached as the deployment says: over https, a proxy learns the address, not what is sent.
- **What to do.** If your server has such a proxy without such an exception, and an engine was started with an Ollama (in
  the log, "connector for provider: ollama") or a Qdrant server at an address in http, tell whoever answers for data
  protection, and ask whoever runs the proxy what it keeps. A start that failed counts too: a proxy that refused to pass
  the request on had received its text. If your Ollama or Qdrant server could be reached only through the proxy, give
  CohortStudio's server a direct route to it: a start now says that it does not answer.

### Sign-in through Better Auth: the passwords no longer go through a proxy

- **What was wrong, since 2.3.0, where the accounts are held by a Better Auth service** (`CMP_IAM_PROVIDER=better_auth`; not
  with local accounts). On a server with a proxy, in its environment or in the settings of Windows or macOS, the requests
  to a service on this machine or on your network went through it, unless one of the proxy's exceptions (`NO_PROXY`, say)
  named the address. In http, as at the default address, the proxy could read each password typed and the service's key
  (`CMP_BETTER_AUTH_API_KEY`).
- **Now** such a service is asked straight, as an Ollama or a Qdrant server is. One elsewhere is reached as the deployment
  says.
- **What to do.** If your server was set so, have the key and the accounts' passwords changed, and tell whoever answers for
  data protection. A sign-in that failed counts too: a proxy that refused to pass the request on had received it.

### Settings: *Creativity (temperature)* is grey with the models that do not use it

- Google's Gemini models since 3.5 Flash, the default among them, ignore the temperature a request carries, and Google
  writes that the next ones may refuse it. The slider moved and changed nothing with them, and nothing said so. It is
  now grey with these models and with Claude's, a line under it says why, and no temperature is sent to them.
  `gemini-2.5-flash-lite`, the Gemma 4 models, and the models of Ollama, OpenAI and Mistral are sent it as before.
- **Answers that can change.** `gemini-3.1-flash-lite`, and any Gemini 3 model before 3.5 Flash, did follow the
  temperature: 0.3 unless you had moved the slider, 0.2 for the graph of Document insight. Google advises leaving it at
  the model's own: none is sent to them either, and their answers may vary more than before. The slider is also grey for
  `gemini-2.5-flash` and `gemini-2.5-pro`: since 1 December, Google answers under these names with newer models.
- For whoever maintains the application: a provider declares the beginnings of the names of its models that take a
  temperature (`temperature_for`), and `takes_temperature(model)` answers its connector and the page.

### Dependency updates: pandas 3.1.2, pypdf 7.2.0, LanceDB 0.42.1 and six others

- Updated in `uv.lock`, as Dependabot proposed: pandas 3.1.2 and pydantic-settings 2.16.4; for the AI engine's
  document library, pypdf 7.2.0, which reads the PDF documents, langchain-text-splitters 1.2.0, which cuts them into
  passages, and lancedb 0.42.1, which indexes them; for the AI connectors, openai 3.65.0, anthropic 2.17.0,
  langchain-core 1.9.1 and httpx 0.29.0. No package joins or leaves the lock, and no licence changes.
- **No index has to be built again.** On 22 pages made for the comparison, the versions before and after read the same
  text and cut it into the same passages, and each version of LanceDB reads and adds to an index the other wrote,
  with the same answers.
- **A damaged PDF of more than 75 MB is no longer read.** When a file's table of objects is broken, pypdf builds it
  again from the whole file; it now refuses to do so above that size, against files made to exhaust a server. The
  document is left out of the index, as any PDF that cannot be read, and the server's log says so.
- **An error that Anthropic answers reads more plainly on the page**: "429 Too many tokens. (path: /v1/messages, type:
  rate_limit_error)", where the whole reply stood as Python writes it. A connection that fails names its address.
- No known vulnerability in these nine (pip-audit, with the databases of PyPI and OSV). Three other locked packages have
  one, with no corrected version yet: `orjson`, `lightgbm` and Pillow.

### AI quality: the last evaluation comes first

- On Admin > AI quality, the table of **Evaluation Details** and its **Detailed View** list the evaluations
  from the last recorded to the oldest. They ran the other way since 2.1.0, so the score just recorded stood
  at the table's end, and the Detailed View, which draws five, left it out once the list held more.
  **Download All Evaluations** keeps the order in which they were recorded.
- A score just recorded is in **Evaluation Details** and in the **Quality Overview** at once. Both were drawn
  before the evaluation ran, so they held it from the next click on only (since 2.1.0).
- The three bars of that table read the score as it is, "6 / 10": a score of 6 out of 10 read "6%".

### AI engine: the renaming suggestions, the variable map and AI quality say when your library was not searched

- **What was so.** Like the AI suggestions (the section "each start forgets the concepts drawn before", below),
  four more requests search your document library before they ask the chat model: **AI Renaming Suggestions
  (RAG)**, the Variable map's **Generate Taxonomy** and **New Taxonomy**, its **Enrich Taxonomy**, and a **Quick
  Evaluation** on Admin > AI quality. When that search failed (the embedding provider or the vector database did
  not answer), the request went on without passages, and what came back was shown with no word of it: the first
  three in every version since 2.0.0, AI quality since 2.1.0, which brought the page. Each now says so, and the
  server's log names the error, by its kind, and by its HTTP status or its words without quoted strings or paths.
  The first three say so too when their search is refused because a start in another tab changed the index, which
  is new in this version (the section "one start of an index at a time", below).
- **AI Renaming Suggestions (RAG)** (Explore > Statistics & correlations, **Columns Renaming**). "Your document
  library was not searched for these suggestions." stands under "AI Suggestions available.", for as long as these
  suggestions are kept. An answer that gives no column another name now reads "No new name was suggested."; it
  read "Suggestions received!" over a list with nothing to apply. The names kept from an earlier request stay as
  they were, with their own line when they have one, and the page says that they are an earlier request's. The
  line also stands under an answer that is no list of names, which is shown as the chat model wrote it.
- **A generated taxonomy** (Knowledge > Variable map). "Your document library was not searched when this taxonomy
  was generated." stands above the tabs for as long as that taxonomy is open. The line is saved with the version,
  by **Save New (vN)** and **Overwrite**, in a small file beside the taxonomy's and the formulas',
  `generation_metadata.json`: **Load** shows it again. **Export JSON** stays the taxonomy alone. A version saved
  by an earlier release has no such file and shows no line, however it was generated.
- **Enrich Taxonomy.** "Your document library was not searched for these suggestions." stands in the sidebar under
  the request's message ("Found N vars & M formulas!" or "No new candidates found."), and in the Overview under
  **Enrichment Proposals** for as long as the proposals are kept. A request that finds nothing while an earlier
  one's proposals are kept says whose they are.
- **The enrichment proposals go with their taxonomy.** They stayed on the page when another taxonomy was generated
  or loaded, and were then offered for merging into a taxonomy they were not drawn for: a new or loaded taxonomy
  now clears them, and the concepts suggested under **Refinement** too; the page says so beside the proposals.
  **Discard All** cleared the proposed variables and left the proposed formulas, so the heading and the formulas
  stayed with no way to discard them (since 2.0.0): it now clears both.
- **The Overview's column "Context" is named "Clinical usage"** and reads "yes" or "no"; it read "Documented" or
  "None" (since 2.3.0). A generated taxonomy's notes on clinical usage are written by the chat model, in a step
  that searches no document. In the CSV downloaded from that table's toolbar, the column's name and its two values
  change the same way: a script that reads it needs the new ones.
- **AI quality: a Quick Evaluation scores nothing when its own search fails.** The page searches your library
  itself, to give the judge its context. When that search failed, the answer was scored against the words "No
  context retrieved", recorded, and counted in the averages of the **Quality Overview**. Now the chat model is
  asked nothing, nothing is scored or recorded, and the page says: "Your document library could not be searched,
  so nothing was scored or recorded. Run the evaluation again; if it fails again, ask a CohortStudio
  administrator: the server's log names the error." The records made before are not changed. To look for them: a
  record of such an evaluation has no `chunks_evaluated` field. A record whose search found no passage, or whose
  judge failed on the context, has none either.
- **AI quality: Run Test Suite.** A test whose search of the library failed read "ERROR" with a score of 0, which
  nothing had given it, and neither the page nor the server's log said why (since 2.1.0). Such a test now has no
  score ("N/A"), the server's log names its error, and a line under the results counts these tests.
- **AI quality: a Quick Evaluation of `suggest_column_renaming`.** The renaming searches the library again by
  itself. When that second search fails, the evaluation is scored as before, with the line under its score and
  `"library_searched": false` in its record, as for `suggest_computed_variables`.
- For developers: the search of the library and its record are in one place, `manage/rag_library.py`
  (`LibrarySearchMixin._library_passages`, with the three sentences the pages show); each request sets
  `library_searched` to None at its start. The simple taxonomy built its search query inside the `try` that
  swallowed the search's errors, so a column name that was not text stopped the search with no word: the query is
  now built first, from the names as text.

### Variable map: a taxonomy opens whole, and the page and the AI engine hold the same one

- **A generation that is stopped changes nothing.** A click, or opening another page, stops a request of the AI
  engine that is still running. The engine opened the new taxonomy from the first of its five steps on: a **New
  Taxonomy** stopped after that step left an unfinished taxonomy in place of the one that was open, as if it were
  the version loaded before, and **Overwrite** wrote it over that version (every version since 2.0.0). A new
  taxonomy now opens once its generation has ended; until then the open one stays, with its formulas and its
  proposals. The page now says, while a generation runs, that a click stops it, and afterwards that it was
  stopped or that the new taxonomy is open.
- **Nor does it change what you open in the meantime.** A stopped request still finishes, on the server, the step
  it was in, while the page already answers you. The formulas of a **New Taxonomy** stopped that way were added to
  those of a version loaded in the meantime, that version's own formulas could be rewritten with other variables,
  and **Overwrite** wrote both to it. The taxonomy of a stopped **Refine Selected Variables** took the place of
  that version, under its name, or of the taxonomy you had merged proposals into (every version since 2.0.0). What
  a stopped generation or refinement finds is now dropped.
- **A Refine that fails changes nothing.** When its answer could be read only in part, the first variables were
  changed on the page under "Refinement failed" (every version since 2.0.0). The open taxonomy now stays as it
  was.
- **A concept added keeps the others.** After **Generate Taxonomy**, the first concept added with **Add to Graph**
  took the place of the whole taxonomy: the map held that one concept, and **Save New (vN)** saved it alone (since
  2.2.0, which brought **Add to Graph**). It now joins the others.
- **A stop and a start of the AI engine keep the open taxonomy.** The engine is stopped by a start that fails
  (since 2.4.1) and, new in this version, when a start in another tab changes its index (below). A taxonomy made
  with **Generate Taxonomy** then left the page; a version loaded in the meantime gave way, at the next start, to
  the taxonomy the engine had held before, and **Overwrite** wrote that one over the version loaded. The open
  taxonomy now stays.
- **A version loaded before the AI engine is started serves the AI suggestions.** Only a running engine received
  the version. With **Use Variable Taxonomy** ticked, the AI suggestions of Enrich went without it and did not
  say so (every version since 2.0.0), and so did the concepts suggested under **Refinement** (since 2.2.0).
- **New Taxonomy starts with no formula.** It kept those of the taxonomy it replaced, and they were saved with the
  new version (since 2.0.0), where the handbook says that a new generation does not start from an earlier
  taxonomy. An answer that holds no variable is now an error and leaves the open taxonomy in place, where it put
  an empty one.
- **Save New (vN)** and **Overwrite** replace each file of a version in one step, the taxonomy's last: a save that
  broke off, on a full disk for example, could leave a file cut short, or a version without its formulas.
- **Overwrite** says which version it replaced ("Overwritten v3!"). It named the file, which is called the same in
  every version (since 2.0.0).
- For developers: `generate_variable_taxonomy` returns `(taxonomy, formulas, error)`, it returned `(taxonomy,
  error)`; neither it nor `refine_variable_taxonomy` sets `RAGManager.variable_taxonomy` any more, and
  `RAGManager.formulas_registry` is gone. The page opens a taxonomy, generated or loaded (`_open_taxonomy` in
  `app_pages/data_insight.py`), in the session and in the engine, running or stopped; an engine built later
  takes the session's (`ui.services.ai_engine`).

### The server's log: an AI provider's error reply and a chat model's reply are no longer written to it

- **A chat request.** When an Ollama server answered a chat request with an error (any status but 200), the
  Ollama connector wrote the server's reply whole into the server's log, after "Ollama HTTP" and the status. A
  reply is the server's own text: as a rule a short message (a model it does not hold), but a server, or a proxy
  in front of it, can repeat in it what it was sent, and a request holds the prompt: passages of your documents,
  and what the feature sends of your data. From 2.4.1, API keys were hidden in that line, as in every line the
  application itself wrote, and nothing else was; in 2.3.0 and 2.4.0, nothing was hidden. The log now gets the
  status alone, with its standard phrase ("Ollama answered HTTP 500 Internal Server Error"). The user who asked
  still reads the server's reply where the answer is shown, without API keys, as since 2.4.1.
- **An embedding request** (the indexing of your documents at a start of the AI engine, and each search of your
  library) holds passages of your documents or the question asked. When the server refused one, the connector's
  error held the server's reply, and each log line that names this error wrote it: whole in 2.3.0, 2.4.0 and
  2.4.1; since "No cell or path in the server's log" (below, not yet released), without what the reply quotes,
  which hides the words of Ollama's own replies (JSON) and nothing of a reply in plain text or of a proxy's page.
  The error now holds the reply in quotes, so that these lines give the status and nothing of the reply
  ("Ollama embedding failed (400)"). A start of the AI engine that fails on it still shows the reply to the user
  who started it, now in quotes, without API keys.
- Both were so in every version that has the Ollama connector: 2.3.0, 2.4.0 and 2.4.1. In a log kept from these
  versions, look for the lines that hold "Ollama HTTP" (a chat request) or "Ollama embedding failed" (an
  embedding request: the same reply, after "Error computing local Ollama embeddings" or "Error computing local
  Ollama query embedding"). A reply over several lines goes on over the lines that follow, up to the next line
  that starts with a date. The Documents chat's "RAG Chat Error" line, and the last line of the traceback under
  it, held the same reply.
- **The other AI providers: OpenAI, Mistral, Google and Anthropic.** Their libraries put the words of an error reply
  (a refused key, a spent credit, a prompt that is too long) into the error they raise, and the log wrote that
  error: whole in 2.3.0, 2.4.0 and 2.4.1 (Claude came with 2.4.0); since "No cell or path in the server's log"
  (below, not yet released), without what it quotes, which hides the words of Google's and Anthropic's own replies
  (JSON), and not OpenAI's, Mistral's or a proxy's page. The log now names such an error by its kind and HTTP status
  ("RateLimitError (HTTP 429 Too Many Requests)"), in every line that writes it and whichever way the library writes
  its text. OpenAI's or Google's short code stands beside the status when it is one of a list written in the
  application ("credit_balance_exhausted", "rate_limit_exceeded"): a 429 is a limit reached or a spent credit.
  Without a code, or with Google's "RESOURCE_EXHAUSTED", its one name for a 429, the provider's console says which.
  For a chat request, the user who asked still reads the provider's words where the answer is shown, without API
  keys, as since 2.4.1.
  An error raised without a reply (a server that cannot be reached), or for a reply that is not HTTP, keeps its own
  words, without what they quote, now the bytes of a reply included.
- In a log kept from 2.3.0 to 2.4.1, look for the lines that hold "OpenAI API Error", "OpenAI embedding error",
  "Could not list OpenAI models", "Mistral API Error", "Mistral embedding error", "Gemini API", "Gemini embedding",
  "Embedding attempt with", "Could not fetch Gemini models list", "Claude API error", "Claude model list
  unavailable" or "RAG Chat Error" (the Documents chat, when the question's embedding failed: the same words, and
  again on the last line of the traceback under it). A reply over several lines goes on over the lines that follow.
  OpenAI's and Mistral's lines exist only where the `openai` package had been installed by hand. Versions 2.0.0 to
  2.2.0, which had Google alone, wrote its words whole on the server's output, after "Gemini API Error (Attempt";
  2.0.0 also after "Failed to embed batch starting at", "Vector Search Error:", "Error processing" and "Error listing
  models:"; 2.2.0 also after "DEBUG: RAG Chat Error:" and in the traceback under it.
- **A chat model's reply that is not JSON, with any provider.** Many AI requests ask the chat model for JSON: the
  suggestions of formulas, concepts and imputations, a proxy, the graph of a document. When a reply could not be
  read as JSON, its first 200 characters were written to the server's log (every version since 2.1.0). A reply can
  repeat what it was sent: passages of your documents, the summary of a column or, in the dialog **Clean a
  variable's values** (below, not yet released), the values themselves. Five of these requests read an Ollama
  server's error reply in the same way, so the log got its start a second time: the graph of a document, the
  imputation formulas, the notation of the suggested formulas, **Find Proxy** and **Find Alternative Formula**. The
  log now gets the reply's length alone ("A chat model's reply could not be read as JSON (412 characters)").
- **A reply that is JSON, with a field of another type than asked**, in **Find Proxy** and **Find Alternative
  Formula**: a list of names where one was asked for. The library that reads it (Pydantic) printed that field's
  words, cut when long, on the server's output beside the log (every version since 2.1.0). It no longer does. The
  log names the field alone, since "No cell or path in the server's log" (below, not yet released).
- In a log kept from 2.1.0 to 2.4.1, look for the lines that hold "Failed to parse JSON:" (the first 200 characters
  of a reply) or "Schema validation failed:" (that field's words, whole), and in the server's output for "Pydantic
  serializer warnings:", whose next lines hold them. Version 2.0.0 wrote the first 200 characters of a reply on the
  server's output, after "JSON Error in formulas:" or "JSON Error in context:". A reply over several lines goes on
  over the lines that follow, here too.
- **At `CMP_LOG_LEVEL=DEBUG`, with Claude.** Anthropic's library then wrote each request whole into the server's log:
  the prompt, with the passages of your documents and what the feature sends of your data (2.4.0, which brought the
  Claude connector, and 2.4.1). At INFO, the default, it wrote none of this. The libraries of Anthropic, OpenAI and
  Google now write their warnings and errors alone, whatever the level, as the HTTP libraries do. In a log kept at
  DEBUG, look for the lines that hold "Request options:".
- For developers: the quality gate that reads the logging calls for an exception's text
  (`tests/test_quality_gates.py`) now reads a reply's words too: the `.text`, `.content`, `.json()`, `.read()`
  and `.reason_phrase` of a server's reply, the `.content` and `.text()` of a chat model's, a document's
  `.page_content`, in the call itself or through a name that was given one. It follows them into a function that
  is given them when a call names it alone, in whichever file it is: `utils.llm_utils.parse_json_safe` wrote the
  chat model's reply that it was given. A status and a length (`len`) stay allowed. `without_values` is no way to
  write a reply: it hides what an exception's text quotes, and a reply in plain text quotes nothing; the gate
  refuses a reply given to it. An exception raised with a reply's body hides its API keys and quotes it
  (`{redact_secrets(reply.text)!r}`), and is written where it is caught. Beside these two lines, the chat
  connector's and `parse_json_safe`'s, the gate finds no such logging call in the application.

### AI suggestions: only what the variable map says of the columns asked about is sent

- **Generate AI Suggestions** (Data > Enrich) and **Generate Concept Suggestions** (Knowledge > Variable map) read the
  variable map to understand cryptic column names, and sent it whole to the chat model: each of its variables, also
  one you had left out of the request, with the percentiles that the map holds. The map stays open when you open
  another dataset, and a saved version belongs to no dataset. So with another study's map open, that study's variables
  and their percentiles went to the chat provider, while the notice you confirm in Settings speaks of your data. It
  was so in every version since 2.0.0 (on the Variable map, since 2.2.0, which brought its concept suggestions); up
  to 2.4.1, whatever else the map held went with them. Now a request takes from the map what it says of the request's
  own columns: their standard name, description, unit, category and clinical usage. No other variable's entry, no
  percentile, no relationship and no formula of the map is sent.
- **Generate Concept Suggestions** also sends the names of the map's categories, for the AI to choose one. It sent
  them when you had chosen a **Target Category** too, although your choice then takes the place of the AI's (since
  2.2.0); it now sends them with **Auto (AI)** alone. With no dataset open, the columns it asks about are the
  variables of the map.
- The concepts that a request draws are kept for the next request like it. They were used again once another map was
  open, or the same map refined, so the suggestions followed the former map's words (since 2.0.0). The chat model is
  now asked again.
- The percentiles could also tell the model a column's unit (a height in cm or in m). Where neither the column's name
  nor the map says it, check the unit conversion of a suggested formula. **Refine Existing Variable (AI)** (Variable
  map, **Refinement** tab) can write the unit into the map.
- For developers: `manage.ai_payload.meaning_of` gives what a taxonomy says of some columns (`MEANING_KEYS`).

### AI engine: each start forgets the concepts drawn before, and the suggestions say when your library was not searched

- **The AI suggestions' concepts across a restart.** **Generate AI Suggestions** (Data > Enrich) and **Generate
  Concept Suggestions** (Knowledge > Variable map) first ask the chat model which concepts the passages of your
  library hold (their names, formulas and descriptions), then map these to your columns. The concepts were kept
  for the whole session, for each request (search term, mode, adherence, columns, taxonomy setting), and no stop or
  start of the engine dropped them. So after you set a document aside under **Documents to index**, or removed it
  from the library, and started the engine again in the same tab, perhaps with another provider's chat model, the
  same request was answered from the concepts kept: the new chat model was sent what the earlier one had drawn from
  that document (the concepts, not the passages). Now each stop and each start of the engine drops them. It was so
  in every version since 2.0.0 (on the Variable map, since 2.2.0, which brought its concept suggestions): the
  session kept one engine, which every start reused, and nothing dropped the concepts. Before 2.3.0 the selection
  was named **Select Documents to Embed**, and every chat model was Google's.
- **When your library was not searched.** The suggestions search your library first. A search that was refused
  (a start in another tab changed the index) or failed (the embedding provider or the vector database did not
  answer) gave the chat model no passage, and the suggestions came back with no word of it. A line under them now
  says "Your document library was not searched for these suggestions.": on Data > Enrich under **Suggestions**, on
  Knowledge > Variable map (**Refinement** tab, **Add Missing Concept Node (AI)**) under **Suggested Concepts** or
  under "No suggestions returned.", and on Admin > AI quality under the score of a **Quick Evaluation** of
  `suggest_computed_variables`. On Enrich, each card of such suggestions gives **Model Knowledge** as its source,
  whatever source the chat model named; where it named a document, the card says that no passage of your library
  was sent to it. An answer that holds no suggestion has the line under its message, and Enrich no longer draws
  the **Suggestions** heading over an empty list. Concepts drawn without your library are no longer kept: the
  same request, once the library answers, is drawn from it. The server's log names the error of such a search, by
  its kind, and by its HTTP status or its words without quoted strings or paths.
  **AI Renaming Suggestions (RAG)** (Explore > Statistics & correlations), the Variable map's **Generate
  Taxonomy**, **New Taxonomy** and **Enrich Taxonomy**, and a **Quick Evaluation** of `suggest_column_renaming`,
  `query (Q&A)` or `custom` went on without passages too: they have their own section, above.
- **The AI quality record.** A **Quick Evaluation** of a suggestion drawn without your library is scored as
  before, and its record now holds a new field, `"library_searched": false`. **Evaluation Details** marks that
  score in its table: "no" under **Library searched**, a column drawn beside **Overall** only when a listed score
  has the mark. Its **Detailed View** shows the line with that score when it is among the five scores drawn there
  (the last recorded). **Download All Evaluations** carries the field. The records of other evaluations have
  no such field, and the averages of the **Quality Overview** still count that score.
- **The Documents chat's errors.** In Knowledge > Documents, a question whose search failed (the embedding
  provider or the vector database did not answer), for another reason than an index changed since the engine
  started, was answered "System Error: " and the error's own text: with LanceDB, the server's paths of the index.
  It is now answered "This question could not be answered. Ask it again; if it fails again, ask a CohortStudio
  administrator: the server's log names the error.", and the server's log names it, by its kind, and by its HTTP
  status or its words without quoted strings or paths. When a chat model answers with an error (a spent quota, a
  refused key, a server that does not answer), the chat shows it as before: its provider's message (CohortStudio's
  own words for an Ollama server that cannot be reached or does not answer in time), without API keys.
- For developers: `RAGManager._drop_connections()`, which every stop and every start runs, drops `concept_cache`.
  `ComputedVarsMixin.suggest_computed_variables` sets `library_searched` (None before a search; False when the
  search raised, which it logs by `exception_said`) and keeps in `concept_cache` only concepts drawn from a search
  that answered; the pages show `manage.rag_library.LIBRARY_NOT_SEARCHED` when it is False, and nothing for
  an engine of older code that lacks it. The session keeps that fact beside the suggestions it is about, with
  their lifetime (`ai_suggestions_unsearched`, `refine_suggestions_unsearched`; `ui/keys.py` now declares
  `refine_suggestions_text` too, and the ceiling of undeclared session keys falls from 31 to 30). The Documents
  chat returns `manage.rag_documents.CHAT_FAILED` for any error its chain raises but `IndexChanged`; the text a
  chat connector answers for its own failure is returned as it is.

### Settings: one start of an index at a time, and an engine stops when another tab changes its index

- **Two starts at once.** The tabs and sessions of one account share its index in each place (LanceDB, the
  embedded Qdrant, each Qdrant server). In Settings > AI engine, a start in one tab while a start in another was
  still building that index went ahead: each emptied the index and added its passages to it, and the one that
  ended last wrote its own list of documents. After "tab A starts with the protocol and the kidney paper; tab B,
  with the protocol set aside, starts with the kidney paper", the index could hold passages of the protocol under
  a list that named the kidney paper alone, and the next start with **Reuse the existing index** on reused it as
  it stood: a question then found passages of the protocol, and these went to the chat model. Now one start at a
  time builds the index of a place. A start that finds another one building it is refused, and changes nothing in
  the index: "Another start of yours, in another tab or session, is building this index: wait until it ends, then
  Initialise / reindex." A start holds the index from its first look at it, before it stops the engine that runs
  in its tab, to the end of its build: the engine in the tab of a refused start still runs. A start with another
  vector database, or another Qdrant server, is not held up.
- **While another start builds the index,** the Vector database card reads "Index: being built by a start in
  another tab or session. A start here is refused until that one ends.", where it read "Index: unfinished" and
  invited a start; the line at the button says "indexes", not "reuses"; and a line above the button says that a
  click is refused until the other start ends. The button stays live, since nothing draws the page again when the
  other start ends: the next action on the page shows the index that start left.
- **An engine running in another tab.** An engine reads its index at each question, and sends what it finds to its
  own chat model. An engine running in one tab went on answering from whatever a start in another tab built in
  that index (other documents, perhaps) or left there half-way. Now an engine answers from no index but the one its
  start left. Each search looks at the description of the index that your workspace keeps, which every start
  rewrites before it empties the index, before it reads the index and again after, also after a reading that
  failed: once the index is no longer the one its start left (rebuilt by a start in another tab or session,
  whatever its documents; being rebuilt; left half-way; its description gone or unreadable), the search gives
  nothing of it, and nothing of it reaches the chat model, even for a question asked as that start begins, or one
  whose reading that start breaks off by emptying the index. The chat of **Knowledge > Documents** then answers
  "The document index changed after the AI engine started: a start in another tab or session rebuilt it, is
  rebuilding it, or left it half-way. This question was not answered. Start the engine again in Settings > AI
  engine (Initialise / reindex), then ask again."; the AI suggestions that read your library go on without its
  passages, as when it cannot be searched; on the AI quality page, **Quick Evaluation** and **Run Test Suite** show
  that sentence and record no score: Quick Evaluation looks at the index again once its answer is made (a
  suggestion searches the index on its own, and goes on without it), and the test suite stops at the test whose
  search was refused. The looks ask no server: they read that description in your workspace.
- **The engine stops** at the next action in its tab, on any page, and in the dialog **Clean a variable's values**
  or at **Find derived variables**, which draw again on their own, before they use it. Its card reads "Stopped"
  and says: "The engine stopped because its index was changed by a start in another tab or session: it no longer
  answers. Initialise / reindex starts it again on the documents selected here." A start that reuses the index, or
  one that is refused, changes nothing, and stops no engine. Should the look itself fail, which is not expected,
  the engine stops too: its card says that its index could not be looked at, and to ask a CohortStudio
  administrator if it stops again for this reason.
- **The limits.** Two tabs with different selections stop each other's engine at each start that rebuilds the
  index: run the AI engine in one tab at a time. Starts are kept apart within one CohortStudio server, which runs
  every session in one process: two servers over one data folder (two instances behind one address, for example)
  do not keep their starts apart, and two starts at once can leave an index that holds passages of a document set
  aside, which a later start with **Reuse the existing index** on reuses. Run one server for a data folder.
- For developers: a start holds its place (`PlaceHold(place)`, over `build_lock(place)`, the process-wide lock of
  `core.workspace.path_lock` on the place's folder, never on a file of it) from its first look at the place, before
  it drops the engine that runs, to the end of its build, without waiting: a start that finds it held raises
  `IndexBusy` (a `VectorStoreError`), and `initialize_system` returns `INDEX_BUSY`. `DocumentIndex.build` runs
  under a hold only: given one (`hold=`), it refuses with `ValueError` one that is not of its place or no longer
  held; given none, it holds its place itself (`DocumentIndex.building()`), so a caller that holds the place passes
  its hold. Settings reads `being_built(place)`, which looks at the lock without taking it.
  `DocumentIndex.answers_for` is the manifest the engine started on (None for an index no engine answers from);
  `changed()` compares it with the manifest now, and each search (`similarity_search`,
  `max_marginal_relevance_search`, the retriever) raises `IndexChanged` (a `VectorStoreError`, its message
  `SEARCH_REFUSED`) once the index changed: before its query, after it, and after a query that failed
  (`DocumentIndex._query`); the Documents chat and the AI quality page catch it. `stop_if_index_changed()` stops
  the engine with the reason `INDEX_CHANGED`, or `INDEX_UNREADABLE` when the look raises; `main.py` calls it once
  per run, before the page (`ui.services.stop_engine_index_changed`, after `stop_engine_off_list`), and
  `ui.services.running_engine()` calls both before it gives the engine to a dialog or a fragment.

### Settings: a library whose PDFs are all in subfolders indexes nothing

- **What happened.** **Documents to index** lists the PDFs of your library's folder. Where it listed none, the
  page said that your library held no PDF, **Initialise / reindex** stayed live, and a click gave the engine no
  selection, which it reads as the whole library, subfolders included: every PDF in a subfolder of your
  library, which the page never showed, was read and split into passages. A selected document was looked for in
  the subfolders too: where the library's folder no longer held it as the engine started (removed in another tab,
  for example), or held a folder of that name (the list showed such a folder as a document), a PDF of that name in
  a subfolder was read in its place. Every version since 2.0.0 did so. CohortStudio makes no subfolder there: only
  PDFs put in one by other means were concerned.
- **What was sent, and where, and whether a confirmation was asked first,** are as for an empty selection (below,
  "an empty selection of "Documents to index" no longer indexes the whole library"). The embedding provider
  received every passage of these PDFs at the start that built the index from them (a start that reused an
  earlier index embedded none of them). The chat model received the first three as the engine started (4,000
  characters at most), at a reuse too, then the passages found for each question and search. A Qdrant server,
  where one was used (2.4.0 and 2.4.1), kept their text. With Ollama on this machine running its own model, for
  the chat and the embeddings, and the index on this server (LanceDB or the embedded Qdrant; ChromaDB before
  2.4.0), nothing left this server.
- **If your library's PDFs were all in subfolders** when you started the engine, its index may still hold them:
  the Vector database card says from how many documents it was built, and when. Choose the vector database you
  used then (for a Qdrant server, the same server), add the PDFs you want under Document library, select them,
  and click **Initialise / reindex**: the index is rebuilt from them, and on a Qdrant server the earlier
  collection is deleted. An index that a version before 2.4.0 built is in a `chroma_db` folder (in the data
  folder, or in your workspace), which no later version reads or deletes: delete it by hand (below, "Removed:
  what remained of ChromaDB").
- **Now** the page tells the engine that no document is selected, so such a start indexes nothing. The button is
  greyed, and the line above it reads "Add a PDF under Document library to enable initialisation." (with every
  document deselected, it still reads "Select at least one document under Document library to enable
  initialisation."). The engine reads a selected document from the library's folder itself, never from a
  subfolder, and the list shows files only. A PDF in a subfolder is never indexed: given no selection
  (`RAGManager.initialize_system(selected_files=None)`), which Settings never gives, the engine reads every PDF of
  the library's folder itself, those the list shows, where it read the folder and its subfolders whole. The page
  and the engine take that list from one place (`core.workspace.library_pdfs`).

### Settings: "Reuse the existing index" reuses only the index of the documents selected

- **After a start that stopped half-way.** In Settings > AI engine, a start that rebuilds the index empties it once
  its first passages are embedded, and wrote the list of the documents the index holds only at its end. A start
  that stopped in between (the embedding provider failed, on a rate limit for example; or another control of the
  page was used, or another page opened, while the engine started, which ends the start) left the first passages
  of its documents in the index, under the list of the index before it. With **Reuse the existing index** on, as
  it is by default, the next start read that list: where it named the documents then selected, the index was
  reused as it stood. So after "I started with the wrong document: I stop, deselect it and start again", the
  engine answered from passages of the document set aside, these went to the chat model with each question, and
  the Vector database card still described the earlier index. On a Qdrant server, the passages stayed there.
  Version 2.4.1 did so; version 2.4.0 reused any index that held passages, whatever its documents.
- **Now** the list is emptied, and the index marked unfinished, before the index is emptied; it names the
  documents again only once every passage is stored. No start reuses an unfinished index: the next **Initialise /
  reindex** builds it again from the documents selected, with or without **Reuse the existing index**, and until
  then the Vector database card reads "Index: unfinished". A start that fails before its first passages are
  embedded changes nothing, as before: the earlier index stays whole, and the next start reuses it if its
  documents are still those selected.
- **A document replaced under its name.** The index was reused whenever the names of the selected documents were
  those it was built from. A PDF replaced by another of the same name (a PDF you add takes the place of one of
  that name in your library) was still answered from the text of the file before it, whose passages stayed in the
  index, and on a Qdrant server. The index now keeps each document's size and the time its file was last written,
  and is reused only while every selected document still has both; otherwise it is rebuilt. Both are kept with
  the index's list of documents in your workspace, on the machine that runs CohortStudio: never on a Qdrant
  server, and sent nowhere. The limit: another file put in a document's place with the same size and the same
  time (a copy made outside CohortStudio that keeps the time of the file it replaces; a PDF you add on the page
  always gets a new time) is not told from the one before; turn off **Reuse the existing index** to rebuild in
  that case.
- **An index that holds more or fewer passages than was built.** A start also counts the passages the index
  holds: when that is not the number its build stored (a collection emptied, cut or added to on its server; a
  start of an earlier version that stopped half-way after this release built the index, unless it left exactly
  as many passages), the index is rebuilt. The number is all that is compared: no passage is read.
- **Your index is rebuilt once.** An index built before this release keeps no size and date, and may be one that
  a start left half-way: the first **Initialise / reindex** with this release builds it again, even with **Reuse
  the existing index** on, and its status says why. That start reads and embeds every selected document: an
  embedding provider outside this server receives their passages, and a Qdrant server keeps them in a new
  collection, the earlier one being deleted. Before that click:
  - **Check Documents to index.** Version 2.4.1 and earlier kept no deselection from one session to the next, so
    your first session with this release selects every document of your library. Deselect again any document
    that is not to be indexed: otherwise it is embedded, for the first time if the earlier index did not hold it.
  - **To know what an earlier version indexed,** read the Vector database card first: until that click it
    describes the last index that version built to its end (how many documents, and when; not a start that
    stopped half-way after it), the only record of it (see "an empty selection of Documents to index", below).
    The rebuild replaces that description.
  - **If a start of yours stopped half-way with an earlier version,** choose the vector database you used then
    (for a Qdrant server, the same server): its index is rebuilt from the documents selected, and holds no
    passage of another.
  - **If you used a Qdrant server with an earlier version,** ask whoever runs it to delete every collection
    whose name begins with `cmp_`, your account's name and `_chunks_`. The Vector database card writes that
    beginning for your account where a Qdrant server is chosen, or your workspace knows one (for the account
    `J.Doe`: `cmp_j_doe_chunks_`; for `j.smith@example.org`: `cmp_j_smith_example_org_chunks_`; where no one signs
    in: `cmp_local_researcher_chunks_`). This release never reuses such a collection, so deleting them loses
    nothing it needs. A start that builds your index on that server deletes those your workspace names; one whose
    name an earlier version lost is named by no page.
  - **If you run a Qdrant server that CohortStudio uses,** you can delete every collection named `cmp_`, an
    account's name, `_chunks_` and eight characters: it comes from an earlier version, whatever the account, one
    that was deleted since included, and this release uses none. Its own are named `cmp_` and 32 characters. An
    installation that still runs an earlier version with that server builds an index again, at its next start, when
    its collection is deleted; two accounts can share a beginning (`J.Doe` and `j-doe`).

  What was already sent stays with each recipient, under its own terms.
- **The line at the button.** With **Reuse the existing index** on and an index of the selected documents, a
  click embeds nothing, and the line still said "indexes the 3 documents". It now says "reuses the index of the 3
  documents selected under Document library (built again if it is gone or has changed by then)" where your
  workspace says that such an index was built with the embedding model selected, and "indexes" in every other
  case. The page asks no server whether the index is still there, and a start in another tab can rebuild it in
  between: a start looks at both.
- An index on a Qdrant server that a start left unfinished stays named in your workspace, with its server and its
  collection. The passages it holds stay on that server until a start with that server rebuilds the index, and
  the Vector database card says so; when that server is no longer in CohortStudio's list, the card names the
  server and the collection, as it does for an index built to its end.
- The step a start reports as it rebuilds an index says why it does not reuse it.
- Two starts of one index at once, from two tabs, and an engine running in another tab: see "one start of an index
  at a time", above.
- For developers: the manifest is version 2 (`manage/vectorstores/base.py`): `stamps`, one `DocumentStamp` (name,
  size, `modified_ns`) per document that gave text, taken before the file is read, and `complete`, false from just
  before a build empties the index (the earlier manifest is written again through `IndexManifest.emptied()`)
  until it has stored every chunk (`DocumentIndex._start_over`). These keys are stored and never renamed; a file
  that names no version is read as version 1. The file is written in one step, and `IndexManifest.load` gives
  None for a file it cannot read as a manifest, one whose values are of another kind included.
  `index_mismatch(manifest, documents, held=...)` gives the reason an index is not reused (`Mismatch`: no
  manifest, unfinished, built by an earlier version, documents changed, another number of chunks than was built)
  and `index_matches` is its yes or no; both take stamps, no longer names, and so does
  `DocumentIndex.build(documents=...)`, which looks at them before it embeds anything. `check_compatible` no
  longer takes on trust an index that no manifest describes, and refuses one whose manifest reads unfinished.
  `embedding_label()` writes the name a manifest gives an embedding model, for the engine and for Settings.
  `PDFDocumentLoader.pdf_files()` lists what `load()` reads; without a selection, the engine walks it to stamp
  each file before reading it.

### Settings: after a start of the AI engine, the page shows the engine as it is

- **After a reindex that failed.** In Settings > AI engine, a start that fails once the rebuild has begun leaves
  no engine running: since version 2.4.1, the engine that ran is stopped first. The page shown at that click still
  described the engine as it was before the start: the badge "Active" in the AI engine card, the engine's provider
  in the sidebar and, in the data-sharing card of this release, "The AI engine runs with ..." over **Withdraw the
  confirmation and stop**. All three changed, without a word, at your next action, and the other pages found the
  AI engine off. The page is now drawn again once the start has ended: the card reads "Not initialised", the
  sidebar "AI engine off", and the red box adds, under the reason: "This start stopped the engine that was
  running: the AI engine is off until Initialise / reindex succeeds."
- **After a start that was refused.** The engine refuses some starts before it rebuilds anything (a key that is
  missing, an Ollama address or a Qdrant server that is no longer in CohortStudio's list, an Ollama server that
  does not say where it runs the model): the engine that ran still runs, the page shows it, and the red box adds
  "The engine that was running still runs, unchanged."
- **After a start that succeeded.** The page shown at that click kept what it read before the start, above a
  status that said the engine ready: after a first start, "Not initialised" in the card and "AI engine off" in the
  sidebar; after a reindex with another chat model, provider or vector database, the earlier ones. This lasted
  until your next action. The page now shows the engine that runs: its badge, the model that answers, the
  data-sharing card and the sidebar; the Vector database card describes the index as that start left it.
- The status of the start stays under the button, folded: opened, it names the last step the start reached. Like
  the reason of a failure, it is gone at your next action on the page.
- **After a stop.** The card says why an engine was stopped (a confirmation withdrawn, an address taken off
  CohortStudio's list), and what to do. It says so until a start begins to rebuild an engine: a start refused
  before that leaves it, and one that fails after it leaves the card at "Not initialised", with that start's own
  reason in the red box.
- Nothing else changes: what a start reads, sends and keeps is as before. A start that is cut short (another page
  opened, or another control used, while it runs) still ends without a word and leaves no engine running: the
  handbook now says to stay on the page until the start ends.
- For developers: the engine's card keeps what a start did in the session (`rag_last_start`, plain values, declared
  in `ui/keys.py`) and asks for the page again (`st.rerun()`); the next run draws it and drops it
  (`app_pages.rag_sidebar._start_outcome`). The status and the reason are drawn only while the engine is as that
  start left it: an engine stopped since then is said by the card's badge alone. `RAGManager.stop_reason` is
  cleared where a start begins its rebuild; a start refused before it changes nothing.

### Settings: the document library keeps what you decided

- **A removed document stays removed.** In Settings > AI engine > Document library, the upload box (*Add literature
  (PDF)*) kept showing the files you added until you cleared it or left the page, and the page stored them in
  your library again at each of its actions. So a PDF removed with **Remove a document** while the box still
  showed it came back at once: it stayed in your library and in the list, selected if it had been, under the line
  "Stored 1 document(s)"; the next start indexed it if it was selected. Each upload is now stored once, when it
  arrives: a document you remove stays removed. The same file added again is a new upload, and is stored.
- **The upload box is empty again once its files are stored.** A file shown in the box carried a cross. The cross
  took the file out of the box only: the PDF stayed in your library. The box now shows nothing that is stored: the
  line under it names the documents stored, the list **Documents to index** shows them, and **Remove a document**
  takes a PDF out of your library. To add several PDFs, add them together, or add the next one once the box is
  empty again: a PDF dropped while the box still shows the one before may not be stored. The server also held a
  copy of each upload in its memory, apart from your library, until you took the file out of the box or your
  session ended, at least two minutes after you closed the tab; it was used only to store the PDF, and was sent
  nowhere. That copy is now dropped as soon as the PDF is stored. A PDF dropped too soon, and so not stored, keeps
  its copy until the session ends, as before.
- **If, with an earlier version, you took back a PDF you had added**, look at the list of your library: the PDF
  may still be there, and may have been indexed since. In versions 2.3.0 to 2.4.1, a PDF taken out of the upload
  box with its cross stayed in your library, and each later session selected it with the others; from version
  2.4.1, a PDF removed with **Remove a document** while the box still showed it came back at once. Remove it with
  **Remove a document**, choose the vector database you used then (for a Qdrant server, the same server), select
  the documents you want and click **Initialise / reindex**: that index is rebuilt from them. What a start sent,
  to whom, and whether a confirmation was asked first, by version, is in the next section.
- **A PDF you add is selected.** A PDF added once the list **Documents to index** had been shown was listed and not
  selected, under the line "Stored 1 document(s). Initialise the engine to index them.": the start that followed
  left it out. It now joins the selection when it is stored, and the line names it: "Stored `kidney.pdf` and
  selected it under Documents to index: the next Initialise / reindex indexes it." For several documents the line
  gives their number and the names of the first three. The line is shown once, after the documents are stored.
  Deselect a document you added before **Initialise / reindex** if it is not to be indexed,
  and so not sent to the embedding provider, nor in passages to the chat model: the selection is then yours, and
  the page does not select it again. A PDF that reaches your library another way (added in another tab, or copied
  into the folder) is selected the same way the first time the list shows it.
- **The page says how many documents a start indexes.** The label of the list counts the selection ("Documents
  to index (2 of 3 in your library)"), and the line above the button, which names the chat model, now ends with
  "and indexes the 2 documents selected under Document library."
- **A deselection is kept between sessions.** The documents you deselect under **Documents to index** stay
  deselected in your next sessions. Before, a deselection did not last. In versions 2.3.0 to 2.4.1, a return to
  Settings from another page selected every document again. Since the change that keeps the choices of Settings
  for the whole session (under Usability), a return kept it, but each new session selected every document again.
  The first **Initialise / reindex** after that indexed them all unless you deselected them again: what it sent,
  and to whom, is described in the next section. The file names of the documents you deselected are saved with
  your preferences (`preferences.json`, in your workspace on this server): their names only, nothing of their
  content. A name leaves the file the next time the list is shown after its document is selected again or leaves
  your library.
- **With two tabs open,** each tab saves what you change in it, and the last decision made for a document is the
  one kept. A tab that shows the list for the first time follows what is saved. A tab that has shown the list
  keeps its own selection until you reload it, even after you visit other pages, and a line under its list names
  any document selected there that you deselected in another tab or session. **Initialise / reindex** indexes the
  documents selected in the tab where you click it.
- **If the selection cannot be saved,** a line under the list says so, and what to do: the session goes on with
  it, and the next session starts from the list saved before, so look at the list then, before **Initialise /
  reindex**. A line also says when your preferences still hold the names of deselected documents that are no
  longer in your library.
- **If your preferences cannot be read** (a file edited by hand, or one that cannot be opened), the list cannot
  follow them: it selects every document, and a line under it says that documents you deselected in earlier
  sessions may be selected. Check the list before **Initialise / reindex**. The next change of the selection
  writes the file again, with the deselections of that session only; where the file could not be read at all, it
  is written without the other choices it held.
- The help of the upload box and that of the list say what is stored, what is selected and what is kept.
- For developers:
  - `manage.preferences.Preferences.documents_set_aside` (at most 500 names of at most 255 characters). The page
    writes the names a session set aside or selected again, not its whole list: `update_preferences` takes a
    function for a value, gives it what the file holds under the file's lock, and keeps what it answers.
    `ui.preferences.stored()` reads the user's file again (the session's copy dates from its sign-in) and answers,
    with the preferences, the names of the fields that the file may hold and that were not read
    (`manage.preferences.read_preferences`: every field for a file that is there and cannot be read, a field that
    is not valid, none for a missing file). `ui.preferences.save` answers whether the file now holds the choices.
  - A preferences file that would be larger than the 64 KiB that are read back is no longer written: the file
    kept before stays, and `update_preferences` returns `None`, as for a file that cannot be written.
    `update_preferences(scope, <name>=None)` forgets any choice, a map of models or the list of documents too.
  - The upload box stores its files from its `on_change` and is then drawn under another key. `ui.uploads.release`
    asks Streamlit's store of uploads to drop their copies. This is no public interface of Streamlit: a test holds
    it to Streamlit's own classes, and where the store cannot be asked, or fails, a log line says so and the
    copies stay until the session ends, as before.

### Settings: an empty selection of "Documents to index" no longer indexes the whole library

- **What happened.** In Settings > AI engine > Document library, with every document deselected under **Documents
  to index**, **Initialise / reindex** indexed the whole library, the deselected documents too: every PDF in the
  library's folder and its subfolders was read and split into passages. The same happened once the only selected
  document was removed from the library. The help of the list says that only the selected documents are embedded.
- **What was sent, and where.** The embedding provider received every passage: at that start or, when the start
  reused an index of the whole library, when that index was built (from 2.4.0, an index is reused only with the
  embedding model it was built with). The chat model received the first three passages of the library as the
  engine started (4,000 characters at most: it infers the documents' context from them), then the passages found
  for each question and search. A Qdrant server, where one was used (2.4.0 and 2.4.1), kept the text of every
  passage, and keeps it until the index is rebuilt there or deleted on that server. With Ollama on this machine
  running its own model, for the chat and the embeddings, and the index on this server (LanceDB or the embedded
  Qdrant; ChromaDB before 2.4.0), nothing left this server. What was already sent stays with each recipient, under
  its own terms.
- **Whether a confirmation was asked first** depends on the version. Before 2.3.0, none was asked. From 2.3.0 to
  2.4.1, the data-sharing notice was to be confirmed for a cloud provider only: an Ollama cloud model, an Ollama
  outside your network and a Qdrant server outside it received these texts without a confirmation. This release
  asks for it before anything goes to any recipient outside this server and your network.
- **Now** an empty selection starts nothing. With every document deselected, **Initialise / reindex** is greyed; a
  line under the list and one above the button say to select at least one. An engine that runs keeps running, with
  the index it has: a deselected document stays in it until the next **Initialise / reindex**, and, with every
  document deselected, the line under the list says so. The engine itself refuses a start whose selection names no
  document (`RAGManager.initialize_system(selected_files=[])`; `None` is every PDF of the library's folder itself,
  as Settings lists them).
- **If you started the engine with no document selected** (every one deselected, or the only selected one removed),
  its index may still hold your whole library: the Vector database card says from how many documents the index was
  built, and when. Choose the vector database you used then (for a Qdrant server, the same server), select the
  documents you want, and click **Initialise / reindex**: the index is rebuilt from them, and on a Qdrant server
  the earlier collection is deleted. An index on a Qdrant server that the list no longer offers stays there: the
  card names its collection, for whoever runs that server to delete it. An index that a version before 2.4.0
  built is in a `chroma_db` folder (in the data folder, or in your workspace), which no later version reads or
  deletes: delete it by hand (below, "Removed: what remained of ChromaDB").
- **For an organisation:** from this release, the server log keeps a line for each start that could send data
  outside this server and your network (`cohortstudio.audit`): the account, the time and the recipients, not the
  documents, for as long as the log is kept. Version 2.4.1 and earlier wrote no line at a start: of a start made
  with them, the only trace is the index that the Vector database card describes (how many documents, and when),
  and of its last build only.
- A start that finds no text to index says which it was, in the page's own words: "No text could be read from the
  selected documents" (none of them was found or could be opened, or none holds text: a scan holds pictures of its
  pages) or "Your document library holds no PDF with text". Before, both read "No PDF documents found in the
  DOCUMENTS folder (or none selected)."
- The dialog of **Remove a document** says that the index is then rebuilt from the documents selected under
  Documents to index; it said "from the remaining documents".

### Settings: a start of the AI engine that fails says why

- **Settings > AI engine > Initialise / reindex.** When a start fails, its reason (a key that is missing, a model
  that did not answer, a server that could not be reached) is shown in a red box right under the status
  "Initialisation failed". Before, the reason was written inside that status, which folds once the start has
  ended: the page showed "Initialisation failed" alone, and the reason only to someone who opened it.
- A start that fails without a reason says "The engine gave no reason."; before, an empty red box was drawn inside
  the folded status.
- As before, the reason is shown as written and cut after 500 characters: its Markdown draws nothing (no heading,
  no image, no link whose words hide an address), and a web or e-mail address written in it is a link to that
  address, as elsewhere in the application. Like the status, it is gone at your next action on the page.

### A criterion is still computed after the application's code is loaded again

- **What happened.** When a source file of the application changed while the server ran (an update put in place
  without a restart, or a developer's edit), Streamlit loaded the code again while sessions were open. A session
  still held rules made by the code as it was, and each ticked criterion, or formula, that a worker process computes
  stopped with "Can't pickle <class 'core.expressions.safe_eval.ExpressionPolicy'>: it's not the same object as
  core.expressions.safe_eval.ExpressionPolicy"; the analyses stopped with it until the application was restarted.
- **Now** the job sent to a worker holds what an expression may use as plain values (`policy_values` in
  `manage.workers.wire`), and the worker builds its own rules from them: the criteria and formulas of an open
  session are computed again, under the rules the session was made with. A worker refuses a job whose rules are
  not the ones it knows (the server and the worker then run different code), and says that the server needs a
  restart.
- **Restart the server after any change of its code.** This ends one error; it does not make a server whose code
  changed under it a sound one. Until the restart, where Streamlit loads the code again (its default before the
  change of the next section; since then, a development run with reloading on), an open session still works with
  objects of the code as it was, and can stop on another error, and a session opened after the change computes
  its formulas and criteria in the server's own process, without the workers' time and memory limits. On any
  server, a worker started after the change runs the new code.

### The source files are no longer watched while the server runs

- **Before**, Streamlit watched the application's source files, which is its default: when one changed under a
  running server, it loaded the application's modules again while sessions were open. The error of the section
  above came about so. A server in use is not the place to load code again.
- **Now** `.streamlit/config.toml` sets `server.fileWatcherType = "none"`, and the Docker image's command passes
  the same option. A source file that changes under a running server loads no module again, and brings no
  "File change." notice with its Rerun. **An update of the code takes effect when the server is restarted:**
  restart it after any change of its files, as before. Until then, what the server reads for the first time, or
  again, comes from the new files: a module first imported after the change (a page opened for the first time),
  `main.py` and a page's own file whenever Streamlit empties its cache of scripts (once no session is open, for
  one), and a worker process started after the change. Such a server runs new code beside the modules it loaded
  before, and a dataset loaded in that time is recorded with the commit of the new files (and, at the process's
  first record, their code fingerprint), not that of the code that runs.
- **Data > Enrich > Create New Variables > AI Variable Suggestions (RAG)**: the message shown when the page and the AI
  engine no longer match said "Please refresh the page (F5) to apply the latest updates". A new session no
  longer takes an update, so it now says that the application's code changed while the server ran, and that the
  server needs a restart.
- **If you develop on CohortStudio** and want the page to follow your edits, start that run with
  `--server.fileWatcherType=auto`, or set `STREAMLIT_SERVER_FILE_WATCHER_TYPE=auto` in the shell that starts the
  server; the developer guide's "Runtime" says more. A line of `.env` does not turn it on (the application reads
  `.env` after Streamlit has read its options), and in the Docker image the command's option comes before the
  variable.

### The server's log: a quoted string that holds a quote, or that is cut before its end, is hidden whole

- An error's text goes to the server's log, and to the error a replay shows, without its quoted strings, which may
  hold a value of the data or a key typed by mistake. Python writes a string that holds both kinds of quote between
  single quotes, with a backslash before each single quote inside it (`'isn\'t "x"'`): the string was read up to
  that quote, and what stood before it stayed in the record. Such a string is now hidden whole
  (`utils.logging_config.without_values`), and every string the earlier reading hid is still hidden. No answer of
  a provider is known to have had that form.
- **A string cut before its closing quote is hidden to the end of its line.** Python writes the first 200
  characters of a text that `int()` could not read, and no closing quote. When a recorded change of type was
  replayed on a column that held a long cell of free text, the error shown on **Reproduce > Versions & traces**
  held the start of that cell: a string that nothing closes was not read as one. The rest of the line is now
  hidden after a quote that opens a string and that nothing closes, and after a string whose only closing quote
  follows a backslash (`'the participants\' diary …`, the start of a cut text that holds both kinds of quote). The
  server's log held the error's kind alone, then as now.
- **What it costs.** A line whose strings are all closed is written as before, with one exception: a folder's path
  written between quotes with its last backslash, by a writer that doubles none (`no folder 'C:\data\' here`),
  reads as a cut string when no other string follows it, and the words after it on its line are hidden with it.
  An apostrophe opens no string after a letter from a to z or a digit (`the file's name`); after an accented
  letter it does, and the rest of that line is hidden.
- **Not hidden, as before:** a value that no quote surrounds (`KeyError: 990017`); a value written as bytes
  (`b'…'`); and what follows a quote inside a value where that quote reads as a closing one, its writer adding no
  backslash (pyarrow writes `'the participants' notes'` so, and `notes'` stays; `'O'Brien'` is now hidden to the
  end of its line). An error raised on the data is logged by its kind alone, for that reason.

### Settings offers the chat models Gemini and Claude list for the key

- **Settings > AI engine > Chat model** offers, for Google Gemini and Anthropic Claude, the chat models the provider
  itself lists for the key in use, and no other: CohortStudio's own models first, in its order, then the others in
  the provider's order. Before, the application's own list came first whatever the provider served, and a typed key
  only added the provider's other models after it: a model the provider had stopped serving stayed offered, and was
  refused at the first question (as `gemini-flash-latest` is on the version of the API that the Gemini SDK calls
  since google-genai 3.0.0).
- **When the provider is asked.** With a key typed in Settings, at once, as before. With the server's key, once you
  have confirmed that data may be sent to the provider, which the help of the confirmation's box says; before, it
  was never asked, and the list stayed the application's own. A provider that is only preselected is still asked
  nothing. A confirmation that names the provider with others counts (Claude answering, Gemini embedding the
  documents): the help of the provider's own box then says that it has already been asked. The key is sent, none of
  your data.
- **A line under the list says whose list it is**: the provider's, for the key typed or for the server's; or
  CohortStudio's own, with what makes the provider's list come (a key, your confirmation), or the fact that the
  provider gave no list (it may have refused the key, or not answered), in which case a model offered may be
  refused. A list is kept an hour at most for a key; a provider that gives none is asked again at your next action
  after a minute, not at each click.
- **A model the list no longer holds is named until you choose one or start the engine**, with the model selected
  in its place: under the list, and in a message shown wherever the page is scrolled to on the run where the
  selection moves. Before, the list selected its first model without a word. Your saved model takes the place when
  the list holds it. A model you chose is selected again, with a message, once the provider's list holds it: a model
  only the provider lists, chosen in an earlier session, comes back with the provider's list. The application's own
  list, offered again after a withdrawn confirmation or while the provider gives no list, brings no model back (it
  would be one the provider's list had left out), and the model the page selected by default is not brought back
  either. The same holds for the models of an Ollama server and for the embedding models; an Ollama model that runs
  on ollama.com is not selected again by itself: the page says that it is in the list again, and you choose it.
- **A model selected in the place of your saved one becomes your saved model once an engine starts with it.** A
  saved model that no list holds any more was named again at every session: the model selected in its place could
  not be chosen, since it was selected already, and a start hid the note for that session only. Once Initialise /
  reindex has succeeded, the model the engine started with replaces the saved one it was selected in the place of,
  for the chat model and for the embedding model: the note under the list says so before the start, and a line
  under Initialise / reindex names the saved model it replaced. A start replaces no saved model whose note does
  not stand under its list, and saves no model where you saved none: a model you did not choose is not kept as
  yours. While the provider, or your Ollama server, has given no list, a start keeps your saved chat model, which
  may be one only that list holds: its note stays after the start and says whose list is waited for, and the
  model is selected again when the list comes.
- **An Ollama server that gives no list: CohortStudio's own models, and your saved chat model kept.** When the
  server did not answer, or held no model, its connector gave a list of its own, which Settings took for the
  server's. Settings now offers CohortStudio's own Ollama models then. A saved chat model that is not among them
  is named under the list until the server lists it, and a start keeps it.
- **The model an engine would start with is named above Initialise / reindex** (with the host that runs it, for an
  Ollama model run on ollama.com), and the model that answers under the engine's *Active* badge. A click on
  Initialise / reindex in the run where the list moves the selected model starts nothing, and says which model is
  now selected.
- **Each provider is given ten seconds for each page of its list, at one attempt.** The Gemini SDK sets no time
  limit of its own, and Claude's list was asked under the chat client's limits (a minute, and three more attempts):
  a network that did not answer held the Settings page, up to four minutes with Claude. Every page of Anthropic's
  list is read, where only the first was; a list that breaks off is no list. When the answer takes more than half a
  second, the provider's card says which provider is being asked, and with which key.
- **The server's log keeps no line for each request to Anthropic.** The HTTP library of the Claude SDK (`httpx2`)
  wrote one at INFO for each request, with the address asked and the answer's status; like Google's, it is now
  written from WARNING up.
- **For developers.** A chat connector says what its provider lists (`listed_models`, None when it gave no list),
  apart from `get_available_models`, which answered with the declared models in that case too;
  `manage.rag.providers.offered_models` orders what Settings offers. `RAGManager.listed_models(provider, api_key)`
  asks with the key it is given, else the server's, never with its engine's key or at its engine's address;
  `RAGManager.get_available_models`, which nothing called, is removed.
  `ConnectorFactory.get_llm_connector(config, for_models=True)` builds a connector to be asked its list, and logs it
  at DEBUG. No test of the default run reaches a provider: the page tests answer in the provider's place, and the
  keys the developer's machine holds for another service (the AI providers', the Qdrant server's, the identity
  provider's) are taken out of the environment of every test not marked `integration` (a page test typed a made-up
  key and let the page ask Google which models it may use, where the AI group is installed).

### The missing-data scan warns of a long run before it starts, shows its progress and can be stopped

- **The drawing of a sparse table stops once its p-value is settled above 0.05** (*Validate > Data Quality
  Dashboard > Completeness*, *Missing At Random (MAR) Indicator*). Random tables are drawn until 500 of them reach
  the table's chi-square, or 9,999 are drawn (Besag and Clifford's sequential Monte Carlo p-value, 1991): stopped at
  the 500th, the p-value is 500 over the tables drawn, which is above 0.05 whenever it can stop. A p-value under
  0.05 therefore rests on all 9,999 tables and is unchanged to its last digit, and no p-value changes side of 0.05,
  adjusted or not. A table whose p-value is above 0.05 stops early: with no association, a drawing takes a fifth of
  the tables on average. On the tutorial cohort, the p-values of the 16 sparse tables rest on 28,132 random tables
  where they rested on 159,984 (the engine draws 31,499, in batches of 500). Above 0.05 a p-value now rests on
  fewer tables, is known less finely (a standard error of 0.017 at most, where all 9,999 tables gave 0.005 at most)
  and moves a little: the missingness of `egfr_ml_min_1_73m2` by sex reads 0.5938 where it read 0.6144, that of
  `hba1c_pct` by site 0.1618 where it read 0.1664; that of `nt_probnp_pg_ml` by site stays 0.0220. With
  Benjamini-Hochberg, the adjusted p-values above 0.05 of other tests move with them: on the tutorial 26 adjusted
  p-values move, 16 of them of tests that are not drawn, by 0.035 at most; none under 0.05, and none with
  Bonferroni. The counts of the tutorial do not change (8, 5 and 25 of 167 tests under 0.05 after
  Benjamini-Hochberg, after Bonferroni and without a correction).
- **In the downloaded file, the test of such a table is named with the rule**: "Chi-square test, Monte Carlo
  p-value (9,999 tables, or until 500 reach the statistic; seed 20260101 with the table's counts)", where it read
  "Chi-square test, Monte Carlo p-value (9,999 tables, seed 20260101 with the table's counts)". On screen it still
  reads "Chi-square test, Monte Carlo". The note above the table now says, in this order: how the test reads, and
  that its p-value is never below 0.0001; that under 0.05 it rests on all 9,999 tables; that above 0.05 it rests on
  fewer and is less precise. The seed, which the file's name of the test gives, is no longer in the note.
- **A long run is announced before it starts.** A text variable of thousands of different values (a postcode, a
  practice) is crossed with each target, and up to 9,999 random tables are drawn for each of these tables, which
  takes longer the more values the variable has: 10 to 20 seconds a table on a laptop for 6,839 values, and the
  page said nothing before the run. When the sparse tables of a run could take twenty seconds or more, a line above
  *Run the scan*, or *Run the analysis*, now says how long the run can take at most ("up to half a minute" to "more
  than an hour", counted at 250 values a second for all 9,999 tables, slower than a laptop) and names the tables:
  how many, which variables with how many different values. Beyond two minutes the line stands in a box. Most scans
  draw nothing long, and the line is not shown (the tutorial's 16 tables have 8 and 10 values).
- **The progress follows the work.** It counted tests, and moved only between two of them: during a drawing of
  thousands of values it stood still, then jumped. It now moves within a drawing, and weighs a table that is drawn
  by the number of values of its variable: a scan of 28 pairs of variables, three of them drawn to their end for
  6,839 values, stood at 0 to 3% for 17 seconds, then at 25%; it now moves by 1 to 2% at a time. A pair of
  variables weighs by the rows beyond 20,000, as its tests take longer the more rows there are and a drawing does
  not. A drawing that stops early is followed by the tables that reach the chi-square, of the 500 that end it: it
  goes through its part of the bar faster than a drawing of all 9,999 tables, as which drawing will stop is not
  known before the run.
- **A run can be stopped.** Beside *Run the scan* or *Run the analysis*, a button, *Stop the scan* or *Stop the
  analysis*, ends the run within a few seconds, also in the middle of a drawing, and the page says in its place
  "The scan was stopped before its end: it has no result." Streamlit's own *Stop*, at the top right of the page,
  acted only at every tenth pair of variables, never within a drawing; it now acts within a drawing as well. It
  leaves the progress on screen as it was, and at the next click the page says that the run was stopped. The page
  says so too when any other choice made on it ended the run, and, on the way back, when another page was opened:
  it now comes back in the mode it was left in, *Single variable analysis* or *Scan of the whole dataset*, where
  it came back in the first whatever was left. The spinner beside "Scanning the whole dataset..." is gone: after
  a stop it went on turning.
- **The download keeps the result on screen.** *Download Results CSV* ran the page again: the table, its sentence
  and its note were gone, and reading them again meant running the scan again.
- **The last result stays on the page**, that of the scan and that of the analysis of one variable, until the next
  run ends or the data change; a run that is stopped leaves it there. Any other choice made on the page cleared it,
  and a scan of some minutes was run again to be read again. When other variables or another test are chosen, a line
  in its place says what the last result answers, and *Show the last result* puts its variables and its test back in
  the lists. Another correction is applied to its p-values at once, without running a test again, and the correction
  chosen is kept for the session, on another page and with other data: it went back to Benjamini-Hochberg each time
  the page was opened.
- **The p-value is held to reference software.** A drawing that runs to its end gives the p-value of SciPy's own
  Monte Carlo chi-square test (`chi2_contingency` with `MonteCarloMethod`) to the last digit, on the tables SciPy
  draws by the same algorithm, and one that stops does so at the 500th of the random tables counted by SciPy's
  `monte_carlo_test` that reaches the statistic. NumPy's multivariate hypergeometric sampler, another algorithm in
  another library, gives p-values that agree with the application's within their Monte Carlo errors on nine tables,
  three of them the tutorial's (200,000 random tables each). A drawing of 199,999 tables by the application's own
  code, without the rule to stop, is held to the same values more finely (to 1% of a p-value of 0.6, to 6% of one
  near 0.05), and NumPy's values are themselves held to the exact p-value of the five tables that have one. All
  this is tested at every run of the tests, with the exact p-value of small tables (every table with the margins
  enumerated) and the error rate of the rule, which is at most the level at each of the 10,000 values a p-value
  can take (0.0477 at 0.05 for a table of five values, as a drawing of all 9,999 tables). A script for R
  (`tests/reference/r/make_montecarlo_fixtures.R`: `chisq.test` with a p-value simulated over 1,000,000 tables,
  and the Besag-Clifford boundary of the package `MChtest`) is run by the manual workflow *R reference fixtures*;
  its comparison is skipped until the values are in the repository, and from then on fails, with R's reason, if R
  did not compute the boundary.

### The missing-data scan compares dates as times, leaves identifiers out and draws the p-value of a sparse table

- **A date is compared as a time** (*Validate > Data Quality Dashboard > Completeness*, *Missing At Random (MAR)
  Indicator*): earlier or later, by how many days, by the test of the numeric variables. It was crossed as one
  category per day: on the tutorial cohort, the missingness of `hf_phenotype` by `enrol_date` read p < 0.0001 (727
  days, most of them of one or two rows) and now reads p = 0.94, the dates 4 days earlier on average. A column of dates
  held as text is read as *Data > Clean > Dates* converts it without asking, for these tests only: the data do not
  change, and the note above the table names the column and the count of values left out of its tests.
- **A text with more different values than half its recorded values** (an identifier, free text, or numbers written
  as text) is not tested: its levels held fewer than two rows on average, so the table compared rows rather than
  levels. The note above the table names it, with every other test not run and why (few recorded values, a single
  value, a small group, a test without a p-value), where the page left them out without a word. The variables of one
  reason are named together, five at most; beyond three reasons, or five names, a list under the table, *Tests not
  run*, names every one.
- **A table larger than 2x2 with an expected count below 1, or more than a fifth of the expected counts below 5, has
  a Monte Carlo p-value** (up to 9,999 random tables with the same margins, drawn by Patefield's algorithm: the same
  table gives the same p-value whatever the names or order of its levels, never below 0.0001). Its test reads
  "Chi-square test, Monte Carlo" on screen, and in full in the downloaded file. The chi-square's approximation does
  not hold for such a table, in either direction: on the tutorial, the missingness of `nt_probnp_pg_ml` by site read
  p = 0.0109 and now reads 0.0220; that of `egfr_ml_min_1_73m2` by sex read 0.9991 and now reads 0.5938 (0.6144
  with all 9,999 tables: the section above gives the rule that ends a drawing).
- **The analysis of one variable runs the scan's tests**, of the values only, and says so with the scan's rules and
  choice of test; it headlines no "Top Influencer". When the smallest p-value is under 0.05, its variable is named by
  that p-value ("Smallest adjusted p-value": the clearest evidence, not necessarily the strongest association), with
  "An association is not a cause.". A number or a date is drawn as a box by group (a date was one bar per day), a
  category as the share of each value in each group, where the bars counted rows from groups of different sizes, and
  a category of more than 8 values as a table of those shares. The variables offered are the first 20, as in the
  scan, where they were the first five: on the tutorial, `hf_phenotype` with those five headlined `enrol_date`
  (p = 6 x 10^-7); none of them is now under 0.05, and `patient_id` is named as not tested.
- **p-values are written as elsewhere in the application** ("< 0.001" where the table read "0.0000"); the
  downloaded file keeps them unrounded. A table of more than about 21,800 tests, which stopped the page with an error
  before its download, gives them to three significant figures.
- **A p-value of 0.05 is no longer counted as under 0.05.** A p-value can be 0.05 itself, once adjusted (0.0025 over
  20 tests) or as Fisher's exact test gives it, and the computer's arithmetic often makes it a hair less,
  0.049999999999999996: its row read "0.0500" and "Yes", and was counted among those under 0.05. It now reads "No"; the
  downloaded file still gives the number as it was computed. On the tutorial cohort no count changes.
- **The table on screen reads in the order of a row**: the two variables and the way ("Values" or "Missingness", as
  the introduction names them), the p-values, the effect and its direction, then the test and the counts of rows. On
  a laptop's screen, the effect was cut and the direction was out of sight. The downloaded file keeps every column, in
  the engine's order.
- **A Mann-Whitney row gives the side of the ranks**, with the rank-biserial r. It gave the side of the means and
  Cohen's d, which can point the other way (a row read "higher mean" where r = -0.71).
- **A test without a p-value is named as not tested.** It was counted as p = 1, so a correction counted one test
  more than were run.
- **A row of two variables' gaps gives the target's groups** (the rows where the target is missing, and where it is
  recorded), as a row of values does. It gave the predictor's.
- **The panel says what an association shows.** It read "Checks if the missingness of a specific variable is
  influenced by the values of other variables."; it now says that an association with the values of another variable
  is evidence against MCAR, that gaps falling in the same rows are not (a visit missed by chance leaves all its
  measures missing together), and that neither shows MAR. When no test of the values is under 0.05, the note adds
  that this is no proof of MCAR.
- On the tutorial cohort with the page's defaults: 167 tests instead of 175; 8 adjusted p-values under 0.05 after
  Benjamini-Hochberg (9 before: the date has left them), 5 after Bonferroni (6), and 25 p-values under 0.05 without
  a correction (26).

### The missing-data scan tests the gaps of two variables once

- **The missing-data scan** (*Validate > Data Quality Dashboard > Completeness*) compares the gaps of two variables
  in one table, whichever of the two is the target. When both were targets and predictors, that table was tested in
  each order, listed twice and counted twice in the correction: Bonferroni and Holm were more severe than the tests
  run, and the pair weighed twice in Benjamini-Hochberg's ranks. Each pair is now tested once, in the first order
  met (the targets in the order given, then the predictors), and its row says what it compares ("whether height_cm
  is missing: rows with bmi_kg_m2 missing vs recorded"). The value tests do not change: the values of one variable
  where the other is missing, and the reverse, are two questions.
- On the tutorial cohort with the page's defaults (its first 20 columns as predictors, Benjamini-Hochberg): 175
  tests instead of 178; 9 adjusted p-values under 0.05 instead of 10, the tenth being the second copy of a pair; no
  other result changes side of 0.05, and the adjusted p-values move by 0.008 at most.

### Explore's descriptive statistics keep the names of the variables when read again

- **Explore > Statistics & correlations** saves its tables of descriptive statistics in the workspace, so that a
  later visit with the same table and the same settings reads them rather than computing them again. Read back, the
  tables named their rows 0, 1, 2 instead of the variables, on the page and in their Excel files: the files were
  written without the names. They are now written with them. A file written before is no longer read (its
  statistics are computed once more) and goes when its table is saved again; *Reset Cache* and *Settings > Clear my
  cached statistics* remove it too.
- **The saved statistics follow the version of the application.** They were read whatever version had computed
  them: after an update that changes a number, the page showed and exported the former numbers until *Reset Cache*.
  A table saved by another version (another release, commit, change of the code, Python or library version) is now
  computed again.
- **The table of the dates is saved with the two others, and read only with them.** It was saved last, and a visit
  read the two others without it: when it had not been saved (the application stopped while computing it, or an
  error after the two others were saved), every later visit showed no table of the dates and no Excel file for it,
  and said nothing.
- **A numeric variable of a few values has one row** in the table of the qualitative variables and in its Excel
  file, where it had two: a constant, or a grade, a score or a count of three to ten values.
- **The cache is cleared whatever the name of the data folder.** Under a folder whose name holds a bracket, *Reset
  Cache* and *Settings > Clear my cached statistics* removed nothing, and Settings said "Removed 0 cached statistics
  file(s)." while the files were there.
- For developers: `DBManager.clear_stats` clears a dataset's saved statistics under every fingerprint and setting
  the page saved them with (it cleared none of the page's files, and said it had), and every clearing removes the
  temporary file a stopped write leaves; `core.workspace.write_atomic` writes bytes as well as text.

### Statistics: the application says what its methods support

A biostatistical read of every text the application shows found numbers that could mislead and wordings that
claimed more than their method gives. The twelve most serious findings and the texts already known are corrected
here, with what the reviews of the correction found; the others are on file for a later round.

**Numbers that change**

- **A 2x2 table has one main p-value.** On *Analyze > Hypothesis tests*, the summary row showed the chi-square with
  Yates' continuity correction (SciPy's default for a 2x2 table) and the 2x2 panel under it Pearson's chi-square
  without it: 0.074 and 0.044 for a table of 16/24 against 25/15, both called chi-square. The row now shows the
  panel's test: Pearson's chi-square without continuity correction, or Fisher's exact test when an expected count
  is below 5. The run's adjusted p-values and the study dossier read the row, so they follow. The panel names its
  three tests: the main one, then the two others with their p-values (Fisher's exact test, the chi-square with
  Yates' correction), written with two significant figures under 0.01. Fisher's exact test is used where it was:
  chosen automatically below 5, or by hand in the detailed view, whose line then says that the row and the panel
  keep the rule's test. A table larger than 2x2 keeps its numbers; when Fisher's test is asked for one, the row
  reads "Chi-Square" with a note, where it read "Chi-Square (Fisher N/A for >2x2)". At step 5.1 of the tutorial
  (its 928 participants) the row of `hf_hospitalisation` by `arm` reads 0.0015, as the tutorial's table already did
  (it read 0.0019).
- **A test family forced for the numeric variables no longer chooses a table's test.** With "Force Parametric" or
  "Force Non-Parametric", the summary run gave its numeric test to every variable, and a table took the name for a
  choice by hand: a 2x2 table with an expected count below 5 went to the chi-square, where the plan above the run
  and the panel under the row give Fisher's exact test (for 6/4 against 1/9, 0.019 on the row and 0.057 in the
  panel). The same held on *Validate > Data Quality Dashboard > Completeness*, in the analysis of one variable. A
  table's test now follows the rule unless one of its own two tests is chosen by hand. An outcome with a single
  value in the groups reads "not computed", as the plan says (it read "Chi-Square", p = 1). It has no p-value, so
  the run's correction no longer counts it among its tests: with five variables under Bonferroni, a p-value of
  0.012 beside it read 0.060 and reads 0.048.
- **The missing-data scan's "Auto-Detect" follows the rule of the group comparisons** (*Validate > Data Quality
  Dashboard > Completeness*): Welch's t-test, and the Mann-Whitney test only when a group has fewer than 15 values
  and one is strongly skewed. It chose each test by a Shapiro-Wilk test in the two groups: a test chosen by a
  pre-test on the same data no longer has the error rate it states, and two mildly skewed groups of 500 values
  went to Mann-Whitney every time. The rule and its reason are written under the option, and the two other choices
  read as what they run (Welch's t-test, or Mann-Whitney, for every numeric variable). The page no longer computes
  the correction a second time on the scan's table: the scan adjusts over every test it performed. In the analysis
  of one variable beside it, a 2x2 table's p-value follows the rule above.
- **The box plot of the detailed view marks the pairs of the result shown above it**: for two groups the test of
  the result card, for three or more the adjusted p-values of the pairwise table. Its brackets came from pairwise
  Welch t-tests of their own, under the summary table's correction (none at all when that correction was "None"),
  whatever test the result used: a figure marked a pair at p = 0.046 that the Games-Howell table beside it gave
  at 0.11.
- **The brackets can be read, in both themes.** They were black with black labels, lost on the dark background, so
  that a figure read as marking no pair; with three pairs each label lay on the bracket above it. They are drawn in
  a grey that reads on both backgrounds, the shortest spans lowest and two pairs that do not meet on one level,
  each with its p-value and no star ("p = 0.012", "p < 0.001"), and each group's number of values stands under its
  name. A p-value adjusted for the number of pairs reads "adj. p = 0.012" on the figure itself, which is exported
  without the caption; next to 0.05 a label takes the decimals that tell it from 0.05 ("p = 0.0496", where a pair
  marked as under 0.05 read "* p = 0.050"). With more than four pairs under 0.05 none is drawn: the figure says so
  above its boxes, with their number, and the caption says where they are. The same on *Explore > Visualize*, for
  box and violin plots.
- **The Power tab loads a result's effect size on its own scale** (*Import from Analysis Results*). The import
  compared names the statistics never give: a rank-biserial r of 0.6 was loaded as P(X < Y) = 0.6, where it stands
  for 0.8; eta squared (H) = 0.187 as Cohen's f = 0.187, where it is 0.48; and a Welch or one-way ANOVA opened no
  calculator. The sample sizes that followed were wrong, by several times in these cases. An effect that no input
  takes (an odds ratio), or that the result does not have, is now left to you and said: 0.3 or 0.5 was loaded in
  its place. The import says what it did: which calculator it opened and what it loaded, or that no effect size
  was loaded, under the import and again under the calculator's field, which keeps the default or the last value
  entered. For an odds ratio the note gives the way to Cohen's w, with the row's own numbers when its test is
  Pearson's chi-square. The Kruskal-Wallis calculator calls its share of variance "Eta squared (H)", as the
  results do.
- **Explore > Visualize, the heat map's features grouped by a test between the sample groups** (the option read
  "P-value (Sample Group)"): one test per feature, with the p-values now adjusted over the features tested, by
  Benjamini-Hochberg unless you choose Holm or "None", and a short text says why. The legend says what was done:
  its title names the test, the correction and the number of features it was taken over ("Mann-Whitney,
  Benjamini-Hochberg over 200 features", or "unadjusted"), and its entries read "adjusted p < 0.05" and "adjusted
  p ≥ 0.05". The rows read "Sig" and "Not Sig" from unadjusted tests: with 200 features and no true difference, 14
  rows were labelled "Sig". The tests are named for what they are: rank tests (the option "Auto-Detect (Robust)"
  ran them whatever the data), or Welch's t-test and Welch's ANOVA (the "Parametric" choice ran the classic ANOVA,
  which assumes equal variances). A feature that Welch's ANOVA cannot test because one group does not vary says
  so, apart from a feature that does not vary at all.
- **Explore > Visualize, the line plot draws the confidence interval of each period's mean**, from that period's
  own values (mean ± t × SD / √n), offered when the plot shows means. "Add Confidence Interval" drew one band
  around every point, the standard error of the whole series' mean, which is the interval of no plotted value:
  ±3.0 for 24 monthly means of 5 values of SD 15, where a monthly mean's interval was about ±18.6. A period with a
  single value, or whose values are all equal, has a point and no interval; a period with no value leaves a gap in
  the line and the band. The note says that the interval takes a period's values as independent (several values
  of one participant make it too narrow). The scale is set by the means and by the intervals of periods of three
  values or more: one period of two values no longer flattens all the others, and its limits are in its tooltip.
  A duration axis by hour no longer stops on an error.
- **The figure of the group means on Analyze takes the same interval**: a group of one participant, or whose
  values are all equal, has its mean and no interval, where a bar of no width was drawn and the tooltip read "95%
  CI 150 to 150".
- **The ANCOVA's Model Diagnostics tab opens with fewer than 10 complete rows**: it says that the checks were not
  run. It stopped on an error, after printing "No evidence against residual normality" for a check that had not
  run. A test of parallel slopes that has no p-value (no residual degree of freedom left: 12 rows, three groups,
  three covariates) is said not to be computed: it read "Evidence against parallel slopes (p n/a)", in a warning.
- **The individual z-score profile counts the values present**: a variable the participant has no value for was
  labelled "nan" and counted as within 1 SD of the reference mean. It now reads "no value" and is counted apart.

**Texts**

- **ANCOVA, Model Diagnostics.** A test that does not reject is "no evidence against", with what that leaves open:
  the tab read "The covariate effect is uniform across groups; standard ANCOVA adjusted means are statistically
  valid" on p >= 0.05, in a green box, under the heading "Methodological Assumptions Verification". The residual
  checks name their test and say to read the plot as well.
- **The guide tab of Hypothesis tests** gives the application's own rule (Welch first; a rank test for a small,
  strongly skewed group; the checks shown as diagnostics, which never choose the test), with a link to *Which
  test?*. It taught the tree the application dropped in October: Shapiro-Wilk p > 0.05 "Normal", Levene's test
  choosing Student's t-test, "n ≥ 30" making parametric tests safe. Its tables on effect sizes, errors, odds
  ratios and sample sizes are corrected: a p-value no longer "tells you if there is a difference", an odds ratio
  of 1 no longer means that "exposure does not affect outcome", the "strength of association" bands of an odds
  ratio and the minimum sample sizes, which had no source, are gone, and the table of sizes for 80% power gives
  394, 64 and 26 per group. The tables read in the dark theme.
- **The z-score tab** describes where a value lies in the reference chosen, which can be the cohort itself: no
  "Abnormally High", "Outside normal range" or "Borderline", and no "Clinical Decision Rules" for an individual
  profile. Its introduction says what each reference is for, where it listed growth charts and laboratory values
  "comparing to reference ranges". The individual profile draws a value more than 2 SD from the reference mean in
  one colour and the others in grey, on a grey band, with a line under the chart saying that it is a position and
  not a clinical reading: green, orange and red bars on a green band read as a laboratory's flags. The summary's
  columns read "n with |Z| > 2" and "% with |Z| > 2", and its sentence gives the share beside the 4.6% it is set
  against. The guides say how often a value lies beyond ±2 by chance (4.6% on one variable; about 37% of
  participants on at least one of ten unrelated ones).
- **The quality score is not a verdict on the analysis.** Its sentence said "Excellent: ready for analysis." for a
  table whose outcome was 40% missing among twenty columns, and the audit's only advice was "Great job! Your
  dataset looks clean and ready for analysis." The sentence now says where the score lies and what the index
  counts ("A score of 90 or more: the index found few of the issues it counts. It does not judge whether the data
  suit an analysis."), read on the score as it is printed; an audit with nothing to advise says so, under "NO
  ADVICE"; the ring gives the score without a word or a colour for its band.
- **The dimension "Statistical Validity" is "Outlier-free values"**, and its tab "Outliers": it is the share of
  numeric values not flagged as outliers by the method chosen, and says nothing of the validity of a statistic.
  The screenshots of the README and the website show the former name until they are taken again.
- **The missing-data scan says "adjusted" only when it adjusted, and concludes nothing on a row.** Its sentence
  read "Found N significant dependencies (Adjusted p < 0.05)" whatever the correction chosen, "None" included.
  Without a correction it now says so, and how many tests fall under 0.05 by chance alone. The table's column
  reads "Adjusted p < 0.05" or "p < 0.05". In the downloaded file, a column says on each row which correction was
  made over how many tests, and the last one, "Compared", says what the row tests: "Conclusion"
  stated a difference on every row, whatever its p-value, and so did "Direction" for a categorical variable
  ("distribution of site differs when ldl is missing", at p = 0.58), which is now empty there. For a numeric
  variable "Direction" says which of the two means is the higher ("higher mean of age in the rows where ldl is
  missing"). A row on the gaps of two variables gives the rows missing both beside the number expected if the gaps
  were unrelated ("0 rows missing both (48.0 expected if unrelated)"): its test is two-sided and phi is given
  without its sign, so two variables that are never missing together have a small p-value as well. The mode has
  one name, "Scan of the whole dataset".
- **Explore, the descriptive statistics.** The column "Kolmogorov-Smirnov p-value" is "Lilliefors p-value", which
  is the test it always computed; "Shapiro-Wilk p-value" says that it is D'Agostino's K² above 5,000 values; the
  three "Not Normal" columns read "p < 0.05 (...)", and are empty, not False, for a column that has no p-value. A
  line under the table says what such a p-value does and does not show.
- **Enrich, the logarithm.** "Natural Logarithm Transformation" computes ln(x + 1): the page shows it as "Natural
  logarithm of x + 1, ln(x + 1)", says how to go back and how to compute ln(x), and the step's description and
  the trace report say what was computed. The name a trace records and the new column's name do not change.
- **The study dossier** writes a Cox model's concordance as "apparent concordance (in-sample)", with a line that
  says why, as the page does, and a table's test as "Pearson chi-square (no continuity correction)": a reader who
  checks its p-value with R's `chisq.test`, which applies Yates' correction to a 2x2 table, finds another. The
  note on a logistic model's apparent AUC says "new participants".
- **Your confirmation is called a confirmation**: the Settings page's header and the About page said "consent",
  which in a study is the participants'. The About page says who confirms and for how long (you, in each browser
  tab), and names every recipient that needs it: the cloud providers, an Ollama cloud model, which runs on
  ollama.com, and an Ollama or Qdrant server outside your network. It read "Ollama runs on your server".
- Removed: three methods of the quality audit that no page called, a "heuristic Little's MCAR test" among them.

**Changed in the files you download**

A script that reads one of these files by its column names needs the new names.

- *Explore*, the Excel files of the descriptive statistics: "Kolmogorov-Smirnov p-value" is "Lilliefors p-value";
  "Shapiro-Wilk p-value" is "Shapiro-Wilk p-value (K² above 5,000 values)"; "Not Normal (Shapiro-Wilk)", "Not
  Normal (D'Agostino K²)" and "Not Normal (KS)" are "p < 0.05 (Shapiro-Wilk)", "p < 0.05 (D'Agostino K²)" and
  "p < 0.05 (Lilliefors)".
- *Analyze > Z-Score & Reference*, `z_score_summary.xlsx`: "n Abnormal (|Z|>2)" is "n with |Z| > 2", and
  "% Abnormal" is "% with |Z| > 2".
- *Validate*, `missingness_dependencies.csv`: "Conclusion" is "Compared"; "Significant" is "Under 0.05" (Yes or No as
  before, for the adjusted p-value, or for the p-value when no correction was chosen); and "n_observed" is
  "n_recorded". On a row of two variables' gaps, "n_missing" and "n_recorded" now count the target's rows (they
  counted the other variable's). A new column, "Correction", says which correction was made over how many tests
  ("Benjamini-Hochberg over 167 tests", or "None (167 tests)"). Two columns change place: "P-Value (Adj)" is the
  sixth (it was the eleventh), and "Under 0.05" follows it (it was the last), then "Correction". "Direction" reads
  "higher mean of age in the rows where ldl is missing" (it read "higher age when ldl is missing"), is empty for
  a categorical variable, and for the gaps of two variables gives the number expected beside the rows missing
  both.
- The study dossier's table of a group comparison: "Chi-Square" is "Pearson chi-square (no continuity
  correction)", and "Fisher's Exact" is "Fisher's exact test". The line of a Cox model reads "apparent concordance
  (in-sample) =" where it read "concordance =".

**For developers**

- `biostats.descriptive` (`mean_ci`, `mean_interval_bounds`): the interval of a mean, in one place.
  `biostats.inference.screen_features` (one test per feature, adjusted over the features);
  `utils.visualization_utils.resample_means`, `mean_interval_figure` and `bracket_levels`;
  `ui.guidance.analysis.power_prefill`; `app_pages.group_figures.pairs_of_the_result`;
  `explore.quality_score.OUTLIER_FREE` and `shown_band`; `enrich.transformation_logic.transformation_label`.
- `utils.epidemiology_utils.ANCOVADiagnosticsResult`: the three flags are `bool | None`, None when their test was
  not run or gave no p-value. `biostats.missing`: the scan's columns "Conclusion" and "n_observed" are "Compared"
  and "n_recorded"; a correction it does not know is refused, and "Holm (recommended)" is Holm (both were taken for
  Benjamini-Hochberg).
- `tests/test_statistical_claims.py` reads every text the code can show, and the chapters the Handbook page
  renders, and refuses the wordings removed here; a wording that still stands in the texts on file has a ceiling,
  which only falls. The session keys written without a declaration fall from 52 to 31: every key the Power tab's
  import fills is declared, and a test holds the import to the declarations.

### Dependency updates: NumPy 2.5.5, DuckDB 2.0.1, pydantic 2.14.4 and seven others

- Updated in `uv.lock`, as Dependabot proposed: NumPy 2.5.5, pydantic 2.14.4, DuckDB 2.0.1, PyYAML 6.0.4 and
  pypdf 7.1.1, which reads the PDF documents of the AI engine's library; for the AI connectors, openai 3.57.0,
  anthropic 2.12.0, google-genai 3.6.1 and langchain-core 1.8.4; for development, ruff 0.17.6, which the
  pre-commit hook follows. No package joins or leaves the lock, and no licence changes.
- No known vulnerability in the locked packages, the optional groups included (pip-audit).

### The architecture explorer

- **An interactive page of the architecture**, built from the code and published with the website
  (`.../Cohort-Studio/architecture/`), at four levels of detail: the README's five groups, the developer guide's ten
  layers, the bricks of each package (the parts that do one job), and every module. Choosing a box shows what it does, the rule it keeps, its files, its libraries and its imports; the
  arrows of the box in focus never pass behind another box. A second view shows the connectors and the catalogues:
  each connector drawn where it runs (on your server, on your network, outside your network), with what it receives
  there and what is asked first. Four calls are followed step by step, the import rules can be tried, and a table
  gives the libraries each feature's files import. Every view has an address that the documents link to.
- **What can be read from the code is read from it.** `dev_scripts/architecture_explorer/` reads the modules, the imports, the
  connector registries and the catalogues; `tests/test_architecture_explorer.py` fails when a module belongs to no
  brick, when a registry or a catalogue of the code is not described, when its words name a file, a module, a class
  or a setting the code no longer holds, or when a document links to a view it does not have. The page fetches
  nothing (its own content security policy forbids it) and holds no host, local path, e-mail address or secret,
  besides its links to the repository.
- **The website is published after CI.** The Pages workflow now runs once CI has passed on a push to `main`, builds
  the explorer from the commit CI checked, and publishes it only while that commit is still the tip of `main`; its
  build job may only read the repository, and the job that publishes runs none of its code. A push that changes only
  the documentation now waits for the whole CI; run by hand on `main`, the workflow publishes without waiting.
- **What the documents said and the code does not**, corrected in the README, the developer guide, the website and
  the README's scheme:
  - no import cycle exists by design any more; no exception is left to the import rules, and three modules that read
    the environment themselves are listed in the layering test, each with its reason;
  - what reaches outside your network: an Ollama outside it, or one running a cloud model, needs the same
    confirmation as a cloud provider, and a service on your network (an Ollama, a Qdrant server) receives what it is
    sent with no confirmation, as Better Auth does at whatever address `CMP_BETTER_AUTH_URL` names; yFiles, once
    installed, is also chosen by the server's setting, and the browser loads its code from yworks.com. The
    researcher's act is called a confirmation, asked in each browser tab;
  - a new connector is one module and one registration for a graph engine only: the developer guide's recipe says
    what a vector database, an AI provider or an identity provider also needs;
  - the catalogues are five (the date formats too); the statistics cache is Parquet files in each workspace, and
    DuckDB holds the accounts;
  - the developer guide: R5 names all the headless code, the settings rule says what the test holds, the recipe of an
    analysis registers its kind in `biostats/plan.py`;
  - the website's architecture block has the README's five groups, and leads to the explorer.

### MissForest no longer prints the imputed table

- **A single imputation with MissForest for one kind of column and another method for the other** (MissForest for
  the numbers and the most frequent value for the texts, for instance) printed the columns it imputed to the
  process's standard output: the numbers, or the texts, as many columns as fit on a line of 80 characters, a
  numeric identifier among them if the table had one, each row with its number; every row up to 60 rows, the first
  and the last five of a larger table; twice for each imputation. It did so on the Enrich page (a draft later
  discarded included) and on every replay of such a step (the Reproduce page). It no longer does, and nothing takes
  its place: no part of the application prints any more (the lint rule T20 keeps it so), but for the message that
  stops the start on a wrong setting, which holds no value; the command line `manage_users.py`, the development
  scripts and the tests print.
- **If you run a server:** since the first version (Cohort Monitoring Package included), wherever MissForest could
  run (every installation before 2.4.0; since then, wherever LightGBM is installed: the Docker image,
  `requirements.txt`, the `ml` extra), that output went to the server's log: the system journal,
  `docker compose logs`, a log service it is shipped to, their archives, a `nohup.out`. A trace's imputation step
  with MissForest for one kind of column only tells when it happened (a replay printed it again on its own day; a
  discarded draft left no step).
  Search the logs and their copies promptly for a line `X data imputation:`: the table follows it, up to a blank
  line. Delete those entries, or the logs that hold them where single entries cannot be deleted. Whether a copy is
  a personal-data breach to report is for you and your data protection officer to judge.
- The other messages that went to the output now go to the log without a file's path or an exception's text, which
  can name an account or quote a value: the clustering of a correlation matrix (on every heatmap), the comparison
  of two tables, the export of correlations to a workbook, a merge or a comparison that was not asked for. The
  imputation's debug lines, which no screen turns on, no longer list the columns after one-hot encoding: they count
  them (an encoded column's name holds a category).

### No cell or path in the server's log

- **An exception's text no longer reaches the log as Python writes it.** Such a text can quote a cell ("could not
  convert string to float: 'Jean Dupont'"), and a file's error its path, which names the account. Four cases wrote
  one at the default level:
  - showing a table whose column mixes numbers and text (a workbook's "<5" among results): Streamlit wrote
    "Serialization of dataframe to Arrow table was unsuccessful" with a traceback whose last line quoted the cell,
    at each run of the page; the preview of Import shows such a table, so this is the most frequent of the four;
  - saving such a table as a dataset version (ticked by default on Import): pyarrow's error quoted the cell;
  - an error a page did not catch: Streamlit wrote its traceback, the cell in its last line. Both of Streamlit's
    lines went to its own log, which the application's filter of API keys never saw;
  - the other log lines that wrote an error's text, a file's whole path or a comparison's name: nearly eighty in
    all, in the loading of files, the comparison of tables, the replay, the identity provider and the AI features.
- **Now:**
  - every log record that carries an exception (as its message, an argument or its traceback), whichever library
    writes it, names it by its kind alone ("ValueError"; a system error with the system's own words for its
    number, "No space left on device"); a traceback keeps its files, its lines and the code's own text, and every
    exception of its chain is named the same way;
  - the application's own log lines name an error on the data by its kind, and the error of a service (the
    identity provider, an AI provider, a store) by its kind and its text without quoted strings and paths (a path
    keeps its file's name), or its HTTP status when it stands for a reply (the section on an AI provider's error
    reply, above). A rule of the developer guide and a quality gate keep it so;
  - every command of `manage_users.py` writes its log the same way, and Streamlit's printing of a page's error
    through the package rich, which goes round the log, is turned off in `.streamlit/config.toml`;
  - not covered: a text that a library puts into its own message before logging it (asyncio's "Task exception was
    never retrieved" is one);
  - the page still shows its user the error whole.
- **If you run a server:** the log kept so far may hold such lines. Whether they hold participants' data depends
  on your files. Search the logs and their copies for:
  - `Serialization of dataframe to Arrow table was unsuccessful` and `Uncaught app execution`: the traceback that
    follows runs to the line that names the exception (`ArrowInvalid: ...`, `ValueError: ...`), which holds the
    text; an exception raised from another one adds a block before it, with its own such line;
  - `pyarrow could not write`, `Error loading file`, `Error loading Excel sheets`, `Lineage sidecar of`;
  - `Error during step`: a replay's error, written whole from 9 October 2026 and without its quoted strings from
    9 November;
  - for the comparison of two tables: `An unexpected error occurred for '` and `File not found:`;
  - for the documents of the AI features: `Failed to read PDF file`, `Skipping non-PDF file`, `Specified path does
    not exist`;
  - `An earlier workspace folder was not moved`.

  The entry above says how to delete entries, and whose judgement a reportable breach is.

### A multiple imputation gives the same values wherever it is drawn

- **Every chain is drawn on one thread of the linear algebra library**, in the page's own process as in the worker
  processes of "Use several processor cores". With several threads, the library adds a long product up in another
  order, and the last digits follow. For a variable imputed by `norm` and observed on more than 10,000 rows, the
  imputed values differed between the two by about 1e-16 of their size (2.8e-14 on values near 120), and so did the
  answer of the Reproduce page, which draws in its own process: an imputation whose chains had run in worker
  processes read "the re-computed imputation differs from the recorded one" although nothing had changed.
  - Measured at about 18,400 observed rows: `logreg`, `polyreg` and `pmm` gave the same values on 14 threads and
    on one, alone and beside a `norm` variable whose values differed.
  - It can show on fewer rows with very many predictor columns (the products of a table of 9,000 rows by 60 columns
    differed; a draw on 8,300 rows with 50 columns did not).
  - Two computers with the same libraries and the same processor family now draw the same values, whatever their
    number of cores.
- **What changes for an imputation already recorded:**
  - one whose chains ran in worker processes (the switch on, and cores free) now reads as reproduced;
  - one whose chains ran in the page's own process (the switch off; or on, when no core was free, the server
    allows one process, or the parallel run failed, as the page or the imputation's warning said), with a `norm`
    variable observed on more than 10,000 rows, can now read "differs", with the reason: "changed since: BLAS
    threads 14 -> 1" (the threads that process had). Its values are as right as before, and the Reproduce page
    keeps naming that change for its step;
  - an imputation drawn from now on is reproduced wherever it is drawn again. If you draw one again, run again on
    it the pooled analyses that are to rest on it: each names the imputation it was computed on.
  - No estimate moves beyond its last digits.
- **The same rule for everything a replay compares: it is computed on one thread, when recorded and when
  replayed.** The application's linear algebra runs on one thread from its start, and a replay's from its first
  step. The number of threads is a setting of the whole process, shared by every session, and it already moved
  under them: the K-Means of Data insight and Validate puts the whole process on one thread for the time of each
  of its runs, so an imputation or a PCA that another session computed meanwhile ran partly on one thread and
  partly on all, and its last digits followed.
  - **A PCA or FAMD of Enrich, or a single imputation by chained equations (MICE), on a large table, recorded
    before this version** on a computer with several cores, was computed on all of them: replayed now, its values
    can differ in their last digits (a PCA's scores by 1.2e-13 and a MICE imputation's values by 4.8e-13 for 50,000
    rows by 13 columns; a PCA's not at all for 20,000 by 6), and the Reproduce page then reads that step as not
    reproduced. Such a step does not record its threads, so the page cannot name the cause: it is this one when
    nothing else changed. Its values are as right as before. A replay on a computer with another number of cores
    was open to the same difference (the order of adding follows the threads); it no longer is.
  - What one thread costs, measured on 14 cores at 5,000, 50,000 and 200,000 rows: nothing for a PCA, a
    correlation matrix or K-Means; a linear regression of 50,000 rows and more, and a logistic one at 50,000 rows,
    take up to half as long again (a linear regression of 200,000 rows by 60 columns: 1.0 s, then 1.5 s); a
    logistic one at 200,000 rows was faster; the imputation's chains were no slower at 12,000 rows.
  - What it brings besides: a result never depends on what another session was computing, and the sessions of
    a shared installation no longer compete for one pool of threads.
  - The loops that other libraries run on OpenMP (K-Means, LightGBM for MissForest) keep their threads.
- **The Reproduce page** draws a large imputation again in the worker processes that are free, as the Enrich page
  does, for the time of that draw; the values are the same in one process.

### Passwords: one rule wherever one is set, and a first administrator's password that cannot be used stops the start

- **Every password set or changed in CohortStudio** (sign-up, the first administrator's page, the Users page,
  `manage_users.py`) has at least `CMP_MIN_PASSWORD_LENGTH` characters: 12 by default, as before. The setting now
  takes 8 to 64: another value stops the start and names the setting. The accounts' own code applies the rule,
  not only the pages and the command line that call it. Two more passwords are refused, in plain words: one of
  spaces only, and one longer than 72 bytes, which the hash of a local account refused in a programmer's words (a
  letter with an accent counts for two or more). Passwords set earlier keep working: the rule applies when a
  password is set or changed.
- **The first administrator made from `CMP_ADMIN_PASSWORD` (or `CMP_ADMIN_PASSWORD_FILE`)** was created whatever
  the password's length, and a file that was missing or blank was passed over without a word. A password that is
  set and cannot be used (too short; a file that is missing, empty or not UTF-8 text) now stops the start: the
  page and the log name the setting and the reason, never the password, and no setup token is written in its
  place. A file saved as UTF-8 with a byte order mark (Notepad) is read without the mark, which was counted in the
  length and stored with the password.
- **A password file in another encoding** (Notepad's ANSI, PowerShell's `>`) raised an error whose text quotes a
  byte of the file and its place: for a file in a legacy code page (ANSI), a byte of the password. It went to the
  container's log and onto the page shown before sign-in. The reason now gives the error's kind only.
- **`python manage_users.py reset-password <username>`** took `CMP_ADMIN_PASSWORD` as the new password whenever
  it was set, without a question: the account then opened with the administrator's password. It now always asks
  for the new password on the terminal, as `create-admin` does for any account but the one named by
  `CMP_ADMIN_USERNAME`. Where nobody can type, the command says so and changes nothing.
- **If you run a server:**
  - Before you update, check that `CMP_MIN_PASSWORD_LENGTH` is between 8 and 64: otherwise the page and every
    `manage_users.py` command stop and name the setting.
  - On an installation with no administrator yet (a fresh install, a script that builds test servers), check that
    `CMP_ADMIN_PASSWORD` has the minimum's length: otherwise the page and `manage_users.py bootstrap` stop with
    the reason. A container still reports healthy: look at the page, or at its log.
  - Once an active administrator exists, the start no longer reads `CMP_ADMIN_PASSWORD`: remove it from `.env`.
  - If you ever ran `reset-password` while `CMP_ADMIN_PASSWORD` was set, that account has the administrator's
    password: reset it again, and change the administrator's.
  - An account given a shorter password while the setting was lower keeps it until it is reset (the Users page,
    `reset-password`).
  - If the start ever stopped with a `UnicodeDecodeError` on `CMP_ADMIN_PASSWORD_FILE`, the log and the page showed
    one byte of that password: change it if it is in use.

### The study definition can hold a study's privacy choices

- **A section `privacy` of the study definition** holds what a study asks for the documents made from it: the
  smallest count they give (k), the outcomes declared followed to the event, the declaration that its rows are not
  people (animal data, simulated data, the tutorial cohort, a teaching set), and the word the documents use for its
  rows. No screen sets it yet: this fixes the file format and its reader, so that the Data privacy settings to come
  change no study file. It holds whole numbers and ids of closed lists only: no reason in words, no date and no
  name.
- **The choices are part of a revision, and select no row.** They are outside the study's fingerprint, so no result
  goes stale for one, and inside the file's checksum. A change of them alone is said for itself ("privacy choices
  changed since revision 2") and is saved as the next revision.
- **They never travel, and they are one study's.** A study definition prepared for sharing and the configuration
  files leave the section out, and a configuration file that holds one is loaded without it, with a notice. In a
  session, the choices are kept with their study, apart from the configuration: a dataset of another study loaded
  afterwards starts without them, where the criteria stay. When a session does not hold the choices that its
  study's latest revision holds, the study's strip says that a revision saved now would not hold them, and offers
  to load the revision.
- **A section this version cannot read refuses the whole file,** in words that quote nothing of it: a key or a
  value written by a later version, a k below 5, a value of the wrong kind, the same choices written in another
  order. Nothing is skipped: a k of 20 written as text and ignored would apply 10.
- Nothing changes for a study without the section, which keeps its fingerprint and its checksum.

### Accuracy of a test: a measure is written one way, on the page and in the Word dossier

- **The Word dossier writes the measures of a test's accuracy as the page does.** Its table read "Sensitivity |
  0.861 | 0.781 to 0.916", "NPV, at the share in these data (10.9%) | 0.98 | 0.967 to 0.988" and "LR- | 0.164 |
  0.1 to 0.266" under a page that read 86.1% (95% CI 78.1% to 91.6%), 98.0% and 0.100 to 0.266. It now writes a
  share as a percentage, a ratio with the decimals of its bounds, the area under the curve to three decimals, and
  each measure under the page's name (*Negative predictive value*, *Negative likelihood ratio (LR-)*): for a
  score, for a yes/no test and for a table typed. The page's table of every measure and the dossier's table are
  built from one list; the estimates themselves do not change.
- **A share next to 0% or 100% takes the decimals that show its distance to it,** and its bounds with it, on the
  page and in the dossier. 2,499 of 2,500 read "more than 99.9%", and now read "99.960%". 9,990 of 9,991 read
  "more than 99.9% (95% CI 99.9% to 100.0%)", where the upper bound is 99.998%: it now reads "99.990% (95% CI
  99.943% to 99.998%)". No bound below 100% is written "100.0%", and none above 0 "0.0%".
- **An area under the curve of 1 is written without an interval.** Where a score separates the two groups without
  overlap, the result read "1.000 (95% CI 1.000 to 1.000)", as if the area were known exactly: the DeLong interval
  has no width there. No interval is written, and a warning says why. An area next to 1 keeps the decimals that
  tell it from 1 (0.9997 read "1.000"). In the Word dossier the row has the page's name, *Area under the ROC curve
  (AUC)*, with the interval's method beside its bounds.
- **No interval either for an area where one group holds a single participant:** the DeLong interval needs two in
  each group, and read far too narrow ("0.400 (95% CI 0.222 to 0.578)" for one participant with the condition among
  30 without). A warning says so. Nor is the direction of the test read from that one participant: the plan said
  that the data contradicted the direction chosen, or quoted that interval; it now says that these data cannot
  show which way the test points.
- **The plan says when the area will have no interval.** Without a cut-off, its step read "The area under the ROC
  curve with its 95% interval, and the curve" where the result writes the area alone: one participant in a group,
  two groups that do not overlap, a score that holds one value where the reference standard is recorded. It now
  reads "without an interval", and the plan says why. For a score that holds one value, the plan quoted "AUC 0.50,
  95% CI 0.50 to 0.50" and said that the test hardly separates the two groups; it now says that the score cannot
  tell participants with the condition from those without, and to check which participants had the reference
  standard. The result's warning says that the area is 0.5 by construction. The plan, the result and the Word
  dossier read one rule.
- **The same rule on Visualize's ROC curve and for a logistic model.** The legend of Visualize's ROC curve read
  "AUC = 1.000, 95% CI 1.000 to 1.000, DeLong" for two groups that do not overlap, and "AUC = 0.400, 95% CI 0.222
  to 0.578, DeLong" for one participant with the condition among 30: it now reads "AUC = 1.000, no DeLong interval
  for these data". A logistic model with a single event (or a single participant without the event), or whose
  fitted probabilities separate the two groups, wrote its apparent AUC with such an interval: it now writes the
  area alone.
- **A ratio with a very wide interval keeps three figures for each number:** a diagnostic odds ratio read "441.0
  (8.0 to 24,372.7)", and now reads "441 (7.98 to 24,373)".

### Accuracy of a test: the 2x2 table of a paper, typed

- **Counts from: Numbers I type**, under *Accuracy of a test* > *Positive or negative*, is a calculator for the
  2x2 table of a paper or of another study: four counts laid out as the table (the test's result in the rows, the
  condition by the reference standard in the columns), their margins written under them to compare with the
  source's. The result follows the numbers: sensitivity and specificity with their intervals, predictive values
  where the sampling allows or at the prevalence you give, likelihood ratios and the diagnostic odds ratio, by
  the same computation as a yes/no test of the dataset. A link opens it from *Which test?*.
- **What the table cannot be** is refused with its reason: no participant with the condition, or none without it;
  a test always positive, or always negative. A test positive more often without the condition than with it is
  said to point the other way (its two rows, or its two columns, may be exchanged). A table typed the other way
  round, the condition in its rows, shows in its totals only: they are written under the grid, to compare with the
  paper's.
- **It can be added to the study dossier,** as every calculator's result, with where its numbers come from. The
  Word dossier writes its measures and its table as it writes those of a yes/no test of the dataset.
- **Privacy:** the counts of a table typed are counted as participants', under the rule of a table of the dataset.
  With fewer than 10 on a side of the reference standard, the Word dossier writes the calculation's title and its
  source, and neither its four counts nor a measure. It does the same for a table typed that holds the four
  counts, in any order, of a table it does not write: the table of an accuracy result computed on this dataset
  since it was loaded (a cut-off found on the data that calls fewer than 10 participants to one side, typed back
  as a table), or another table typed that is held back (the same counts typed again with rows and columns
  exchanged). The calculator says beforehand when a side is too small, and the Study dossier page says which
  table is not written, and why.
- **In the study dossier, the accuracy of a test is titled by the form of its test:** *Diagnostic accuracy of a
  score* and *Diagnostic accuracy of a yes/no test*, where two results of the same columns both read "Diagnostic
  accuracy"; a table typed is *Diagnostic accuracy of a yes/no test (numbers typed)*. A result added before keeps
  its title until it is added again.
- **A share with the condition next to 0% or 100% is written with the decimals that show it** in *Accuracy of a
  test*, for a test of the dataset too: 24 of 50,000 read "0.0% (a series)" beside a negative predictive value of
  99.992%.
- **The interval of a share of 0% or 100% ends at 0 or at 1 exactly.** For 12 of 12, the Word dossier wrote
  "1.00000000 (0.75750599 to 1.00000000)": the bound was 0.9999999999999999.
- **The prevalence where the test will be used** stands under the question on how the participants entered the
  study: beside it, its label wrapped onto two lines in a narrow window.
- **One engine for the measures of a 2x2 table.** An older function that computed them by other rules (a
  sensitivity of 0 where it has no value, no interval for a likelihood ratio) is removed; nothing on a page used
  it.

### The calculators' results can go into the study dossier

- **Add to the study dossier** now stands under the result of each calculator (one rate, two rates and their ratio,
  observed against expected, a share from numbers you type), under the line *From the numbers typed*, which writes
  the numbers with their names ("15 events over 1,200 person-years (group compared) against 4 over 1,000 (reference
  group), rates per 1,000 person-years"). A calculator's result was not kept, and could not be added.
- **Where the numbers come from (optional)** is the last field of each calculator: a publication and its table, a
  report, a count of your own and its date. It is written with the calculation, as typed. The same numbers are one
  item of the dossier: a source typed after adding replaces the one kept (**Update the source in the study
  dossier**).
- **A calculation is kept apart from the results of the dataset.** It read no data: it is never stale, has no
  analysis population and no number analysed, and the participant flow does not count it. Like a result, it is
  cleared when another dataset is loaded. The Study dossier page lists it under *From numbers typed by hand*, with
  a chip "typed"; the Word dossier writes it in a section of its own, **6. Calculations from numbers typed by
  hand** (the references become section 7), with the numbers typed, their source and the result.
- **The Word dossier computes each calculation again from its numbers,** by the same method as the page, so the
  two give the same result. What the numbers are taken to be is said as a note (the events as first events, the
  expected number as known, the reference share as fixed beforehand).
- **Privacy:** numbers typed and where they come from are kept in the session only, and go with the dataset:
  loading another dataset or signing out clears them. They are never logged (an error logs its type only), and are
  never in the trace, the study definition or the results of the dataset. The Word dossier writes them exactly,
  small counts included, as it writes counts: its rules for small groups read the results of the dataset, not
  numbers you type.
- **A share against a reference reads the same whatever its source.** The dataset's share is written in the
  dossier as a typed one is: "Share: 30.0% (30 of 100; 95% CI 21.9% to 39.6%, Wilson); against a reference of 20.0%:
  p = 0.017 (exact binomial test, two-sided); 10.0 points above the reference" (it read "observed proportion
  (reference 0.2) = 0.3 ... n = sample: 100"). Its title is *Share against a reference*, the page's words (it read
  "One-sample proportion").
- **A share next to 0% or 100% is written with the decimals that show it,** on the page and in the dossier: 24 of
  50,000 against 0.02% read "0.0%" against a reference of "0.0%" beside p < 0.001 (now "0.048%" against "0.020%").
  The headline says "equals the reference" only when it does. A reference next to 0% or 100% takes its own
  decimals beside a share far from it (3 of 10 against 0.04% read "against a reference of 0.0%").
- **The standardised ratio's test is named by its rule** ("exact Poisson test, twice the smaller tail"): it agrees with
  the exact interval, and R's `poisson.test` computes its p-value another way (0.128 where this gives 0.165 for 25
  observed against 18.4 expected). Fewer than 1 event expected is said with the result wherever it is written.
- **The Word dossier's first section** reads "Trace integrity: intact (the hash chain holds)".

### An analysis spec refuses an option value it does not know

- **A spec of the accuracy of a test or of the stratified analysis** read back with a sampling, a form, a cut-off's
  mode, a direction or a design that this version does not know is refused with the option named ("written by a
  later version"), where it was read as its own. Nothing a user sees changes: no such spec is written yet.

### The study dossier: a typed cut-off that calls few participants is written without its value

- **A cut-off typed beforehand that calls fewer than 10 participants to one side** is written in the Word dossier
  with its 2x2 table and its measures, and no longer with its value: typed at the largest score of 400
  participants, "3,987" was that participant's score, in the result's title ("positive at least 3,987"), in the
  table's row and, as "3987", in the settings line. The three now read "a cut-off fixed beforehand, not written: it
  calls fewer than 10 participants positive", "Test positive" and "not written". A cut-off that calls 10 or more
  to each side is written as before, and so is a yes/no test, whose positive value is a code of the data.

### Accuracy of a test: a yes/no test, and predictive values by the sampling

- **A test whose result is already positive or negative can be assessed** (*Accuracy of a test*, which drops
  "(ROC)"): "The test's result is: A number / Positive or negative". For a yes/no test, the reference standard, the
  test's column and the value that means a positive test (offered when one reads so) give the 2x2 table on the
  rows where both are recorded, with sensitivity, specificity, likelihood ratios and the diagnostic odds ratio. No
  curve and no AUC: a yes/no test has one point. The list of tests held numbers of three values or more only.
- **Predictive values are read by how the participants entered the study,** asked for a score and for a yes/no
  test: at the share with the condition in the data for *a series* only; at a prevalence given whatever the
  sampling. Before, they were given at the share in the data whatever the sampling: a test of sensitivity 85% and
  specificity 90%, read on 100 participants with the condition and 100 without, sampled apart, gave a positive
  predictive value of 89.5%; where 2% have the condition, it is 14.8%. The question starts at *Not stated*: **a
  result at a cut-off no longer shows predictive values at the share in the data, nor the share classified
  correctly, until it is answered.**
- **Numbers that change:**
  - *A predictive value at a prevalence given has an interval,* carried from its likelihood ratio's (Mercaldo's
    logit interval), the prevalence taken as known. With no false positive among 8 participants without the
    condition, it read "100%" at a prevalence of 2% where the data allow 4.9% to 100%.
  - *A likelihood ratio at a zero cell has the one bound the data leave* (Koopman's score interval, computed by
    root-finding: the library's own is wrong whenever a share is 100%). "LR- 0" stood without an
    interval or a word (now "0, at most 0.142" where 30 of 30 participants with the condition tested positive and
    24 of 30 without it negative); a ratio without an upper bound read "undefined" (now "no upper bound, at least
    2.5"). Simel's log interval stays wherever it has a value.
  - *No likelihood ratio when the test calls no one positive, or everyone:* "LR- 1.00 (1.00 to 1.00)" was written.
    No diagnostic odds ratio either, nor for a table with no one on a side of the reference standard; and no
    predictive value at a prevalence given (the prevalence itself was written, without an interval, as if it were
    exact).
  - *A prevalence of 0 or 1 is refused* (a predictive value is then 0% or 100% whatever the test).
- **Partial verification is said from the data:** when those who tested positive had the reference standard more
  than 1.25 times as often as those who tested negative (or less than 0.8 times), the plan and the result give the
  counts and which way sensitivity and specificity then err (Begg & Greenes 1983); the likelihood ratios and the
  predictive values at a prevalence given err with them, and the share with the condition among those who had the
  reference standard is then no prevalence, even in a series. With few participants they add that the difference
  may be chance. When one test result never had the reference standard (biopsies after a positive screen only),
  they say that sensitivity and specificity cannot be read from the data.
- **A sample taken apart says so in its result:** sensitivity and specificity may read higher than where the test
  will be used (Lijmer et al. 1999).
- **Indeterminate results:** the help of a yes/no test and the handbook say how to read them (the test on its
  definite results, then with them counted as positive, and as negative; Shinkins et al. 2013).
- **A small prevalence reads as typed** ("0.04%" for 1 in 2,500, which read "0.0%" beside "100.0% (95% CI 100.0%
  to 100.0%)", now "99.9933% (95% CI 99.9893% to 99.9958%)").
- **The prevalence where the test will be used** stands beside the question, no longer folded under "More
  options"; both are asked with a cut-off only (the curve and its AUC do not depend on them).
- **The study dossier** writes a yes/no test's 2x2 table with its measures, and the table of a score at a cut-off
  beside its measures (STARD item 23); the diagnostic odds ratio, whose zero-cell warning was written without it;
  how the participants entered the study, beside the predictive values. One rule for a side of the reference
  standard, whatever the index test: with fewer than 10 participants on a side, neither the table nor a measure is
  written (a yes/no column cut from a score would otherwise write what the score's block holds back). A result
  that cannot be written no longer stops the Word download: a line says so in its place. A character a Word
  document refuses (a vertical tab pasted into a value, a NUL of a fixed-width export) is replaced, where it
  stopped the download of every section.
- **A diagnostic result has its record** (the table, each measure its sampling supports, the AUC, the cut-off): a
  cut-off found on the data and the ends of its range are marked as one participant's.

### How the participants entered the study: each analysis reports what the design supports

- **The stratified analysis, the 2x2 panel and the pooled 2x2 of imputed data ask "How did the participants enter
  the study?"** and report only what the answer supports. Before, the stratified analysis gave a risk ratio whatever
  the sampling, and the 2x2 panel set to *case-control* still showed the risk ratio, the risk difference and a number
  needed to treat beside a note that they cannot be estimated. In a case-control sample the "risk ratio" measures the
  share of controls drawn: from one population whose risk ratio is 2.00, case-control samples gave adjusted "risk
  ratios" of 1.50, 1.98 or 1.19 depending on the number of controls, while the odds ratio stayed between 2.39 and 2.53.
  - *Not stated* (where they start): the odds ratio and the test of the association, which every sampling supports.
  - *Followed over time* (a cohort; a randomised trial): risks, their ratio and difference, and the number needed to
    treat for a trial only (it reads as the effect of an intervention).
  - *At one point in time* (cross-sectional): prevalences, the prevalence ratio and difference.
  - *By their outcome* (case-control): the odds ratio only; the stratified table then reads by cases and controls.
  - The design is part of the result's settings; the dossier writes it, and a result kept before the design was
    asked is written as it was, with "Study design: not recorded".
- **Each test that the strata are alike stands beside its own measure:** a new Woolf test for the risk (prevalence)
  ratios, Breslow-Day for the odds ratios. Breslow-Day stood beside the risk ratio: in simulated cohorts of four
  strata of 800 with a common risk ratio and baseline risks from 5% to 45%, it said "the strata differ" 42% of the
  time, since the odds ratios differ when the baseline risks do. When the two tests part, either way, the result
  says so, and gives that reason only where the reference group's risks differ between the strata (at one baseline
  risk a common risk ratio is a common odds ratio).
  - Woolf's test reads the strata with an event in both groups. A stratum with events in one group only (a ratio of
    0, or without an upper bound) is counted beside its verdict; when Breslow-Day reads it and finds that the strata
    differ, or when Woolf's test cannot run, Breslow-Day's line and its chip stand in.
  - A stratum's ratio without an upper bound (no event in the reference group) reads "no upper bound", as its odds
    ratio, where it read "not estimable".
- **An adjusted risk (prevalence) difference** with Sato's variance in the Details, in percentage points, beside the
  strata's own differences (on the UGDP table of Rothman, Greenland & Lash 2008: 3.5 points, 95% CI -2.8 to 9.7; the
  risk ratio 1.33, 0.80 to 2.20; Woolf p = 0.51). When every stratum lies at the edge (a difference of -100 or +100
  points) Sato's variance is 0, and no interval is given where one read "-100 to 100".
- **The change in estimate is read as the design reads it:** chance, not confounding, in a randomised trial; the
  odds ratio with the matching's caveat in a case-control sample.
- **With imputed data and a zero cell,** the summary and the dossier give the pooled chi-square test (D2) where they
  gave the risk difference, which a case-control sample does not support.
- **The 2x2 panel's button** carries the design to the stratified analysis with the other choices.
- **The number needed to treat says which way the difference goes:** "for about every 10 participants in
  'Intervention' rather than 'Control', one event fewer". It read "about 10 people ... per one additional event"
  whatever the sign, of an intervention that prevents one.
- **The 2x2 panel:** the design's ratio first, as in the stratified analysis; the question on a row of its own (the
  trial's label was cut); the risk difference in percentage points; a zero cell's correction named for the ratios
  the design reads, once.

### The summary table's significant p-values readable in the dark theme

- **The Analysis tab's summary table** marks a p-value below 0.05 with a pale green background, and set no text
  colour: in the dark theme the text stayed white and could not be read. It now takes a dark green text with its
  background, in both themes.

### The analysis plan refuses what it cannot read

- **A spec or a record of the analysis plan holding a key this version does not know is refused** with its reason,
  never read as if the key were not there (a check of a package then reads "not run").

### Formulas and criteria are computed in a worker with a time limit and a memory limit

- **Every formula and every criterion is computed in a separate worker process, stopped when it takes longer than 30
  seconds or needs more than 2,048 MB.**
  - **What used to run in the server's own process, which every user shares:** a formula typed on Enrich, an AI
    engine's suggestion tried on the data before it is offered, a declared derived variable's check and fills, the
    criteria of the analysis population and of Validate, those of an uploaded study configuration or trace, and the
    steps of a replay.
  - **What could hold or end the server for everyone:** a pattern that backtracks (`(a+)+$` on one long value of a
    free-text column read as objects, where Python's pattern engine holds the process while it searches), or a formula
    whose steps each stay within the evaluator's budget but together hold more than a gigabyte (`np.where(df['site']
    == 'Alpha', df['site'].str.pad(95), df['site'].str.pad(96))` on a million rows).
  - **Now:** such an expression is stopped, and the page says which limit stopped it. Nothing is changed, and the
    other users do not notice. A stop is remembered: the same expression on the same table is refused at once, and
    the page says it was stopped earlier. After a second of waiting, a line says "Computing a formula or
    criterion..." where the computation was started (under Compute & Preview, under Validate's criterion form, else
    at the top of the page); Stop or a click elsewhere ends the wait and the worker. A ticked criterion is computed
    in the run that follows the tick, under that line, rather than before it.
  - **When no worker can compute:** the sidebar says "Population not computed" and the page carries on, so its
    navigation, Settings and Log out stay usable; the analyses see no row, never rows the ticked criteria may exclude;
    a page that needs a formula or a criterion says why in the line's place, with Try again; an AI engine's
    suggestion says "Not tried on your data yet". The pool is asked once in that run, and again at the next.
  - **The results are the same as before:** the worker computes with the same evaluator, on a copy of the columns the
    expression reads, and the test suite computes every criterion, formula and check through the worker's channel,
    with the same rows and values.
  - **The limits on each system:** on Windows, the memory limit is a Job Object, which also ends the worker with the
    server and keeps it from starting a process; on Linux, it is a limit of the worker's data, and the system's
    out-of-memory killer takes the worker first; on macOS, only the time is limited.
  - **The settings:** `CMP_FORMULA_SECONDS` (30), `CMP_FORMULA_MEMORY_MB` (2,048) and `CMP_FORMULA_WORKERS` (2). The
    server needs up to workers times memory beyond its own, which the log says at start when it is more than half the
    machine's; a table larger than half the memory limit is not sent. A worker ended after a stop is replaced in the
    background. When no worker can start, formulas and criteria are not computed, and the log says why in fixed
    words; they are never computed in the server's process instead. `CMP_FORMULA_IN_PROCESS` does that, for
    development only: it removes both limits, so it must never be set on a shared or production server, and the log
    warns while it is on.
  - **What a worker holds, and what it does not stop:** it holds no setting or key, and keeps nothing of a table
    between two expressions. Its answers are read by a reader that takes back values and errors and nothing else. A
    worker serves every user in turn, and the evaluator offers no function that reads memory it was not given, or a
    file: a test keeps it so. It does not stop code that got past the evaluator's whitelist from reading files or
    using the network: the whitelist remains the barrier against running code, and the worker the one against holding
    the server.
  - **The server's log holds no formula's text:** two debug lines that wrote it, or its parts, now give their
    lengths.
- **A formula's subtraction of two dates is computed by the evaluator, with its checks**, and only read in days by a
  helper: before, the helper itself subtracted, out of the checks' sight.
- **The quality dashboard and the criteria let "no worker" through:** a failure swallowed there would have been kept
  with the audit, which is cached by the data.

### Dependency updates: Streamlit 1.67, pypdf 7, google-genai 3 and seven others

- For a known vulnerability: opentelemetry-api 1.45.2 (CVE-2026-126360), which the Anthropic SDK uses; no pull
  request named it.
- Updated in `uv.lock`, as Dependabot proposed: Streamlit 1.67.0 (every plot type of Visualize and the z-score tab
  read in the browser, light and dark), pypdf 7.0.0, which reads the PDF documents of the AI engine's library,
  google-genai 3.0.0, the SDK of the Gemini connector, pandas 3.1.1, pyarrow 26.0.1, pydantic 2.14.3, openai 3.46.0,
  anthropic 2.6.0 and langchain-core 1.7.6; for development, ruff 0.17.4, which the pre-commit hook follows.

### Privacy: what the exports and the dossier hold, and who confirmed the AI engine's data sharing

- **Explore > Visualize says what each file of a figure holds.** The interactive figure (HTML) and its JSON hold the
  data behind the figure: for most plots each participant's exact value, even under a histogram's bars or a box,
  and the columns chosen for the tooltip (an identifier too); the cohort files are the rows, every column, not only
  the two drawn. Nothing on the page said so, and the caption offered "publication-quality figures, standalone
  interactive graphics". The expander now says first that the image the camera icon saves is the one for a
  publication (the figure as drawn, without its tooltips; after a zoom, the points out of view stay in it, hidden,
  so it is saved at the full view), then that the files below hold the data, to share only where the dataset
  itself may go; each button says what its own file holds.
- **The server log keeps each confirmation of the AI engine's data sharing**: who ticked or unticked the box, for
  which recipients, and when; never what is sent. The confirmation lives in one browser tab, so an organisation
  asked whether study data went to a cloud provider on a given day, and by whom, had no answer. A sign-out ends each
  confirmation with a line of its own, and an engine that starts under one writes a line too: a confirmation is a
  permission, the start says that data could then be sent. These lines have a logger of their own
  (`cohortstudio.audit`) at INFO, which `CMP_LOG_LEVEL=WARNING` silenced without a word; `.env.example` says how
  to keep that log under Docker, where it lives with the container. A name, or an Ollama server's answer, can no
  longer break a line of the log: every character that is not printable is written as its escape (a line separator,
  a terminal's escape), and an answer that is no readable address names its recipient "an address that cannot be
  read", still to be confirmed (a "[" in it stopped Settings' AI card with an error).
- **The Word dossier keeps a cut-off found on the data to the page when it calls fewer than 10 participants to one
  side.** Found by Youden's J, such a cut-off is the score of the participant it calls positive, or of a few, and
  the measures at it read them one by one: the dossier wrote "positive at least 412", with its sensitivity and its
  predictive values. Its value, its range and its measures are now left out, with a line that says so, and an end
  of its range with fewer than 10 participants beyond it is named by where it lies. The same holds for a side of the
  reference standard: with fewer than 10 participants with the condition, or without it, the AUC and the measures
  at any cut-off rank them one by one (the dossier wrote "AUC 1 (1 to 1)" beside one participant with the
  condition, who had the largest score). A cut-off typed beforehand is written as before, and the page shows
  everything, as it did.
- **Two more exports say what they hold, and one holds less.** Epidemiology > Z-scores wrote every column of every
  row (an identifier, initials, a birth date) for the z-score of one variable: its file now holds the row number,
  each variable with its z-score and the reference grouping, and its button says it holds one value per participant.
  Validate's comparison of two datasets writes both whole beside the summary of what differs: the page now says so
  before the click. A clustermap whose labels are hidden no longer writes them in its file: every sample's identifier
  was there, on its axis and in its heatmap, though none was shown.

### Visualize: the smooth density draws again, and every figure reads in the dark theme

- **Histogram > Representation > "Smooth Density (KDE)" draws its curves again.** It called Plotly's
  `figure_factory.create_distplot`, which Plotly 7.1 no longer has, and the mode stopped with an error. Each group's
  density is now a Gaussian kernel density with Scott's bandwidth, as before, drawn from three bandwidths below its
  smallest value to three above its largest, where it falls to about nothing.
- **In the dark theme, a figure's axes, ticks and titles are readable again.** The page paints each figure with its
  own template (white paper for the default one), while Streamlit's theme coloured the ticks and axis titles light:
  they nearly vanished. The figure now keeps its own template in both themes.

### Hypothesis tests & epidemiology: two tabs, one analysis at a time

*Diagnostic accuracy & agreement* and *Paired, rates & stratified* stacked eleven analyses on two long tabs, each
with its own form and button, the first columns of the file already chosen. They now follow Survival & regression.

- **One analysis is open at a time**, chosen by **Question** at the top of the tab. Diagnostic accuracy & agreement:
  *Accuracy of a test (ROC)*, *Agreement of two measurements* (Bland-Altman and the ICC, one Run), *Agreement of two
  raters (kappa)*. Paired, rates & stratified: *Paired measurements* (a number, or yes or no), *One group against a
  reference* (a mean, or a share), *Stratified (Mantel-Haenszel)*, *Rates (from counts)*. Each keeps its choices and
  its result while another is open.
- **Nothing is preselected.** The first columns of the file gave a treatment arm as reference standard and age
  against height. A second column's list puts first the columns named like the first.
- **Before you run: the plan** (Guidance on) says what Run will do, on how many rows, and what to check: rows left
  out for a missing value, a direction the data contradict, two columns that do not hold the same values, a
  reference equal to the data's own mean, strata too small. Run is disabled only while nothing can be computed.
- **A result reads the estimate first**, with its 95% interval, then the test, then the counts, and one sentence
  saying what was compared and which way. The statistic, the effect sizes, the assumption checks and the method are
  folded under Details. p-values are written "< 0.001", no longer "1.5e-43" or "0".
- **Every analysis of the dataset keeps its result** with what it was computed on, and can go to the study dossier.
  Kappa, the ICC and the share against a reference vanished at the next click, and the stratified analysis had no
  such line. After a change of the choices, the page says which choices the last result belongs to.
- **The calculators** (rates, the ratio of two rates, observed against expected events, a share from typed counts)
  start empty, have no button, and say under their result that it comes from the numbers typed, not from the dataset.
  Rates are shown per the person-time unit you name.
- **Accuracy of a test** asks which way the test points (the condition more likely when it is higher, or lower) and
  shows the median with and without the condition. The cut-off is none by default (the curve and its AUC), a value
  fixed beforehand, or the one found on the data, said to be exploratory. Predictive values are given at the share
  with the condition in the data, and at a prevalence only when you type one.
- **Agreement of two raters** asks whether the categories are names or ordered grades, and for grades shows the
  order the weights read, which you can correct.
- **Stratified** asks for the outcome and its event, what is compared and its **reference group** (as the 2x2 panel
  of the Analysis tab does), then the variable to adjust for. The strata table is headed in words.
- **With imputed data selected**, each analysis says what it reads, in place of one note for the whole tab.
- **Analysis type** and **Transform numeric variables** moved into the Analysis tab, the only tab that reads them.
- **Links open the analysis they name.** "Which tab do I need?" is a map whose buttons open a tab and its analysis;
  "Which test?" opens the analysis it recommends and lists the questions its four cannot reach (accuracy,
  agreement, strata, rates); Survival & regression links to the 2x2 panel, to the stratified analysis and to the
  rates; the 2x2 panel links to the stratified analysis, and carries its outcome, its event, its groups and its
  reference group there (the variable to adjust for is left to choose).

**Results corrected with it:**

- **A marker that falls with the condition** (a low ejection fraction) was read as rising with it: the cut-off found
  called everyone positive and the AUC fell below 0.5. Choose *lower*: the test is positive at most the cut-off.
- **A cut-off that calls everyone, or no one, positive** stopped the analysis on a division by zero. The predictive
  value that has no value is left empty, with the reason.
- **Predictive values "at prevalence 0.502"**: the prevalence field kept the share of the first column's first value
  when the reference standard changed, and the result reported it. The one-sample test kept a reference value the
  same way (the mean of the first numeric column). Both fields start empty and are cleared with their column.
- **A weighted kappa took the alphabetical order of the labels as the order of the grades** ("mild", "moderate",
  "severe" by luck; "high", "low", "medium" not). The order is shown and can be corrected, and is kept with the
  result.
- **Kappa was 0 when one rater's codes were whole numbers and the other's decimals** (2 against 2.0): the categories
  are now compared by value. The cross-table holds the same categories on both sides, so that its diagonal is
  agreement when one rater never uses a category. With a missing rating the table was not square and kappa
  stopped: it reads the participants rated by both.
- **McNemar's test paired two columns of different values by alphabetical order** ("Yes"/"No" against "1"/"0"). It
  now asks for two columns holding the same two values, and which value is counted.
- **A stratified analysis whose homogeneity test could not be computed read "heterogeneous across strata".** It reads
  "not tested" when fewer than two strata hold both groups and both outcomes, or when the combined odds ratio is 0
  or has no value.
- **A result's own warnings were not shown** on these tabs: the pairs a signed-rank test leaves out, fewer than 10
  pairs that changed, a difference that changes with the size of the measurement.
- **A pooled paired or one-sample t-test stamped every row of the population as analysed**; it gives the rows its
  imputed datasets read.
- **"0 events" in the reference group gave an infinite rate ratio**, because 0 also meant "one rate only". One rate
  and two rates are now two settings; with no event in the reference group the ratio reads "no upper bound", with its
  lower bound.
- The dot on the ROC curve is the 2x2 table's own point (it was the nearest threshold of the curve, another point for
  a typed cut-off). A benchmark (Landis & Koch, Koo & Li) is read on the interval, in Details, and not given for a
  weighted kappa. "Subjects" became "participants".

**Corrected on the rebuilt tabs** (statistics and sentences):

- **The two tests of a stratified analysis read the strata that hold both groups and both outcomes.** A stratum in
  which every participant had the event has no odds ratio of its own; counted among the strata compared, it gave the
  Breslow-Day test a degree of freedom too many (p = 0.48 where the informative strata give 0.33), and a stratum of a
  single row left both tests without a value. The result says how many strata the tests read and how many rows the
  tables hold; the combined odds ratio is unchanged, and the risk ratio still reads every stratum. When the strata
  differ, it is said beside the combined ratio, not under it.
- **The caution under a cut-off found on the data could say the opposite of the result.** With *lower* chosen, the
  functions read the reversed marker and their own words were shown as they were ("higher values go with the other
  level... Take the other level as positive", which gives the accuracy for the absence of the condition). A grade
  from 1 to 5 whose best cut-off is 5 read "nearly no one is called positive" with a third of the participants called
  positive. The caution is now written from the result, in the words of the direction asked, and kept with it.
- **With imputed data selected, the plan of the pooled paired and one-sample t-tests described the complete-case
  analysis**: "1,023 of 1,206 rows" and "183 rows are left out" above a test that reads all 1,206, and "ready" above
  the signed-rank summary, which is not pooled and has no Run. The plan counts what the imputed datasets give, says
  how many values are imputed, and names a column that was not.
- **The sentence under an AUC counted ties as wins**: "in 66 of 100 pairs the one with the condition has the higher
  value" for 51 pairs, with 30 ties. The three shares are counted.
- **The plan said "the direction fits" for higher and for lower on the same data** when the test separated nothing.
  It now says so only by its silence: it speaks when the data contradict the direction, or do not show one.
- **A weighted kappa of grades written in words no longer starts from their alphabetical order** ("high, low,
  medium, none" under a plan that read "ready"): the order is offered when the grades say it (numbers, Roman
  numerals, IX after V), and placed by the user otherwise, before Run.
- **The change in a yes/no characteristic names its value** in the dossier ("-0.0625" read "0.0625" with the other
  value counted, and nothing said which).
- **Two values that differ by a hidden space are written apart** ("`Yes`" and "`Yes␣`") in the sentence that refuses
  them, and the column can be cleaned from the plan, for two raters as well.
- **Kappa and the ICC at their edges:** kappa's interval stays within -1 and 1 (19 of 20 in the same category gave up
  to 1.09); a rater who uses one category gives "0 by construction" in place of an interval of no width; two
  constant columns are refused in the plan (the headline read "ICC nan", benchmark "excellent"); the note on 90% of
  participants in one category asks for the same category.
- **Smaller:** a reference is compared with the data's own mean for the mean and with their median for the typical
  value, and asked about ("was it read from them?"); how rough the limits of agreement are is computed for the
  number of pairs (1.24 SD at 10 pairs, not "about 0.65"); "1" is offered as the value that means present beside 0
  only; the stratified result says how many rows it read; p-values below 0.001 are written so in "How to read this"
  and in the normality line as well.

**Lighter, and written one way** (the same two tabs):

- **The map folds when it opens an analysis.** A button of "Which tab do I need?" opened its analysis below the
  open map, off the screen.
- **A disabled Run says what is missing** in its help, with Guidance off as well: the plan is not drawn then, and
  nothing said why Run was grey.
- **One "How to read this" per Run.** *Agreement of two measurements* gives two results from one Run: each is
  named in its first figure ("Bland-Altman: mean difference", "ICC(2,1)"), and one reading follows the last. The
  share against a reference, a single rate and two rates without an event have their reading too.
- **Said once.** What is true of an analysis whatever the data (a change within one group is no treatment effect,
  count first events, the expected number is taken as known) left the plan and the top of each result for "How to
  read this". The numbers typed in a calculator stand in its fields and in the line under its result, no longer
  in the figures between them. A plan gives its rows once when every step reads the same rows.
- **The method is inside Details everywhere**: it stood in full under the accuracy result, the share and the
  calculators.
- **Numbers.** An estimate and its interval are written with the same decimals, those the bounds need and never
  more than one beyond the estimate's ("3.125, 95% CI 0.996 to 12.935", where the estimate read "3.12";
  "-0.071, 95% CI -0.694 to 0.552" for a difference next to none), in every result of the two tabs and in "How
  to read this"; an AUC, a kappa and an ICC take three decimals with their intervals; the sentence under a result
  repeats the headline's figure ("5.5 lower" stood under "-5.50"); thousands are grouped at any size and the
  whole part is no longer rounded (a statistic of 60,962.5 read "61,000"); a half is rounded away from zero,
  in a p-value too (McNemar's exact 0.0625 read "0.062"); no exponent is left ("+9.37e+04", "3.65e+06", and
  "2.47e+03" in "How to read this"); a p-value next to 0.05 takes the decimals that tell it from 0.05 (0.0499
  and 0.0501 both read "0.050"); the table of every accuracy measure is in percentages, as the headline; the
  limits of agreement and their intervals share their decimals ("20.17" stood over "95% CI 19.4 to 21.0"); the
  plans write a number by the same rule as the results (a plan said that a score "runs from 174 to
  2.802e+04").
- **Tables.** The cross-tables of kappa and of McNemar's test are headed by the categories, the caption naming
  the two axes; McNemar's has its totals.
- **Rates.** The sentence states the result ("The group compared has 3.125 times the rate of the reference
  group"), where it named its methods; the figures are labelled "Rate, group compared" and "Rate, reference
  group"; the second row of fields no longer repeats "(reference group)".
- **Words on the screen.** "Last result here" names the options as the page labels them ("Names without an
  order", not "names"). When "Which test?" recommends a signed-rank test, its link opens the page on that
  summary (it opened on the mean, and Run gave the t-test), and the recommendation says what the test
  supposes (differences that are roughly symmetric) and that it is not pooled with imputed data. The Terms of
  each analysis hold the tests it runs. "Create new variables" in an empty state opens Enrich on that tab.
- **The dossier writes what the page writes:** "mean difference" and the slope with its two readings for
  Bland-Altman (it read "Proportional bias", and its warning "consider ratios or log scale"); the
  Cochran-Mantel-Haenszel test by its name, which group is compared with which, and how many strata the tests
  read; "number counted" for a share (it read "successes"); the sentence on near misses beside a weighted kappa.
- **A share whose test and interval part** says so under the result: the exact binomial test and the Wilson
  interval are two methods (3 of 10 against 10% gives p = 0.070 beside 10.8% to 60.3%).
- **Kappa: two codes are one category only beside a column of numbers.** Texts that read as the same number
  ("250.0" and "250.00", "01" and "1") were merged whatever the columns: two raters who never wrote the
  same code could reach a kappa of 1. Two columns of texts are now compared as written, and the plan names such
  writings, with the column to clean if they are one grade. A column of numbers beside a column of texts is
  still compared by value (2 against "2.0"), and the plan says which writings were read as numbers. A
  category written "nan" no longer upsets the order of the others.
- **The Breslow-Day test at a combined odds ratio of 1.** With opposite strata, or a balanced table, the
  combined odds ratio is exactly 1: the test then had no value ("strata not compared", over two strata of odds
  ratios 9.00 and 0.11, where the statistic is 40), and one rounding away from 1 a wrong one (28.1 for 5.57).
  It is now computed in the application's own code, with the same numbers everywhere else.
- **The strata, said by their number.** "The two tests read the other 1" stood where one of them read none;
  with no stratum that holds both groups and both outcomes the plan refuses the analysis. A stratum whose odds
  ratio has no upper bound (a cell of its table is empty) reads "no upper bound" in the table, where a ratio
  without a value reads "not estimable", and the sentence on the strata names it: "run from 0.458 to 0.861"
  left out the one stratum that differed. A test that was not run is no longer written "chi2 = n/a, p n/a"
  in the details.
- **A test and an interval that disagree say so, for McNemar's test as well** (5 changed one way and none the
  other among 40: p = 0.0625 beside -23.6 to -1.4 points). The share's note gives the end of the interval
  with the decimals that tell it from the reference ("15.0% to 85.0%" stood beside "leaves 15% out").
- **Kappa without a standard error** (one rater uses one category) has no interval: "-1 to 1" was written in
  the dossier, and "0 to 0" for a table whose standard error rounds to 0. A text is read as a number only
  when it is written as one ("1e3" and "1_000" are names).
- **Two columns that hold the same values, or stand a constant apart** (a copy of a column, or one computed
  from the other): the plan says so before the run. The result read "`a` reads 0 higher than `b` on average
  ... the two differ by between 0 and 0", an ICC of 1.000 over "(Shrout-Fleiss)" alone, "F = n/a" and a
  slope with "p n/a": each now says what there is (the same value in every pair, no interval, no F test, no
  slope). Under consistency, two columns 10 apart in every row give an ICC of 1 without being said to "hold
  the same values".
- **A direction the data contradict** gives the two medians only when they differ ("median 2 against 2"
  stood for a score of few values); **an area about a half** is said of the test ("it hardly separates the
  two groups") only when its interval is narrow, and of the number of participants otherwise.
- **Smaller, on the screen:** the one "How to read this" of two measurements stands before the last line
  "Computed on"; a result's warnings stand in one box, as sentences; Swap turns the differences round and keeps
  the ICC; the reference share of typed counts is no longer that of a variable of the dataset; a single rate
  has no row label; the strata's ratios are aligned as numbers; the plan no longer repeats what the line under
  it, the headline or the reading say (pooled, no cut-off, the ICC's dependence on the participants).
- **Known limits** of the two tabs are listed in the handbook (chapter 5).
- Smaller: the cut-off field says "at least" or "at most" only once a direction is chosen; the options of the
  ICC and of the limits of agreement show with their analysis only; the intervals of the limits of agreement
  are visible on the dark theme; the reference share is cleared when its variable changes; "Adjust for" stands
  in the left half, under what is compared.

### Documentation: the tutorial says "participants"

- The tutorial chapter, the dictionary of the tutorial cohort and the two cards of the Start page say
  "participants", as the application does (they said "patients"). The column `patient_id` keeps its name, and "No
  real patient is involved" stays.

### Security: the Ollama and Qdrant addresses are chosen from the server's lists, never typed

- Settings > AI engine offers the Ollama addresses the server allows, in a list that cannot be typed in, instead of a
  box where any address could be written. On a shared server, a typed address let any signed-in user make the server
  send requests (the model list, a model's details, the chats, the embeddings of the whole library) to a machine of
  its network.
- `OLLAMA_BASE_URL` is offered first, as before; `CMP_OLLAMA_ADDRESSES` (comma-separated) adds others. An
  administrator adds addresses for every user, and removes them, under **Manage Ollama addresses** below the choice
  (Enter adds; a removal can be undone at once). Without sign-in, whoever opens the page is the administrator: run
  that way only bound to this machine (`--server.address=127.0.0.1`). The address that embeds Claude's documents is
  chosen the same way. **Upgrading a shared server:** list the Ollama addresses your researchers used (in
  `CMP_OLLAMA_ADDRESSES` or under Manage Ollama addresses) and the Qdrant servers (under Manage Qdrant servers, in the
  Vector database card; `CMP_QDRANT_URL` holds one).
- The Qdrant server is chosen the same way: the embedded Qdrant first, then `CMP_QDRANT_URL` (chosen at first when
  set; read as the client reads it, https when written without a scheme and the server's key is set), then those an
  administrator adds, written with `https://` or `http://`. The deployment's key still goes to its own server only,
  recognised however it is written, and a key typed for one server is never sent to another. **Test the connection**
  says what failed in words (a refused key, no answer, a reply that is not Qdrant's), and neither it, building the
  index nor a search shows what an address answered any more: the client's error quoted the first bytes of the reply,
  whatever service answered there. An index of yours on a server no longer offered stays on that server: the card says
  how to use it again (an administrator adds that address) or whom to ask to delete its collection.
- The Ollama address and the Qdrant server you choose are kept for your next session, as the model is: only one the
  list holds, and one removed since is named once and replaced, as within a session, by the first one (for Qdrant, the
  embedded one, never the deployment's server). An administrator can give an added address a short name ("GPU server,
  Biostatistics"), shown before it in the list (a service's, never a person's: no "@" nor "://", and no two alike),
  and change or remove it with Rename on its row. Naming an address never moves a page to it, and Add it back restores
  a removed address with its name.
- An address is `http` or `https`, written in ASCII, a host, an optional port and a path with no empty, `.` or `..`
  segment (a client would follow one to another host), with no user name, password or query. `OLLAMA_BASE_URL`,
  `CMP_OLLAMA_ADDRESSES` and `CMP_QDRANT_URL` follow the same rule at start-up: a wrong one stops it, named without
  its value (an address written with a full-width "@" was quoted whole, password included).
- No request goes to an address the list does not hold: a value forged around the list is replaced by the first option
  (for Qdrant, the embedded Qdrant), and the engine refuses to start on one. When an administrator removes an address,
  every AI engine started on it stops at its next use, and a session that had chosen it is told which address replaces
  it.

### Results corrected before the study package (M8, first steps)

- **The Analysis tab's transformation** (Hypothesis tests & epidemiology): switched to Log1p after a run, the ANCOVA
  on the raw values was still shown under "Log1p applied", and a Log1p run of the group comparison was shown while the
  dossier kept the raw run, labelled current. The transformation, and the columns it changed, are now part of each
  result's settings, and the group comparison is stored whenever a run computes new results.
- **The proportional-hazards test** (Survival & regression): with tied event times its p moved with the order of the
  rows (0.371, 0.376 or 0.373 for the same rows of the tutorial cohort). It is computed on the rows in the order of
  their ids.
- **The paired t-test's d_z interval** was missing when SciPy's noncentral t gave no value far in a tail (t = -14.74
  on 777 degrees of freedom), and present for the same rows in another order. The search moves inwards first, and a
  large-sample interval (Hedges & Olkin) stands in when none is found, as for the two-group effect size.
- **A two-group difference** took the groups in the order their rows came: +6.64 in the file's order, -6.64 sorted by
  the group, and the dossier did not say which was subtracted. The first group in sorted order is the reference, and
  the results and the dossier say "mean difference (Intervention - Control)".
- **A study replayed in another environment:** the replay finds the tables a trace names by the fingerprints the trace
  recorded. Another pandas or numpy hashing the same table otherwise made a draft's population read on another table,
  and a fill replayed one value short.
- **A merge records the checksum of the bytes it read** (an upload, or a file entered by its path, parsed from those
  very bytes), and the replay names a file found under the same name that is not the one merged (a corrected export
  uploaded since). A file entered by its path is recorded as the file read, no longer under the name typed in the box
  beside it. Row-id fingerprints are computed over little-endian integers on every platform (unchanged on this one).
- **MissForest imputation gives the same values on any machine:** its LightGBM learners run in their deterministic
  mode whatever the number of processors (they were built to use every processor without it), and the seed it draws
  with is recorded with the imputation step and used by the replay (a step recorded before draws with the process's
  seed, as before). A new MissForest run gives other values than an earlier version's.
- **The intervals of the rank-based estimates are computed, no longer drawn at random.** The Hodges-Lehmann shift
  of a Mann-Whitney comparison, the pseudo-median of a Wilcoxon signed-rank test (paired or one sample) and the
  rank-biserial r had percentile bootstrap intervals of 200 to 1,000 resamples. At 300 resamples an end moved with
  the seed by 0.15 standard error: on the tutorial cohort, troponin by arm (Mann-Whitney p = 0.068) had an interval
  that excluded 0 for 4 seeds of 30. The shift and the pseudo-median now have the interval that belongs to their
  test, from the ordered pairwise differences (or averages) and the test's null distribution, as R's
  `wilcox.test(conf.int = TRUE)`: exact below 50 per group without ties, a normal approximation corrected for
  continuity and ties otherwise. It holds the shifts that the test does not reject, and its two ends: with tied
  values an end can be a shift that the test itself rejects, so the interval can touch 0 beside p < 0.05 (on the
  tutorial, hospital visits by arm: p = 0.00003, -1 to 0), and the result then says so. The rank-biserial r has
  DeLong's interval on the logit scale. **These intervals change**: slightly in large groups (NT-proBNP by arm on
  the tutorial's analysis population: -194 to 169, where it read -199.2 to 194.5), by up to a third wider in groups
  of 4 to 10, where the bootstrap held 89 to 92% for a nominal 95%. A sample too small for 95% (groups of 3 and 3
  or 3 and 4, 5 differences) and an r of 1 or -1 get no interval. The intervals of Validate's missingness check are
  these too. The estimates and the p-values do not change. The same data give the same interval, in any order of
  the rows, and a comparison of two groups of 5,000 takes half a second where it took minutes; groups of 50,000 no
  longer need 20 GB of memory. A result now also says:
  - when the spreads differ between two groups of unequal size: the Mann-Whitney p-value and the Hodges-Lehmann
    interval assume two distributions of the same shape, and the interval holds 87% for a nominal 95% when the
    smaller group is the more spread (the bootstrap held 92 to 94% there); the rank-biserial r does not assume it;
  - how many pairs without a difference (or values equal to the reference) a signed-rank test left out: its
    pseudo-median and its interval are those of the others (on the tutorial's paired blood pressures, 34 of 778);
  - when infinite values (a ratio with a zero denominator) were left out of the shift, which the test ranks.
- **A group comparison's result card and its summary table give the same numbers.** The card took the groups in the
  order their rows came and the table in sorted order: on the tutorial's analysis population, whose first row is an
  Intervention row, the table read "mean difference (Intervention - Control) -6.637" and the card "(Control -
  Intervention) +6.637", each with its own bootstrap interval. Both take their groups from one function, the first
  group in sorted order being the reference.
- **The Youden cut-off** keeps a bootstrap range, now of 2,000 resamples (it drew 300: its upper end ran from 38.7
  to 42.3 over 30 seeds for troponin against adjudicated myocardial infarction), named for what it is: the middle
  95% of the cut-offs found in the resamples, not a confidence interval. The rows are put in order before they are
  resampled, so the same data give the same range in any order of the rows (the range of a result computed before
  can differ a little). The resamples and the seed are recorded in the result's settings ("bootstrap of 2000
  resamples (seed 20260101)") when a range is drawn (Youden mode, 5 rows or more of each level), so a result drawn
  with another seed (`CMP_RANDOM_SEED`) is another result; a manual cut-off draws nothing. The page and the dossier
  say that the range is rough when the ROC curve is flat near its top, and the dossier now gives the range. A marker
  that points the other way gave an infinite cut-off with a sensitivity of 0: the cut-off is always an observed
  score, and the result says that the marker points the other way.
- **The log-rank test compares the groups that are drawn.** A group of fewer than 2 rows gets no Kaplan-Meier curve,
  but it stayed in the test, whose degrees of freedom were those of the curves drawn. On the tutorial cohort by
  `site` as recorded (seven spellings, one of them held by one participant who died on day 108), the page read chi2
  17.81, 5 df, p = 0.007 beside six curves; the six groups drawn give chi2 4.53, p = 0.48. The warning now says that
  a skipped group's rows are in neither the curves nor the test. A result with a skipped group changes; the others do
  not. Pooled over imputed datasets, a group without an event no longer stops the pooling.
- **The count models end at their optimum.** The negative binomial fit stopped where its quasi-Newton search
  (BFGS) stops, up to some thousandths of a standard error from the optimum (further with more rows), at a point
  that depends on the path taken: another start, or another machine's arithmetic, could end elsewhere. It now
  finishes with Newton steps (estimates within 1e-11 standard error whatever the start; the rate ratios shown move
  in their sixth digit at most) and says when it did not converge. The Poisson fit took its standard errors from
  the step before its last: they are now those at the optimum, and move in their eighth digit.
- **A criterion cannot change the table it reads.** An expression written with `inplace=True`
  (`df['age'] == df.replace(97, 60, inplace=True)`, `df.fillna(0, inplace=True)`) changed the table the criterion
  was evaluated on, without a step of the trace, even when the criterion was then refused. The evaluator now
  refuses `inplace` unless it is False (a stored criterion written `fillna(True, inplace=False)` reads as before),
  and gives each expression a table of its own, which shares the caller's values until one is written; formulas
  were already computed on such a copy. The sizes the evaluator limits are read when they are given by name or as
  a shape of several dimensions too (`np.ones(shape=10**9)`, `np.zeros((10**4, 10**4))` and
  `str.pad(width=100000000)` were accepted), and a text repeated in several steps is counted in all
  (`('x' * 10000) * 10000`). A size passed through `int`, `float`, `abs`, `round`, `max` or `min` is read as the
  number it is (`str.pad(int(1e8))` and `np.ones(int(1e12))` were accepted). A column of texts repeated more than
  10,000 times is refused when it is computed (`df['site'] * 100000000`): only a text written in the expression was
  counted. An expression nested too deep to be read (240 methods called one after the other) is refused as too
  complex, where the application stopped on it. What an expression builds is bounded when it is computed, not
  only the sizes written in it: at most 10,000,000 values or characters, or 100 per row of a larger table.
  `(df['site'] * 10000) * 10000`, `df['site'].str.pad(10000) * 10000`, `[0] * 10**12` and `np.ones(len(df) ** 4)`
  were accepted, each step passing on its own; a power of whole numbers of more than 1,024 bits is refused too.
  Counted the same way: texts joined (`+`, `add`, `np.add`:
  twenty padded columns added were twenty times the column), a selection by a computed list of labels, by what
  it selects (`df[['age'] * 10000]`; `df['age'][[0] * 3500][[0] * 3500]`, a label held 3,500 times selected
  3,500 times), a long text written into every row (`replace`, `where`, `mask`, `fillna`), an array given a
  fixed-width text type (`dtype='U100000'`, `astype`) or spread over every row (`np.full`, `np.where`,
  `np.select`, `+`) or laid out from a list (`np.array([np.array(['x'], dtype='U100000')] * 200)`), the order
  of `np.diff`, each order being a pass over the values, and two columns or tables combined by an operator, a
  method or a function of two values, which pandas first aligns by their labels (`df['age'][[0] * 3200] -
  df['age'][[0] * 3300]` held 10,560,000 values: each label held 3,200 times on one side and 3,300 on the other).
  A sum of texts (`sum`, `np.sum`, `np.nansum`) and a cumulative sum of texts (`cumsum`, `np.cumsum`, a list of
  columns included) are refused: they have no use in a formula, and numpy joins texts one by one, in a time that
  grows as the square of their length. So is a text formatted with `%`, whose width is a number written inside
  the text (`'%20000000d' % 1` was a text of twenty million characters). Not bounded: the time a pattern takes,
  what several steps hold together, and what a step builds by a way these checks do not see. The budget refuses
  what the checks see before it is built; it is no memory limit and no time limit.

### Privacy: what today's documents leave out (M8, first steps)

- The Transformation Report and the study dossier no longer name an encoded variable's categories: a one-hot
  encoding's columns are counted ("4 columns, one per category of site"), and an ordinal encoding's order of
  categories, every value of the column, is never printed (its number of categories is). A value held by one row, a
  name, travelled with both documents.
- The dossier's Kaplan-Meier figure draws only the groups whose medians it shows (10 participants or more), and says
  how many it leaves out: a smaller group's curve steps at its participants' event times. The pooled table withholds
  such a group's survival at the last time too.
- A stratified analysis's warning counts its small strata ("1 of 3 strata has fewer than 5 participants in a group"),
  never names them: a stratum's value (a site, a clinic) was copied into the dossier.
- A replay error no longer quotes values of the data ("could not convert string to float: '...'"), in its message or
  in the log: every quoted text becomes "…", and a path its file name. An id of the trace this version does not know
  (a step, an approach) is still named, with the valid ones.

### Making room for the study package (M8, Phase 1)

- **A revision of the study definition is saved from the Study dossier.** A strip at the top of the page names the
  study (the dataset's name: every version saved under it belongs to it) and says *no revision saved*, *changed since
  revision n* (with what changed), *labels changed since revision n* or *revision n, saved* on a date.
  - **Save revision n** keeps the criteria with their descriptions, which of them are ticked, the follow-up and the
    declared derived variables with their notes, as written, in the workspace. A revision is never changed afterwards;
    a corrected description is saved as the next revision, and an unchanged definition saves none.
  - **Delete revision n** removes one, after a confirmation, its number never given again: a text typed in it is
    removed that way.
  - **Load revision n** is offered when the session holds no criteria and the latest revision does (a saved version
    loaded again the next day), where the strip would otherwise have offered to save an empty definition.
  - The trace records each revision (a new step, *Study Definition Saved*) by its numbers and fingerprint only, never
    its contents nor a checksum covering its descriptions; the trace report and the Word dossier name it by its
    number. The data's own counter is now called the *data revision* wherever it is shown.
- A dataset's name folds its accents (`Étude données.csv` is `Etude_donnees`, where it was `tude_donn_es`), since the
  name also names the study; a name that keeps no letter of its own takes part of its file's checksum into its
  study. The trace download's help no longer suggests replaying it elsewhere: it holds row numbers and values of the
  data.
- **A pooled result names its imputation by what was drawn.** Its settings hold the fingerprint of the imputed cells,
  the one the multiple imputation's step records (`cells_fp`), where they held the session's run id, and say when an
  imputation fitted on more rows than the analysis population was used. The same specification and seed drawn again
  give the same name, so a result computed on them is current again. In the session that drew the imputation, the
  name finds its step in the trace; after a saved version is loaded with its imputation, the step is in the trace
  the version came from.
- **The imputation's step records what its draws depend on, and the replay says what changed.** Besides numpy and
  scikit-learn, the step now holds SciPy's version (its solver enters the draws of `polyreg`), the system, the
  machine, and every BLAS library the process loaded (numpy and SciPy each bring one) with its version, its kernel
  and its threads: two machines with the same lock file can run different kernels. Never a path or a host name.
  When a replayed imputation differs from the recorded one, the message names what changed ("changed since: scipy
  1.15.0 -> 1.18.1, machine aarch64 -> AMD64"), and what a step written by an earlier version did not record
  ("scipy not recorded").
- **The software a dataset is analysed with names the code exactly.** The trace and the study dossier record
  CohortStudio's full commit (7 characters were kept), a fingerprint of its own code (SHA-256 over its Python sources,
  line endings read as LF) and the lock file's checksum. The fingerprint names the code that ran when no commit can: a
  checkout with local changes, an image built without its commit. A Docker image records its commit from the build
  argument `BUILD_COMMIT` (`build_docker.bat`, Compose and CI pass it); the dossier's line reads "CohortStudio 2.4.1
  (commit 0e88a92, code eaf86db4), Python …".
- The replay engine is now `manage/replay/engine.py` (it was `manage/reproduction_manager.py`): a script that imported
  the old name must import the new one.
- One list of the files a trace makes the replay read (`files_needed`, with `locate`) serves the replay and the
  Reproduce page. The page no longer asks for the saved version a study was begun from when the workspace holds it,
  asks once for a file two merges read (naming both steps), finds the source by the path it was loaded from when its
  recorded copy is gone, and refuses a file that is not a trace with the reason, rather than stopping on it (so does
  the replay). The saved version a source stands for is the one its load recorded, never a table that happens to bear
  the dataset's base name. An older trace that names a saved version and records a load path no longer found reads
  the saved version.
- **A replay that took a step from its recorded table is no longer called reproduced.** A step the engine cannot
  recompute (data replaced outside the app, the single imputation adopted from the former panel) is still taken from
  the table recorded with it, and the page says so ("1 step(s) taken from their recorded tables: not reproduced"),
  where it said "Reproduced exactly".
- **A group comparison gives the number analysed of each variable.** Its caption and the dossier's flow box gave the
  rows of the selected groups, whatever each variable lacked: on the tutorial cohort, 928 for `sbp_6m`, which is
  recorded for 778 of them. The summary table and the dossier's table now have a column **n** (the rows where the
  variable and the group are recorded; the summary also gives them per group), and the caption and the flow box give
  the range ("N analysed 778 to 928 by variable"). No test or estimate changes.
- **Rows left out for another reason than a missing value are no longer called missing values.** A comparison of two
  groups among three read "87 not used: missing values" of the third group's rows, and a Kaplan-Meier plot the same
  of a group too small to draw. The caption, the flow box and the dossier now say "87 not in the compared groups"
  or "1 in a group too small to draw", apart from the rows that lack a value. A row with a follow-up time below
  zero is counted the same way ("2 with a follow-up time below zero").
- **A pooled result gives the rows its imputed datasets read.** Its caption and its flow box gave every row of the
  population, whatever the fits read: where the event is missing for 20 rows of 400 and no imputation fills it, the
  page said 400 analysed beside curves of 380. The number analysed is now the fewest rows a dataset's fit read
  (survival curves, Cox, logistic and count models), and the others are counted as missing values ("20 not used:
  missing values"). No estimate changes.
- **Each result of Survival & regression is kept with its specification** (`biostats/plan.py`): the variables by
  their role (which one is compared, which ones adjust for it), the options, what was read on the data when it ran
  (each factor's levels with the reference first, the values read as an event, the event's level, a covariate
  dropped because it is constant), the libraries' versions, and what it was computed on. The page computes the
  Kaplan-Meier curves, the Cox, logistic and count models through that specification, observed and pooled, so the
  study package will compute a result again by the same call, with the factor levels it recorded. The numbers do
  not change. "Compare arm, adjust for age" and "adjust for arm and age" fit the same model but are two requests:
  each result now says which it answers, where the second showed the first's result as current.
- **A specification has two names.** Its request id covers what was asked (kind, variables, options): the same on
  every machine, and what a package meant to travel will carry. Its fingerprint also covers what it ran on (the
  fingerprints of the data and of the population's rows, the study definition's hash, the trace's head and its
  number of steps; for a pooled result the imputation by the fingerprint of its imputed cells and its step of the
  trace): it stays in the session and in a package that holds the data, since a guess of the excluded rows could be
  tried against it. What a result was computed on is a typed record with a view that holds none of these.
- **A result can be written as a record of named numbers** (the same module): each number with how closely a value
  computed again must agree (counts exactly, closed-form statistics to rounding error, fitted models to a small part
  of their standard error), and each part with the counts behind it. A part's id holds no value of the data: a
  factor's term is named by its factor and its level's place, the level's own name being a label that a shared
  package can drop. The Cox, logistic and count models count the rows and events at each level of each factor, and
  at each value of a covariate coded with two values (0 and 1, True and False): such a covariate is read as a
  number, so one participant coded 1 carried the whole model's counts. A numeric covariate of three to twenty
  values is counted value by value (a score from 0 to 8, a dose that is 0 for all but two participants), and one
  of more values that at least half of the rows hold at one value, on and off that value. The term of a numeric
  covariate is labelled as a ratio per unit; it is labelled as the higher value against the lower only where its
  two values are one unit apart (a dose coded 0 or 50 read "50 against 0" beside an odds ratio for one unit of
  dose). A count model also counts the rows with an event, since its events are not people.
  Pooled, the counts are the smallest over the imputed datasets, and are named so (`rows_min`); where an imputation
  gives a covariate of two values other values (a normal draw), its cells are those of its recorded values, counted
  wherever the covariate is recorded, whatever the outcome (a participant coded 1 whose outcome is missing is a row
  of the cell). A pooled Kaplan-Meier record holds the fewest rows its datasets read. A
  record holds no residual and no point of a figure; the steps of a Kaplan-Meier curve, the times its follow-ups
  end, its median and the last follow-up time, which are one participant's, are marked so that a shared package
  coarsens or leaves them out. Whether a fit converged, whether a term's estimate is extreme, how many groups were
  skipped and how many rows were left out (by a pooled result too: the most over its imputed datasets) are numbers
  of the record, no longer only words of a warning.
- The titles of the stored results come from one catalogue of analysis kinds (the same 20 titles).
- **The smallest count a shared package may show is set for an installation** (`CMP_DISCLOSURE_MIN`: 10 by
  default; an administrator may lower it to 5, never further). The rules a shareable study package will apply are
  in place (`core/disclosure.py`); nothing shows them yet. A count of participants is given exactly or as "fewer
  than 10" (the larger of what the study asks for and of the installation's number). The participant flow is shown
  so that no withheld count comes back by subtraction, and a result is shown with the analysis the flow shows for
  it, or withheld with it.
  - **What each kind counts.** A model as a whole and each group of curves must hold k rows, k with the event and
    k without (a count model: k rows with an event and k without one). So must each cell behind a term of a
    logistic model: a cell where nobody, or everybody, had the event says so of each of its participants. A cell
    behind a term of a Cox or a count model must hold k rows and k with the event: no count stands beside a
    term, so nothing written shows its rows without the event, and counted they withheld the ratios of the very
    levels with the most events (a level where everybody had the event has its term written). A count model of
    a yes/no outcome keeps the three counts, since it is a logistic model fitted another way; so does, in any
    count model, a level that holds no more events than participants, read level by level (read on the whole
    model, one participant with a count of 2 lifted the rule for every level; read on a variable, a site of 78
    falls among 30 participants was withheld for the 3 without one, which its term does not show). Cells
    withheld together are judged on the three counts when one of them is. So do the cells of a variable
    of which the package writes a count per level elsewhere. A count model as a whole no longer writes its
    rows with an event and without one beside its terms.
  - **An outcome the study declares its participants are followed to** (the event of a time-to-event analysis
    that nearly everybody has in the end; never a yes/no outcome): the groups of its curves and its Cox and
    count models then need k rows and k with the event, and the count without the event is written exactly
    (a pooled count model writes only its share, the largest over its imputed datasets).
    The declaration does not hold for a result of which more than 5% of the rows are without the event, unless
    it carries an explicit override, which is off unless asked for and has no ceiling: the person who shares
    is then warned, and the policy records the override. Each result the declaration holds for says so: its
    rows without the event, their share (for a pooled result, the largest share over its imputed datasets),
    the cap, whether the share is beyond it, and whether the declaration changed what the result writes. The
    cap is read on the result as a whole, and the person is told when a group shown lies above it.
  - **What the person who shares is told is never written in a package**: a declaration that is refused, the
    warning of an override, what to check of a declared unit. A refusal that said "5.8% of its rows are
    without the event" travelled with a result of 120 rows withheld for that very count: 7.
  - **A model's term** is shown only when the cells behind it each hold those counts (a factor's level or a
    covariate coded with two values, and the reference; every value of a numeric covariate of three to twenty
    values; the rows on and off the commonest value of one of more values that half of the rows hold at one
    value), and not when its estimate has no maximum. No count travels beside a term. In a model of categories
    alone a coefficient and its standard error are its cells' counts in another form, so the cells withheld of a
    variable hold together k of each count a cell is judged on, the cell shown that holds the fewest rows being
    withheld with them
    otherwise; when that cell is the reference, every term of the variable is withheld. The numbers of the fit
    as a whole (likelihood, AIC, pseudo-R2, AUC, concordance, whether it converged) are written only when no term
    is withheld: with its only term withheld, a model's AUC gave the cell back.
  - **A model is withheld whole** when none of its terms can be shown, or no term of its comparison; when a term is
    withheld for a cell of fewer than k rows, for one where nobody or everybody had the event, or for an estimate
    without a maximum (the terms left would be those of the model fitted without those rows: beside the same
    model without the variable, they gave the outcome, the arm and the age of a participant alone in a cell); and
    when a term is withheld while every term written would compare categories (such a model is a table). A cell
    of k rows with few events withholds its term only. So does a rare value of a numeric covariate of three to
    twenty values, whose term is a slope: its rows stay in the fit (a count of hospital visits with one rare
    value withheld every model it adjusted). Such a model is withheld when fewer than k rows are off the
    covariate's commonest value; when none of them, or in a logistic model all of them, had the event; when
    the values that carry half of the slope's weight, taken from the farthest down, hold fewer than k rows (a
    dose of 0, 1 and 50: the model written was the model without the participant at 50; doses of 40, 45 and
    50 for one participant each, of whom none carries nine tenths; or 4, 4 and 5 beside 40 participants at
    1, whom the heaviest value taken first hid); when the slope has no
    maximum; and, as for any term, when every term written would compare categories. The message says what to
    do: join a small level to another, cap or group the values of such a covariate (in a study of 100 to 150
    participants a skewed count is often carried by fewer than k of them: a negative binomial count of
    visits withheld most of the models it adjusted at 100 rows, a fifth at 300; cap it at 1 or 2), or take
    the rows out of
    the analysis population by a criterion, and run the analysis again.
  - **A Kaplan-Meier curve** is given at multiples of one time step for the whole result (a hundredth of the
    follow-up shown, and five times the unit its times are recorded in, as far as a tenth of the follow-up
    allows: a follow-up in whole years keeps its four points), with at least k events between two times and none
    or at least k after the last, to the time until which k rows were followed. The unit is the larger of the
    one the study declares for the time variable (an hour, a day, a week, a month or a year, with its size in
    the variable's numbers) and of the usual gap between two recorded times, and the curve says which of the
    two set its step: read on the data alone, a few rows recorded finer than the others set it. Its values are
    written to 2 decimals, and its limits to 2 decimals where its rows times the value written there come to
    400 or more, to 1 decimal below; the curve says which, time by time. The limits are rounded outwards, so
    that the interval written holds the interval computed: rounded to the nearest, a band narrower than a
    tenth read "0.92, limits 0.9 to 0.9". Each limit then lies within one unit of its last decimal inside
    what is written, which the reading notes say: a standard error worked out from limits at 2 decimals, each
    taken half a unit inwards, is off by about 3 to 11%, and taken as written 15 to 30% too large. With more
    digits, a value and its
    limits count the rows whose follow-up ended between two times: a reader who fits the whole curve at once,
    supposing a common closing date, got 3 of them back exactly from three decimals in cohorts of 93 to 3,000
    rows, and from a fourth decimal in larger ones. Limits coarser than the value are what blurs it, and the
    switch between 2 decimals and 1 is read on numbers the curve writes: read on the rows actually followed, it
    said by itself that rows were lost before a time. In groups of about 90 to 150 participants, a reader who
    supposes a common closing date and a single time of loss can read, in some of them, the number of
    participants lost to follow-up, and a second time leaves two or three values. That residue is accepted:
    the count is of participants whose
    follow-up ended without the event, not of an outcome; it comes back only under an assumption that a
    reader cannot test; and the numbers at risk under a curve and the losses in a flow diagram give it
    exactly. Its median is rounded up to the step,
    its lower limit down and its upper limit up, or said to be later than the follow-up. A group is withheld with
    others until those withheld hold k rows, k events and k rows without the event together; the curves and a
    model of one grouping withhold the same cells, and a result can be given the cells another one withholds. The
    complete cases beside a pooled result take the groups it withholds, and may withhold more; they are
    written only when they are on the pooled result's rows, or lack at least k rows with the event and k
    without it (k with it, for an outcome declared followed to the event).
  - **No warning's wording travels**: a model's parameters and events per parameter, whether a Poisson model is
    overdispersed (a pooled one, when one of its imputed datasets is), whether a term rests on fewer than 10
    participants, or fewer than 10 with the event (in a logistic model: or without it), a curve's step and its
    follow-up are written as numbers, with fixed sentences to read them by.
  - **What the writer of a package must still do** is listed with the rules, with a function for each duty
    that needs one. One set of withheld cells per grouping across the results: each result is given the cells
    that the results before it named, and names its own with the reason. Of two results of one outcome
    computed on different rows, one is written when the rows between them give back what a group would not be
    shown for (fewer than k of them with the event, or fewer than k without it: all of them, or none,
    included): by default the one on more rows. Two results of one variable that count different levels as
    the event (death from the disease, death from any cause) must differ by none of the rows at the levels
    only one of them counts, or by at least k. One of two models that differ only by variables of which no
    term is written. The variables of which the package writes a count per level are named to the rules. And
    what a result tells the person who shares is shown to them and kept in the export log.
  - The study definition travels without the rows a rule lists and without notes.
  - **Before a package is offered**, the texts that come from its user and from the data are read for a value that
    fewer than k rows hold (a criterion that names a site, a column named after a level, a code, a date,
    "age == 97", a range that takes one value, a criterion stored as numbers or as numbers written as text): a
    hit names its place and its column, never the value, and a column named after a level by its position. A
    threshold is no level, written `>= 8`, `≥ 8` or `8+`. A pattern is run by an engine that cannot backtrack,
    whatever the data hold; a test that cannot be run safely (a look-around, flags, a pattern inside the text that
    is tested), a pattern that this engine and pandas would not count alike (a class such as `\w` on values
    with accents) and a text too deep to be read are reported as not checked, and the datasets given to the scan
    are never changed.

### Documentation: the architecture scheme

- The README's architecture scheme is redrawn from the application as it is: the packages on their layers, with
  imports going down only; the two ways in (the browser through the interface, the command line and scripts at the
  services, below it); the four connector families, with what reaches outside the server marked; the catalogues of
  the engine; and what a workspace stores. It comes in a light and a dark version, drawn by
  `dev_scripts/make_architecture_diagram.py`, and a test fails when it no longer names every package of the layer
  table or when its files are not what the script builds. The text under it says how to read it (two ways in, one
  writer of the data, connectors, catalogues, storage), and the developer guide shows the same scheme.

### Statistics: results corrected (follow-up programme M5)

- **Rate ratio** (Analyze > Hypothesis tests > Paired, rates & stratified).
  - The 95% interval is now the exact conditional (Clopper-Pearson) interval, the one of R's `poisson.test`.
  - The p-value is the matching exact conditional one (twice the smaller tail), so the interval excludes 1 exactly
    when p < 0.05.
  - Before, a score interval was paired with the minimum-likelihood exact test, two methods that can disagree. With
    no events in one group, the score interval collapsed to a single value.
  - Example: 15 events in 1,200 person-years against 4 in 1,000 give a rate ratio of 3.1, now with 95% CI 0.996 to
    12.9 and p = 0.051; before, 1.09 to 8.96 and p = 0.038.
  - The score interval remains available (`ci_method="score"`), paired with the score test.
- **Mantel-Haenszel.** The note no longer calls the stratum variable "a confounder" whenever the crude and adjusted
  odds ratios differ by more than 10%: odds ratios are non-collapsible, so they can differ without any confounding.
  - The crude risk ratio is now reported next to the crude odds ratio, and the note reads the risk ratios first.
  - When the risk ratios differ too, the stratum variable "may be a confounder".
  - When only the odds ratios differ, the note says that this need not mean confounding.
- **Survival: the event indicator.**
  - **Codes:** only 0 and 1 (or words such as Yes/No and Dead/Alive) are accepted.
  - **A code of 2:** before, it passed through, and the Kaplan-Meier estimate counted such an event twice. A 1/2
    coding (R's survival package) is now refused with how to recode it, and a 0/1/2 coding is refused as a
    competing event.
  - **Unknown words:** before, a word that was neither an event nor a censoring word (a misspelling, "relapse")
    silently became censored. It is now refused too.
  - "Death", "deceased" and "survived" are now recognised.
- **Multiple imputation: zero cells in a 2x2 table.**
  - **Before:** the +0.5 (Haldane-Anscombe) correction was decided table by table. When a cell was zero in some
    imputed datasets only, corrected and uncorrected odds and risk ratios were pooled together.
  - **Now:** the ratios are then not pooled. The risk difference still is, and a warning says why.
  - **Sensitivity analysis:** a new option adds 0.5 to every cell of every table, so that the ratios can be pooled.
    The page and the dossier label that run as a sensitivity analysis.
- **Multiple imputation: three groups or more are compared without assuming equal variances.**
  - **Before:** on the observed data, three groups or more are compared with Welch's ANOVA, which gives each group
    its own variance. Pooled over the imputed datasets, they were compared with a linear model that assumes equal
    variances (a one-way ANOVA), because Welch's ANOVA has no pooling rule.
  - **Now:** the pooled comparison compares the group means as Welch's ANOVA does. Each group keeps its own variance
    (s²/n, the HC2 variance of the linear model on the groups), and each pooled quantity has Welch-type degrees of
    freedom: n − 1 for a group mean, Satterthwaite's for a difference, Welch's (1951) for the D1 test of the group
    effect, which also takes Welch's second-order correction. When the imputations agree, the pooled statistic is
    Welch's F. For two groups it is Welch's t-test, as before. Below the pooled result, the complete cases show their
    group means and Welch's ANOVA.
  - **When the variances differ, the results change.** Simulations where the means were equal and the smallest
    groups varied most, rejections at the 5% level. Complete data: 2,000 runs, the F test against Welch's ANOVA.
    Imputed: 30% of the values missing, 5 imputations within each group, 1,000 runs, both tests by D1.

    | Group sizes (standard deviations) | Complete, equal variances | Complete, now | Imputed, equal variances | Imputed, now |
    | --- | --- | --- | --- | --- |
    | 10, 20, 40 (4, 2, 1) | 22% | 5.0% | 12.5% | 4.4% |
    | 5, 20, 40 (4, 2, 1) | 34% | 6.2% | 13.7% | 4.0% |
    | 8, 12, 20, 30, 40 (4, 3, 2, 1.5, 1) | 26% | 5.3% | 12.8% | 5.3% |

    The biostatistician's review of a first version, with HC3 variances and the residual df, found it rejected too
    often on complete data in the same settings (6.2% and 8.4%), and much more with 2 to 4 values per group.
  - **Small groups:** a group with a single value has no variance of its own: the page asks to deselect or merge
    it, or to choose the equal-variance model. Below 5 values, a warning says that the test can reject too often.
  - **Imputation:** the pooled test only sees the differences in variance that the imputations keep, so the page
    advises imputing within each group when the variances may differ.
  - **Choose the method** keeps the equal-variance model, with a warning; the summary and the dossier mark it as
    chosen.
  - The R reference script checks the variances (`sandwich::vcovHC`), Welch's ANOVA (`oneway.test`), the pooled
    means and differences (`mice::pool.scalar`) and the test (`mitml`); the check runs once the reference values
    are regenerated.
- **D1 test with no variance between the imputed datasets.** When the imputations of the variables of a model did
  not differ (a fully observed variable), the D1 test used F(k, ∞) instead of the model's complete-data df
  (mitml's rule). Whether that happened depended on rounding. Such tests now use the complete-data df, so their
  p-values are slightly larger.
- **D1 test with a small complete-data df.** Reiter's small-sample df, which the D1 test uses when the model has a
  complete-data df, needs that df to be large enough. With Welch's df of a group of three values it gave a
  negative df (no p-value) or one larger than the data allow (too many rejections). A Barnard-Rubin-type df is then
  used instead, and the test says so. With too few imputations for Reiter's df (two or three), the large-sample df
  ignored the complete-data df and could reach hundreds where the data allow four: the same combination now applies.
  mitml uses Reiter's formula throughout.
- **Transformations (Enrich > Create new variables) replay to the same table.** The page computed the new
  columns with its own copy of the transformation engine; the replay of the trace used the shared one.
  - Applying a transformation twice gave `age_Z-Score_Standardization_1` on the page, but a second column with
    the same name on replay.
  - PCA was not seeded, so every replayed PCA step differed slightly and was flagged.
  - The page now calls the shared engine. The renaming and the refusal of missing values moved into it, and PCA
    is seeded like the other methods.
  - Older traces now replay with the names the page gave.
- **Criteria: one reading of the rules on every screen.** The Validate checks and the quality dashboard read the
  rules with older helpers, the population with `core.criteria`. They could disagree:
  - a rule holding both a range and an expression counted 3 rows in Validate but 6 in the population;
  - a threshold family counted 5 rows on the dashboard but 1 in the population;
  - an inclusion rule that could not be evaluated still showed rows "to include", while the population refused it;
  - an outlier rule (frozen bounds or rows) was not evaluated by the checks at all.

  Now:
  - Validate and the dashboard evaluate the rules as the population does, with the family's operator, and show a
    rule that cannot be evaluated with its reason.
  - A rule with both shapes is refused.
  - The participant flow and the dossier describe a one-sided *exclude* rule the right way round: "age < 18", not
    "age >= 18".
  - Operators are read without regard to case: `"All"` made an inclusion family an exclusion family.
  - An uploaded configuration with an unknown operator or an ambiguous rule is refused, with the list of its problems.
  - The legacy helpers (`enrich/custom_metrics_and_filters.py`) are removed.
- **Files read for an enrichment (and for Compare data files) go through the import engine.** A file given by its
  path went through a legacy loader, which the replay did not use:
  - a semicolon file with decimal commas came out as one column;
  - "-" and "?" stayed text on the page, but were missing values on replay;
  - a chosen sheet replayed as the first sheet;
  - date keys were parsed on the page only, so the replay skipped the merge;
  - the merged columns changed order with Python's hash seed.

  Now every entry point reads with the import engine, the enrichment step records how the file was read, the
  replay reads it the same way and parses the date keys the same way, and the merged columns keep the file's order.
  The legacy loader (`manage/file_handling.py`) is removed.
- **Outliers: one detector for Validate, the quality dashboard and the health score.** The three screens had their
  own detectors and flagged different rows for the same method:
  - quantile: 370 vs 400 rows on the tutorial cohort;
  - Isolation Forest: 140 vs 133 (different seeds);
  - LOF: 30 vs 27 (different numbers of neighbours);
  - Validate skipped the nullable integer columns.

  Validate's clip preview used the last column's outliers for every column: it showed a maximum NT-proBNP of
  28,017 where the recorded clip gives 9,055.

  Now all three use `biostats/outliers.py`, with one table of defaults:
  - the bounds that flag a value are the bounds that clip it, so the preview is the clip that is recorded and
    replayed;
  - a 0/1 column is never clipped;
  - the multivariate methods assess the complete rows only and say how many they left out. Validate used to
    impute those rows first (with MissForest, from the optional ML extra), so it now flags only among the
    complete rows.
- **One name, one statistic.**
  - **Cramér's V:** the missingness scan reported the uncorrected V (0.500 on [[3,1],[1,3]]), while every other
    screen reports the bias-corrected one (0.354). It now reports the bias-corrected V and says so; a 2x2
    co-occurrence keeps its phi.
  - **Normality:** above 5,000 values, Describe's "Shapiro-Wilk p-value" was Shapiro-Wilk's, which is not reliable
    there, while the analyses use D'Agostino's K². Describe now uses the analyses' test, and the column's help says
    so.
- **Logistic regression: the apparent AUC.** The AUC of a logistic model is computed on the data the model was
  fitted to, so it overstates how well the model would discriminate in new patients. The page and the dossier now
  call it the "apparent AUC (in-sample)", with a note saying so. Validated performance comes with the prediction
  analysis (M11).
- **FAMD** (Enrich > Create new variables, Validate's outlier projection, Data insight's clustering).
  - An integer column, such as the age in years, was analysed as one category per value: prince takes only
    decimal columns as numbers. Numbers are now quantitative and other columns categories, as in FactoMineR. A
    FAMD with integer columns gives other components, and a recorded FAMD step replays with the corrected method:
    the replay reports that its table differs from the recorded one.
  - Enrich offered every text column, so a date stored as text became one category per day. Dates, text with mostly
    distinct values (identifiers, free text) and single-value columns are no longer offered; a caption says which
    columns are left out and why. A date column is refused with what to do.
  - The explained-variance plot showed percentages on an axis that read as fractions, over the first components
    only. It now shows the cumulative percentage over every dimension of the data (one per numeric column, and per
    categorical column its categories minus one), reaching 100%, with "k components explain x% of the variance".
    On the tutorial cohort, the 11 columns of the example gave "0.79" for 3 components (0.79%, out of 810
    dimensions); without the date column there are 25 dimensions, and 3 components explain 16.4%.
  - The contributions table gives each variable's share of a component, rather than each category's.
- **PCA projection on Validate** (outliers): the columns are standardised, as in Enrich's PCA and Data insight. On
  raw values, the variable with the largest variance (a weight in grams) made the projection on its own.

### Privacy: what leaves the app

- **Traces hold no value of the data and no server path.** A trace is shared with the people who check or repeat
  the work.
  - Malformed lines skipped at import were copied into the trace (and its Word report); now only their count and
    line numbers are recorded, while the Import page still shows them.
  - Paths are written relative to the user's workspace instead of the server's absolute paths, which named the
    account.
  - The source file's checksum is SHA-256 (older traces keep their MD5, shown as such).
  - The software of the session (CohortStudio version and commit, Python, key libraries) is recorded when a
    dataset is loaded.
- **What the AI features send about the data**: one summary per column, never a row.
  - The column renaming sent the minimum and maximum of every numeric column, which can single out one participant,
    and the exact first and last dates. The suggested criteria sent the first 3 rows of the table.
  - Now the renaming, the variable map, the unit hints and the suggested criteria all send the 5th to 95th
    percentiles, the frequent values shared by at least 5 rows, and the years covered by dates.
  - The consent card of Settings lists exactly that.
- **The variable map no longer sends the extremes of a column.** Refining it sent the minimum, maximum and mean of
  every numeric column, though the notice says the minimum and maximum are never sent. Later prompts then sent the
  whole map with them, and a map imported or edited could carry anything. The prompts that carry the variable map
  now keep only the percentiles of its statistics (an allow-list) and none of its keys that hold values of the data;
  the refinement sends the summary the notice lists.
- **Withdrawing the confirmation stops the AI engine.** The data-sharing confirmation was checked only when the
  engine started, so an engine kept answering, and sending data to its cloud provider, after the box was unticked.
  - Unticking *I confirm this data may be sent to …* now stops an engine that uses one of the providers it names:
    its connections are dropped, so nothing more is sent from this tab. Settings shows the engine as stopped, and
    why.
  - **Withdraw the confirmation and stop**, at the top of the Data sharing card, does the same whatever provider is
    selected. The card says which providers the running engine sends data to: with Ollama selected, it read "no
    data leaves this server" while a cloud engine ran.
  - **Every recipient needs it.** With Claude, a cloud embedding provider receives the documents and every search
    text; the confirmation of Claude covered it. The box now names both, and confirms them together: a provider
    confirmed as Claude's embedding provider is not confirmed to answer on its own. A confirmation given for one
    provider was shown as given for the next one chosen in the list. Ollama is exempt on this machine and the
    private network; an Ollama at a public address needs the confirmation too.
  - **So does a Qdrant server outside the private network** (Qdrant Cloud, say): it keeps the text of every indexed
    PDF and receives the vector of every search, and it was used without a confirmation. It is now named in the
    same box as the AI provider, the notice says what it receives (no column summary, no chat message), and
    nothing reaches it, not even the index's creation, before the box is ticked (the connection test asks it for its
    list of collections, with the key typed, and nothing else). A Qdrant server on this machine or the private
    network is exempt.
  - **An address is read as the client connects to it.** An address written to look local, with a backslash before
    an `@` or a host written as a number (134744072 is 8.8.8.8), no longer skips the confirmation of an Ollama or a
    Qdrant server outside the network.
  - Only ticking or unticking the box counts: looking at another configuration changes nothing.
  - A refused, failed or interrupted start keeps no connection, and no longer relabels the engine that runs, which
    a later withdrawal could then miss.
  - The documents stay indexed on disk: once the box is ticked again, **Initialise / reindex** reuses the index.
- **Smaller leaks closed.**
  - Listing a cloud provider's models could send the typed key to the Ollama address of an earlier engine.
  - Google Gemini's graph extraction uploads the PDF file itself. The notice now says so, and Google is asked to
    delete the file however the extraction ends, also when the upload fails after Google stored it. The upload no
    longer carries the file's name: the app sends it from an open file under a name it chooses (the PDF's own
    details, such as its title and author, travel with the file). A PDF that Google is still processing after five
    minutes is left out of the graph (the extraction waited without limit).
  - The notice says what Document insight sends the other providers: the text of the first 30 pages that have text
    of each PDF whose graph is extracted, 35,000 characters at most, indexed or not. It said "the text of indexed
    PDFs".
  - The chat, the questions about chosen documents (Document insight) and the search for formulas sent each passage
    of a PDF with the PDF's path on the server, which named the user's account and the server's folders. They now
    send the PDF's name only, and the notice says that each passage goes with it.
  - A Qdrant server (Settings > AI engine > Vector database), which can be Qdrant Cloud, stored with every passage
    the PDF's path on the server, in a collection named after the account. The index now names each passage by its
    PDF's name only, searches send it names only, and a new collection gets a random name. An index an earlier
    version built on a server is never reused: the card says so, and the next initialisation rebuilds it, which
    deletes the old collection. Each server's index is kept track of on its own, so building elsewhere first no
    longer loses it.
  - The administrator's Qdrant key (`CMP_QDRANT_API_KEY`) was attached to any Qdrant address a user typed, a
    connection test included; it now goes to the server's own address (`CMP_QDRANT_URL`) only. An emptied Qdrant
    address means the embedded Qdrant, as the field says: the administrator's server was used. An address written
    without a scheme or a port is read as the client reads it (https with a key, port 6333), so the card no longer
    calls such a connection unencrypted, and its spellings share one index. A collection an earlier version left on
    a server without recording which one is named on the card (see "A Qdrant server", above).
  - With Claude, the graph extraction uploaded each PDF to Anthropic (whose client has a files API too) and left it
    there. The file API is now used with Gemini only; the other providers receive the document's text.
  - LangChain's tracing service (LangSmith) is switched off at start-up, its four environment switches and its own
    global switch: a tracing switch left in `.env` would have sent every prompt there.
  - An Ollama address on another machine is shown as such, not as "Local: no data leaves this server", with a
    warning when it uses http. The sidebar and the Start page say so too; a cloud model behind it shows both
    recipients, the model's host and the server's address with its http warning.
  - **A silent Ollama server is never read as running the model here.** A server that does not say in time where it
    runs a model (late, unreachable) refuses the engine's start, and Data > Clean asks it again at Send, sending
    nothing when it does not answer or names another place than at the start: a copy of a cloud model would
    otherwise read as a model of this machine, and be sent every value. The page says "Nothing was sent" for its own
    refusals, apart from the engine's errors. The sign-in page says that data stay on the server unless an AI engine
    that sends them elsewhere is chosen. Settings no longer draws such a server as "Local: no data leaves this
    server" beside the model, for a minute: it says that where the model runs is not known (or marks the model run
    elsewhere when the server's list says so), and asks again on the next run; its Data sharing card no longer says
    that the local provider keeps the data on this server. At an address off this machine, what the address says is
    still shown (the network's badge, the http warning), and the Data sharing card names the server, and a Qdrant
    server that keeps the index. Both name the model, and say that nothing is sent until the server says where it
    runs it, a model run elsewhere being asked about here first; where nothing listens at the address, Settings says
    that the server did not answer there.
  - The notice says that the confirmation is the user's, for one browser tab, and does not replace the approvals of
    a data-protection framework, and that what was sent stays with the provider. "Mistral AI (cloud, EU)" claimed
    a location the app cannot check: it reads "Mistral AI (cloud)".
- **Sharing a study configuration**: a switch leaves out the outlier rules that list row ids, which only mean
  something for the user's dataset.
- **Text from a file or the AI engine draws nothing on the page.** Streamlit reads some text anew after Markdown's
  escapes, so escaping did not stop it:
  - an answer of the AI engine with a `mermaid` block was drawn as a diagram, whose image shapes the browser fetched
    from any address the text named (the data-protection review had one fetched); a `math` block drew a formula;
  - `:material/name:` in a file's column, a rule's name or an answer was drawn as an icon, and so were character
    references such as `&colon;` once read; `:streamlit:` drew Streamlit's logo.

  These are now shown as written.

### Configuration and identity

- **`.env` is read at start-up.**
  - Before, it was read only when the Settings page's AI section was first imported. Outside Docker, the identity
    provider, the first administrator (`CMP_ADMIN_*`), `DATA_ROOT` and the log level ignored it. The AI keys were
    found only after someone had opened Settings.
  - `main.py` and `manage_users.py` now load it first. A variable already set in the environment still wins, as
    with Docker.
  - A setting written in `.env` now applies outside Docker.
- **An unknown identity provider stops start-up.** A misspelt `CMP_IAM_PROVIDER` (for example `ldap` or
  `better_authh`) silently gave local accounts. The app now shows the error and the valid names instead.
  `better-auth` is accepted, and the names are read without regard to case.
- **Admin > Users manages the accounts of the configured identity provider.** It always managed the local accounts,
  so under Better Auth its activations, deletions and password resets reached nobody who signs in. The page now names
  the provider, and says there is nothing to manage when sign-in is disabled.
- **A replayed trace reads the user's own files only.**
  - A trace can be uploaded, and the replay loaded a saved version it named by joining the name onto the datasets
    folder: a name such as `../../<user>/datasets/<version>` read another user's version. A saved version is now
    looked for in the user's datasets folder only, and a file chosen on the Reproduce page must lie in the user's
    workspace, as the paths a trace records already had to.
  - A replay without a workspace reads no file. It read any file of the server, and a signed-in user could have no
    workspace (see the next item).
  - A network path (`\\server\share\...`) in a trace, or typed on the Reproduce page, made a Windows server connect
    to that share to check it, sending the server account's credentials. Such a path is now refused before anything
    is opened, unless the data folder is on that share.
  - The Reproduce page no longer checks whether the statistics files an older trace names exist: nothing records them
    any more, and the check told whether any file of the server existed.
- **Every signed-in user has a workspace of their own, and two names share one only if they differ by letter case
  alone** (one folder on Windows and macOS; local sign-up refuses such a name).
  - A workspace folder was the username with each run of other characters than ASCII letters, digits, `_`, `.` and
    `-` replaced by `_`, and those three trimmed from its ends. Two names could share a folder: "j.smith@chl.lu" (a
    Better Auth e-mail) and "j.smith_chl.lu", which anyone could register in the application, so an account an
    administrator activated could open another's workspace; also "o'neil@x.org" and "o_neil@x.org", or "drlee." and
    "drlee".
  - A name that keeps nothing as a folder name (no ASCII letter or digit, such as "Мария") or that is longer than 64
    characters gave no workspace at all. Such a user's datasets and traces were saved in the shared folders under
    their name, and their document library and its indexes were those of every such user.
  - Now a name that is a folder name keeps it: every account created in the application. Any other name gets `_`
    and a readable code of it, which no folder name and no other name has: "j.smith@chl.lu" gets
    `_j.smith_at_chl.lu`, "o'neil@x.org" gets `_o_x27_neil_at_x.org`. A code longer than 64 characters gets `_` and
    32 hexadecimal characters of the name's SHA-256. Windows device names (`nul`, `con`...) get a code too.
  - **A local account whose folder changed finds its files at its first sign-in**: the folder the earlier version
    gave it is moved, when no other local account could own it (as its folder now or an earlier one), its new folder
    holds no file, and the folder is no link. Otherwise the folder stays where it is, and the server log names it.
  - **With Better Auth, run `python dev_scripts/move_workspaces.py` after updating.** Its list of accounts may come
    in pages, or name an account by its e-mail, so nothing is moved at sign-in (the log names the folder left). The
    script prints the plan, and with `--apply` moves a folder when no other listed account could own it. It can tell
    only when the identity provider lists every account, under the name each signs in with: check the count it
    prints. A folder two names shared stays with the account it is named after until an administrator splits it.
  - Creating an account in the application refuses a name whose folder exists, with the message of a name already
    taken: the folder may hold another account's files, such as the earlier folder of an account that has not
    signed in since. `manage_users.py create-admin` refuses it too, unless the operator adds `--reuse-folder` (a
    users database replaced, its folders kept). Accounts registered directly at Better Auth are not checked.
  - What a user without a workspace saved before stays where it was, and is no longer shown to them. In the data
    folder, the files of `datasets`, `stats`, `traces` and `traces/artifacts` whose names start with the user's name
    are theirs. The files of `traces/snapshots`, `uploads` and `vectors` (with its Qdrant collection), and the
    `DOCUMENTS` folder where the application runs, were shared by every such user and name nobody.
  - `dev_scripts/migrate_user_layout.py` moves the files named after a user into that user's folder and the others
    into the administrator's; it leaves `uploads` and `vectors`. Read its `--dry-run` plan first. A document index is
    rebuilt from the documents.
- **The cached statistics and correlation workbooks of Statistics & correlations follow every row and the user**
  (results corrected).
  - Streamlit tells two tables apart by a sample of 10,000 rows once a table has 50,000 or more. Two versions of a
    cohort that differed outside the sample (a corrected value, a few changed rows) could get the statistics and the
    correlation workbook computed for the other. Each cached result is now keyed by every row of its table, with
    the categories of a categorical column and the kinds of value of a text column.
  - The statistics saved in the workspace for a saved dataset were named after the dataset and its content only:
    the number of top values asked after the first had no effect. Their name now includes the settings that shape
    them.
  - The workbooks are cached for every session of the server, and the statistics for every user signed in to one
    browser session in turn: another user with a table that hashed alike could be served them. Each cached result
    is now keyed by the signed-in user's workspace too.

- **Better Auth: one workspace per account, however its name is typed.** The signed-in name, and so the workspace
  folder, is the identity provider's spelling of the account (its e-mail, or its username), never the text typed:
  Better Auth matches e-mails without regard to case, so one account typed in two cases had two workspaces. A
  provider that names no account refuses the sign-in; a name typed to a Better Auth without usernames signs in as
  the name of its `<name>@local.cohort` e-mail.
- **For the operator of a Better Auth deployment on Linux or in the Docker image** (a file system that tells case
  apart; on Windows and macOS the spellings were always one folder): an account may have, under `data/users/`, a
  folder of a spelling it signed in with before (`_Alice_at_Example.org` beside `_alice_at_example.org`), holding
  participant data of its sessions, which its user no longer reaches. The sign-in logs it, and
  `dev_scripts/move_workspaces.py` lists it: merge it into the account's folder after review (both may hold files
  of one name: keep both), or delete it under the study's retention rule; until then, a request to erase that user's
  data must cover it. A folder of another listed account is never such a folder: local accounts sign in by their
  exact name and are not looked at, and the script marks a listed account's folder whose name differs by case alone
  "another account's folder: never merge it" (two local accounts, `alice` and `Alice`, could exist before
  2026-10-20). Under local accounts, the script never plans such a merge either: a folder of a name in another case is
  a deleted or an earlier account's, kept for its owner or deleted under the study's retention rule; under another
  provider, it says to check whose the folder is first (a former local account's, after a change of provider).

### Usability

- **Show Explained Variance (Data > Enrich, PCA or FAMD) names the incomplete columns** and their missing values,
  where it showed the library's "Input contains NaN.".
- **The OpenAI and Mistral providers work.** Both use the `openai` package, which the `ai` group did not install:
  choosing either in Settings gave "'openai' package is not installed". The group now installs it, and `httpx`, which
  the Ollama connector uses, is declared rather than arriving through other packages. A test checks that each
  provider's packages belong to the `ai` group.
- **Settings keeps its choices for the whole session.** Streamlit forgets a choice when its page is not shown:
  - the day-first default never reached Import, the page that reads it;
  - a return to Settings showed Ollama, the first model and an empty consent box, and withdrew the consent of the
    engine that runs.

  The provider, models, typed keys, consent, chosen documents, vector database and import default are now kept. When
  an engine runs, Settings starts from its provider, model and consent.
- **Reset Cache on Home clears your statistics only.** It emptied every cache of every user of the server. The
  statistics are now kept per session, and freed when the session ends. The cache of correlation workbooks (Excel)
  keeps at most 8, for an hour.
- **Versions & traces: Download the trace (JSON).** The selected trace downloads as recorded, so its integrity
  check passes on another machine. Before, the page offered only the Word report.
- **Text files with an unusual delimiter.**
  - When none of the usual delimiters (comma, semicolon, tab, pipe) fits, the import detects rarer ones from
    laboratory, HL7 or older exports: colon, caret, tilde, hash, exclamation mark, broken bar, and the ASCII unit
    separator. Files read correctly before are read the same way.
  - The Import page offers **space** and **other…** (any single character). Enrich's external file and Validate's
    Compare get the same choice in **How the file is read**, which opens by itself when only one column is found;
    before, they had no way to change the delimiter.
  - A delimiter that cannot work (a letter, a digit, a double quote, or the decimal or thousands separator) is
    refused with the reason.
  - The delimiter chosen is recorded with the step, and the replay reads the file the same way.
  - Enrich and Compare used to read files given by their path with the `detect-delimiter` package, which found
    colons and tildes but read semicolon files with decimal commas as one column. They now use the import engine,
    and the package is no longer a dependency.
- **Visualize: Select columns to display on hover works again.**
  - Choosing a column raised an error since Plotly 7, whose traces no longer have `.get`.
  - Before that, every trace received the values of the whole table, so with a colour group a point showed another
    row's values, and bars or boxes showed the first rows' values.
  - The columns now go to Plotly Express, which matches them to the points of each trace. The choice is offered where
    each point is one row: scatter plots (points or regression), and line plots without aggregation or interval band.
- **Analyze > Hypothesis tests: the result card explains its assumption checks.**
  - The card showed "normality (No)" and "normality (Yes)" side by side, with neither the group variable, the
    finding, nor whether the check matters for the test.
  - Each check is now one line: the group it concerns (*Normality, diabetes = No (n = 506)*), the finding with its
    test and p-value, and what it means for the test that ran. For example, unequal variances are "Not required:
    Welch's test allows the groups different variances", and non-normality with 30 or more values is not critical
    for a test of means.
  - The same reading feeds "How to read this".
- **Analyze > Hypothesis tests: the figures of the detailed view.**
  - They stretched to the full width at fixed heights, the histograms overlaid opaque counts, and one Q-Q plot of
    the pooled residuals sat beside per-group normality checks.
  - Four figures now form a two-column grid at one height, one colour per group throughout (the colour-blind-safe
    palette): box plot with brackets and n, means with 95% CI, histograms as the percentage of each group, and a
    normal Q-Q plot of each group.
  - Significance brackets give "p < 0.001" rather than scientific notation, here and on Visualize.
- **Group comparison pooled over the imputed datasets: Test selection.** *Recommended* keeps the automatic choice.
  *Choose the method* lets a numeric variable in two groups be compared with Student's t-test (equal variances)
  instead of Welch's, pooled the same way, and three groups or more with the equal-variance linear model (see
  Statistics). A warning says why the recommended analysis is recommended, and the summary and the dossier mark
  the chosen one. The page says which analyses have a single pooled analysis (categorical variables) and which
  have no pooling rule (rank tests, Fisher's exact test).
- **Enrich > Create new variables: the columns chosen for a transformation stay chosen.** Applying a transformation
  adds columns to the draft, and the column list then started again empty, so a second transformation of the same
  columns meant choosing them again. The three column lists (encoding, PCA and FAMD, the other methods) now keep
  the choice.
- **Groups to include: groups that differ only by a space are told apart.** "Luxembourg" and "Luxembourg " are two
  groups, which the list showed identically, so the tutorial cohort's sites seemed to be listed twice.
  - A space at either end, or a run of spaces, now shows as ␣ (*Luxembourg␣*).
  - A warning names the groups that differ only by spaces or capitals, and where to clean them: Data > Clean >
    Categories, into a copy beside the variable (`site_clean`) to group by.
  - Nothing is merged for you: the analysis uses the values as they are.
  - The same applies to the pooled comparison over the imputed datasets and to the power analysis.
  - Another grouping variable now starts with all its groups. The list kept the previous variable's choice, none of
    which is a group of the new variable, so it was empty (Analyze and the power analysis).
- **The conda environment installs what the application uses.** `environments/environment.yml` kept a list of its
  own, which had drifted: it installed ChromaDB and three LangChain packages that the application no longer uses,
  and none of the vector databases (LanceDB, Qdrant), the OpenAI, Anthropic and Ollama connectors, pyarrow, xlrd or
  lifelines. It now installs Python 3.14 from conda-forge only (never the user's `defaults` channel), then the
  locked packages of `requirements.txt`, which follow `uv.lock`; a test keeps it so. The README shows how to use it,
  how to update it (create it again), and that on macOS the full install needs Apple silicon.
- **Rules read as written.** A comparison written with `<=`, `>=`, `->` or `--` between spaces was shown with ≤, ≥, an
  arrow or a dash wherever Markdown shows text: the participant flow read "age: excluded unless 18 ≤ age ≤ 85" where
  the rule's box reads "18 <= age <= 85", and an expression appeared as its user did not write it.
- **A configuration loaded on Validate shows its criteria in the sidebar at once.** The sidebar still said "every
  row", with nothing to tick, until the next click. The file is now read once when it is uploaded: it was read again
  on every click while it stayed in the uploader, so a rule removed from the session after the upload came back from
  the file.

### Internal structure: one catalogue of trace steps

- **`core/steps.py` registers every kind of trace step once**, on the new shared kit `core/registry.py`. Each kind
  declares:
  - its title in the trace report;
  - the part of the workflow that records it;
  - how the replay treats it;
  - whether it changes the data.

  Before, seven files kept their own lists of step names: the replay, the trace report, the workflow progress, the
  participant flow, the study dossier and the imputation bookkeeping. They now all read the catalogue.
- **The trace report titles every step.** Five appeared as their name in words: renamed columns, clipped outliers,
  the import's parse report, saved versions, and data replaced by a page.
- **Old traces still read and replay.** Four kinds that no page records any more are kept as legacy:
  `apply_filter`, `missing_value_handling`, `multiple_imputation` and `outlier_handling`. A trace holding
  `outlier_handling` now replays from its snapshot instead of skipping the step as unknown.
- **A step recorded under an unregistered name is logged**, and the test suite refuses it.

### Internal structure: the safety net for the architecture work (M5b)

- **The layers are checked.** `tests/test_layering.py` classifies every module by layer, from `utils` up to the
  pages, and checks five rules:
  - imports go down the layers;
  - no import cycles;
  - nothing below the user interface reaches Streamlit;
  - the AI providers' packages are imported only by their connectors;
  - the command-line entry point loads neither Streamlit nor the AI packages.

  It follows what actually runs: imports inside functions, parent packages, and modules named in strings. Today's
  exceptions are listed, each with the step that removes it, and the lists can only shrink.
- **Formatting covers every file.** CI and pre-commit now check the whole repository with `ruff format`, except a
  list of the 166 files not yet formatted, which can only shrink: a test fails when a listed file is formatted and
  still listed. Each file is reformatted in its own commit, recorded in `.git-blame-ignore-revs`.
- **Type checking covers every package.** pyright now checks all twelve packages and both entry points, where it
  checked six. The errors of today's code are counted in `dev_scripts/pyright_baseline.json` (24 in 11 files when
  the check was added, 17 in 10 since the Validate changes below). CI fails when a file has more errors than its
  count, and when it has fewer until the count is lowered, so the count can only fall. A setting that pyright did not recognise (`reportPossiblyUnbound`) now has its real name.
- **Every package has a coverage floor**, about 2 points under its measured coverage: the pages, `utils`,
  `prompts` and `monitor` had none (`monitor`, at 8 %, needs tests). Floors only rise: a package more than 4 points
  above its floor fails until the floor is raised. The overall minimum rises from 63 % to 70 % (72 % measured).
- The pre-commit hook and CI format with the same version of ruff, which a test checks against `uv.lock`.

### Runtime (M5b)

- **An interrupted imputation stops all its processes and deletes its copy of the data.** A click during a parallel
  multiple imputation reruns the page, which skipped the clean-up. The run's interpreter and its worker processes
  ran on, unseen, on cores already given back to other runs, and the temporary folder with a copy of the data stayed.
  The workers now exit with the interpreter that started them, and the folder is deleted however the run ends. On
  Windows, the run starts the base interpreter of the virtual environment, as Python's multiprocessing does:
  stopping the environment's launcher left the interpreter it started running. The interruption itself reaches the
  page unchanged; it no longer turns into a failed run that was redone in one process.
- **Imputations share the processor cores of the server.** Each session started as many worker processes as the
  server has cores minus one, so two people imputing at once ran twice that number. The worker processes are now
  shared by every session of the server: a run gets the ones that are free and never waits. When fewer than two
  are free, it runs in one process, and the page says so. `CMP_MI_MAX_WORKERS` sets the total (default: the cores
  minus one); set it on a container with a CPU quota (`cpus:`), which the app cannot see.
- **Changes that never reach the trace no longer leave copies of the data behind.** Each merge, transformation
  and imputation prepared on the Enrich page saves a copy of the whole table (a snapshot) in the workspace before it
  joins the draft. The copy stayed when the change never reached the trace: a draft discarded, redone on newer data
  or refitted on the current population, or dropped when another dataset was loaded, the dataset was cleared or the user signed out; a change that changed nothing or failed; and a
  copy whose writing failed part-way. These copies are now deleted. Only files in the workspace's snapshots folder
  are deleted, and never one that a saved trace names (the replay and the fast mode of Reproduce use them).
  - Limits: a draft still pending when a session ends without signing out (a closed tab, a server restart) keeps
    its snapshots, and copies left by earlier versions stay until they are deleted by hand.
  - A deletion is a plain file deletion: copies kept by backups or synchronised folders stay (README, "The data
    folder").
- **The column types are worked out once per dataset.** Validate, Statistics & correlations, Visualize, Hypothesis
  tests & epidemiology and Survival & regression sorted the columns into numeric, categorical, date and other types
  on every click, trying a dozen date formats on each text column; Statistics & correlations did it four times per
  click. The types are now kept until the data or the ticked criteria change.
- **The quality audit on Validate runs once per dataset and detection settings.** The dashboard audited every row
  again on every click, a score weight included. The audit is now kept until the data, the criteria definitions or
  the outlier detection settings change.
- **The health scorecard follows the outlier detection settings at once.** It sits above those settings and used
  the ones stored in the click before, so it followed a change one click late, and showed the default settings for
  one click after each change of the data. It now reads the settings from their controls.
  - The settings are kept when the data change, wherever the change is made, and when you leave the page and come
    back: the quantile limits started again at 0.01 and 0.99, while the scorecard still used yours. Loading another
    dataset resets them.
  - With a multivariate method, the score uses every numeric column, as its help now says; the table below it
    counts the outliers of the columns selected.
- **Each tab reads its own data** on Validate, Statistics & correlations and Hypothesis tests & epidemiology; the
  tabs passed their table on to the next one.
  - On Validate, the anomaly check's flag columns reached the Outliers tab, where a multivariate method (Isolation
    Forest, Local Outlier Factor, DBSCAN) selected them by default: its result depended on whether the check had
    been run. The inclusion check also showed the anomaly flags. Each check now shows its own flags, and the
    outlier detection works on the dataset.
  - On Hypothesis tests & epidemiology, the chosen transformation is computed in the Analysis tab only, where it
    applies, and its note is shown there.
- **Validate runs only the open tab.** Each click ran all six tabs: the dashboard, both criteria checks, the
  outlier detection, the participant flow and the file comparison. Now only the open tab runs. Compare Data Files
  still shows its source controls while it is closed, because its file uploaders cannot keep their files otherwise,
  but reads and compares nothing until it is opened. The preview of the text columns that look like dates is worked
  out once per dataset. The controls of a closed tab keep their values while you stay on the page;
  the confirmations (overwriting a criterion, keeping only the population's rows) are asked again. The dashboard
  records the quality check and the workflow step when it is open, which it is when Validate opens.
- **Statistics & correlations runs only the open tab.** Each click computed the statistics, rebuilt the renaming
  table and prepared the benchmark's copy of the data (the benchmark itself runs from its button). Now only the open
  tab runs, and its controls keep their values while you stay on the page.
- **Hypothesis tests & epidemiology runs only the open tab.** Each click ran the six tabs. Now only the open tab
  runs; its controls keep their values while you stay on the page, and a result of the Analysis tab is still
  offered to the Power tab.
- **The session keys shared between the tabs of these pages are declared** in `ui/keys.py`: the module that
  writes each, how long it lives and the modules that read it. A test checks the declarations against the code.
  What the application clears when another dataset is loaded, or when the data change, is derived from these
  declarations (`ui.state.DERIVED_KEYS`, `KEPT_ON_DATA_CHANGE`), which now cover every key it clears: the dataset's
  own state (`working_df`, the Enrich draft, the results, the multiple imputation, the workflow marks) and what the
  pages computed on it. Fourteen names that nothing wrote any more are gone, among them the analysis results the
  result store replaced, and a quality gate counts the keys written without a declaration, a count that only falls.
  For developers, "working" now names one table only: `working_df`, the analysis population; what Enrich works on
  (its draft, or the dataset) is `draft_frame()`, which was `working_frame()`, with its fingerprint `draft_fp`.
- **Inputs that show a value kept elsewhere follow it again.** Keeping every control's value while its tab is closed
  made three inputs come back stale: a column renamed and renamed back was renamed again at the next Apply; the
  Mann-Whitney effect returned to its old value after a change of scale; and a chi-square result loaded into the
  power calculator kept the calculator's previous effect and minimum dimension, under "Parameters loaded!". These
  inputs are no longer kept on their own, and loading a result sets the calculator's inputs themselves.
- **Opening Validate's quality dashboard no longer keeps the browser busy for a minute.** Its nullity matrix gave
  every row a label, 1,206 of them in 500 pixels for the tutorial cohort, which could not be read and took the
  browser about a minute to draw; since only the open tab runs, that minute came back each time the dashboard tab
  was opened. The matrix now labels the rows that fit (every 20th row there; the hover names each row): reopening the
  dashboard kept the browser busy for 63.5 s, and now for 2.7 s (the tutorial cohort, in Edge).

### Settings and preferences (M5b)

- **One settings object** (`utils/settings.py`): every setting the application reads, under the name of its
  environment variable (unchanged), grouped by subsystem and validated; the keys and passwords are hidden when
  printed. A test checks that `.env.example` lists exactly these settings, in both directions, that its values are
  the defaults and that its secret lines are empty.
- **A wrong setting stops start-up, with its name.** The application and `manage_users.py` load `.env`, then
  validate every setting before anything reads one; a wrong one stops start-up with the variable's name and what is
  expected, never its value. Before, some wrong values counted silently as others (`CMP_LOG_LEVEL=verbose` as INFO,
  `CMP_OFFLINE=enabled` as off), and some failed later (`CMP_MI_MAX_WORKERS=0` at the first imputation). Check your
  `.env` when you update: a value accepted before may now be refused.
- **A `.streamlit/secrets.toml` is no longer read.** Streamlit copied every value of that file into the environment
  when the server started, over the environment and `.env`: a `CMP_IAM_PROVIDER="disabled"` left there turned
  sign-in off without a word. The committed configuration now turns it off (`[secrets] files = []` in
  `.streamlit/config.toml`), so the settings come from the environment and `.env` only. A file that still exists is
  named in the start-up log. **If you kept values there, move them to `.env` before you update.**
- A setting that stops start-up is also written to the server log (`docker compose logs`), with the reminder that
  `.env` is read once: correct it, then restart.
- **No credentials in an address, none in the log.** An `OLLAMA_BASE_URL` or `CMP_QDRANT_URL` holding a user name or
  password stops start-up: it was shown to every user in Settings and logged. The log redaction also removes the
  credentials of any address (`http://user:password@host`) and a key's value without the spaces around it, the form
  the settings use. A password is used as it is, spaces included. A wrong boolean names the accepted spellings (1/0,
  true/false, yes/no, on/off), and an unknown identity provider is named without its value.
- **One workspace per account.** A new username must begin and end with a letter or a digit, and is refused when it
  differs from an existing one only by case or by a final `.`, `_` or `-`: `drlee.`, `drlee_` and (on Windows and
  macOS) `DrLee` were valid new accounts that shared `drlee`'s workspace folder, its datasets, documents and
  preferences, once activated. Existing accounts are not changed.
- **An empty value counts as unset everywhere**, as `.env.example`'s empty lines mean: `CMP_IAM_CACHE_TTL=` stopped
  the identity manager, and `CMP_RANDOM_SEED=` every statistics module at import. Every part of the application now
  reads its settings from the one object, the log redaction included (from the raw environment, so that a wrong
  setting cannot stop it).
- **Settings keeps your choices for the next session**: the AI provider and its models, Claude's embedding
  provider, the vector database, the graph engine and the day-first reading of dates, saved in your workspace
  (`preferences.json`) when you change them, also from a page's own graph engine menu. Before, every sign-in started
  from the defaults. API keys, the confirmation that data may leave the server and the addresses of an Ollama or
  Qdrant server (they decide where the data go) are never saved: a cloud provider kept from the last session starts
  nothing until you confirm again. A saved choice the server no longer offers is not used, and the page names it.

### Connectors: the AI providers, vector databases, graph engines and identity providers share one shape (M5b)

- **An unknown graph engine or vector database stops start-up**, as an unknown `CMP_IAM_PROVIDER` (see
  "Configuration and identity") and the new `CMP_AI_PROVIDER` do: a `CMP_GRAPH_RENDERER` or `CMP_VECTOR_STORE` this
  version does not offer stops start-up with the variable and the valid names, never the value (a mistyped value can
  be a pasted key or address). Names are read in any case, with the spellings already accepted, and an empty value
  means the default.
  - Before, an unknown vector database counted as `auto` without a word, and an unknown graph engine as `auto` with
    its value written to the server log: if you ever set one wrongly, look in older logs for a key pasted by mistake.
  - **Check your `.env` when you update.** The server itself still starts, and Docker's health check stays green: the
    application shows the message instead of the sign-in page, and writes it to the server log (`docker compose
    logs`) when a page is opened.
- **New setting `CMP_AI_PROVIDER`** (`auto` by default, meaning Ollama at `OLLAMA_BASE_URL`; or `ollama`, `gemini`,
  `openai`, `mistral`, `anthropic`): the AI provider Settings preselects for a user who chose none. The user's own
  choice wins. A cloud provider named there receives none of the user's data until the session confirms it. An engine
  started without a provider now uses the server's, with the models that provider declares first (it was Google
  Gemini, a cloud provider nobody chose).
- **One choice control in Settings** for the AI provider, the vector database and the graph engine.
  - It offers only what can run on this server, and says which one is used and why: your choice for this session,
    your saved choice, the server's setting, the default, or the recommendation for this machine.
  - It names a saved choice or a server setting that was set aside, until you choose again, and lists what cannot
    run here with the reason and the group to install.
  - An AI provider whose library is not installed is no longer offered (it was, and failed when the engine started).
  - The vector database control can no longer be emptied.
  - The graph engine's first option names the engine it gives: "Automatic: Plotly (offline)", or "Server default:
    <engine>" when `CMP_GRAPH_RENDERER` names one (it said "offline first" even when the server's yFiles drew).
- **A choice that cannot run here gives way to the next one, and the page says why**: the session's choice, then the
  saved one, the server's setting, the recommendation for this machine, then the default order. "Automatic" at any
  level leaves the choice to the next one, so the session's "automatic" is the server's default. A saved name matches
  in any case; a name shown in a notice drops control and invisible characters and is cut at 64 characters.
- **Graph engines.**
  - The availability checks no longer import Plotly, NetworkX or yFiles: a broken install is listed, and fails only
    when drawing. A yFiles 2.x that lacks part of the API is now offered; drawing with it shows an error, then falls
    back to Plotly (with `CMP_GRAPH_NO_FALLBACK`, only the error). Before, it was listed as unavailable.
  - Offline (`CMP_OFFLINE=1`), an engine that needs internet access is reported as disabled by the offline mode, not
    as one to install.
  - After a failed drawing the fallback is Plotly only, and the notice names it. The licence caption names the engine
    that drew: it showed yFiles' usage-data notice under a graph that Plotly drew.
  - A drawing error is shown as code and cut. The server log gets the engine and the type of error only (a library's
    message can quote the graph's labels), with the details at the debug level.
- **Vector databases.** The server's setting and the machine's recommendation are used only when their engine can run
  here; otherwise the next one is used, and the card says why. A saved engine this version does not offer is named
  as "not offered here". When no engine can run, initialising the engine says so, with the reasons and the install
  command.
- **AI providers.**
  - The providers are declared in one place, each with its chat and embedding models, its key and whether it is a
    cloud provider; Settings and the engine read it. The default models are worked out in one place: Claude's engine
    no longer gives Ollama Gemini's embedding model, and a custom endpoint's index names its model.
  - Document insight names each PDF left out of the graph, with the reason. When none gives a graph, it says why,
    instead of showing an empty one and saying the graph was merged from every document.
  - The key field of Gemini and Claude says that a typed key asks the provider which models it may use: the key is
    sent, none of your data. The Start page's AI card no longer promises Ollama on this machine.
- **Identity providers** are a connector family too, still chosen by `CMP_IAM_PROVIDER` only. Importing the identity
  package no longer loads DuckDB, bcrypt or requests.
- **For developers.** `core/registry.py` holds the connector kit: `ConnectorRegistry`, `Selection` and `Availability`.
  - A family is a `Base*` class with `name`, `display_name` and `availability()`, registered lazily as
    `"module:Class"`, with one contract test per family (`tests/connector_contract.py`).
  - `ui.components.connector_selector` is the one choice control, and `manage.connectors.check_connector_settings`
    the start-up check.
  - Moved: `graph.ui` and `graph.legend` are now `ui.graph_view` and `ui.graph_legend`.
  - Removed: `GraphRendererType` (`GraphConfig.renderer` is a checked name), the graph manager's `registry()` and
    `available_renderers()` (the registry `GRAPH_RENDERERS` and `availability()`), and
    `manage.vectorstores.ENGINE_TITLES`, `ENGINE_SUMMARIES` and `resolve_engine` (`VECTOR_STORES.display_name`, each
    engine's `summary`, `select_engine`).
  - `ConnectorFactory.create_connectors` raises `ValueError` on an unknown provider; it built Gemini's connectors.
  - A renderer's `capabilities` is a class attribute, and `availability()` returns an `Availability`.

### The services of a session, built in one place (M5b)

- **Statistics & correlations and Enrich no longer load the AI packages when they open.** Each built an AI engine on
  every visit; the engine is now built by Settings, or by the feature that needs it. Validate and Visualize no longer
  build a dataset store that nothing read.
- **Signing out stops the AI engine** before the session is cleared. It was deleted without being stopped, and kept
  its connections until Python released it.
- **A session never holds anything of another user.** The user changes only by signing in again. A session that
  finds another user's services, dataset store, trace or AI engine (which the application itself does not produce)
  ends as a sign-out ends it, and asks for a sign-in.
- **A replay reads files only through the resolver it is given** (`manage/paths.PathResolver`): the user's workspace
  in the application, only the named files for a command line, and no file without one. The fixes this brought are
  under "Configuration and identity".
- For developers:
  - `manage/services.py` builds the services of the server process (`Shared`) and of a session (`Services`). It loads
    neither Streamlit nor the AI packages, so M8's command line will build the same services. `ui/services.py` keeps
    them for the session: `shared()`, `services()`, `ai_engine()`, `end_session()`.
  - `DBManager`, `TransformationManager` and `RAGManager` take the user's workspace (`scope=`) and never ask the
    Streamlit session; only the composition root builds them, which a test checks.
  - `run_trace`, `apply_steps`, `load_source` and `execute_trace_pipeline` take `paths=` (a `PathResolver`) instead of
    `path_overrides`.
  - `utils/session_scope.py` moved to `ui/session_scope.py`; `utils/path_utils.py` was removed (`manage/paths.py`).
  - The shims that imported pages from below were removed: `utils.analysis_utils.render_analysis_configuration`,
    `utils.statistics_utils.show_test_guidelines` with `app_pages/statistics_guides.py`,
    `explore.corr_matrix.get_yfiles_network_data` and `app_pages/transformation_logic.py`.
  - The layer test's exception lists for imports going up and for Streamlit below the user interface are empty.

### Criteria: one reading of a rule, kept as written (M5b)

- **Opening Validate's anomalies or inclusion tab no longer changes the analysis population** (results corrected).
  The tabs set their family's operator to "any" and "all" on every run. A loaded configuration whose family keeps
  "at least 2 rules" lost it when its tab opened: the criterion "At least 2 rules of clinical_anomalies" no longer
  existed, so a population that had it ticked dropped it without a word. A family keeps how it reads now (one
  without an operator reads "any"); a tab, or the AI assistant's "Add", gives an operator only to a family it
  creates.
- **A loaded configuration adds its rules whole, never mixed into the session's.** A rule of the same name was merged
  key by key: a numeric rule "age" and a loaded expression "age" became one rule holding both, which was refused
  while the page said the configuration was loaded. A rule the session holds now keeps the session's definition
  whole, and the page names the rules whose definition in the file differs, as it already did for the derived
  variables. A family that holds rules keeps how it reads, and is named when the file's operator reads otherwise.
- **A malformed rule is refused when a configuration is loaded, and never stops a page.** A bound written
  `"18 years"`, frozen bounds or listed rows of the wrong shape, or a threshold rule written `"two"` passed the check,
  then raised an error the pages did not expect: the sidebar counts every criterion before each page, so every page
  failed until the session ended. Such a rule is now refused by name when the file is loaded; one already in a
  session reads "cannot be evaluated". A listed range is clipped to the table before it is expanded: `[[0,
  1000000000]]` made the server allocate gigabytes. What evaluates today (a bound written `"18"`) still loads.
- **The participant flow and the dossier describe every rule in full.** Nothing a population or a trace records
  changes: only these words.
  - A family of rules that fire together read "at least 2 of: old, age", without the rules' definitions, though the
    dossier gives the definition of every criterion. It now reads "at least 2 of: old (df['age'] > 80); age (age <=
    85)", and says when such a rule is met by every row or by none (at least 0, or more rules than it has).
  - Listed rows always read "(a multivariate outlier method)", also when Validate froze z-score, IQR or quantile
    outliers. They now say how and where they were flagged: "one of the 3 listed rows (flagged by |z| > 3 on sbp)",
    "(flagged outside quantiles 0.01–0.99 on any of ldl, hdl)", "(flagged by Isolation Forest on age and sbp
    together)". Only the methods Validate offers and the names of columns are written: a loaded file can hold any
    text there. A rule frozen from Validate's outliers records the columns the method analysed: an identifier chosen
    for a multivariate method, which the method leaves out, was named as if it had been used.
  - Ranges are written as comparisons, which say whether a bound itself counts: "18 <= age <= 85", "potassium < 2.5
    or potassium > 7", not "within [18, 85]". A frozen bound open on one side read "age outside [None, 85]"; it now
    reads "age > 85". Bounds on several columns read "ldl < 0.5 or ldl > 9 or age > 85", and reversed bounds are said
    so.
  - A rule that the check of a loaded configuration refuses reads "cannot be evaluated" and why, never "age <= None".
- **The flow says what each criterion does, and how a missing value counts.** Each criterion in the details of an
  exclusion reads "Implausible age: excluded when df['age'] > 110" or, for an inclusion criterion, which is a
  requirement, "Adult: excluded unless age >= 18". A population kept as the dataset lists both roles under one exit,
  where "Adult: age >= 18" read as if the adults had been removed; the dossier now gives these criteria too, one line
  each under the step, since keeping the population unticks them. A note under the details and under the dossier's
  criteria says: "A participant whose value is missing meets no condition on it: an exclusion criterion keeps them,
  an inclusion criterion excludes them. In an expression, a missing value meets .isna(), and may also meet a
  condition written with != or ~ (not)."
- **Validate and the quality dashboard show one box per rule, in the flow's words.** Their lists decided a rule's
  kind by "numeric" alone: frozen bounds, listed rows and a rule "at least k of" showed as an "Expression" with "No
  expression defined". Each box, closed until opened so that a long list stays short, is titled with the rule's name
  and its kind ("Implausible age · Expression"), and gives what makes it fire, the words of the participant flow and
  the dossier, with its description; a rule that cannot be read says why. Names, descriptions and the flow's details
  show as written, never as formatting. The dashboard's anomaly report highlights the cells of the columns each rule
  reads: only a rule named like a column had its cells highlighted, so an expression's never were.
- **The AI assistant's "Add" replaces a rule of the same name only when asked.** It replaced it without a word, so a
  ticked criterion could change under the user. Validate's form asks before it overwrites a rule, and the assistant
  now does too ("Replace the rule `age`"); both show the names as written.
- **A configuration for someone else is a file of its own, and holds only the criteria and the derived variables**
  (privacy). The download for sharing was a switch, off by default, that left out only the rules listing row ids at
  the top of a family. What went into the file:
  - a rule "at least 2 of" whose combined rules included listed rows kept the dataset's row ids;
  - every other key of the configuration: this installation's folders, and the full paths of the files uploaded for
    an enrichment, which name the user's workspace;
  - the notes of the derived variables, and any key a hand-written file held in a rule.

  **Download for Sharing** now writes `config_for_sharing.json`, beside the whole `config.json`.
  - It holds the description, the criteria and the derived variables without their notes.
  - Each rule keeps only the keys its kind reads, each with a value of the type read there; a rule holding
    another value there, that cannot be read, or that fails the checks of a loaded file, is left out whole. A
    family's operator and each derived variable are read the same way: the copy never relies on those checks
    having run.
  - A rule that lists rows (outliers frozen as rows by any method, also inside a rule "at least k of") is left out.
    A family counted "at least k of" goes whole when one of its rules is left out: "at least 2 of" the rules left
    would select other rows.

  The page names what was left out, and the rules shared without keys this version does not read; everything else
  is kept as written (the names, the descriptions, the expressions and the derived formulas).

### Criteria: a missing value never fires a rule, written with "!=" or "~" too (results)

- **Before:** an expression fired on a missing value when written with `!=` or `~` (not): `~(df['height_cm'] >= 100)`
  fired on every missing height (58 rows of the tutorial cohort, against 3 for `df['height_cm'] < 100`), and
  `df['status'] != 'withdrawn'` on every missing status, against the rule that a missing value fires no criterion.
- **Now:** an expression is read in three-valued logic, as SQL's `WHERE` reads it: a comparison or a test of a value
  (`isin`, `between`, the tests of `.str`) on a missing value is unknown, "not unknown" is unknown, and a rule fires
  where its expression is true only. One reading however the test is spelt: `.ne()`, `.ge()` and the other comparison
  methods (`.ge(other=100)` too), `np.logical_not` and its siblings, `(test) == False` and `(test).eq(False)`, a
  comparison of two tests (unknown where either is), and `between` (its bounds given by keyword too) with a missing
  bound (unknown unless the other comparison is false). `.isna()` still finds the missing values, and `df['x'].isna() |
  (...)` fires on them; an expression that gives a missing value a value itself decides it, whatever the column's dtype:
  a test's `.fillna(True)` or `.fillna(False)` fills its unknowns (`(df['status'] != 'withdrawn').fillna(False)` fired
  on the missing statuses of a text column, and `(df['egfr'] >= 30).fillna(True)` kept the missing values of an Int64
  column only), and an `isin` list holding a missing value finds the missing values (`np.nan` found a float's, not an
  Int64's), their keyword spellings too (`fillna(value=True, axis=0)`, `fillna(True, inplace=False)`,
  `isin(values=[..., None])`). Inside any other call (`np.where`, `.astype`) and in a text test's `na=` it is read as
  before.
- **An inclusion criterion written as a negation** ("not pregnant", `df['pregnant'] != 'Yes'`) now excludes every
  participant whose value is missing, men included where pregnancy is recorded for women only: write
  `df['pregnant'].isna() | (df['pregnant'] != 'Yes')` to keep them, or the rule as an exclusion criterion.
- **Said where it counts.** The participant flow and the dossier count apart the rows an inclusion criterion excludes
  for want of a value ("Not pregnant: 500 of the 508 rows it excludes first lack a value it reads (pregnant)"), a
  reason for non-participation of its own (STROBE item 13), however the criterion is written: with `.fillna(False)`,
  `.notna() & ...` or a missing value in an `isin` list, the same 500 rows lack the value (they counted 0). The
  criterion editor says it before a criterion is added, with its share of the rows ("under 1%" for a few, never "0%";
  "over 99%" short of all, never "100%") and the expression that keeps them (for a criterion of two columns or more,
  its negation added as an exclusion criterion: `isna() | (...)` over each column would also keep a minor whose
  consent is missing), and leaves alone a criterion that says what a missing value gives; the AI engine that writes
  criteria is told the rule. A rule counting "at least k of" its rules lacks a value only where its missing rules
  could still decide it, each rule read by its value (`(a > 1) | (b > 2)` is known where `b` is 5): a row whose known
  rules already keep it under k is excluded for a known reason. A population kept as the dataset gives the dossier's
  table its "lacking a value" column too.
- **A trace recorded before** replays its populations with the rows they kept then, and says that the rules changed
  (version 1), not the data; a population now records the version of the rules it was read under. A population that
  kept more than 20,000 rows holds the rows its criteria excluded instead, and the table's other rows are used; one
  that holds neither stops the replay at a step that changes the data on it (a freeze, an imputation), rather than
  read its criteria under the new rules. So is a population of this version whose criteria keep other rows of the very
  table it was recorded on (its fingerprint): the same definitions on the same data, so a spelling is read otherwise
  since (a test's `fillna(True)` on a float column), and the replay says so, where it said that the data differed.
- **A study configuration written before** says so when it is loaded: the configuration downloaded records the
  version of its rules (`rules_version`), and one uploaded without it, or of an earlier version, names the criteria
  that select other rows of the loaded data now, with how many more or fewer rows each excludes, a family counted
  "at least k of" its rules included.
- **What changes:** a study whose criteria use `!=` or `~` on a column with missing values may select other rows. The
  rules' version is now 2, so every study with criteria gets a new fingerprint; its files, saved before, still load.
  The participant flow, the dossier and the quality dashboard's help say how a missing value counts.
- **What to write, criterion by criterion.** The notice of a configuration written before tells each criterion of
  one column the expression that brings back, as before, the rows whose value is missing: kept by an inclusion
  criterion, excluded by an exclusion criterion (it said to keep them for every criterion, the opposite of what an
  exclusion criterion needs); any other is said to check. It counts in rows, and no longer speaks of "rules of
  version 1".
- **The study's own count.** A criterion's count is not the study's: "not pregnant" excludes every man whose pregnancy
  is not recorded, whom "women" excluded already. The notice now ends with the rows the ticked criteria keep, now (as
  the sidebar counts them) and under the earlier reading; with none of its criteria ticked, it says that the analysis
  population is the same either way (it counted every criterion of the file, ticked or not, and said "as the file was
  written" of a file that states no version).
- **Where the notice is said.** It sat below the fold of the sidebar, went when the page was left, and said nothing
  when no data were loaded yet. The sidebar now gives one line; the notice above Validate's tabs says which criteria
  select other rows and what to write for each, once the data are loaded (a file uploaded before them is said when
  they come), until it is dismissed. A file stating no version (downloaded before the version was recorded) is said to
  be possibly of the earlier rules, not certainly. The notice reads the criteria the session took from the file, as
  the session holds them, not a copy of the file: a criterion corrected as it advises, or removed, leaves it, the
  criteria of a second earlier file join those of the first, and its counts are those of the data loaded now. The
  tutorial's configuration states the version of its rules, so that its own file, loaded on Validate, is never said to
  be an earlier one, and loading the tutorial cohort with its configuration clears the notice.

### Internal structure: one catalogue of criterion kinds (M5b)

- **Each kind of criterion is one entry of a catalogue** (`core.criteria.CRITERION_KINDS`): how a rule of that kind
  is recognised, evaluated, described, checked when loaded, shared, and how it treats a missing value. The five kinds
  (a threshold of rules, listed rows, frozen bounds, a numeric range, an expression) were branches in four functions;
  the rows each selects, its fingerprint and its words are as they were.
- **A definition may state its kind** (`{"kind": "date_order", ...}`): M6's date checks and M9's concepts are one
  registration each. The five kinds are still read from their keys, whatever a stated kind says. An older version
  refuses a rule of a kind it does not know, and names that kind.
- **Every rule the application writes comes from one writer per kind**, and a quality gate keeps it so.
- The developer guide's chapter on the study configuration gives the kinds, how a definition is read, why a stored
  definition is never rewritten, and how to add a kind.

### Documentation: the developer guide's architecture (M5b)

- **The architecture chapter is rewritten.** Its picture predated `core`, `biostats`, `ingest`, `enrich`, `graph` and
  `ui`. It now gives the layers and the rules the layer test holds, the two extension mechanisms (connector families
  and catalogues), the composition root, settings and preferences, the session state and what the application clears,
  the runtime, and the checks that keep it so.
- **Recipes** for adding a connector, a kind of trace step, a criterion kind, an analysis and a page panel, each with
  the test that guards it.
- The contributing notes no longer send new helpers to `utils`: new code goes in the layer it belongs to.

### Formulas: a text inside a formula is no longer rewritten (results corrected)

- **A column's name inside a text literal broke the formula.** The evaluator renamed the columns in the formula's
  text before computing it, text literals included: in `np.where(diabetes == 'Type 2 diabetes', 1, 0)`, the
  "diabetes" of the literal was renamed too, so the comparison never matched and the new variable was 0 on every row,
  without an error. Columns named like the evaluator's internal names (`var_0`, `var_1`) could also be taken for one
  another. The columns are now renamed in the formula's parsed form, never in its text.
- **Replaying a trace** computes such a formula correctly, so it can differ from the value recorded by an earlier
  version; the log notes every formula that holds a column's name inside a text literal.
- `round()`, `abs()`, `min()` and `max()` now work in a formula, as the documentation said (they were taken for
  columns and refused); a bare `sqrt()`, `log()` or `exp()` is refused with the hint to write `np.sqrt()` and so on.
- A formula longer than 3,000 characters is refused, and the evaluator refuses sizes no clinical formula needs: a power
  of constants such as `9 ** 9 ** 8` (it kept the server busy for minutes), an exponent above 1,000, an array of more
  than ten million values (`np.ones`, `np.full`, `np.zeros`), a padding width or a repeated text above 10,000.

### Imputation and the analysis population (results corrected)

- **An imputation by formula** (Data > Enrich > Handle Missing Data > Targeted Imputation) now follows the analysis
  population, as the global imputation does. With criteria ticked in the sidebar, the formula is computed on the
  included rows only and fills them only, and the excluded rows keep their missing values. Before, it filled every
  row: on the tutorial cohort with every criterion ticked, the suggested formula for `sbp_6m` filled 183 values
  instead of the 150 of the 928 included patients. A formula of each row's own values (a weight from the BMI and the
  height) gives the included patients the same values as before; one with an aggregate, such as a mean, no longer
  sees the excluded patients, so its values change. The page names the rows used, the AI suggestions are tried on
  them, and **Apply** is unavailable while a ticked criterion cannot be evaluated.
- **The Enrich draft checks the population of every imputation in it.** An imputation added while no criterion was
  ticked was applied on every row when criteria were ticked before **Apply to the dataset**, and of two imputations
  on different populations only the last was checked. The draft now asks to refit them on the current population.
- **A redone or refitted imputation is recorded as what it did** on the current data: the rows it used, the values it
  filled and its description. Before, it kept those of the first fit: the trace of a refitted imputation named the
  old population, the replay of a targeted imputation warned that it filled another number of values, and a draft
  redone after a change of the data asked to be refitted as well.
- **The analysis pages' notice about imputed values fitted on other rows** than the current population now also names
  a statistical imputation applied when no criterion was ticked: it was fitted on every row, the patients excluded
  since included. Its advice now works whatever the change: tick the same criteria again, or go back to the data
  before the imputation (Reproduce > Versions & traces, Reproduce to Step) and impute on the current population.
  Before, it advised imputing again, which fills nothing when the population lost rows.
- **A redo or refit that leaves a change with nothing to do** now names it: the draft keeps only the changes that
  still change the data, and the message said they had all been redone.
- **"Exact formula" is refused for a formula that uses other rows:** an aggregate such as a mean, a quantile or a
  rank, a running or shifted value, the value of another row, a test against a column (`a.isin(b)`), or dates kept as
  text, whose order of day and month is read from the rows (convert them on Validate first). Its values are estimates,
  which the analyses and the multiple imputation kept as observed values. The refusal names what uses other rows; the
  page reads the formula itself to tell, and each function a formula may use is classified. A mean across columns
  written out, `np.nanmean([sbp_1, sbp_2], axis=0)`, is a value of each row.
- **The notice covers the imputations by formula:** one that uses other rows whenever the population changed, one of
  each row's own values only when the population gained rows that it left missing. Imputing exactly, then ticking
  criteria, raises no notice.
- **An exact formula fills only the rows where every one of its variables has a value, and a value it computes from a
  single-imputed variable counts as single-imputed.** Before, `sbp_baseline + np.where(hba1c_pct >= 6.5, 5.0, -2.0)`
  answered a missing HbA1c with its "false" branch, and the value was kept as observed (on the tutorial cohort, 47 of
  the 183 values of `sbp_6m` it filled); a weight computed exactly from an imputed height counted as observed too, so
  the analyses and the multiple imputation took an estimate for a measurement. The step's description says how many
  values were left missing, and where which variable has no value. A trace recorded by an earlier version replays with
  the same values; the cells it computed from a single-imputed variable, or where a variable of the formula had no
  value, now count as single-imputed. A formula that handles a missing value itself (`x.fillna(0)`,
  `np.where(x.isna(), a, b)`) makes an assumption, not an exact value: apply it unticked.
- **The trace records the population with each imputation,** also when no criterion is ticked, and the replay
  evaluates the recorded criteria again and fills the rows they keep (it warns when they keep other rows than when
  the step was recorded). An imputation recorded by an earlier version without a population replays on every row, as
  it was computed.
- **The fills of one Enrich draft replay on the population they were made on.** Every fill of a draft uses the
  analysis population of the data before the draft, but the replay evaluated the criteria on the table as filled so
  far: a weight filled at 360 kg from a mistyped BMI made "Implausible weight" fire, took its row out of the next
  fill, and the replay diverged. Each step's population is now evaluated on the table it was evaluated on when
  recorded.
- **An exact formula fills no infinity:** a division by zero leaves the value missing instead of writing an
  infinity into the column. The step records it, so a trace recorded earlier replays as it was computed.

### Derived variables, declared, checked against the data and filled exactly

- **Data > Enrich > Handle Missing Data > Derived variables**, a new first tab, optional: declare the variables your
  data compute from others in the same row (a BMI from the weight and the height, a total from its items, a unit
  conversion). With no definition, nothing changes.
- **Each definition is checked against your data, on this machine, before it is added**: computed on the rows where
  the variable and every variable of its formula are recorded, and compared with the recorded value, within the
  precision the variable is recorded with. It agrees (99% of those rows, beyond chance), mostly agrees (90%),
  disagrees (also when it disagrees for one group, as a factor wrong for women only), or has too few rows to check
  (under 60). A constant factor that explains a disagreement is named (10,000 for a height in cm instead of m), and
  the rows that disagree can be shown, never saved: often entry errors. A definition the data mostly agree with, or
  cannot check, is used only once accepted; one they disagree with never.
- **Inverses**: a definition can say how to recover each variable of its formula from the others (a weight from the
  BMI and the height), each checked in the same way. A definition can be edited, its inverses kept; two definitions
  that would compute each other are refused (add one as the other's inverse).
- **Find them with the AI engine**: one request for the whole dataset, instead of one variable at a time. The engine
  is sent the column names, how each is stored, the variable map's units and, unless unticked (for the whole
  session), each number column's typical values to two digits (5th, 50th and 95th percentiles, never the minimum or
  the maximum); no row. It proposes the definitions it recognises, every published variant as its own proposal, with
  their inverses; each is checked here against your data and listed with the best evidence first. **Add the N that
  agree** adds those at once and the others are ticked one by one; one the data disagree with is never added, nor an
  inverse they disagree with, and replacing one of your definitions says so.
- **No percentile of a small column is sent to the AI engine**, by this or any other AI feature: with fewer than 21
  values, the 5th and 95th percentiles are interpolated with the minimum and the maximum, which can single out one
  participant (a creatinine of 2,500 among 15 values went out as "60.7 to 801.1").
- **The definitions are kept with the criteria**, in the configuration downloaded and uploaded on Data > Validate. An
  upload adds the definitions the session does not have, each whole; a variable defined in both keeps the session's,
  and the upload names it.
- **Fill exactly** (the tab's second block): the missing values the definitions can give, on the analysis
  population. Each variable is computed from its formula, and a variable of a formula from an inverse (a height from
  the BMI and the weight), in the order the definitions depend on each other (a variable's exact formulas first), and
  again while a fill gives another formula a value. A value is filled only where every variable of the formula has a
  finite value and a text or code variable takes a value the check saw in at least 10 rows (a formula using a text of
  more than 20 values fills nothing). It is rounded as the variable is written, half away from zero as records are.
- **How the values count:** observed (exact) when the data agree with the formula and either the variable was
  computed from the recorded values, or rounding the formula's variables moves it, in 95% of the rows, by at most the
  variable's own precision or 5% of its standard deviation. Otherwise they are single-imputed: so are the values of a
  definition with a declared tolerance this bound does not cover, of one accepted although the data only mostly agree
  with it or cannot check it, and a value computed from a single-imputed one. A table lists each fill, how its values
  count and the values still missing, before **Fill N values**.
- **Each fill is one step of the draft, recorded with the definition it used:** its formula and inverses with their
  fingerprints and the check's numbers (never the check's words, which can name a value of the data, nor the
  definition's source note, free text a sealed step could never lose), and the decisions the replay repeats instead
  of making them again (the formula computed, whether the values count as observed, their rounding, the values of a
  text variable it is limited to, each held by 10 rows at least). The replay never reads the declared list, so
  editing a definition later changes no recorded result; the draft says when a definition was edited or removed after
  its fill. A draft whose data changed underneath is filled again, not redone. One snapshot of the table per run.
- **A definition's check leaves every imputed value out:** a value filled exactly agrees by construction, and would
  have added to the evidence. The tolerance it allows for rounding an input now takes the larger move, up or down: a
  curved formula (a height from a BMI recorded to the unit) only mostly agreed for want of it. A declared tolerance is
  no longer taken for the variable's own rounding. A definition's source note is one line of 300 characters at most.
- **A draft redone on newer data** (Redo my changes) evaluates each change's population on the dataset, as the page
  did, not on the table the earlier changes of the draft had filled.
- **Global Imputation keeps the derived variables' formulas.** With **Compute the declared derived variables'
  missing values from the imputed values** (ticked by default when a definition can be used), Apply Imputer first
  fills what the formulas give exactly, then imputes the rest with each derived variable still missing kept out,
  neither imputed nor used to impute any other variable, then computes its missing values by its formula from the
  imputed values; a value computed from an imputed one is single-imputed, and the step's description says so. The
  three parts reach the draft together or not at all. Imputed as a variable of its own, a BMI no longer followed its
  formula, and with chained equations the height and the BMI predicted each other, so that they barely moved from
  their first guesses. The page names what stays
  missing and the rows where a recorded derived variable no longer matches its imputed variables. The option is
  unavailable with one-hot encoding, scaling or dropped columns. The imputation step records the variables kept out
  (the replay keeps them out too) and the definitions used or declined; declining them leaves the imputation one that
  can be redone or refitted. On the tutorial cohort, the 24 BMIs of the patients without a height are computed from
  their imputed heights.
- **Multiple imputation computes the derived variables in each imputed dataset** (passive imputation, "impute, then
  derive"). With **Compute the declared derived variables in each imputed dataset from its imputed values** (step 2,
  ticked by default), each derived variable of the model that has missing values is left out of the chains, neither
  imputed nor used to predict any variable, the variables of its formula join the model, and its missing values are
  computed by its formula from each imputed dataset's values, rounded as it is written; its recorded values are kept.
  A derived variable whose formula reads a date or a free text is imputed as a variable of its own, which the page
  says. Its method is "derived": the fingerprint of the imputed cells, the saved imputation (with its formulas), the
  exports and the methods paragraph cover it, and the analyses pool it with the others; the methods paragraph names
  the formula and no longer lists it in the model. The suggested m counts the imputed variables only. The page reminds
  you to fill exactly first (a warning when an inverse can recover a variable), the diagnostics say what stays
  missing, the recorded values their imputed variables no longer match, and when more than 5% of the values were
  computed from imputed ones (attenuated non-linear associations; smcfcs as a sensitivity analysis). A definition
  edited after the run is named. The step records the approach (`impute_then_derive`, an id that is never renamed,
  any other stopping the replay) with the formulas, their variables, order and rounding, or the definitions declined;
  the replay computes the same cells, and the imputation watches the variables its formulas read.
- **Validate's dashboard checks the declared derived variables** (Recommendations & best practices): on every row of
  the dataset, the rows where a recorded value is not the one its formula gives (probable entry errors, or another
  unit when a published factor explains them), the missing values its formula can compute, and a formula that
  cannot be used, cannot be checked (too few rows, or a variable taking one value) or that the data disagree with,
  also for one value of a code or text variable, which it does not name. Variable names and counts, never a row's
  value nor the check's reason, which can quote one; the values an imputation filled are not compared. A link opens
  the Derived variables tab. Advice only: the quality score does not change. The audit is computed again when the
  definitions change. The recommendations are no longer headed "AI-Driven": they are rules.
- **A unit the check names comes with its published factor** (2.2046 for kg and lb, 88.4 for a creatinine in mg/dL),
  no longer the ratio measured on the rows that disagree, which a few rows' values give.
- **The Start page's Enrich card links to the Derived variables**: the link opens Data > Enrich on Handle Missing
  Data > Derived variables. A page declares in the navigation registry the tabs a link can open (`tab` in the
  address); a value it does not declare opens the page as usual.
- **The tutorial cohort has three variables computed from others** (41 columns): `bmi_kg_m2` from the weight and the
  height, `egfr_ml_min_1_73m2` (CKD-EPI 2021, not reported under 18) and `hf_phenotype` (ESC 2021) from the ejection
  fraction. They hold the values of the hospital record and the laboratory, so each disagrees with its formula
  exactly where a typing error was planted (the heights in metres, the age 212, the ejection fraction 155), and each
  has gaps its formula can fill: 34 BMIs, 49 eGFRs and 30 phenotypes in the analysis population. 55 heights are now
  missing, more often in older patients; 17 have a BMI that recovers them. Every other value, the 16 anomalies and
  the 928 patients are unchanged; more than half of the rows now miss a value, so the suggested number of
  imputations is higher (56 instead of 48 on the whole file). The tutorial (step 3.3) declares and checks them, step
  3.2 computes the eGFR at the 6-month visit instead of a BMI and an eGFR the file now holds, and the imputations
  compute the BMI of the patients without a height from their imputed heights.

### Privacy: what the AI engine writes, and the cells of a file, are shown as text

- **No answer of the AI engine makes the browser fetch an address.** A language model's answer can carry an image
  whose address holds part of the conversation, for instance when a PDF it reads tells it to write one; the page would
  have fetched it. The chat answers and document summaries (Knowledge > Documents) and the clinical usage and
  references of the variable map (Knowledge > Variable map) keep their paragraphs, lists and code, but no image, no
  link whose text hides its address, and no colour, badge, icon or formula is drawn from them. The model's other words
  (names, descriptions, categories, citations, quoted passages, labels, error messages) are shown as written: on the
  Variable map, Documents, Statistics & correlations, Data > Validate, Data > Enrich, Settings and Admin > AI quality,
  and in the sidebar's criteria. The quoted passages of a PDF were the most direct path.
- **The cells and column names of a file are not read as HTML.** The most frequent values of a column (Explore >
  Statistics & correlations, renaming) were shown as HTML: a cell such as `<img src=…>` would have been fetched. They
  are text, as are the column names and the AI engine's suggested names there, and the column names in the boxes of
  variables by type and the criteria's headings on Validate.
- **A formula drawn by the variable map** can no longer end its formula block and continue as Markdown.
- **Validate shows a rule that cannot be evaluated as text.** Its name and the reason, which can quote a cell, were
  drawn as Markdown: a cell such as `![x](http://…)` in a rule's column would have been fetched. The names of the
  rules and criteria added on Validate are shown as code.
- **The values of the groups' warning and the names of the quality advice are shown as code.** The warning under a list
  of groups wrote its values in backticks by hand, so a value holding one left the code span and its Markdown became a
  live link; the dashboard's Completeness and Outliers advice and its Data types panel set column names in bold. Each
  is quoted as code now, as the plan's caution and the Uniformity advice were.

### AI engine: suggested formulas are read and tried as the application computes them

- **The diagram of a suggested variable** (Data > Enrich > Create New Variables > AI Variable Suggestions) is drawn
  from its formula as the application computes it: each variable the formula uses, present in your data or missing,
  and the new variable. Before, the page read the formula with a parser of its own and drew "Error" for some
  suggestions, such as a column written `` `Heart Rate` `` or a list of missing variables the model did not give as a
  list. The model's own list of missing variables is no longer used: the formula decides.
- **Each suggestion is tried on your data before you can use it**, by the evaluator of "Compute" and "Apply": a
  suggested variable says for how many rows it gives a value, an imputation formula how many missing values it fills.
  One that cannot be computed says why, naming the text columns it uses: on the tutorial cohort,
  `sbp_baseline + np.where(nyha_class > 2, 5.0, -2.0)` compared `nyha_class` ('I' to 'IV') with a number and failed
  only after **Use Formula** and **Apply**. Its **Use Formula** button is now disabled.
- **What the counts include:** only usable values (an infinity fills nothing), and the rows that got a value although
  an input was missing are named: `np.where(hba1c_pct >= 6.5, 1, 0)` gives a value for all 1,206 rows of the
  tutorial, 266 of them from a missing `hba1c_pct`, which `np.where` sends to its "false" branch. A code the formula
  compares a text column with that occurs in no row (`nyha_class == 'Class III'`) is flagged, since the comparison
  then answers the same everywhere. An imputation formula that gives yes/no values or text for a column of numbers is
  refused. The examples of a text column's values are values held by five rows at least, cut to 24 characters.
- **The imputation suggestions know how each column is stored** (number, text, date, yes/no; a date kept as text is a
  date), and the prompt asks to test a text column only with `==`, `!=` or `.isin`. Like the column names, this sends
  no value.
- **A suggested formula is written in the application's notation.** A language model writes `` `a name` `` for a
  column with spaces and `^` for a power; they become `""a name""` and `**` when the suggestion arrives (a `^` inside a
  text stays), and a leading `name =` is dropped when it names the variable computed (`sex = 'F'` stays refused, never
  the constant 'F'). **Apply to Editor** and **Use Formula** then give the editor what the card computed. A formula the
  model corrected keeps the quotes of a column name at its ends (they were stripped before); an answer longer than a
  formula is dropped before it is read.
- **The model's words are shown as written** on the suggestion cards (titles, descriptions, sources, proxies): a link,
  an image, a colour or an icon in them stays text. The graph engines' labels stay text too.
- **`^` is refused in a new formula, with the hint to write `**`.** In a formula, `^` is a bitwise exclusive or, not a
  power: `height_cm ^ 2` gave 168 for a height of 170, without an error (whole numbers; with decimals it failed). The
  editors of Create New Variables and of the targeted imputation refuse it, and the hint adds that one of two yes/no
  conditions but not both is written `(a) != (b)`. A formula already recorded in a trace replays as it was computed.
- One reading of a formula now serves the suggestions, their diagrams and the computation; three disagreed before.

### AI engine: Gemini Flash-Lite

- **The Gemini chat models now include Flash-Lite**, cheaper and faster for the AI features: `gemini-flash-lite-latest`,
  `gemini-3.5-flash-lite` and `gemini-2.5-flash-lite`.
- **2.0 Flash, 1.5 Flash and 1.5 Pro are no longer offered**, because Google no longer serves them.
- **One list:** the Settings page reads the provider's list instead of keeping its own copy.
- **A typed API key** may still add the other chat models it can use; the image, speech and robotics models are left
  out.

### Documentation: a DOI to cite

- Releases are archived on Zenodo from 2.4.1 on. The concept DOI
  [10.5281/zenodo.23436094](https://doi.org/10.5281/zenodo.23436094) resolves to the latest version; each version
  also has its own (2.4.1: 10.5281/zenodo.23436095).
- The DOI is in `CITATION.cff` (GitHub's *Cite this repository*), the README (a badge and the BibTeX entry) and the
  site's APA and BibTeX citations. A test keeps it the same everywhere.

### Documentation: the number of tests

- The README and the site's "Tested on every push" card say "more than 2,500 automated tests" (2,552 today),
  where they said more than 1,500 and more than 800.

### Dependency updates: DuckDB 2, the Anthropic SDK 2, pandas 3.1 and seven others

- Updated in `uv.lock`, as Dependabot proposed:
  - qdrant-client 1.20.0, langchain-core 1.7.0, openai 3.37.0, prince 0.23.0, pypdf 6.21.2 and google-genai
    2.33.0; for development, ruff 0.17.2, which the pre-commit hook follows;
  - DuckDB 2.0.0, which holds the local accounts. An accounts file that DuckDB 1 wrote is read and updated as it is,
    and stays readable by DuckDB 1. A file that DuckDB 2 creates, on a new installation, cannot be opened by an
    earlier CohortStudio. Saved versions are written by pyarrow, as before;
  - anthropic 2.3.0, the SDK of the Claude connector, whose calls (the client, the model list, a message and its
    reply) are unchanged;
  - pandas 3.1.0. Its type hints read a column taken from a table as a column or a table, so the type check flagged
    each place that tests a count, a mean or a check of a column: these now convert the value, with the same
    results.
- Ready for pandas 4: the quality dashboard, Validate's charts, Enrich and the data insight page select text columns
  by their type. pandas 4 leaves them out of a selection of "object" columns, so these checks would have skipped every
  text column without a word. A use of pandas that pandas 4 removes now fails the tests.

### Dependency updates: pypdf, pyasn1 and virtualenv for their known vulnerabilities, and nine others

- For their known vulnerabilities:
  - pypdf 6.21.4 (seven), which reads the PDF documents of the AI engine's library;
  - pyasn1 0.6.5 (four), which the Google AI connector uses through google-auth;
  - for development, virtualenv 21.15.5, the one pre-commit uses: its Bash activator could run the text given with
    `--prompt`.
- Updated in `uv.lock`, as Dependabot proposed: pydantic 2.14.2, pydantic-settings 2.16.2, openai 3.42.0, google-genai
  2.34.0, langchain-core 1.7.3, lancedb 0.41.0 and prince 0.23.1; for development, pytest 9.2.0 and ruff 0.17.3, which
  the pre-commit hook follows.

### Internal structure: the date work in one place (M6)

- Date parsing and the column profile moved into `ingest`, where files are read: `utils/date_parser.py` is now
  `ingest/dates.py`, and `utils/data_analyzer.py` is `ingest/analyzer.py`. Nothing is left at the old paths. Today's
  parsing is pinned by tests, its wrong readings included, since traces that recorded it replay with it.
- Validate's tabs are a registry (`ui/components/tabs.py`): each tab a function, and only the open one runs, as
  before. A link can now open one of them, which the date checks use.
- The study definition has a model and a store, for the steps that follow; nothing is saved yet.
  `core/protocol.py` holds its body (the criteria, the ticked population, the follow-up, the derived variables)
  apart from its metadata. Its fingerprint reads each rule as it selects rows (a bound of 18.0 is 18; the labels and
  the order of keys and of ticks are left out) and keeps the order of the families, of their rules and of the
  derived variables. A file is checked by a checksum of its body as written, so that a study saved by an earlier
  version is always read. `manage/protocol_store.py` keeps it in the user's workspace: a working copy written in
  one step, numbered revisions that are never rewritten and whose numbers are never given twice, and the copies
  another session had saved (the last 10, for 30 days, until discarded). There is no shared folder of study
  definitions. A file written in one step, such as `preferences.json`, now holds the same bytes on every system,
  and reaches the disk before it replaces the previous one.

### Enrich: a merge says how many participants it would repeat, and asks (M6, results)

- **A file that holds an identifier on several rows no longer repeats participants silently.** Merged on that
  identifier, each row of the dataset came out once per matching row of the file, and the analyses counted every
  repeat as a participant: the trace counted them, nothing showed it, and the participant flow called them added
  rows. Before the merge, Enrich now says how many rows of the dataset match more than one row of the file and how
  many rows the merge would add, and asks how many rows of the file each takes: the first or the last it holds (in
  the file's order), or every one (a long table, a row per visit). The merge waits for the answer. A file with one
  row per identifier is merged as such, and pandas checks it (`validate="many_to_one"`).
- The choice is recorded with the step and replayed; a merge recorded before replays as it did, every matching row
  kept.
- After a merge, Enrich says what it did: the rows before and after, those repeated, added from the file or left
  out. A merge that cannot be done (identifiers holding different kinds of values) says so, where it reported a
  success and added an unchanged step to the draft.
- The participant flow tells the rows a merge repeated from the rows its file added.
- A merge that pandas refuses no longer writes into the log the identifiers it found repeated.
- **A file that repeats only identifiers no row of the dataset holds merges again** (a regression of the check
  above): pandas checks every identifier of the file, so such a file, or one with two rows without an identifier,
  was refused, with a message about the kinds of values and no way round. It now merges every row of the file,
  which still gives each row of the dataset one row of the file. A file with no rows says so.
- A merge that the replay cannot do again (the file now repeats an identifier the step took once) stops the replay
  at that step, where it went on and failed one step later on a missing column.
- **A missing identifier matches no other.** pandas merges missing keys with one another: a participant without an
  identifier took the values of the file's rows without one (all of them, the first or the last), with nothing asked.
  Enrich now merges with `missing_keys="never"`, recorded with the step: such a row takes nothing from the file,
  says so before the merge and after it, and a row of the file without an identifier is no one's (an outer merge adds
  it as a row of its own). A merge recorded before replays as it did.
- **A date identifier is read as the dataset's dates were.** A file's date column of the same name was read day
  first by position, whatever Date checks had decided for the dataset's: with the dates read month first, a merge on
  (participant, visit date) matched nothing while Enrich said "3 rows before, 3 after". The file's column is now
  read with the format its own values show (an ISO export as ISO; its date cells as they are), the order of day and
  month, where its values do not show it, taken from the format Date checks recorded for the dataset's column (else
  the import's setting). The formats are recorded with the merge and replayed. Excel serial numbers, and a column
  whose values show no date format, are read as before; a merge recorded before replays as it did.
- After a merge, Enrich counts the rows of the dataset that matched no row of the file, and warns when none matched,
  whatever the kind of merge: an inner merge that matched nothing left no row and said it had completed.
- **The first or the last row of the file can be the earliest or the latest by a column of dates.** The first or
  the last row a file holds for a participant followed the file's order, which nothing recorded: the choice was as
  reproducible as that order. When the file holds dates (its date cells, or a text column whose values decide their
  format and the order of day and month), Enrich asks which row is the first or the last: by its place in the file, as
  before, or by the earliest or latest date of a column. Rows on the same date keep the file's order, and a row
  without a date is taken only when none has one. The choice is recorded with the merge and replayed; a merge recorded
  before replays as it did. Enrich also says that repeated measurements usually need one value per participant
  defined against the index date (the last before inclusion, say) or a summary of them.

### Survival & regression: the outcome first, the effect first

- **The page starts from the outcome:** *Time to event*, *Binary (yes/no)* or *Count or rate*, the words of the
  Which test? guide. Each asks for the outcome, then what is compared (**Compare by**) and what it is adjusted for
  (**Adjust for**). Before, four forms followed one another (Kaplan-Meier, Cox, logistic, count), each with its own
  copy of the variables: the follow-up time and the event were chosen twice, and one list of covariates mixed the
  comparison with the adjustment.
- **The plan before the run** (Guidance, on by default): what Run will do, on how many rows and events, checked on
  the data: event codes other than 0 and 1, negative follow-up times, rows left out for a missing value, fewer than
  10 events per term, a level where every row or none has the event, a count model without person-time. It advises;
  what runs is what you chose.
- **What would make a model's terms unstable, before it runs:** a variable left with one value in the rows used
  (the model left it out without a word), one value written several ways ("F", "F␣", "female", each a group of its
  own, to clean on Data > Clean), levels held by fewer than 10 rows or without an event, variables that are
  exact combinations of others, and strong collinearity (variance inflation above 10, the generalised VIF of Fox and
  Monette for a categorical variable), each with the variable it is most correlated with.
- **A level without events is named whatever its size, and an extreme estimate is flagged.** The plan looked for
  event-free levels among levels under 10 rows only: a 40-row level without deaths gave "ready" and a hazard ratio of
  7.6e-11 (standard error 29,174, an interval from 0 to infinity) with no warning, as did a count model, and a 0/1 code
  held only by events gave an odds ratio of 1.1e11. The plan now reads every level by its events: without an event (for
  a binary outcome, every row or none with it) its ratio goes to 0 or to infinity and cannot be estimated; with fewer
  than 10, it may be imprecise. It names the remedies: clean spelling variants, merge a level only on subject-matter
  grounds chosen without looking at the outcome, Firth's penalised likelihood for a real event-free level. After the
  fit, Cox, logistic and count models flag terms with a log ratio beyond 10 and a standard error above 100 (counted,
  not named); a Cox fit that did not converge says so; covariates that are exact combinations of others are refused
  before the Cox fit, with that reason rather than the monotone likelihood's.
- **A Cox model with no finite estimate stops with the reason.** In the tutorial, `sex` holds one value written ten
  ways, eight of them on one row and four without an event: adjusting for it sent a hazard ratio to infinity,
  statsmodels returned missing values for every term (the arm's included), and the proportional-hazards test said
  "high collinearity", with lifelines' advice and a link. The model now refuses with the reason, the error card's
  first line gives it, and a diagnostic that cannot run says so in one line.
- **One click for a time-to-event analysis:** the Kaplan-Meier curves with the log-rank test and the Cox model of the
  comparison and the adjustment; **Analyses** keeps either or both.
- **The effect first:** the comparison's hazard, odds or rate ratio for each level against the first, with its 95%
  interval and p-value, then the figure, the warnings of the fit, *Model details* (every term, the reference levels,
  the method) and *Checks* (events per term, the proportional-hazards test, the concordance, the apparent AUC, the
  dispersion). The ratios of the adjustment variables are shown as adjustment terms, not effects to interpret.
- **The figures:** the numbers at risk under the Kaplan-Meier curves, at round times (every 250 days, not 500), each
  curve's band in its own colour, and the ratios of a logistic or count model on a log scale read as ratios (0.5, 1,
  2, 4: Plotly labelled 0.5 to 0.9 "5 ... 9"), the comparison's terms filled and in colour, the adjustment terms
  hollow and grey. A level's text in a chart's legend or labels is shown as text (it could draw a link). A warning
  that the curves and the model both give is shown once; a median whose interval is never reached reads "not
  reached"; "1 row with a negative follow-up time was left out" (was "1 row(s) ... were").
- **What the data and the models say is drawn as text:** an event code the plan quotes, a model's warning (which can
  name a level or a term), a level in a chart's hover label. Drawn as Markdown, an image among them made the browser
  fetch its address. lifelines' own warnings, which printed the design's column names (levels included) to the
  server's log, are kept in. A Kaplan-Meier group skipped for having fewer than 2 rows is counted in the result, and
  so in the Word dossier, where it was named; the plan names it on screen.
- **How a ratio reads:**
  - a numeric comparison with two values reads "b vs a" only when they are a unit apart (0/1, a boolean): a dose of
    0 or 50 read "50 vs 0" beside the model's ratio per unit;
  - the events beside a hazard ratio are its model's (adjusted for a variable with missing values, it had shown the
    curves' 300 of 928 beside a ratio fitted on 718 rows), the curves' said beside when they differ, and the
    log-rank test reads "(unadjusted)" beside an adjusted ratio;
  - without person-time, a count model's ratio reads "ratio of mean counts", not "incidence-rate ratio".
- **With imputed data, only its variables are offered:** comparing by a variable created after the imputation stopped
  the page.
- **Each result says what it is about:** the hazard of the event, the odds of the outcome at its event level, the rate
  (or mean count) of the count. A binary outcome's event level is, by default, the level that reads as an event (Yes,
  Died, Event, 1: the event indicator's words), where the last level in sorted order took "Survived" for Died/Survived
  and "No event" for Event/No event.
- A numeric code of three values or more (NYHA 2, 3, 4) draws curves per value but enters the Cox model per unit, as a
  trend: the plan says so, and how to compare its values (make it categorical).
- Choosing to compare by a variable no longer drops it from the adjustment for good; the Cox model chosen without any
  variable says it needs one; with no analysis chosen, the plan reads "nothing to run", not "ready".
- **The Kaplan-Meier curves run to the last follow-up**, flat after their last event, with a tick in the curve's
  colour where rows were censored: they stopped at the last event (the tutorial's Intervention arm at 1,138 days,
  though 66 rows were followed to 1,448, its row at risk showing 41 under no curve), and the help mentioned ticks that
  were not drawn.
- **Collinearity is read for what it does to the comparison:** strongly collinear variables are named as a set (they
  were named in pairs, two of three), and the advice says whether the comparison is among them: if so, its own ratio is
  imprecise; if not, only the adjustment terms' ratios are, which are not read, and the comparison's ratio is not
  affected. It no longer invites dropping a confounder ("keep the one that answers your question"). Exact combinations
  name every variable they combine (`smoking_status` and `smoker_baseline`, where only the first was named).
- The plan and the rows at risk are kept until the data, the analysis population or a choice changes: computed on
  every rerun, a plan took 0.5 to 0.7 s on 100,000 rows, at each click.
- Each stored result's "Add to the study dossier" says which result it is; with imputed data, the pooling line and
  the warnings are shown once. The checks say that the concordance and the AUC measure prediction (a well-adjusted
  comparison can sit near 0.5), and the glossary that censoring is assumed non-informative and a competing event is
  not censoring.
- A level written with a hidden space reads as the lists show it ("Esch-sur-Alzette␣") in two more messages.
- **The numbers do not change:** the same functions on the same rows; the model is the comparison plus the
  adjustment, so the same covariates give the same fit. Stored results and the study dossier are unchanged. Median
  survival times read without an exponent (1,119 days, not 1.12e+03).
- A result computed before CohortStudio was updated on a running server (its code reloaded) is no longer shown: the
  page says so and asks to run the analysis again, and the study dossier leaves it out, even with the stale results
  included. Such a result was an object of the old code, and the page or the dossier stopped on a field it lacked.

### Survival: one rule for every median (M6, results)

- **Every median of a survival curve is read by one rule, R's** (Brookmeyer and Crowley): the first time the curve
  falls to 0.5 or below, and the midpoint of a stretch where it stays at exactly 0.5. Three rules gave three medians
  of one curve: a Kaplan-Meier curve took the first time strictly below 0.5 (6.0 for times 1 to 10, every one an
  event), a curve pooled over imputations the first time at or below it (5.0), and R 5.5. A median moves only where
  the curve stays at exactly 0.5; the Gehan leukaemia data keep 23 and 8.
- The Kaplan-Meier median comes with its 95 % interval, the same rule on the band's curves (Brookmeyer and
  Crowley), on Survival & regression and in the dossier.
- **Where no one is left without the event (S = 0), the band is undefined**, as R's log-log band is: the median's
  interval reads "not reached" there, where the last event time became a limit (three participants, every one an
  event: "1 to 3", R "1 to not reached").
- **A pooled median reads a flat stretch at 0.5 up to the last follow-up**, as a single curve does (times 1 to 6,
  the first three events: 4.5, where the pooled curve gave 3.0), and comes with its interval, read on the pooled band.
- The dossier gives median times without rounding a midpoint away (1,119.5, which it printed 1,120), and an interval
  neither end of which is reached as "not reached".

### Dates: read by the day-first choice or a declared format (M6, results)

- **Day first by default.** Until a user chooses otherwise (Settings > Import defaults: "Read 03/04/2024 as 3 April
  (day first)"), an import reads dates day first, the order of the region the application serves; month first stays
  one switch away there and in each import. Before, the default was month first: a file whose dates show no order (all completed to the 1st of the
  month, 01/MM/YYYY) was read with day and month swapped. A file read outside Import (an enrichment file, Compare,
  a configuration's data) takes the same choice, which its step records: it was read month first.
- **Dates completed to the 1st decide their order.** Where no value shows the order but one reading puts every date
  in one month (03/01/2024 read day first: 3 January, and so on), Date checks pre-fills the other, whatever the
  setting, and asks: accepted as pre-filled, a month-first file of such dates was read wrong in 365 of 400 values.
  Only a constant 1 over more than one year reads so: dates of one month's first 12 days (a March window, a campaign
  every March, a January window) keep the setting's order, and a merge keeps the order recorded for the dataset's
  column. Date checks writes the earliest and latest dates as 1 Jan 2024, which neither order misreads (01/12/2024
  beside "Month first" read as the wrong order), and says the two readings once.
- **Date checks reads each column with one format, from the shape of its values.** The parser before took the order
  of day and month from the largest numbers and otherwise passed each value to a general date reader: in one column
  it read two-digit years month first twice and day first once, took 20210305 for the year 57233 and 2021 for 1905,
  completed 03/2021 to the 1st, made empty Excel cells into dates of 1899 and 1900, and lost a date that held a time.
  Now:
  - a format is chosen when nearly all values (95 %) have its shape, and proposed when half do;
  - the values decide day first or month first when some can be read only one way, all the same way (at least 5 % of
    them); otherwise the order is asked, pre-filled from the import's day-first setting, which was recorded but never
    read; fewer values showing it, all one way, pre-fill it instead (30 of 1,000 read only day first, none only month
    first: the import's month first read 888 others with day and month swapped); with no value showing it (dates on
    the 1st), the page says what each order gives ("month first, every date in one month");
  - a two-digit year is read with a pivot you confirm (with 26: 21 is 2021, 68 is 1968);
  - eight digits are read year first or day first, as their values show (20210305, 05032021);
  - whole numbers are read as Excel serial dates only when you choose it;
  - a month and a year, or a year alone, stays missing, never completed;
  - the placeholder dates no one has (1900-01-01, 9999-12-31...) are ticked to be set missing; 1970-01-01 is not;
    each column has its own choice from the whole catalogue (1970-01-01 can be a real birth date and a placeholder
    visit), and the conversion records it as the rule, with how many values it set to missing: it recorded only the
    placeholder dates the column held, which told the trace that a participant was born on 1 January 1970;
  - a column that would lose more than 5 % of its values converts only when you say *Convert anyway*, asked per
    column (one answer for every column let a column of identifiers block a column of real dates);
  - eight digits are a date only when they read as a real date in one order: text identifiers 20230001... were
    decided as dates; whole numbers of eight digits (seven when the leading zero was lost: 5032021) are proposed in a
    column named like a date, where they never reached Date checks;
  - Excel serial numbers are proposed only from 1910 on (serial 3,654) and never for a measure named like a date
    (birth_weight, enrol_age, visit_number, days_to_death, annee_naissance); more names are read as dates' (ddn,
    inclusion, entrée, décès, randomisation, diagnosis); a proposal read from numbers starts as text;
  - a column the data decided can be left as text (*Leave as text*).
- The conversion records each column's format, where its order came from, the pivot, the placeholders set missing
  and the counts of values, of unreadable and of partial ones; the replay reads the columns with them and never
  detects again. A conversion recorded before replays as it did.
- Every format is read whole, never value by value: 24,000 values in 0.3 s.
- **Date checks says what reading the dates found**, column by column: the values that cannot be read and the
  partial dates among them (with up to five examples, on the screen only); the dates that read otherwise in the
  other order, and who decided the order; two-digit years; dates with a time of day; placeholder dates; dates
  before 1900; dates after the extraction date, which is pre-filled with the day the dataset was loaded (a column
  that may hold planned dates, such as a next appointment, is not counted); the earliest and latest dates (on the
  screen only); and a note when dates heap on 1 January or on the 1st of a month, as dates the source completed
  from a month or a year would: each tested apart (1 January was counted among the 1sts of the month too) against
  what dates spread over the year hold by chance (a binomial tail below 0.001; five times the expected share flagged
  even dates one time in ten at 76 dates). The values that cannot be read are shown on request, in a closed section;
  partial dates, left missing, are said with the usual way round (a stated completion, the 15th or 1 July, as a
  derived variable).
- The conversion records these counts with each column, never a date or a value of the data, and the extraction
  date with the step.
- **The columns already dates are checked too:** date cells read on load (an Excel file's) and the columns converted
  here. They had no check, so an Excel file's 1900-01-01, or a date after the extraction date, stayed uncounted.
  Date checks now counts what they hold as it counts a conversion (dates with a time of day, placeholder dates, dates
  before 1900 or after the extraction date, heaping; the earliest and latest on the screen only), and sets the
  placeholder dates you tick to missing: one step of the trace, recorded as a conversion with the format "dates"
  (counts only), which the replay reads the same way. One extraction date and one list of columns that may hold
  planned dates serve both kinds of columns.
- **What a date step records no longer tells which placeholder date a column held.** Each column recorded how many
  of its values fell on any placeholder date beside how many were set to missing: the difference counted the
  unticked ones, so with 1904 and 1960 ticked one more value said that a participant was born on 1 January 1970.
  That count is now shown on the screen only. The step that sets the placeholders of columns already dates to missing
  records no extraction date and no count after it: two extraction dates for one column would bound a date between
  them. When 1 to 4 values of the data fall on the extraction date typed, Date checks asks you to check it: a
  participant's date typed there would be recorded as typed.
- The tutorial's two date columns read day first, as their values show (740 and 1,041 values only day first reads).

### Data > Clean: one page for how values are written (M6)

- **A new page, Data > Clean, between Validate and Enrich**, fixes how values are written; Validate keeps the quality
  checks, the rules, the criteria and the population. No row is removed on Clean, and each fix is one step of the
  trace. The Start page's Validate box is now *Validate & clean*, with links to both.
- **Categories:** a variable's values as written, each with its rows, are given a clean value or set to missing, and
  written into a new text column right after the original, which is kept (`sex_clean` beside `sex`). Values that
  differ only by spaces take the spelling most rows hold, and so does a word's case variant held by a typo's number of
  rows (*MALE* beside 300 *Male*). In a code of three characters or fewer, or where capitals sit inside words, case can
  mean something (Kell *K* and *k*, *g/l* and *G/L*, Rh *CcDee*): those variants are offered instead. Offered, never
  applied, in groups that can each be ticked at once: a one-letter code and the only longer value it begins (*F* and
  *Female*); a variant, the same spelling once accents are set aside and *ae* or *oe* read as *e* (*Pétange*,
  *Petange*; *Anaemia*, *Anemia*); a spelling one letter apart (*Luxembourgg*), to check, since one letter can still
  separate two terms (*Dysphasia*, *Dysphagia*); a case variant; the codes that may mean missing. A spelling is never
  offered between two categories (*Normal* and *Abnormal*, *HFrEF* and *HFmrEF*, *Stage IIIA* and *IIIB*,
  *Hypokalaemia* and *Hypocalcaemia*, *Craniectomy* and *Craniotomy*). A value set to missing says what missing means
  there (unknown or not done, not applicable, declined), or that it is a result to keep (*ND*: not detected); a
  merge of two categories by hand (NYHA IV into III), or of two values that each hold 5 % of the rows, is a grouping
  and says why. A clean value that is itself given another is followed (*MALE* → *male* → *M*). The values are listed
  A to Z, a value's spellings side by side, or by rows; the table sits beside a chart of the groups before and after;
  the page shows each value's rows only, never an outcome beside them. Before, the analysis pages suggested an Enrich
  formula (`sex.str.strip().str.lower()`), which kept *f* and *female* apart.
- **The AI engine can propose more** (Settings > AI engine): *Ask the AI engine* shows what it would send, the
  variable's name and its values as written, no count and no row (to any recipient but an Ollama on this machine, only
  the values held by 5 rows or more), and sends it on a second click. Its proposals, a synonym, a translation or an
  abbreviation that no spelling rule finds (*Femme* and *Female*, *MI* and *myocardial infarction*), are offered in a
  group of their own, with its reason, never applied; a proposal naming a value it was not sent, setting one to
  missing, or crossing a number, a sign or a Roman numeral is left out. A ticked proposal is recorded with the kind
  *ai*, the provider and the model, never the prompt or the answer; one that merges two values of 5 % of the rows each
  is a grouping, its reason pre-filled. Free text is never sent.
- **What the trace keeps:** the fold of spaces and capitals as a rule, which the replay recomputes, and only the
  values the user chose, with what each became, why, what missing means and why each grouping; what it records always
  gives the preview. Counts by kind and meaning, the rows already missing apart from those set to missing, and
  fingerprints of the values seen and of the copy. The trace report prints the counts, and each grouping with its
  reason, naming its values only when each held 5 rows or more. The copy keeps the imputation marks of the values it
  copies (an imputed value recoded is still imputed), 2 and "2" are one value in it, and it is written again only
  while no later step changed it. The replay says when the values it reads differ from those the step saw. The choices
  are kept per variable until they are applied, and never follow the user to another dataset.
- **Asked why only of a grouping.** Each value merged is tested against the clean value it ends at (the clean value's
  own spelling, or for a new name the group's most held one), never against another value merged: two of the page's
  own offers for one word (a capitals variant and a close spelling) no longer ask why, in one step or two. A
  neighbouring category merged with them still does, and its question names it first (Why group Hypotension with
  Hypertension? Also merged, as its spellings: ...), six values at most, then how many more. For a new name, the most
  held value is a category of its own, named with the new name and never as one of its spellings (Why group
  Hypotension with Hypertension, as BP disorder?): 400 rows of hypertension renamed "Hypotension (low BP)" read as a
  spelling.
- **A copy a later step left behind.** When an imputation or a merge changes the source after its copy was written,
  the page says so ("sex changed since sex_clean was written (a later step): write it again to bring those rows in"),
  the list reads "cleaned into sex_clean, which no longer follows it", and Write again is on: it said "Nothing
  changed". The recode records a fingerprint of its source for this. A freeze (Keep only these rows) or a change of
  the source's type leaves the copy as it should be, and says nothing: the copy follows its source when the recorded
  recode of the source as it is gives the copy as it is. The list says so whichever page was opened first: Validate's
  line above its tabs filled the same list without it.
- **Choices dropped when a step changes the values** are said, with how many and the step, until the next choice;
  a grouping recorded before that no longer groups anything is recorded as a choice; the AI engine's caption says
  that the rules' own offers come below its group.
- **A correction that leaves the copy's values as they are** (what missing means, why values are grouped) is a step
  that changes no data: the Start page no longer counts it as a new revision of the data or marks the analyses and the
  report out of date, the quality history adds no revision for it, and the replay checks that redoing it leaves the
  table as it was.
- **The analysis warnings and the quality dashboard point to Clean.** The warning under a list of groups (two-group
  tests, the pooled comparison over imputed datasets, the power analysis) and Survival & regression's plan said to
  add a cleaned copy in Enrich with a formula (`sex.str.strip().str.lower()`, which keeps *f* and *female* apart);
  they now say to clean the variable on Data > Clean > Categories, into a copy beside it, and use the copy. The
  dashboard's Uniformity advice names its columns as code, says the same, and links to Clean's Categories tab, as
  does its Uniformity panel.
- **Cleaned where it is analysed.** The warning under a list of groups (two-group tests, the pooled comparison over
  imputed datasets, the power analysis) offers "Clean `site` here": Data > Clean's editor opens in a dialog, so the
  analysis page keeps its choices; Apply writes the copy and closes it, and the warning then offers "Group by
  `site_clean`", which sets the page's grouping. The pooled comparison says instead that a copy written after the
  imputation needs it run again, and a variable that Clean does not list (more than 200 values) is said so. Grouped
  by a copy whose values still differ, the dialog opens its source. Survival & regression's plan does the same for
  a variable it compares by or adjusts for: cleaned in the dialog, then "Use `sex_clean`, its clean copy, instead of
  `sex`" takes the variable's place in "Compare by" or "Adjust for" (under a multiple imputation, only a copy the
  imputed datasets hold).
- **Once a variable is cleaned, the quality score and the warnings follow its copy.** A variable cleaned on Data >
  Clean into a copy that still follows it no longer counts against the dashboard's Uniformity score: the copy is
  scored in its place (cleaned, the tutorial cohort's `site` and `sex` take Uniformity from 92.5% to 100%), and the
  Uniformity panel names each pair. The advice says what each flagged column needs, and the dashboard links there:
  Clean for a variable it lists; cleaning again for one whose copy was written before a later step changed it; its
  original cleaned again for a copy that kept some values apart; a formula on Data > Enrich > Create New Variables for
  free text or an identifier (more than 200 values), which Clean does not list and the advice sent there all the same.
  The warning under a list of groups says "`sex` is cleaned into `sex_clean`: group by `sex_clean`" once the copy
  exists (it still said to clean `sex`). A copy that a later step left behind (an imputation, the rows of a merge) is
  no longer offered in its variable's place, where the rows changed since would have left the analysis unsaid: the
  warning, or Survival & regression's plan, says so and offers "Clean `sex` again here".
- **The dialog keeps what is typed in it.** It closes only through its own buttons. After Find values, a keystroke
  could close it with what was being typed in its table (Find values is now a field in the dialog, not a popover), and
  Escape or the cross kept its choices unannounced: "Close, keeping my choices" says they wait, here and on Data >
  Clean, until applied, and "Discard my choices" drops them. The groups' warning and Survival & regression's plan say
  what the button below them does, and no longer send the user to Data > Clean, a page that dropped the analysis
  page's grouping; in the plan, the copy is offered with "Compare by", its field's name, and said to be the variable's
  once written. What Apply did is said under its own variable, and said too when it leaves no groups to warn of; a
  covariate whose clean copy is the comparison already is offered to leave the list, not to be read twice.
- **Survival & regression offers a variable written several ways, and capitals that name categories are said so.** A
  text variable's values are counted with spaces and capitals set aside for the 8 values a model offers: the
  tutorial's `sex`, written 10 ways, was in neither "Compare by" nor "Adjust for", so its plan could never offer to
  clean it. Where capitals may name categories (Kell's K and k, Rh's CcDee and ccdee, single letters), the groups'
  warning and the plan's advice say so and ask to check them before merging, rather than calling them one value
  written several ways. The Hypothesis tests plan names the groups that hold one value ("one value in f, m ...: leave
  them out of the groups"), where it said "fewer than two groups with two or more values" beside two groups of
  hundreds.
- **The handbook and the tutorial clean on Data > Clean.** The Data Validation chapter, which the Clean page's
  Handbook link opens, describes Clean: the Categories tab (what is offered and never applied, Find values, the table,
  the grouping question, the copy and when it follows its variable, the AI engine's preview, cleaning where a variable
  is analysed) and the Dates tab. The tutorial cleans `site` and `sex` there (step 2.6: 4 values instead of 8, F 493
  and M 713), where it wrote Enrich formulas, and the dashboard's Uniformity then reads 100%.
- **Dates:** Validate's Date checks tab is now Clean's *Dates* tab; its links keep working. Validate's line above its
  tabs counts the text columns that look like dates and the variables with values to look at, with a link to each
  tab.

### Data > Clean: the AI engine reads a messy column too

- **Before:** a column of more than 30 values, half of them typos held by 1 to 4 rows beside a few frequent
  categories, read as an identifier, and "Ask the AI engine" was disabled where it helps most.
- **Now:** a value of 1 to 4 rows that misspells a value held by 5 rows or more (the same word written another way,
  or a typo's edits away) counts as that value, so a messy column's typos count as the categories they misspell.
  Every other value counts as its own, however rare: a column of names, participant codes or dates on visits of more
  than 30 people still reads as an identifier, and is never sent (30 people or fewer are counted as rows until the
  dataset says which column names a participant).
- **Settings > AI engine says that rows are counted, not people:** the column summaries and Clean's values are sent
  when 5 rows hold them, so a value written on 5 visits of one person is sent; the notice beside the consent box now
  says so, as Clean's preview did.
- **The column summaries send no value of a column of names, codes or dates on the visits of more than 30 people.**
  Data insight, the criteria assistant, the column renaming and Enrich's unit hints sent the five most frequent values
  of each text column with their counts, so five names, participant codes or birth dates of a table of visits, where
  Clean reads the same columns as identifiers and sends nothing. A column that Clean's test reads as free text, mostly
  rare values or an identifier is now summarised by its name and type only. With 30 people or fewer, a name is counted
  by its rows like any value until the dataset says which column names a participant, and the consent notice says so,
  and that the percentiles are those of numeric columns of more than 10 values (fewer are described by their values).
- **No birth date leaves through a percentile.** On visits, one person's rows sit side by side once sorted, so a
  percentile can be that person's value: 4 of the 5 percentiles of a birth date written as a number (19620115), 40
  people on 1 to 8 visits, were participants' own birth dates, and a count of days since 1960 the same. A number
  written yyyymmdd is now read as a date (its first and last year), a number named as a date (`dob`, `date_of_death`)
  keeps its name and type only, and every percentile is rounded to two significant digits of its column's largest
  (sbp: 100 to 160), a variable map saved before included. The consent notice says so.

### Data > Clean: values found by a text or a regular expression

- **Values picked at once.** "Find values", beside Values on Data > Clean > Categories, picks the values that hold a
  text (found anywhere in a value as written, `*` standing for any text; `n.a.` finds n.a. only), or match a regular
  expression when "Regular expression" is ticked, case ignored unless asked, for Map, Set to missing or Keep as
  written: a messy column is cleaned in a few strokes, without the AI engine. While Values holds the pick, the row
  names the values with their rows, the largest first, and Set to missing says how many rows it sets; a search that
  finds nothing leaves Values as it was.
- **Safe for a shared server.** The search runs in a separate process, with no environment, and has 2 seconds once
  that process is ready: a pattern that backtracks without end (`(a+)+$` on a long value) stops there, with a word,
  and never holds the server; a busy server's slow start is said apart; an invalid or empty search says why, in the
  open popover. A process that ends before it is ready is said to be the server's ("could not start"), never the
  values'. The first search of a fresh server no longer loads the multiple-imputation engine to find its interpreter
  (`biostats.processes`, light to import): it took several seconds before the search began.

### Validate: Date checks, a tab of its own (M6)

- **Converting text columns to dates is a tab of Validate, Date checks.** It sat above the tabs, in a box that parsed
  those columns whenever Validate opened on new data, whichever tab you came for. A line above the tabs now says how
  many text columns look like dates, counted by the shape of their values without reading them, and opens the tab; the
  Start page's Validate card links to it. The tab shows how each column would be read, the format found and the
  values that would become missing, and converts them on request as one step of the trace, recorded and replayed as
  before.
- The warning of a column that would lose dates counts them among its recorded values ("40 of the 80 recorded
  values"). It compared them with all the rows, so a sparse column could lose half its dates without a word.

### Removed: what came before the per-user workspaces

- The name prefixes of saved versions and traces (`<user>_name`, `<user>_session_...`), and the filters that listed a
  user's files by them (the dataset and trace stores, Reproduce): they served only without a workspace, which every
  signed-in user now has. A name that holds a prefix, kept from an earlier version, still loads as it is.
- The user methods of `DBManager`, which only wrapped the local accounts: the application, the Users page and
  `manage_users.py` go through `manage.iam`.

### Removed: what remained of ChromaDB

- ChromaDB, which LanceDB and Qdrant replaced, was no longer installed. Settings no longer looks for a ChromaDB index
  left by an earlier version, nor offers to remove it, and the document index no longer reads a ChromaDB filter, which
  nothing sent. A leftover `chroma_db` folder, in the data folder or in a workspace, can be deleted by hand: neither
  the documents nor the current index use it.
- qdrant-client 1.20.0 writes the index file of the local document store in one step, so that a crash no longer
  leaves it half written. On Windows, that step can fail while another program holds the file (an antivirus scanning
  it): it happened once in the tests, right after the installation, and not in 140 runs since.

### Validate: the nullity correlation matrix orders its columns again

- **Data Quality Dashboard > Completeness (Missing) > Visual Diagnosis: the nullity correlation matrix clusters its
  columns again.** It showed "Could not cluster variables: module 'scipy.cluster.hierarchy' has no attribute
  'distance'" and kept the columns in file order: SciPy 1.18 no longer makes `scipy.spatial.distance` available
  under `scipy.cluster.hierarchy`. With "Filter Complete Columns" unticked, it also failed with any SciPy: a column
  that has no missing value, or no value at all, has no correlation, not even with itself, and SciPy refused the
  distances. Such a column is now at distance 1 from every other column, and 0 from itself.

### Validate: Domain Validity counts the checks a rule can make (M6, results)

- **Domain Validity is the share of the plausibility checks that pass.** A check is one rule on one row that holds
  the values the rule reads, so a row missing a value no longer passes the rule that reads it (Completeness counts
  that value). Before, every row counted: on the tutorial cohort the height rule passed the 55 rows without a height.
  A bounds rule makes one check per column; a family read with *all* or *at least k* makes one check per row where
  its rules settle the result; a row where a rule fires is always checked. How a rule is written no longer matters:
  a `.notna()` guard or `fillna(170)` checks only the rows holding the value, and a date that `pd.to_datetime(...,
  errors="coerce")` cannot read is no pass. An imputed value is no check. Listed rows found by a multivariate method
  count the rows holding all its columns. Every criterion kind gets these checks by default, so a kind added later
  cannot go back to counting every row.
- On the tutorial cohort, 16 of 9,593 checks fail: **99.83%** (98.67% by rows before). With the tutorial's diabetes
  rule, 32 of 10,533: **99.70%** (97.35% before). The global score moves from 97.3 to 97.6. The rows listed as
  breaking a rule, and those the population excludes, are unchanged (16, and 32).
- **A failing check never reads 100 %.** The score was rounded before the dashboard compared it with 100, so one
  failing check in more than 20,000 read "Perfect" and hid the row; a failing score now stops at 99.99, and the
  advice and the tab test the failing checks.
- The details list each check as "flagged, of N rows checked", and a rule no row can check as "not checked". Domain
  Validity reads N/A when no check can be made, and says why; an empty table scored 100. A rule that cannot be checked
  is listed and the others still count (before, some malformed rules blanked the whole dimension). The advice says
  how many checks fail, and on how many rows; it is *high* when one rule fails often (below), whatever the pooled
  score. The scorecard and the ring's hover say how many rows break a rule. The Domain Validity tab charts the
  failing checks of each rule, as shares of the rows each rule checks, instead of shares of all rows; in an *all*
  or *at least k* family it charts the family's line, which is what counts, and lists its rules apart.
- A rule whose checks cannot be made on the recorded values is listed, never silently left out; a listed-rows rule
  whose columns were renamed is not checked. The rows said to break a rule are those of the recorded values, and the
  advice says how many break one only through an imputed value (an imputation that wrote implausible values says so
  even when no recorded value fails). The advice is *high* when a rule, a family, the rows or the pooled line fails 3
  checks or more and the lower end of the exact (Clopper-Pearson) 95 % interval of the share that fails is 5 % or
  more: one rule that rises
  with the evidence (3 failures among 10 checks are high, 10 among 100 are not, 2 among 2 are no evidence; the
  tutorial cohort's advice stays medium), and the global score's sentence never says "ready for analysis" beside a
  high-priority advice. A failing score never prints 100.0 (the ring, its hover, the breakdown, the card's change).
- A rule named by its column alone reads as what makes it fire ("potassium_mmol_l < 2.5 or potassium_mmol_l >
  7.0"), in Domain Validity's lines, in "Where the score loses points" and in the *Rules broken* column of the rows
  it breaks; Failing and Checked are whole numbers in every locale, and each card says how far its score is below
  100 ("0.17 points below 100"), in the body's muted colour, its band a dot beside the score (the band's green on
  white read at 2.33:1).

### Validate: clinical anomalies are now implausible values

- **The rules that flag what domain knowledge says cannot be are plausibility rules, and the rows they flag hold
  implausible values.** "Clinical" was too narrow: the same rules check registries, administrative files and other
  fields, such as a discharge before admission or a negative duration. The tab is **Handle Implausible Values**; the
  sidebar says *Exclude: implausible values*; the participant flow, the study dossier, the trace report and the
  Start page say *implausible values*. The quality dashboard's *Clinical Validity* is now **Domain Validity**, beside *Statistical
  Validity*: the share of rows that break none of the plausibility rules, counted as before.
- **Files and traces are unchanged.** The family keeps its id `clinical_anomalies` in configuration files, criterion
  ids and traces, so earlier files load and traces replay as they did, and the population's fingerprint is the same.
- The tab's AI assistant is asked for plausibility rules (values or combinations that domain knowledge says cannot
  be right) rather than for rows to flag as suspicious.
- The dashboard's table of the rows that break a rule names its first column *Rules broken*, and downloads as
  `implausible_values.csv`.
- The check's counts read *Rows flagged* and *Rows not flagged* (no row is removed), its view names its columns in
  words (*Rules matched (implausible values)*), and the examples of the expression form and of the AI assistant
  are plausibility rules (a heart rate out of range, a discharge before admission), or inclusion criteria on the
  inclusion tab, where they suggested a blood pressure above 140 and a check for missing values. The outlier
  dimension of the dashboard is *Statistical Validity* in its tab and its advice, as on the scorecard.

## [2.4.1] - 2026-10-17

Security work, fixes found by code scanning and in use, and one addition to imputation. The first release archived
on Zenodo, which gives it a DOI.

**Highlights**

- **Code scanning**: every CodeQL security alert is fixed in the code (paths typed by the user stay in their
  workspace, log entries cannot be forged, no regular expression backtracks on long input). API keys no longer
  appear in the log or in the errors of the AI engine.
- **AI engine**: a chat model that cannot answer is reported as such instead of "Suggestions received!" over an
  empty list; the default Gemini model is one Google still serves to new keys.
- **Exact imputation by formula**: a missing value the other variables determine (a weight from the BMI and the
  height) is imputed exactly and counts as observed in a later multiple imputation.
- **Start page**: "Your documents" is ticked only when the library can be used; a document can be removed.
- **Documentation**: the variables the AI engine suggests for a concept, shown on the site and in the README.

### Security and fixes: the code-scanning alerts resolved

CodeQL (the `security-extended` and `security-and-quality` suites of `.github/workflows/codeql.yml`) reported 195
results on 2.4.0. Every security alert is resolved in the code, not dismissed, and the analysis was run again to
confirm it.

- **Paths chosen by the user** (20 alerts). `core.workspace.resolve_within`, which keeps a typed or recorded path
  inside the user's workspace, is now written in the form code scanning recognises (`os.path.realpath`, then a
  prefix check that stops at a separator); a test covers a sibling folder sharing the prefix. The page helpers
  that accept a typed path refuse it when no user is signed in, instead of using it as typed. A trace is
  user-supplied JSON: the existence of its recorded paths is now checked inside the workspace only, and a recorded
  file name is looked up inside each search folder, never above it.
- **Log entries** (17 alerts). A file path, formula or user name written to the log is kept on one line
  (`utils.logging_config.single_line`), so typed text cannot forge another log entry.
- **Regular expressions** (2 alerts). The parser of the anomaly expressions no longer backtracks on long input;
  its output is unchanged on the expressions tested.
- **Bugs found on the way**:
  - a nested loop on Enrich reused the index of the suggestion cards, whose button keys could then collide;
  - external data enrichment returned nothing when no enrichment was requested, and its caller then failed;
  - "Session outdated" on Enrich dropped the dataset for the rest of the run;
  - the Gemini connector returned nothing when no attempt was allowed;
  - dead code removed: an outlier summary that read an undefined column and a mask-family form that called a
    helper with a missing argument, both unreachable, and a commented-out copy of an old page.
- Variables assigned in only some branches now start with a value or close their branches with an `else`, so no
  path can reach them unset.
- Code-quality notes: a bare `except:` is now `except Exception:` (or narrower), so an interruption is no longer
  swallowed; each remaining silent `except` says why it is safe. Three silent failures in statistics code could
  hide a missing result and are now logged: the AUC of a logistic regression, a predictor left out of the MAR
  check, and a p-value left out of the MCAR heuristic. No computed value changes. Unused code and commented-out
  code are removed, and the generated developer documentation is regenerated.
- 6 of the 195 results remain, all false positives to dismiss:
  - `biostats.mi.analyze.analyze_mi` passes the imputation index only to the functions that take it (2);
  - `biostats.mi.engine` and `biostats.mi.parallel` import each other inside functions, for the subprocess entry
    point (2);
  - the `_CONFIGURED` flag of `utils.logging_config` is read through a `global` statement;
  - `enable_iterative_imputer` is the import scikit-learn requires before `IterativeImputer`.
- CodeQL Action v4 (v3 is deprecated in December 2026).

### Security: API keys no longer appear in the log or in the AI engine's errors

- A provider can quote the key it refuses: Google answers a suspended key with "Consumer 'api_key:...' has been
  suspended". The providers logged that answer as it was, and Settings > AI engine showed it when the
  initialisation failed.
- Every log record, its traceback included, is now written without keys, and so is the initialisation error. A key
  is recognised by its shape (Google, OpenAI, Anthropic), as the value of an `api_key`, `x-api-key` or
  `Authorization` field, or as the value of a configured `*API_KEY`, `*_SECRET` or `*_PASSWORD` variable, which
  covers keys without a recognisable shape (Mistral). The one-time setup token of the first start stays in the log.
- Tests cover the redaction, the log handlers and the initialisation error; a browser check confirmed both with a
  refused key.

### Documentation: the variables the AI engine suggests, shown

- A short animation, on the site (AI section) and in the README (*AI Assistant*), follows a request on the
  tutorial cohort with a review of the body-surface-area formulae indexed (Redlarski et al., *Sci Rep* 2016,
  CC BY 4.0). It shows the request for *BSA*; a suggestion, the Du Bois formula mapped onto `height_cm` and
  `weight_kg`, citing the review; and its preview, where the five values made from entry errors stand out.
- Data Enrichment (chapter 03) shows the suggestion card in a worked example. A test checks that every image of the
  documentation exists.
- `dev_scripts/ai_screenshots.py` captures the screens; it needs a provider key and the review in the library. The
  screenshot library keeps them, and `dev_scripts/make_readme_assets.py` builds the images. The five formulas the
  engine proposed were each checked against their published reference.

### Fixed: a chat model that could not answer was reported as a success

- Google no longer serves gemini-2.5-flash, the default Gemini chat model, to new API keys. Every call failed,
  yet the AI engine said it was initialised, and AI Variable Suggestions showed "Suggestions received!" over an
  empty list. The connectors answer a failure with the error as their message, and the suggestion pipeline read
  it as an answer without suggestions.
- The default Gemini chat model is now gemini-3.8-flash, as Google recommends; the 2.5 models stay in the list
  for older keys.
- An error answer is now recognised (`utils.llm_utils.provider_error`). The initialisation stops with "The chat
  model ... did not answer: ...", the suggestions show the error, and a failed answer is no longer cached. When
  the model answers but no suggestion fits, the page says so instead of "Suggestions received!".
- A failed initialisation leaves the AI engine off; it used to stay marked active with replaced connectors.
- The connectors' error answers no longer quote an API key either (the chat shows them).

### Fixed: "Your documents" was ticked on the Start page workflow although no document could be used

- The documents path of the workflow map counted as done whenever the workspace's library held an indexed PDF or a
  saved knowledge graph. That held for every dataset and even with the AI engine off, and for good, since a document
  could not be removed from the library.
- It is now done when the AI engine is on and the library holds documents that are indexed and still there. Without
  the engine, the box shows *AI off*. The hover names the documents.
- Settings > AI engine > Document library: **Remove a document** deletes a PDF from the library, after a
  confirmation (never a file outside it).
- With *Reuse the existing index* on, the index is reused only when it holds the documents being indexed, and is
  rebuilt after a document is added or removed. Before, an added document was not indexed until the option was
  turned off.
- Tests cover the workspace evidence, the removal, and the reuse or rebuild of the index on LanceDB and Qdrant; a
  browser check covers the map and the removal.

### Exact imputation by formula (Data > Enrich > Handle Missing Data)

- Targeted imputation has an **Exact formula** option, for formulas that give the true value because other
  variables determine it: a weight from the BMI and the height, or a total from its parts.
- Such values are imputed exactly and recorded apart from the single-imputed ones. Nothing was estimated, so:
  - the analyses treat them as observed, without the single-imputation warning;
  - the multiple-imputation panel keeps them as observed values with a short note, instead of advising to undo
    them;
  - the study dossier lists them as imputed by an exact formula, next to its formula under *Data handling*.
- This lets an exact imputation come before the statistical ones, which then have fewer cells to estimate.
- Unticked (the default), and for steps recorded before this option, nothing changes: the values are flagged as a
  single imputation.
- The choice is recorded in the trace step (`exact`). It is kept with saved versions (the lineage file) and restored
  by a full replay.
- Tests cover:
  - the session's bookkeeping and the replay, including steps recorded before the option;
  - the dossier paragraph;
  - an application test: no warning, and the record kept across saving and reloading.

### Documentation: missing values, imputed exactly first, then statistically

- The documentation now presents the imputation tools as one sequence:
  1. impute by an exact formula what other variables determine (targeted imputation);
  2. impute the rest statistically, by single imputation for exploration (KNN, missForest, chained equations, mean
     or median) or by multiple imputation for inference.
- Imputing exactly first leaves the statistical imputations fewer cells to estimate and more information to estimate
  them from.
- Chapter 03:
  - opens *Handle Missing Data* with a table, *which approach for which missing value*;
  - describes targeted imputation precisely: it fills the missing cells only, fits nothing, and fills every row
    whose inputs are known;
  - describes the *Exact formula* option and how the filled cells are flagged;
  - corrects two claims: the AI imputation suggestions use the related columns, not the documents; and the editor's
    example (a BMI computation) did not fill a missing variable.
- Site: the imputation feature, now labelled *Imputation*, shows the three steps.
- The README, the handbook and the short tutorial follow the same order.

---

## [2.4.0] - 2026-10-17

The follow-up programme after an external architecture review (M0 to M4), the rename to CohortStudio, and a pass over
the documentation and the site.

**Highlights**

- **One analysis population** (M1): inclusion and exclusion criteria are filters ticked in the sidebar and used by
  every page; each result states the data and the population it was computed on; the trace is hash-chained and its
  replay verified.
- **Multiple imputation end to end** (M2): a chained-equations engine fitted on the analysis population, Rubin's
  rules with the D1 and D2 tests, pooled survival and regression models, checked against R `mice` and `mitml`.
- **Participant flow and study dossier** (M3): the participant flow (STROBE item 13), and a Word dossier of the
  results with their provenance.
- **Packaging and deployment** (M4): optional dependency groups, a Docker image checked in CI, and a first
  administrator created from a one-time setup token.
- **Connectors**: Anthropic Claude, and LanceDB or Qdrant for the document library.
- **Documentation**: a redesigned site, a README with an animated tour and a plot gallery, each claim linked to the
  test that checks it, and a `CITATION.cff` for GitHub's *Cite this repository*.
- **Behaviour changes**: filters no longer delete rows, Enrich changes reach the analyses when the draft is applied,
  and dates are no longer parsed silently (see *One analysis population, one source of truth* below).

### Documentation: each claim links to the test that checks it

- README, *Verification & Test Suite*:
  - A table, *What is checked, and where*, links each strong claim to its test or workflow: the parity with R
    `mice` and `mitml`, the weekly bias and coverage simulation, the hash-chained trace, the pipeline integrity, the
    layering, the workspaces and the sandbox, and the coverage floors.
  - It replaces the table of test modules, whose static *PASSED* column said nothing the CI badge does not.
  - The test count no longer drifts ("more than 800" instead of "776 passed").
  - "Multi-user isolation" is now "Per-user workspaces": the workspaces separate accounts in the application; they
    are not an operating-system sandbox.
- Site: each fact of the facts strip links to its proof: the parity tests, the trace code, the CI runs, the licence.
- A test checks that every relative link of the README points to an existing file.

### Documentation: creating variables from formulas, and the variables the AI engine suggests

- The documentation never described two features of Data > Enrich > Create New Variables:
  - the assisted formula editor: column suggestions as you type, a check of the name and the formula, and a preview
    with the statistics of the new variable on the analysis population;
  - the variables the AI engine suggests from the columns of the dataset: a concept search with three strategies,
    or an exploratory scan for standard indices and scores. Each formula is checked against the columns, cites its
    source, can look for a proxy for a missing input, and goes to the editor before anything is added.
- Updated:
  - chapter 03, which also loses its old "AI Variable Discovery" paragraph and its claim about units;
  - the README (overview, enrichment and AI assistant);
  - the handbook steps and both tutorials;
  - a cross-reference in chapters 06 and 07;
  - the Enrich step and the Optional AI section of the site.

### Documentation: the site shows the plots and the tour

- A new feature row, "Describe and plot", presents the data description of Explore and the figures of
  Visualize. Its image shows four figures from the tutorial cohort (`docs/assets/shots/plots.webp`, built by
  `dev_scripts/make_site_assets.py` from the screenshot library).
- The Workflow section ends with the animated tour of the README. Visitors who ask for reduced motion see its
  first screen instead.
- The tour now lives in `docs/assets/shots`, the folder GitHub Pages publishes, and the README shows it from
  there, so it is stored once.
- The facts strip now says "more than 800 automated tests".

### Documentation: a README header with an animated tour, the workflow and a plot gallery

- The README opens with the CohortStudio wordmark, light or dark to follow the GitHub theme. Below it come the
  tagline, links to the main sections, and an animated tour of nine screens on the tutorial cohort, from the Start
  page workflow to the Word study dossier.
- The overview shows the workflow map of the Start page.
- A new section, "Describe and Visualise the Data", has two parts:
  - a short animation of the data description on Explore: column types, descriptive statistics and correlations;
  - six Visualize figures: a box plot with p-values between groups, a clustermap that tags each variable by its
    p-value, violin plots, a clustered correlation matrix, a scatter plot with regression lines, and a sunburst.
- The screenshots are kept in a library, `assets/screenshots`, as lossless WebP, so the README and site images
  rebuild without running the application. `dev_scripts/keep_screenshots.py` adds a capture run to the library.
- Scripts:
  - `dev_scripts/site_screenshots.py` now also captures Explore, the Visualize figures and the workflow map.
  - `dev_scripts/make_readme_assets.py` builds the README images.
- The animations are animated WebP. Between two screens only a band of the window changes, which keeps each file
  under 2 MB, the limit of the large-file hook.
- Tests check that:
  - the README images exist;
  - the animations loop and stay under 2 MB;
  - the library holds every screenshot the builders use.
- The Docker image leaves out the README images and the screenshot library.

### Fix: the colour scale of the Visualize correlation matrix

- On Explore > Visualize, the correlation matrix fitted its colour scale to the values shown. With a diverging
  map such as RdBu, a correlation of zero could therefore be drawn dark red. The scale is now fixed from −1 to 1
  and centred on zero, as on the Explore correlation heatmap (audit S13). A test covers both heatmaps.

### Documentation: the data and statistics engine

- The README architecture diagram and the site call the plain-Python layer the **data and statistics engine**,
  next to the AI engine. Its three parts are named by what they do: statistics (`biostats`), file import
  (`ingest`) and the data session (`core`). The layer used to be called "Engine", which was easy to confuse with
  the AI engine.

### Dependency updates: pyarrow 26 and Streamlit 1.66, Google libraries, ruff 0.17

- Updated in `uv.lock`:
  - google-genai 2.30.0 and google-auth 2.62.0;
  - pyarrow 26.0.0, which brings Streamlit 1.66.0: Streamlit 1.65 required a pyarrow below 26, and it no longer
    needs `toml` and `httptools`;
  - jsonpatch 1.35, pycparser 3.11 and truststore 0.10.5;
  - for development, ruff 0.17.0; the pre-commit hook follows it.
- Not taken:
  - websockets 17.2 and tenacity 9.2.1, because google-genai requires a websockets below 17 and a tenacity below
    9.2;
  - aiohttp, which is no longer a dependency.
- Checks:
  - ruff 0.17 reports nothing and changes no formatting, and the whole suite passes.
  - A browser walk-through on Streamlit 1.66 covered the tutorial, the multiple imputation, the pooled survival and
    Cox models, the comparison, the dossier, the Enrich draft and the Variable map.
  - Streamlit 1.66's breaking changes do not touch the application's stylesheet: the main area is a `<main>` element
    and the sidebar state moved to `data-collapsed`.
- GitHub Actions, the versions Dependabot had proposed:
  - `actions/checkout` v7, `astral-sh/setup-uv` v7 and `actions/upload-artifact` v7;
  - for the documentation site, `actions/configure-pages` v6, `actions/upload-pages-artifact` v5 and
    `actions/deploy-pages` v5.

### Fixed: a Streamlit warning on Analyze > Power & Sample Size

- A group comparison and **Load Parameters into Calculator** prefill twelve inputs of the power calculator
  (effect size, group sizes, ratio, number of groups) through the session state. The inputs also passed a default
  value, so Streamlit logged a warning about a widget with both.
- The default is now passed only while an input is unset. The prefilled values are the same, and the help text is
  required by the helper.

### Dependency updates (2026-10-16)

- Updated in `uv.lock`:
  - numpy 2.5.4;
  - pydantic 2.14.1 with pydantic-core 2.50.1;
  - starlette 1.8.0;
  - pypdf 6.20.1;
  - langchain-core 1.6.10 and langsmith 0.14.8;
  - narwhals 2.27.1 and jsonpointer 3.2.1.
- Checks: the whole suite passes, a browser walk-through of the tutorial ran, and the pooled Cox model of the
  tutorial gives the same numbers.
- Not updated:
  - uuid-utils 1.0, because langchain-core requires a version below 1.0;
  - portalocker 4, because every qdrant-client requires a version below 4.0.

  Dependabot had proposed both in the requirements files only, where they would have broken pip installations.
- Dependabot now proposes updates of direct dependencies only. For an indirect dependency, its `uv` support edits
  the requirements files without touching `uv.lock`, so CI never installed the proposed version. Indirect updates
  are made with `uv lock --upgrade-package` and tested.
- The requirements files are also left out of Dependabot's scan (`exclude-paths`). They list every package, so
  Dependabot took each one for a direct dependency and kept proposing requirements-only updates.
- The requirements workflow also runs when the requirements files alone change on `main`, and brings them back to
  `uv.lock`.

### Dependency updates through `uv.lock`

- Dependabot updated only `requirements.txt` and `requirements-yfiles.txt` (its `pip` ecosystem). Those files are
  exported from `uv.lock`, which CI and the Docker image install from, so merging its pull requests would have
  made pip and uv install different versions.
- Dependabot now updates `uv.lock` (its `uv` ecosystem). The GitHub Actions updates are unchanged.
- A new workflow (`.github/workflows/sync-requirements.yml`) exports the two requirements files from `uv.lock`
  whenever `uv.lock` changes on `main`, and commits them when they differ. It can also be run by hand.

### Licence inventory generated from the lock file

- `documentation/developer/License_Dependencies.md` listed the packages of a whole development machine (Sphinx,
  Scrapy, aiobotocore and others the application does not use). It also recommended a licence for a project
  already released under Apache 2.0.
- `dev_scripts/license_inventory.py` now writes it:
  - The packages and versions come from `uv.lock`, per group: core, `ai`, `ml`, `survival`, `graph-yfiles`, and the
    development tools, which are not shipped.
  - The licences come from the installed package metadata.
  - Packages installed only on other platforms (the browser) are left out.
- The copyleft licences among the shipped packages are named. They are three weak, file-level MPL-2.0 licences:
  `certifi`, `orjson` and `tqdm`. The analysis of the proprietary yFiles engine is kept.
- `tests/test_license_inventory.py` fails when the lock file lists a package that the inventory does not, so a
  new dependency gets its licence reviewed. A version bump alone, such as a Dependabot update, does not make it
  fail.

### Fixed: the Enrich draft banner was at the bottom of the page (Data > Enrich)

- The banner with **Apply to the dataset** was drawn after the tabs, so it appeared under all their content,
  while the messages said to apply the draft "at the top of the page".
- It is now above the tabs. It is filled at the end of each run, so it also lists the change just added.

### Fixed: a saved Variable map version needed two loads to show its formulas (Knowledge > Variable map)

- **Load vN** on the page without a taxonomy read only the taxonomy file. The formulas, the links between the
  variables and their formulas, and the AI-engine sync came only with a second load from the sidebar.
- Both buttons now use the same loader, so one click brings the taxonomy, its formulas and the repaired links.
  The loaded version is also remembered for **Overwrite**.
- The files are read as UTF-8.

### Legacy Excel workbooks (`.xls`)

- `xlrd` joins the core dependencies: `.xls` files import like `.xlsx` (sheets, merges, decimals, accented text).
  They used to be accepted, then fail on the missing package.
- Every upload of the application (Import, Enrich, the comparison on Validate, the missing files of a replay)
  accepts the same file types.

### Documentation site redesigned (`docs/`)

- The site at karimelmernissi.github.io/Cohort-Studio now uses the application's logo and wordmarks
  (`assets/brand`) and its colours, in place of the former illustration.
- The content describes what the application does today, with screenshots of the real application on the
  tutorial cohort:
  - the analysis population and its participant flow, data quality, multiple imputation, the analysis plan, the
    pooled survival and Cox models, and the study dossier;
  - the methods with their references and the R parity figures;
  - the optional AI, the architecture, the installation and the citation (version 2.3.0).
- Removed:
  - the decision tree, which contradicted the Welch-first defaults;
  - the invented use cases;
  - the version 0.2.0 badge and citation;
  - Google Fonts.
- The page now loads nothing from third parties and sets no cookies.
- `tests/test_docs_site.py` checks the page:
  - No regulatory or marketing claims: 21 CFR Part 11, compliant, immutable, certified, or "signed" outside "not
    an electronically signed record".
  - Nothing is loaded from other sites, and every local file exists.
  - Every image has a text alternative and its real size.
  - The citation names the current version.
- `dev_scripts/site_screenshots.py` (Playwright) and `dev_scripts/make_site_assets.py` regenerate the
  screenshots, the WebP page images, the icons and the social preview.

### Packaging, deployment and CI (follow-up programme M4)

- **Optional dependency groups** (`pyproject.toml`). The statistics engine, the data pipeline and the analysis
  pages need none of them; `uv sync --extra all` installs everything (the Docker image, `requirements.txt`).
  - `ai`: LLM connectors, document library and vector databases.
  - `ml`: MissForest (LightGBM), UMAP, FAMD (prince).
  - `survival`: the proportional-hazards test and concordance (lifelines).
  - `all`: the three above.
  - Without an extra, its methods are not offered, with the install command (`utils/optional.py`). The AI pages
    and Settings say that the AI engine is not installed, and LightGBM is imported only when MissForest runs.
  - The unused `langchain` and `langchain-community` packages are removed, with LangGraph, SQLAlchemy and about
    15 packages they pulled in.
  - Verified in an environment without any extra: the whole suite passes, with the AI tests skipped.
- **First-run administrator** (`manage/iam/setup_token.py`). A fresh installation without `CMP_ADMIN_PASSWORD`
  writes a one-time setup token to the server log. The login page then creates the first administrator with it.
  Only a hash of the token is stored, and it stops working once used or when an administrator exists.
  - The Docker image runs the bootstrap before the server (`python manage_users.py bootstrap`), so the token is in
    `docker compose logs cohortstudio` from the start.
  - A page load never replaces a pending token. `python manage_users.py setup-token` issues a new one, for a lost
    log.
- **CI** (`.github/workflows`):
  - A job without the optional groups runs the whole suite, with the AI tests skipped.
  - A job builds the Docker image, starts a fresh container, waits for its health check, finds the first-run setup
    token in its log and issues a new one from the command line inside the container.
  - A weekly workflow runs the statistical simulation suites (`pytest -m slow`).
  - The integration workflow is pinned like CI (uv 0.10.9, Python 3.14), installs every optional group and gets
    `ANTHROPIC_API_KEY`.
  - Coverage floors are raised to the measured values minus about 2 points: 63 % overall; per package, biostats and
    core 92, graph 91, ingest 87, ui 81, explore 74, manage 61, enrich 56.
- **Docker**:
  - `run_docker.bat` mounts `./data` and `./config`, reads `.env` and shows the log with the setup token.
  - The start scripts use Docker Compose v2.
  - The optional Qdrant server is pinned to `qdrant/qdrant:v1.19.2`, the client's release.
- Documentation: the README and the site describe the optional groups, Docker Compose with the setup token and
  the CI jobs, with the current test and coverage numbers. The audit report marks M4 done.

### Fixed: wording in the application and a Student's t in the MAR check

Found while correcting the documentation:

- **Validate > Data quality dashboard**: the MAR check of one variable used Student's t-test under "Force
  Parametric". It now uses Welch's t-test, like the dependency scan and the rest of the application.
- **Visualize**: the test choices for the significance brackets name what runs, pairwise Welch t-tests or pairwise
  Mann-Whitney U tests. The former labels named ANOVA and Kruskal-Wallis, which never ran there.
- **Explore > Statistics & correlations**: the "Optimization Settings" of the benchmark are removed. Nothing used
  them, and their "Preferences saved" message was misleading. The benchmark itself stays, for information.
- **Enrich > Clustering**: the methods note says that the selected columns must be complete. It used to say that
  incomplete rows were excluded, while the page stops on a missing value.
- Two more messages, on Start and Enrich, sent users to the sidebar or "the Home page" to set up the AI engine.
  They now point to Settings > AI engine. Module docstrings use the current page names.

### Fixed: documentation claims that no longer matched the application

A read-only comparison of the README, the handbook chapters and the About page with the code found claims that
were stale or never true. They are corrected:

- **Storage**:
  - Each version is a complete Parquet file written with pyarrow. DuckDB holds the accounts and the statistics
    cache. There is no "zero-copy" versioning and no DuckDB query acceleration.
  - ChromaDB is gone; the document index is LanceDB or Qdrant.
- **Statistics**:
  - Holm is the default correction, and normality checks are diagnostics.
  - ANCOVA has one outcome.
  - Significance brackets use pairwise Welch t or Mann-Whitney tests.
  - Enrich offers min-max, z-score and log(x+1) scaling and three encodings. The elbow and silhouette chart only
    helps choose K.
- **AI**: column-name suggestions come from the language model and are not checked against UMLS, LOINC or SNOMED
  CT. Claude is among the cloud providers that need a consent.
- **Replay**: Fast replay loads the recorded snapshots; Full replay recomputes from the source file.
- **Accounts**:
  - Providers implement `BaseIAMProvider`: local, Better Auth sidecar or disabled.
  - The roles are administrator and researcher.
  - There is no Keycloak or LDAP adapter.
- **Handbook chapters**:
  - page and button names;
  - features that do not exist;
  - the Fast and Full replay descriptions;
  - the transformation lists;
  - the MCAR wording ("no evidence against MCAR").
- **README**:
  - The marketing wording is gone (enterprise-grade, production-ready, zero-lock-in).
  - The unsourced comparison with commercial EDC systems is replaced by a factual summary.
  - The architecture diagram is redrawn (Mermaid).
  - The chapter index lists the existing chapters.
- `.env.example` documents `CMP_GRAPH_NO_FALLBACK`, `CMP_RANDOM_SEED` and `CMP_STRICT_STATE`.
- `tests/test_docs_site.py` also checks the README and the chapters for the regulatory and marketing claims removed
  in M0.

### Fixed: PCA without the `ml` group, offline HTML figures, page names in two messages

- PCA on Enrich runs with `prince`, from the `ml` group, yet it was offered without that group and then failed. It is
  now offered only when `prince` is installed, like FAMD.
- The interactive HTML download of Visualize was described as self-contained but loaded Plotly.js from the internet.
  It now embeds Plotly.js, so the file opens offline (about 4.5 MB). The file is built only when the button is
  clicked, no longer at every rerun of the page.
- Two messages named pages that no longer exist ("RAG & AI Configuration", "Data Insight"). They now point to
  Settings > AI engine.

### Fixed: the study dossier failed with a group comparison in it (Reproduce > Study dossier)

- With a group comparison of Analyze > Hypothesis tests & epidemiology added to the dossier, the page and the Word
  download stopped with `AttributeError: 'list' object has no attribute 'values'`. Counting the imputations of a
  result assumed every comparison was pooled, while the comparison on observed data keeps a list of rows.
- The dossier tests now include an observed group comparison.

### Fixed: statistics of a new variable dominated by entry errors (Enrich > Create New Variables)

- The preview statistics of a new variable used every row with the mean and SD only. A few entry errors made
  them meaningless: on the tutorial cohort, BMI had mean 660 and maximum 276,715 because three heights are
  entered in metres.
- The preview now uses the analysis population. It adds the median, quartiles, missing and infinite values
  (`enrich.formulas.numeric_summary`).
- It lists the values beyond 3 interquartile ranges from the quartiles, with their source values
  (`far_outside`). Without ticked criteria it suggests excluding entry errors with the clinical-anomaly criteria.
  The tutorial's BMI then reads mean 28.6, SD 5.1, range 17.0 to 45.7.

### Fixed: a failed parallel imputation no longer stops the multiple imputation

- When the separate process that runs the chains in parallel fails, the chains now run in one process, with a
  warning. This happened intermittently under load in a full test run. The result is the same, since each chain
  has its own random stream.

### Participant flow and study dossier (follow-up programme M3)

- **Participant flow model** (`core/attrition.py`, STROBE item 13). The flow runs from the records read in the
  file (malformed lines skipped) through the rows removed or added by recorded steps and the rows excluded by
  each family of criteria, to the analysis population and the N of each reported analysis (or the imputed
  datasets it pooled).
  - Each exclusion lists the criteria that excluded the rows first, with their definitions.
  - Every box is checked to add up.
- **Participant flow diagram** on Validate > Analysis population (`ui/components/flow.py`). Clicking a box, or
  choosing it in the menu below, shows its details: the criteria with the rows each excluded first, and their
  definitions. The same diagram is drawn as a picture for the Word dossier (`manage/flow_figure.py`).
- **Results go into a study dossier** (`ui/results.py`, Reproduce > Study dossier):
  - Every stored result has an **Add to the study dossier** button under it. Each set of settings is a separate
    item, kept with the stamp of what it was computed on.
  - The new page shows the participant flow with a box for each analysis in the dossier (N analysed, or the
    imputed datasets pooled), and lists the results.
  - A result computed on other data or another population is marked stale.
  - The observed group comparison is now kept in the result store too, so that it can be added.
- **Word study dossier** (`manage/dossier.py`, `manage/report_tables.py`), downloaded from Reproduce > Study
  dossier. Its sections:
  1. Provenance: dataset, source file and hash, parse options, data fingerprint, trace with its integrity,
     software versions.
  2. Analysis population: the participant flow figure, the exclusions with the criteria behind them, and every
     criterion's definition.
  3. Data handling: the recorded steps that changed the data, with their formulas.
  4. Missing data: missing values per variable, values filled by single imputation, and the multiple imputation
     with its settings, methods per variable, status and methods paragraph.
  5. Results: each result with its settings, what it was computed on, its tables and, for survival analyses, the
     Kaplan-Meier figure.
  6. References: those of the methods used, plus STROBE and, with multiple imputation, Rubin, Barnard-Rubin,
     van Buuren, White and Sterne.
  - Results computed on other data or another population are left out and listed. They can be kept instead,
    marked as not current.
  - The dossier says it supports STROBE item 13 and the Sterne et al. (2009) items, without claiming compliance.
- The Word trace report summarises long nested parameters (row-id ranges) instead of printing them whole.
- Documentation: the README, handbook chapters 2 (the flow diagram) and 8 (the Study dossier page), the tutorial
  (step 8 builds the dossier), the documentation site and the audit report (M3 done).

### Multiple imputation end-to-end (follow-up programme M2)

- **Pooling layer** (`biostats/mi`): Rubin's rules with the formulas of R mice, including Barnard-Rubin
  degrees of freedom from the complete-data df (as mice 3.19: imputations that agree give infinite df). Each
  term reports riv, lambda and FMI. Tables of regression terms come with a D1 Wald test of
  several terms (a factor; Reiter's small-sample df) and a D2 combination of chi-square statistics. R^2 is
  pooled with Harel's method. Ratios, proportions, correlations and survival probabilities are pooled on the
  log, logit, Fisher z and cloglog scales and reported back. Analyses that cannot be pooled (rank tests,
  bootstrap intervals, ICC, Bland-Altman limits, standardised variables) are listed with the reason and the
  alternative.
- `rubin_pool` keeps its signature. The pooled means of the Enrich MI panel now use the complete-data df n - 1.
- **R parity harness**: `tests/reference/r/make_mi_fixtures.R` computes reference values with R mice and
  mitml: pool.scalar cases, and linear, logistic, Poisson and Cox models pooled on datasets that mice imputed,
  with D1, D2 and pooled R2. The manual workflow "R reference fixtures" runs it and pushes the values to the
  `r-fixtures` branch under the repository owner's identity. `test_mi_r_parity.py` fits the same models on
  the same completed datasets and compares every pooled quantity.
  - With R 4.6.1, mice 3.19.0 and mitml 0.4.5 every quantity matches: 1e-10 for pooling, 1e-8 for the
    linear model, 1e-6 for the logistic model, 1e-5 for Poisson and Cox. R's glm convergence tolerance limits
    the last two.
  - The comparison corrected three points to match R: no floor on lambda in the Barnard-Rubin df; mitml's
    full form of Reiter's df for D1; events minus parameters as the complete-data df of a Cox model.
- **What pooling needs from each analysis** (additive; existing callers unchanged):
  - `biostats/design.py` builds the design matrices of the regression and Cox models. Factor levels can be
    fixed from the observed data, so every imputed dataset estimates the same terms. A level absent from
    the rows or a value outside the levels is named in the error (instead of "singular matrix").
  - Logistic, Poisson, negative-binomial and Cox results carry their coefficients, covariance matrix and
    complete-data df (n - p, as R's df.residual and mice).
  - t-test results carry the standard error of their estimate. The 2x2 analysis keeps the SEs of the log
    odds ratio, the log risk ratio and the risk difference. Kaplan-Meier curves keep their Greenwood SE.
    `MIInfo` describes a pooled result.
- **Linear regression and ANCOVA** (`biostats/linear.py`): OLS with the coefficient table, covariance and
  residual df, a Type II table (Wald F of each covariate, equal to the extra-sum-of-squares test in a model
  without interactions) with partial eta squared, and adjusted (least-squares) means with their SE. It
  reproduces statsmodels' `ols`, `anova_lm(typ=2)` and `get_prediction`. The ANCOVA page switches to it when
  it gains its multiple-imputation mode.
- DeLong AUC: placement values by sorted search (identical, ties included): 25 ms at 50,000 rows instead of
  seconds, so the AUC can be computed on every imputed dataset.
- **Analyses over imputed datasets** (`biostats/mi/data.py`, `analyze.py`, `adapters.py`):
  - `MIData` stores a multiply imputed dataset compactly: the observed table plus the imputed cells per column.
    It rebuilds any completed dataset, and exports and imports the mice long layout (`.imp`, `.id`) that R
    and Stata read.
  - `analyze_mi(fn, mi)` runs one analysis on every completed dataset and pools it through an adapter for
    its result type:
    - linear regression and ANCOVA: D1 test of each covariate (Type II), Harel R^2, pooled adjusted means;
    - logistic and count regression and Cox: ratios reported back from the log scale, D1 test of each
      factor;
    - t-tests: a pooled test result with its MI information;
    - 2x2 tables: odds ratio, risk ratio and risk difference, D2 on the chi-square;
    - Kaplan-Meier: curves pooled on the cloglog scale, median read from the pooled curve, D2 on the
      log-rank.
  - A failure names the imputed dataset. Rank tests are refused with the reason and the alternative.
    Warnings are counted across imputations, and the complete-case analysis is kept for comparison. A time
    budget gives a result labelled as a preview.
- **Imputation engine** (`biostats/mi/engine.py`, `methods.py`, `spec.py`): chained equations like R mice.
  - Methods: `pmm` (Bayesian regression draw, type-1 matching, 5 donors), `norm`, `logreg` (augmented against
    perfect prediction, White, Daniel & Royston 2010), `polyreg` (augmented, bootstrap of the observed rows
    for parameter uncertainty) and `rf` (random-forest donors, Doove et al. 2014). miceforest was evaluated
    and not adopted: its imputations carry no parameter uncertainty and its inference is unvalidated.
  - The m chains are independent, one random stream each (`SeedSequence(seed, (stratum, chain))`): results
    are reproducible, do not depend on m, and are identical when the chains run in parallel processes
    (`workers`). 50,000 rows x 20 variables, m = 20, 10 iterations: 2.7 minutes with 10 processes.
  - Constant, collinear and dependent predictors are left out before each fit (scale-free).
  - Options: imputation within the levels of a variable (`by`); for a Cox analysis, the event indicator and
    the Nelson-Aalen H(T) replace the follow-up time as predictors (White & Royston 2009). Chain traces come
    with an indicative R-hat. `suggest_m` gives the percentage of incomplete cases (White, Royston & Wood
    2011).
  - A `slow` test suite (200 replications under MAR, `pytest -m slow`) checks that the pooled estimate is
    unbiased with 95% coverage while the complete-case estimate is biased. It is excluded from the default
    run and from CI.
- **Imputation bound to its data, saved with versions** (`biostats/mi/binding.py`, `manage/mi_store.py`,
  `ui/state.py`):
  - An imputation keeps a hash of the model columns of every row it was fitted on. A change elsewhere in the
    table (a new derived variable) leaves it valid.
  - Against the current analysis population it is fresh, an exact union of whole strata (`by`), a strict
    subset (usable only with a caveat, or run again) or stale (rows not imputed, observed values changed),
    with the reason.
  - `AppState` keeps it across changes of the same dataset (`set_mi`, `mi_status`, `analysis_mi`) and drops
    it when another dataset is loaded.
  - Saving a version saves a still-valid imputation with it (cells, row hashes, binding and diagnostics in
    the `mi/` folder). Loading the version restores it.
  - `MIData.flong()` gives the Stata "flong" layout next to the mice long layout.
- **Imputation replayed and checked** (trace step `mi_impute`):
  - Keeping an imputation records the specification, the population and a fingerprint of the imputed cells
    in the trace, with the engine and library versions.
  - The replay re-evaluates the population, re-runs the engine (it is deterministic) and checks that it
    finds exactly the same cells; a difference is reported, with any library version that changed since.
  - The adopted single imputation of the former MI panel (`multiple_imputation`) stays reported as not
    recomputable.
- **Guided multiple-imputation panel** (Enrich > Handle missing data > Multiple imputation, replaces the former
  expander that pooled only means):
  1. Population and missingness: rows, share of incomplete rows, suggested m, missingness per variable, the MAR
     assumption.
  2. Model: variables (identifiers, dates, free text and categories with more than 20 levels left out by
     default), the outcome of the planned analyses kept in, and a method per incomplete variable.
  3. Settings: m, iterations, seed, strata, a planned Cox model, several processor cores.
  4. Diagnostics: chain traces, R-hat, observed against imputed values, predictors left out.
  5. Use, save, export: status against the analysis population, saving a version with the imputation, mice long
     and Stata flong files, and a methods paragraph following Sterne et al. (2009).
  - The single imputation of "Global imputation" remains, for exploration.
  - Parallel imputation runs in a separate Python process: worker processes no longer re-run the Streamlit page
    script, which is `__main__` inside the application.
  - The event indicator of survival analyses reads text (yes, event, died) everywhere (`event_indicator`).
- **Pooled analyses on the Survival & regression page** (`ui/components/mi_mode.py`):
  - Once an imputation exists, the sidebar offers "Analysis data: Observed | Imputed (m = ...)" under the
    population, with the status of the imputation.
  - With imputed data every analysis of the page runs on the m datasets of the analysis population and is
    pooled: Kaplan-Meier curves (cloglog scale, median read from the pooled curve, log-rank by D2), and Cox,
    logistic and count models (ratio, 95% CI, df, FMI and RIV per term, a D1 test per factor). The
    complete-case analysis is shown for comparison. The proportional-hazards test runs on the first 5 imputed
    datasets.
  - An imputation that is out of date, or fitted on more rows than the current population, is never used
    silently: the page says why and analyses the observed data. The second case can be used with a caveat.
- Fixed: a negative follow-up time made the log-rank test and the Cox model fail with a length error when a
  group or covariates were given. Such rows are now left out of every survival analysis, with a warning.
- **Pooled analyses on the Analyze page** (`app_pages/analysis_pooled.py`):
  - Group comparison with imputed data, per variable:
    - numeric, two groups: Welch t-test with the mean difference pooled;
    - numeric, three or more groups: a linear model with pooled group means and a D1 test of the groups;
    - binary variable: odds ratio, risk ratio and risk difference, with a Wald test on the pooled log odds
      ratio and the chi-square by D2;
    - other categorical variables: the chi-square test of independence by D2 (`chi_square_independence`).
  - The multiple-testing correction applies to the pooled p-values. A pooled test card shows m, df, FMI and
    RIV.
  - ANCOVA with imputed data: Type II tests by D1, pooled adjusted means and Harel's R2.
  - Rank tests and Fisher's exact test are listed as not poolable, with the reason and the alternative.
    Transformations are not offered with imputed data: z-scores and min-max scaling differ between imputed
    datasets.
  - The other tabs say that they analyse the observed data.
- The observed ANCOVA runs on `biostats.linear`: the same Type II table and partial eta squared as before, plus
  the adjusted (least-squares) means with their CI. Its result stays until the data, the population or the
  settings change.
- t-tests can skip their standardised effect sizes (`effect_sizes=False`). Their bootstrap took about 2 s per
  call, too slow to repeat on every imputed dataset.
- **Paired and one-sample t-tests pooled** (Analyze > Paired, rates & stratified): with imputed data, the mean
  paired difference and the difference from a reference value are pooled. The Wilcoxon tests say why they cannot
  be pooled.
  - McNemar, Mantel-Haenszel, diagnostic accuracy, Bland-Altman, kappa and the ICC say that they analyse the
    observed data.
  - Diagnostic accuracy and kappa are not pooled yet. Bland-Altman limits and the ICC have no pooling rule.
- **Values filled by single imputation are flagged** (`core/session.py`, `ui/results.py`):
  - The session remembers which cells the global and formula imputations filled (row ids per column). Saved
    versions keep them in their lineage file, and a full replay finds them again.
  - Every result that reads such values shows a warning under it: the analysis treats them as observed, so its
    standard errors and p-values are too small.
  - The multiple-imputation panel flags them too, since it would treat them as observed. The analysis-data
    selector then reads "Observed + single-imputed".
- **Documentation**: the README, the About page, the workflow map, the documentation site and the handbook
  describe multiple imputation as it now works:
  - chapter 3: the multiple-imputation panel;
  - chapter 5: what each page pools, how to read df, FMI, RIV, D1 and D2, and what is not pooled;
  - chapter 8: the replay of a multiple imputation;
  - the tutorial: multiple imputation in step 3.3 and pooled analyses in step 6.1.
  - The audit report closes S4 and marks M2 done.
- The Word report gives the methods paragraph of a multiple imputation (Sterne et al. 2009), written from its trace
  step, which now records the share of incomplete rows.

### Repository moved to Cohort-Studio

- The code is now at https://github.com/KarimELMERNISSI/Cohort-Studio and the documentation site at
  https://karimelmernissi.github.io/Cohort-Studio/. The former `Cohort-Monitoring-Package` addresses no longer
  exist; clone the repository again from the new address.
- The Google API key exposed in the former repository's history (owner action of 2.3.0) was revoked and replaced
  on 2026-10-15. The history had been purged and the former repository deleted on 2026-10-14.

### Fixed: replay of Windows traces on Linux, trace files read as UTF-8, CI failures readable

- A trace recorded on Windows names its source with backslashes; on Linux (the Docker image) the replay now finds
  that file by its name in the data folders, as it already did on Windows.
- The Word report reads a trace file as UTF-8, like the rest of the application (accented descriptions were
  garbled on Windows).
- CI: the failed tests and the coverage verdict are published as an annotation of the run.

### One analysis population, one source of truth (follow-up programme M1)

**Behaviour changes**

- **Inclusion and exclusion criteria are filters, not deletions.** Validate's buttons now tick the criteria
  ("Exclude these anomalies from the analysis population", "Restrict the analysis population to these criteria");
  the sidebar lists every criterion with what it excludes, and every page analyses the same population. The dataset
  keeps all its rows: *Keep only these rows* (Validate > Analysis population) is the one action that deletes rows,
  after a confirmation, as a traced step.
- **Enrich works in a draft.** Merges, derived variables, transformations and imputations reach the analyses when
  the draft is applied (banner at the top of the page, or "Use This Dataset for Further Analysis"). A draft built on
  data that changed since, or whose imputation was fitted on another population, cannot be applied as it is: it can
  be redone or refitted, or discarded. The Enrich page no longer loads files of its own (use Data > Import).
- **Imputation is fitted on the analysis population.** Excluded patients neither inform nor receive imputed values;
  one-hot encoding, scaling and dropping remainder columns need every row.
- **Dates are no longer parsed silently.** Validate previews the text columns that look like dates and converts them
  on request, as a traced and replayable step.
- **Outliers**: excluding them adds a criterion of the *outliers* family (the flagged rows, frozen); clipping is a
  traced step with its bounds.
- **Results are not shown as current after a change.** A result computed on other data or another population
  disappears with a notice; the analysis is run again. Every result says what it was computed on.

**Under the hood**

- `core/session.py` (`DataSession`) owns the data: committed table with row ids (`__row_id`), fingerprint and
  revision; the Enrich draft; the ticked criteria. `ui/state.py` (`AppState`) is its Streamlit facade and the only
  writer of the session data (quality gate); the legacy keys are views reinstalled every run, and the tests run in
  strict mode (modifying them in place raises).
- `core/population.py`, `core/criteria.py` (strict evaluation, one-sided bounds fixed), `core/lineage.py` (SHA-256
  chain, `verify_trace`), `core/fingerprint.py` (row ids, ranges); `ui/results.py` (stamped results);
  `ui/components/population.py` and `ui/components/staging.py`.
- Trace schema 2: data block (rows, columns, fingerprints in and out) and hash chain on every step, population
  block for population-scoped steps, `applied_at` for applied drafts; loaded traces are read-only.
- Replay (`manage/reproduction_manager.py`): every step checked against its fingerprint; new handlers (targeted and
  population-scoped imputation, population definition, freeze, clipping, merges with distinct identifiers);
  non-recomputable steps listed, their snapshot used. The formula evaluator and the imputer moved to
  `enrich/formulas.py` and `enrich/imputation_service.py`.
- Saved versions keep row ids and dtypes (pyarrow) and get a lineage file; loading one links the trace to its parent,
  restores the ticked criteria and detects a file modified outside the app.
- Merges keep the row ids of the main table and record join counts; they no longer print the merged tables
  (patient data) to stdout.
- Workflow marks: a revision is a step that changed the data fingerprint; an analysis made on another population
  shows as "run again".
- Tests: end-to-end acceptance test (tutorial cohort 1,206 -> 1,190 -> 928, imputation on the population, replay to
  the analysed table, chain verified), core suites for the population, criteria, lineage and session, AppTest suites
  for the population selector, the Enrich draft, result provenance and saved-version lineage.

### Truth and safety net (follow-up programme M0, after an external architecture review)

- **Claims brought back to what the code does** — The documentation site no longer claims FDA 21 CFR Part 11 audit-trail integrity, "signed" Word dossiers or certificates, "immutable" traces, STROBE/CONSORT compliance, 100 % test coverage, "0 hallucinations" or deterministic 100 % replay. It now describes a recorded, replayable trace and a Word report of it (not an electronically signed record), and names the steps that cannot be replayed yet. The code sample uses the real API (`run_trace`, `TraceDocumenter.generate_report`). README, About page, workflow map, tutorial and epidemiology chapter describe multiple imputation as what it is today: a diagnostic that pools the imputed means; analyses are not yet pooled. The README test section gives the real numbers and the install step for the test tools.
- **Audit report** — S4 (multiple imputation) is marked partially open, E8 (stale state) and E10 (replay equals the analysed table) are reopened with the findings of the review, and a follow-up programme (M0 to M4) is recorded.
- **Validate filter reaches Enrich** — Applying a filter restarts Enrich's working copy from the filtered rows; imputation can no longer be fitted on excluded rows or put them back into the analysed data.
- **Results follow the data** — Analysis results (survival, regression, paired, McNemar, Mantel-Haenszel, multiple imputation, clustering, document coverage) are cleared when another dataset is loaded; the group-comparison results are keyed by a content fingerprint (`core/fingerprint.py`), so imputation, clipping or a change of transformation recomputes them.
- **Traces stay in the workspace** — A trace saved under a relative name lands in the user's trace directory instead of the process working directory; traces are written as UTF-8 with an atomic replace.
- **Multiple-imputation advice** — The panel no longer suggests leaving the outcome out of the imputation model; "adopt" is labelled as single imputation.
- **Wheel** — The wheel now ships `biostats`, `core`, `ingest` and `ui` (an installed wheel could not import before); a quality gate keeps the wheel list equal to the first-party packages, and CI installs the built wheel in a clean environment and imports every package.
- **CI** — uv (0.10.9) and Python 3.14 are pinned: without a pin uv downloads the newest interpreter allowed by `requires-python` (3.15 since October 2026), for which duckdb, pyarrow, pydantic-core and others publish no wheel yet, so `uv sync` has to compile them. `uv lock --check` runs before the install, the workflow can be started by hand, the global coverage floor is 55 % (measured about 58 %), and per-package floors (biostats and core 90 %, graph 91 %, ingest 87 %, ui 75 %) are read from pytest-cov's report by `dev_scripts/check_coverage_floors.py`.

### Anthropic Claude connector

- **Claude as an AI provider** (`manage/rag/providers/claude.py`, official `anthropic` SDK) — Next to Ollama, Gemini, OpenAI and Mistral. Models listed from the API when a key is given, otherwise `claude-fable-5-1` (default, most capable), `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`. System messages go to the `system` parameter, turns are made to alternate as the Messages API requires, stop sequences are passed, text blocks are returned with token usage. Errors come back as readable messages like the other connectors. Cloud provider: API key (`ANTHROPIC_API_KEY` or typed per session, never pre-filled) and the explicit data-sharing consent are required.
- **Separate embedding provider** — Anthropic has no embedding API, so with Claude the documents are embedded by another provider chosen in Settings: local Ollama by default (the library is indexed on the server; only the passages retrieved for a question reach Claude), or Gemini, OpenAI or Mistral with their own key. `ConnectorFactory.create_connectors(embedding_provider=...)` and `RAGManager.initialize_system(embedding_provider=..., embedding_api_key=..., embedding_base_url=...)`; the consent covers both providers and the vector index records the embedding provider, so reusing an index built with other embeddings is refused.
- **Tests** — `tests/test_claude_connector.py` (message translation, request without temperature, response, LCEL chain, errors, factory pairing, consent and key checks, embedding provider passed to the index) and `tests/ui_layer/test_settings_claude.py` (Settings offers Claude with Ollama embeddings by default).

### Tutorial pack: a richer cohort, its study configuration and a full walk-through

- **Tutorial cohort** (`assets/tutorial/`, generated by `dev_scripts/make_tutorial_cohort.py`, seed 2027) — A synthetic randomised heart-failure cohort: 1,200 patients at 4 sites, 1,206 rows (6 duplicates), 38 variables. Planted data-entry errors, patients failing the inclusion criteria, MCAR / MAR / structural missingness, inconsistent codes, two raters, paired measurements, two blood-pressure methods, a marker against an adjudicated diagnosis, binary, count and time-to-event outcomes with real effects, a stratifying site, and a 6-month laboratory file to merge.
- **Study configuration** (`tutorial_config.json`) — 8 clinical anomaly rules (expression and numeric range rules) that flag exactly the 16 planted errors, and 4 inclusion criteria (consent, age 18-85, NYHA II-IV, creatinine at most 265 umol/L).
- **Full tutorial** (handbook chapter *14 Full tutorial*) — Load, validate, filter, merge, derive (including eGFR CKD-EPI 2021), impute, explore, test, model and report, with the result to expect at each step. `tests/test_tutorial_pack.py` recomputes every number of the chapter and checks the files against the generator.
- **Start page** — A *Tutorial cohort* card: load the cohort with its configuration, open the tutorial, download the files.
- **Fixes on Validate** — *Apply Filtering Criteria for Further Analysis* now works after *Run Anomaly Detection* / *Run Inclusion Criteria Check* (the results disappeared on the next rerun, so the button could never be used); the check is reset when another dataset is loaded. The exclusion percentage reads 22.14% instead of 2.2e+01%. The help of the numeric rule *strategy* now says what the code does (include = inside the range matches, exclude = outside). The developer guide documents the real configuration format.

### Guidance in Analyze > Hypothesis tests & epidemiology

- **Guidance switch and orientation** — A *Guidance* switch (on by default) and a "Which tab do I need?" panel mapping questions to the six tabs, with a link to the *Which test?* chooser.
- **Every parameter explained** — The 38 inputs that had no help now have one (power calculator, detailed view, z-scores, plot references); the configuration panel uses the same texts. `tests/ui_layer/test_guidance.py` now checks the page, its configuration panel and the paired/rates module, so no input can lose its help again.
- **Before you run: the plan** — Live, before anything is computed: the group sizes, for each variable the test that will run and why (the engine's own rules, so the prediction matches what runs), missing data, and warnings (groups under 2 or 5, unbalanced groups, more than 6 groups, 20% or more missing, several tests without correction, transformed scale). A suggested multiple-testing correction applied in one click.
- **Detailed view and ANCOVA** — Notes on the assumptions of a hand-picked test; an ANCOVA model check (observations per parameter, rows excluded, covariates largely explained by the group).
- **Guided power calculator** — Four-step plan; effect sizes from expected means and SD (t-test, Mann-Whitney), group means and SD (ANOVA, Kruskal-Wallis) or event proportions per group (chi-square, degrees of freedom derived); results as sentences with a dropout reminder and power put in context; an effect size of 0 is refused with an explanation.
- **Code** — `ui/guidance/analysis.py` (rules and texts, pure), `app_pages/analysis_guidance_ui.py` (rendering). Tests: `tests/test_analysis_guidance.py`, `tests/ui_layer/test_analyze_guidance.py` (plan, one-click correction, switch, power from means and proportions, ANCOVA check on the sample cohort).

### Renamed: Cohort Monitoring Package becomes CohortStudio

- **Why** — "Monitoring" suggested clinical-trial monitoring or safety surveillance, and "Package" a library; the application is a workbench that takes a cohort from raw file to reproducible evidence (quality, enrichment, biostatistics, literature knowledge, traced reports). Tagline: *Clinical cohort data, from raw file to reproducible evidence.*
- **Where** — Browser tab, sign-in card, page heroes and the header wordmark (regenerated: "Cohort" in navy, "Studio" in teal); the Python project (`cohortstudio`), the conda environment, the Docker image, container and compose service (`cohortstudio`), the launch scripts, the handbook, the developer docs, the documentation site and its citation (`elmernissi2026cohortstudio`). The name lives in one place in the code (`ui.theme.APP_NAME`); `tests/ui_layer/test_branding.py` keeps the former name out of the application.
- **Unchanged on purpose** — The `CMP_` prefix of the server settings (existing deployments keep working), the GitHub repository and documentation-site addresses (until the repository itself is renamed), internal identifiers, and historical documents (audit report, legacy docs, earlier changelog entries).
- **Also** — `requirements.txt` and `requirements-yfiles.txt` re-exported from the lockfile: they now list LanceDB and Qdrant instead of ChromaDB.

### Vector database connector: LanceDB or Qdrant (ChromaDB removed)

- **Engine-agnostic RAG** — The document index goes through `manage/vectorstores/`: the RAG code only sees `DocumentIndex` (similarity search, maximal-marginal-relevance search, retriever, build), whatever the engine. Filtering by document is a list of sources that each engine translates (SQL `IN` for LanceDB, a payload filter for Qdrant).
- **LanceDB** (default) — embedded and serverless, vectors on disk in the Lance format: low memory, exact search below 50 000 chunks and an IVF index above. **Qdrant** — embedded (in memory, small and medium libraries) or a server via `CMP_QDRANT_URL` / `CMP_QDRANT_API_KEY` (one collection per user; for several users or very large libraries). ChromaDB and `langchain-chroma` are removed.
- **Choice for the machine** — Settings > AI engine > Vector database: LanceDB or Qdrant, with the recommended engine and its reasons from the machine (CPU cores, memory, free disk, probed without extra dependencies), the library size and the presence of a Qdrant server; Qdrant server URL, key and connection test; status of the current index. Server default: `CMP_VECTOR_STORE` (`auto`, `lancedb`, `qdrant`).
- **Safer indexes** — Each index has a manifest (engine, embedding model, dimensions, chunks, documents, build time); reusing an index built with another embedding model is refused instead of returning meaningless neighbours; embedding failures are reported after three attempts instead of silently skipping chunks. Indexes live in `<workspace>/vectors/<engine>/`; an old ChromaDB index is detected and can be removed (the PDFs are kept, the index is rebuilt).
- **Fix** — The Start-page evidence for Documents no longer creates an empty `chroma_db` folder; an empty one left behind is removed.
- **Tests** — `tests/test_vectorstores.py` (the same contract on both engines: build, search, document filter with quotes, legacy filter, MMR, retriever, reopen, rebuild, embedding mismatch, failure reporting, recommendation, settings), `tests/test_rag_vector_integration.py` (RAGManager end to end on both engines).

### Interactive global quality score (Validate)

- **Ring built from the dimensions** — The static gauge is replaced by a ring whose coloured segments are the audit dimensions, sized by their weights; the grey gap after a segment is the points it loses. Hover a segment for its score, weight, points added and lost; the ring follows the weight sliders; the centre shows the score, its band and the change since the previous check. Theme-aware (light and dark).
- **Where the score loses points** — A bar per dimension, most costly first; clicking a bar lists the columns, rows or rules behind the loss (empty cells per column, outliers per column or rows flagged by a multivariate method, numbers or dates stored as text, spacing or capitalisation issues, duplicated rows, clinical rules). The breakdown is a fragment, so a click does not rerun the audit.
- **Score history** — One point per version of the data (as loaded, then after each merge, computed variable, imputation or applied filter), recomputed with the current weights; each dimension can be added from the legend.
- **Code** — `explore/quality_score.py` (weighted decomposition, bands; pure), `DataQualityAuditor.details` (where points are lost), `ui/quality_charts.py` (ring, bars, history), `ui.progress.record_quality_check`, `core.progress.revision_labels`. Tests: `tests/test_quality_score.py`, history checked end to end in `tests/ui_layer/test_workflow_progress.py`.

### Workflow progress on the Start page

- **Ticks and "suggested next" follow what you did** — The workflow diagram and the step cards show, for the dataset currently loaded, which steps are done (green tick), done before the data changed (amber circular arrow, "run again") and which step comes next (pulsing ring). Hovering a box gives its status in a sentence, e.g. "Checked before the last 2 changes to the data: check the quality again."
- **Evidence, not clicks** — Data changes come from the transformation trace (merge, computed and transformed variables, imputation, adopted multiple imputation, applied filters), which gives the revision of the data; saved versions count as reporting. Pages record a step when they perform it on the current data: the quality dashboard on Validate, descriptive statistics on Explore, every Run of a test or model on Analyze and Survival (not the calculators that take typed-in numbers), the Word report of the session's own trace on Reproduce. Documents and Variable map are done when the workspace holds a knowledge graph or index, or a saved variable map.
- **The enrichment loop** — After an enrichment, Validate and Explore & analyse turn amber and Validate is suggested again; once both are redone, saving a new version completes the round. Loading another dataset starts afresh.
- **Code** — `core/progress.py` (pure rules: revision, done / stale / to do, next step), `ui/progress.py` (`mark_step`, `current_progress`), the map and the Start page read the same progress. Tests: `tests/test_progress.py` (rules and the loop), `tests/ui_layer/test_workflow.py` (badges, ring, hints), `tests/ui_layer/test_workflow_progress.py` (Start, Validate, Explore, a data change and a new dataset, end to end).

### Fixed: imputation after adding variables, one-hot encoding, multivariate outliers

- **Imputation column mismatch** — "Shape of passed values is (500, 20), indices imply (500, 19)": columns that were neither numerical nor categorical (dates stored as text, identifiers) were imputed and kept by the transformer but missing from the list of output names. It happened on any cohort with a date read from a CSV, with or without a new variable. Every column is now assigned to exactly one group (numerical, categorical, pass-through) and the names are built from that partition (`enrich.data_imputation.partition_columns`).
- **Pandas 3 text columns** — High-cardinality text such as patient identifiers is recognised again as a pass-through column (pandas 3 stores text as `str`, not `object`), so identifiers are no longer imputed or one-hot encoded.
- **Yes/no computed variables** — A variable such as `age > 65` (true/false) no longer fails with "Some column names are not columns of the dataframe"; the column reordering step no longer drops any column.
- **One-hot encoding** — The "Apply one-hot encoding" option, and the multivariate outlier detectors (LOF, Isolation Forest, DBSCAN) on data with missing values, failed because the encoder returned a sparse matrix; the output is now a dense, named table.
- **Clearer error** — An imputation failure shows a readable message with the technical details folded away. Unused copies of the imputer factory were removed.
- **Tests** — `tests/test_imputation_columns.py`: the sample cohort with a computed numeric and a computed yes/no variable, every imputation method, one-hot encoding, the drop strategy and MissForest; names are checked against the values.

### Interactive workflow map, incremental enrichment

- **Clickable map** — Every box of the Start-page workflow opens its page (mouse, or Enter/Space from the keyboard). Hovering or focusing a box highlights it and the links that connect to it, dims the rest and explains the step in a line under the map, including when it needs the AI engine. Built as a Streamlit custom component (`ui/components/workflow_map.py`) that follows the light and dark themes.
- **Enrichment is a loop** — Validate ↔ Enrich ↔ Explore & analyse are drawn as two-way links ("iterate"): derive or impute a variable, validate and analyse again, come back for the next one. Descriptions, the optional-path card and the handbook say so.
- **Clean layout** — Each link has its own lane: no two links cross or share an anchor, labels sit beside their line, "suggested next" sits above its box, the pulse ring is drawn under the arrows and a legend explains boxes and arrows inside the drawing. `tests/ui_layer/test_workflow.py` checks the geometry (no crossings, no link or label over a box, a label, the legend or "suggested next").

### Workflow with optional paths

- The Start page shows the workflow as a diagram: the core path (load, validate, explore and analyse, report) and the optional branches (enrich after validation; map your variables to your field and learn from your documents, both with the AI engine), with where each joins. Cards for each optional path give its purpose, when to use it, its status (AI engine on/off, PDFs in the library) and links (`ui/workflow.py`). The handbook describes the core and optional paths.

### Visual redesign

- **Brand** — Theme built from the new logo (navy, teal, cyan, mint) with full light and dark variants, a tighter type scale, softer radii, widget borders and branded chart palettes; the top bar shows a "Cohort Monitoring" wordmark that switches with the theme (`assets/brand/`, `dev_scripts/make_brand_assets.py`); the Deploy button is hidden.
- **Hero banner** — Every page opens with a gradient banner: section name, title, one-line purpose and a Handbook pill (`ui.components.page_header`, scoped stylesheet `ui/styles.css`). The large empty band above page titles is gone.
- **Sign-in** — A centred branded card with icons in the fields and a one-line trust statement.
- **Sidebar** — Compact dataset card (name, version and origin badges, size, Change / Save with icons), AI engine badge, quick links and a user block with role badge; the oversized logo moved to the top bar.
- **Start page** — Personal welcome banner, a row of bordered figures (dataset, rows, columns, missing cells, saved versions), three workflow step cards with status badges, and cards for saved versions, the sample cohort and the AI engine.
- **Settings** — The AI configuration is grouped into cards (provider and models, data sharing, document library, retrieval, engine) in two columns; tabs carry icons; the other tabs use fixed-width cards.
- **About** — Six feature cards instead of coloured alert boxes; the LinkedIn badge no longer loads an external image.
- **Analysis page** — Analysis type and transformation controls moved from the sidebar onto the page; legacy duplicate page titles demoted to section headings.
- **Tests** — Theme tokens, WCAG AA contrast of the theme colours, brand assets and an offline-only stylesheet are checked.

---

## [2.3.0] - 2026-10-13

The October 2026 audit and professionalisation programme (phases P0-P8; see `documentation/13_Audit_Report_2026-10.md`).

### Statistics Tier C: survival, regression, rates, paired tests, reliability, multiple imputation (audit phase P8; findings S4, S11)

- **Survival & regression page** — Kaplan-Meier curves with pointwise Greenwood intervals and medians, the log-rank test, Cox proportional hazards (Efron ties; Grambsch-Therneau proportional-hazards test and concordance with the optional `survival` extra, `lifelines`), logistic regression (odds ratios with Wald intervals, DeLong AUC, events-per-parameter warning) and Poisson / negative-binomial regression with person-time offsets (`biostats.survival`, `biostats.regression`).
- **Paired, rates & stratified tab** — Paired t-test and Wilcoxon signed-rank with CIs and Cohen's d_z, one-sample t / Wilcoxon / exact binomial, exact McNemar, incidence rates with exact Poisson intervals and rate ratios, Mantel-Haenszel odds and risk ratios with the Breslow-Day test and a crude-vs-adjusted confounding note, standardised ratios (`biostats.paired`, `biostats.rates`).
- **Reliability** — Cohen's kappa (unweighted, linear, quadratic) with CI and Cohen's kappa interpretation, ICC(2,1) and ICC(3,1) with Shrout-Fleiss intervals (`biostats.reliability`), on the Diagnostic accuracy & agreement tab.
- **Multiple imputation** — m completed datasets by chained equations with posterior sampling, Rubin's rules with the fraction of missing information, on the Enrich page (`biostats.imputation`); adopting a completed dataset is traced.
- **Guidance** — The test chooser now routes paired, one-sample and survival questions to the pages that run them; twelve glossary entries added.
- **Tests** — Reference values: Gehan 6-MP trial (medians 23 / 8, log-rank 16.79, Cox log HR 1.572, SE 0.412), statsmodels spector logit (ORs 16.88 / 1.100 / 10.79), incidence 15/1200 py (7.00 to 20.62 per 1000), SMR 25/18.4 (0.879 to 2.006), McNemar [[59,6],[16,80]] p 0.0525, kappa [[20,5],[10,15]] 0.400 (0.151 to 0.649), Shrout-Fleiss ICC example, Rubin pooling (T 0.060, df 64, FMI 0.272).

### Quality gates (audit phase P7; finding E14)

- **CI** — `ci.yml` runs ruff with the project configuration, `ruff format --check` on the audit packages, pyright (errors only, scoped by `pyrightconfig.json`) and the offline test suite with a coverage floor; `integration.yml` runs the live-provider tests on demand only.
- **Ruff configuration** — `[tool.ruff.lint]` is now explicit (E/F/W/I/B/UP/SIM/TID + selected RUF/PL rules); the legacy pages and helpers carry per-file ignores until they are split; imports are sorted project-wide.
- **Pre-commit** — ruff check/format, gitleaks, large-file/TOML/YAML/JSON/private-key checks (`.pre-commit-config.yaml`).
- **Source gates** (`tests/test_quality_gates.py`) — no `eval` outside the whitelisted evaluator, no artificial sleeps, no hard-coded `data/` paths, raw-HTML and `print()` ratchets, version recorded in the changelog, test directories never named like packages; `tests/test_layering.py` enforces the dependency direction.
- **Docker** — uv-based image with locked dependencies, `libgomp1` instead of `build-essential`, non-root `app` user, offline graph engine and local IAM by default, `WITH_YFILES` build argument; `.dockerignore` excludes secrets, data, tests and the virtual environment; `docker-compose.yml` without the obsolete `version` key, optional `.env`, no shared `DOCUMENTS` mount (document libraries are per user).
- **Project metadata** — version 2.3.0 (aligned with this changelog); `pyright` added to the dev extra; coverage configuration.

### Structure: layering, dead code, single replay engine, traced mutations (audit phase P6; findings E4, E8, E10, E13, U4, U5, U6)

- **One replay engine** — `manage.reproduction_manager.run_trace()` replays a trace headlessly (optionally up to a step, from a pre-loaded frame, with path overrides chosen in the UI) and reports a missing file as structured data instead of rendering widgets; the Reproduce page's own replay loop and the Enrich page's duplicate "Reproduce Analysis" sidebar were removed. Supported steps: enrichment, imputation, variable transformation and computation, type conversion, missing-value handling, column renaming and row filters. The source file is read through the import engine with the parsing options recorded at import.
- **Traced mutations** — Column renaming (Explore) and "Apply filtering criteria" (Validate: anomalies, inclusion criteria, outliers) are now logged in the trace with the kept rows, so they replay; applying a filter asks for confirmation.
- **Layering** — No Streamlit in `utils/analysis_utils.py`, `utils/statistics_utils.py`, `utils/path_utils.py`, `utils/visualization_utils.py`, `utils/multipage.py`, `manage/reproduction_manager.py` (widgets moved to `app_pages/analysis_config.py`, `app_pages/statistics_guides.py` and the Visualize page); `enrich/transformation_logic.py` holds the transformation logic (the `app_pages` module is a shim); `tests/test_layering.py` enforces the dependency direction and bounds the remaining lazy page imports.
- **Dead code removed** — `app_pages/data_preparation.py`, `app_pages/statistical_tests.py`, `explore/statistics.py`, `explore/stats_examples.py`, `manage/anonymize.py` (commented-out), `utils/custom_gemini.py` and its test; the Excel export (`to_excel`) and the empty-config factory now exist once; the legacy loader delegates to `ingest.loaders`.
- **Correctness** — Statistics caches on disk are keyed by a content fingerprint of the frame (filters and renames no longer serve stale statistics); DuckDB benchmark queries quote column identifiers; the Analyze page runs its battery of tests on an explicit "Run analysis" button and keeps results until the configuration changes; artificial `time.sleep` pauses were removed; two raw-HTML snippets became native elements.
- **Logo** — New application logo (transparent background).

### Statistics Tier B, result cards and guidance (audit phase P5; findings S6-S10, S12-S16, U4, U7)

- **Welch-first inference** (`biostats.inference`) — Two groups: Welch's t-test by default with the mean difference and its CI; Mann-Whitney with the Hodges-Lehmann shift (bootstrap CI). Three or more: Welch ANOVA by default, one-way ANOVA, Kruskal-Wallis. Normality (Shapiro/D'Agostino) and Levene are reported as diagnostics with sample-size caveats; they never select the test.
- **Pairwise comparisons** (`biostats.posthoc`) — Games-Howell, Tukey HSD, Dunn (tie-corrected, Holm), pairwise Welch/Student t and Mann-Whitney with Holm; every pair is reported with raw and adjusted p-values, estimates (group 2 minus group 1), CIs where the method provides them and an effect size. Plot significance brackets now use the same family and correction as the summary table.
- **Effect sizes with intervals** (`biostats.effect_sizes`) — Hedges' g with the exact correction and a noncentral-t CI (Steiger 2004), Vargha-Delaney A and rank-biserial r with the sign of g (bootstrap CI), eta squared with a noncentral-F CI and omega squared, bias-corrected Cramer's V (Bergsma 2013) with a bootstrap CI, eta squared (H).
- **Multiplicity** (`biostats.multiplicity`) — Explicit families; Holm is the default for the variables of a run, Benjamini-Hochberg for screens; NaN-safe adjustment.
- **Normality** (`biostats.normality`) — Lilliefors replaces the self-standardised KS test; Anderson-Darling returns a real p-value; large-sample caveat in the verdict.
- **Little's MCAR** (`biostats.mcar`) — EM estimates of the mean and covariance (Dempster 1977) instead of available-case means and pairwise covariance; wording "no evidence against MCAR" and "cannot distinguish MAR from MNAR". The README/docs no longer claim a permutation test.
- **Diagnostic accuracy and agreement** (`biostats.diagnostic`, `biostats.agreement`) — New Analyze tab: sensitivity, specificity, PPV/NPV (Wilson), prevalence-adjusted predictive values, LR+/LR- (Simel log CIs), diagnostic odds ratio, AUC with the DeLong interval, Youden cut-off with a bootstrap CI and an optimism note; Bland-Altman with SD (ddof = 1), CIs for the bias and both limits, and a proportional-bias check. ROC curves on the Visualize page show the DeLong interval.
- **Mixed-type associations** (`biostats.correlation`) — Pearson/Spearman with Fisher-z / Bonett-Wright CIs, point-biserial, correlation ratio, bias-corrected Cramer's V, BH-adjusted p-values; the correlation heatmap is centred on zero and pairs with fewer than 10 complete observations are left empty.
- **Outliers** (S14) — Binary and boolean columns (any dtype, including 0/1 integers) are skipped by the Z-score and IQR detectors; nullable and 32-bit numeric columns are handled; Isolation Forest is seeded; a robust MAD-based detector was added.
- **Reproducibility** (S16) — LightGBM learners in missForest are seeded and deterministic; date-format sampling is seeded.
- **Interpretation wording** (S9) — Result quadrants are CI-first ("inconclusive: large observed effect, p >= 0.05" instead of "underpowered", "not significant, small observed effect" instead of "true negative"); ANCOVA diagnostics read "no evidence against ..."; power is "power at this sample size", never "achieved power".
- **Result cards and guidance** (U4, U7) — `ui.components.result_card` renders estimate -> CI -> p (raw/adjusted) -> n -> effect sizes -> diagnostics -> references -> "How to read this"; a declarative **Which test?** page (four questions, 60 routes, 16 available now, the rest marked planned); a 50-term glossary (popover and Handbook); `documentation/11_UI_Style_Guide.md`; a test enforces `help=` on every input of the new modules.
- **Tests** — `tests/biostats_layer/`: reference values from R's PlantGrowth (Welch F 5.181, Tukey p 0.012, Kruskal H 7.988), Hedges J(8) = 0.902703, g CI [-0.133, 2.361], V_c = 0.3977 for [[30,10],[20,40]], DeLong toy AUC 0.875 / var 0.020833, Lilliefors calibration, EM-vs-available-case bias under MAR.

### Navigation shell, typed state and onboarding (audit phase P4; findings U1-U3, U5, U6, E8, E11)

- **Information architecture** — The app runs on `st.navigation` with sectioned pages and real URLs: Start; Data (Import, Validate, Enrich); Explore (Statistics & correlations, Visualize); Analyze (Hypothesis tests & epidemiology); Knowledge (Variable map, Documents); Reproduce (Versions & traces); Help (Handbook, Settings, About); Admin (Users, AI quality). Page files live in `app_pages/views/`, the registry in `ui/nav.py`. The custom "Go to" selectbox and `MultiPageApp` are gone.
- **Sign-in screen** — Centred in the main area (the sidebar no longer hosts login/sign-up).
- **Shell sidebar** — A dataset card (name, version badge, rows x columns, origin) with **Change** (saved versions, import, sample) and **Save version** dialogs, the AI engine status, a Handbook link and the user menu. The three duplicated "Dataset History" sidebars and the automatic loading of the newest dataset on the Visualize page were removed.
- **Typed state** — `core/state.py` (`DatasetRef`, `ParseOptions`) and `ui/state.py` (`AppState`): `set_dataset()` is the single place that installs a dataset; it clears every derived result, starts the trace in the user's workspace, stores the source file as an artifact and logs the parsing options and parse report.
- **Import flow** — `Data > Import`: choose a file; check how it is read (encoding, delimiter, decimal and thousands separators, header row, skipped lines, day-first dates, missing-value tokens, Excel sheet selection/merge), with a 20-row preview, column types and a parse report (malformed lines are counted, never silently dropped); name and load, optionally saving v1. Engine in `ingest/loaders.py` (semicolon + decimal-comma exports are detected; Windows-1252 is preferred over guesses for non-UTF-8 files).
- **Onboarding** — Start page with the three-step checklist, saved versions and a bundled, documented **sample cohort** (`assets/sample_cohort.csv`, 500 synthetic patients, generated by `dev_scripts/make_sample_cohort.py`); every page shows a consistent empty state with links to Import/Start and a one-click sample load instead of warnings pointing to pages that did not exist.
- **Handbook in the app** — `Help > Handbook` renders the researcher documentation offline with a table of contents; each page header links to its chapter.
- **Settings page** — AI provider, keys and data-sharing consent (moved out of the per-page sidebar), graph engine, import defaults and a confirmed "clear my cached statistics". The Ollama probe and the cloud model list are cached (60 s / 1 h) instead of running on every rerun; the upload hash is computed once per file.
- **Theme and components** — `.streamlit/config.toml` themes (clinical blue primary, light/dark), `ui/theme.py` tokens and a registered Plotly template (Okabe-Ito palette); `ui/components` (page header, sections, status chips, empty states, confirmation dialog, long-operation status, error card). The Main View cache reset now asks for confirmation and only clears the user's own cache.
- **Tests** — `tests/ingest_layer/` (detection, parse reports, Excel merge, sample cohort properties) and `tests/ui_layer/` (tokens vs config, navigation registry, `set_dataset` invalidation and trace, AppTest smoke over every page with and without data).

### Security hardening (audit phase P3; findings E3, E4, E5)

- **E3 Expression evaluation** — Every user-, config-, LLM- or trace-supplied expression (custom metrics, filters, enrichment formulas, naming patterns, replayed traces) now runs through `core/expressions`, an AST whitelist evaluator: only `df`, `np`, `pd` and a fixed list of pandas/numpy/Series/`.str`/`.dt` operations are reachable, builtins are reduced to `abs/bool/float/int/len/max/min/round/str`, dunder/private attributes, imports, lambdas, comprehensions and I/O helpers are rejected with a clear message. Naming patterns use `safe_format` (known fields only). The unused `enrich/conditional_transformations.py` (a second `eval` path) was removed.
- **E4 Per-user workspace** — Datasets, statistics caches, traces, artifacts, snapshots, uploads, taxonomies, knowledge graphs, the document library and the vector store now live under `<DATA_ROOT>/users/<username>/` (`core/workspace.UserScope`). `DBManager`, `TransformationManager` and `RAGManager` bind to the signed-in user's scope; dataset and trace listings are directory-scoped (the username-prefix convention is kept only outside a session, e.g. CLI/tests). Manually entered server paths (Enrichment, Validation, Reproduce Analysis) and paths recorded in trace files are only accepted inside the user's workspace; uploaded file names are sanitised; snapshots carry a random suffix; DuckDB file paths are bound as parameters or escaped. Logging out clears the whole session state. Existing installations: run `python dev_scripts/migrate_user_layout.py --dry-run`, then without `--dry-run`, to move the legacy flat layout into per-user workspaces.
- **E5 Login lockout** — Five consecutive failed logins lock the account for 15 minutes (`CMP_MAX_FAILED_LOGINS`, `CMP_LOCKOUT_MINUTES`); a successful login resets the counter.
- **Tests** — `tests/core_layer/`: allow/deny expression corpora, naming patterns, workspace path containment, cross-user dataset/trace isolation, DuckDB quoting, lockout behaviour.

### Statistics: wrong-number fixes (audit phase P2; findings S1-S5)

- **S1 2x2 orientation** — Binary outcomes coded No/Yes, 0/1 or False/True had their risk measures inverted (the sorted crosstab put the non-event in the "event" column). New `biostats.contingency` engine with an explicit table orientation (`TwoByTwo.from_crosstab` with reference group and event level, auto-detected or chosen in the UI), labelled tables, risk per group, Newcombe risk-difference interval, NNT interval (Altman 1998), primary test by expected counts, design-aware guidance. Example: Placebo 40/100 vs Treatment 15/100 events now reports RR 2.67 (95% CI 1.58 to 4.51) instead of RR 0.71.
- **S2 ANOVA / Kruskal-Wallis power** — statsmodels' `nobs` is the total sample size; the page treated it as per group (required sizes overstated by k, achieved power understated). `biostats.power` states total and per-group sizes explicitly; the chi-square calculator takes degrees of freedom instead of "number of categories".
- **S3 Missingness scan** — The global dependency scan now returns every performed test with family-adjusted p-values (`biostats.missing`); previously only p < 0.05 results were kept and then "corrected", so the correction controlled nothing. Wording is associational.
- **S4 Imputation** — "MICE" relabelled as single imputation by chained equations (IterativeImputer) and "MissForest" as tree-based iterative imputation with LightGBM; a warning explains that imputation uncertainty is not propagated; estimators are seeded; missForest models are fitted on originally observed rows only.
- **S5 Z-scores** — A control group coded 0/False no longer silently falls back to mean 0 / SD 1; the manual-reference mode has mean/SD inputs; computation moved to `biostats.zscores`.

### Graph rendering connector (audit phase P1; findings G1-G8)

- **New `graph/` package** — Renderer-agnostic model (`GraphSpec`), a palette/legend single source of truth, pure builders for the correlation network, the clinical knowledge graph and the document graph, and a renderer contract (`translate()` / `render()`) with three backends: Plotly + NetworkX (offline default), yFiles (opt-in extra `graph-yfiles`) and Graphviz (static). See `documentation/developer/Graph_Rendering.md`.
- **yFiles is optional** — Removed from the required dependencies (`requirements.txt`; use `requirements-yfiles.txt` or `uv sync --extra graph-yfiles`), selected with `CMP_GRAPH_RENDERER=yfiles`, refused with `CMP_OFFLINE=1`; third-party notice on the About page and under every yFiles-rendered graph (license clause 1.7).
- **Pages** — Main View, Data Insight and Documents Insight render through `graph.ui.render_graph`; graph selection now reaches the pages (the Data Insight selection panel works, a graph click selects the entity on the Documents page); a renderer failure shows an error card and falls back to the offline engine instead of blanking the remaining tabs; JSON/HTML exports and an in-page "Graph engine" selector were added.
- **Fixes** — Stable node/edge ids and ordering (no uuid per rerun, no `hash()` ids); node heat computed from the numeric correlations rather than rounded labels; one idempotent `make_formula_id()` (no `FORM_FORM_` double prefix); one variable-type vocabulary with a style for `Outcome`; document-graph relations remapped after entity merge (no spurious "Inferred" nodes); one correlation-strength threshold table (`explore/correlation_strength.py`, Schober et al. 2018) shared by the graph, the Excel export and the UI; the dead `plotly_corr_network` was removed and `explore/corr_matrix.py` no longer imports a UI library (`get_yfiles_network_data` remains as a deprecated shim).
- **Tests** — `tests/graph_layer/`: model integrity and serialisation, palette coverage, builder reference graphs, Plotly and yFiles translation (the latter replayed through the library's own mapping engine), renderer-selection policy, headless renderer contract.

### Security and stability (audit phase P0; finding IDs refer to `documentation/13_Audit_Report_2026-10.md`)

- **Audit report** — Added `documentation/13_Audit_Report_2026-10.md` with the verified findings and the remediation programme.
- **E5 Admin takeover** — Signing up with the username `admin` no longer creates an active administrator. Administrators are bootstrapped from `CMP_ADMIN_USERNAME` / `CMP_ADMIN_PASSWORD(_FILE)` on first start or with `python manage_users.py create-admin <name>`; all privilege checks now use the stored role (`manage/iam/authz.py`). Minimum password length is 12 (`CMP_MIN_PASSWORD_LENGTH`), usernames are validated. `reset_password.py` is replaced by `manage_users.py` (passwords are prompted, never passed on the command line).
- **E6 Cloud LLM** — The AI provider now defaults to local Ollama. Cloud providers require an explicit per-session confirmation listing exactly what would leave the server; `RAGManager.initialize_system` refuses cloud providers without it. Server API keys are no longer pre-filled into the sidebar and user-typed keys are no longer written to `os.environ`.
- **E7 Patient data on stdout** — Debug `print` calls that dumped data frames, rows and identifiers (`enrichment`, `monitor/changes.py`, `enrich/external_data.py`, dashboard) were replaced by `logger.debug` of shapes and column names. Logging is configured centrally (`utils/logging_config.py`, `CMP_LOG_LEVEL`); global warning suppression in `main.py` was removed.
- **E12 Tracked secrets** — `.streamlit/secrets.toml`, client study configs (`config/*.json`) and the `DOCUMENTS/` PDF library are no longer tracked (git-ignored; local copies kept). Added `.streamlit/config.toml` with usage statistics disabled.
- **E2 Visualization page** — Fixed the `ImportError` (`DataAnalyzer` now imported from `utils.data_analyzer`) that prevented the page from loading.
- **G1/G2 yFiles 2.0** — Replaced `Layout.HIERARCHIC` with `Layout.HIERARCHICAL`, moved height/directed to `show()`, removed widget attributes ignored by yfiles-graphs-for-streamlit 2.x, and isolated graph rendering so a failure no longer blanks the other tabs. The dead `app_pages/yfiles_test.py` page was removed.
- **E9 Crashes** — Fixed 16 undefined names (`compute_transformations` imports, `logger` in `utils/analysis_utils.py`, `Any` in `utils/export_utils.py`, `time` shadowing in Data Insight) and the empty-state crashes on Data Enrichment and Data Validation (clear notices instead of `KeyError` / `UnboundLocalError`).
- **U4/U8 Copy** — Fixed the comparison export always reporting failure, the duplicate dictionary key in Visualization, the empty delete-user button label, and the French label on the comparison tab.
- **E14 CI** — Added `.github/workflows/ci.yml` (ruff syntax/undefined-name check + offline pytest); `pytest` now excludes `integration` tests by default so a plain run never calls live LLM APIs.

### Owner actions still required

- Revoke and rotate the Google API key committed in `fdd29cb` (it is still the key in the local `.env`), purge it from history and enable GitHub secret scanning. Rotate the admin password that was tracked in `.streamlit/secrets.toml`.

---

## [2.2.0] - 2026-02-10

### Documentation Overhaul

- **README.md** — Added clustering, user management, RAG quality monitor, DBSCAN outlier detection, document summariser, replay modes, full configuration table, and expanded tech stack.
- **02_Data_Validation.md** — Added DBSCAN, outlier visualisation (2-D projection), handling strategy matrix, and impact analysis measures.
- **03_Data_Enrichment.md** — Added Import External Data, AI imputation modes (Free Thinking / Guided), clustering (K-Means, DBSCAN, GMM), scaling methods, and dataset versioning.
- **04_Visualization.md** — Added medical plots (Kaplan-Meier, Bland-Altman, ROC), integrated statistics table, and export formats.
- **05_Epidemiology.md** — Removed duplicate sections; consolidated into clean structure with test recommendation, post-hoc tests, and effect size interpretation.
- **06_Data_Insight.md** — Added taxonomy refinement (repair, enrich, concept nodes), versioning, graph visualisation details, and export options.
- **07_Document_Insight.md** — Added document summariser tab, concept merging, citation tracking, and coverage analysis details.
- **08_Reproduction.md** — Added Fast vs Full replay modes, cross-platform path resolution, and TraceDocumenter reporting.
- **09_Clustering.md** — Aligned with Data Enrichment naming; added cross-references and common pitfalls.
- **10_Developer_Guide.md** — Added user management architecture, trace & reproduction system, clustering utilities, RAG quality monitor, and config documentation.
- **00_Researcher_Handbook.md** — Added Knowledge & Literature phase and Reproducibility phase; aligned all phases with navigation order.
- **Tutorials.md** — Added tutorials for clustering, document analysis, and reproducing analysis sessions (9 total).

---

## [2.1.0] - 2026-01-02

### Architecture Improvements

#### RAG Manager Refactoring

- **Mixin Pattern**: Split monolithic `rag_manager.py` (2098 lines → 451 lines)
  - `rag_taxonomy.py` - Taxonomy generation
  - `rag_documents.py` - Document processing
  - `rag_computed_vars.py` - Variable suggestions

#### LLM Reliability Enhancements

- **NEW** `manage/rag_schemas.py` - Pydantic models for type-safe LLM responses
- **NEW** `utils/llm_utils.py` - Robust JSON parsing with:
- Multi-strategy parsing (markdown extraction, bracket balancing)
- Automatic repair (trailing commas, unmatched brackets)
- Schema validation with Pydantic
- Retry mechanism with LLM self-repair

### Utility Extraction

#### Home Page Modularization

- **NEW** `utils/data_analyzer.py` - Consolidated DataAnalyzer class
- **NEW** `utils/export_utils.py` - Excel export functions
- **NEW** `utils/statistics_utils.py` - Normality tests and guidelines

### Performance
- Added `@st.cache_data` for `get_statistics_dataframe()`
- Added `@functools.cache` for `generate_palette()`

### Documentation
- Updated README with architecture diagrams
- **NEW** Developer Guide (`documentation/10_Developer_Guide.md`)
- **NEW** CHANGELOG.md

---

## [2.0.0] - 2025-12-22

### Features
- RAG Quality Monitoring Dashboard
- Document Knowledge Graph
- Taxonomy Generation
- AI-powered column renaming

---

## [1.0.0] - 2025-11-01

### Initial Release
- Data loading and versioning
- Data quality checks
- Visualization suite
- Epidemiology module
