# Documents

The **Documents** page (Knowledge > Documents) enables you to analyse research PDFs using AI — generate structured summaries, chat with documents via retrieval-augmented Q&A, build knowledge graphs from extracted concepts, and check how well your dataset variables are covered in the literature.

---

## Document Selection

Add one or more PDF files in Settings > AI engine > **Document library** (*Add literature (PDF)*), then click
**Initialise / reindex**. Documents are split into chunks, embedded and indexed into your vector database for
retrieval. On the Documents page, choose the documents in the sidebar (*Choose Document(s)*) and click
**Generate Graph**; the tabs described below appear once a graph is generated or loaded (*Load Saved Analysis*).
- Supported format: `.pdf`
- Documents are stored per-user for data isolation.
- Previously uploaded documents can be reused across sessions.
- **Add literature (PDF)** stores each PDF you add in your library, then is empty again: a line under it names
  the documents stored, and the list below shows them. To add several PDFs, add them together, or add the next one
  once the box is empty again: a PDF dropped while the box still shows the one before may not be stored. The copy
  the server held in its memory while you added the PDF is dropped once it is stored.
- **Documents to index** (under *Add literature (PDF)*) lists the PDFs of your library: only the selected ones are
  indexed, at the next **Initialise / reindex**; until then, an engine that runs answers from the index it has.
  Every document is selected until you deselect it. A PDF you add is selected when it is stored, and a line says
  so: deselect it before **Initialise / reindex** if it is not to be indexed. The label of the list counts the
  selection ("2 of 3 in your library"), and the line above the button says how many documents a click indexes.
  With every document deselected, **Initialise / reindex** is greyed, and a line under the list and one above the
  button say to select at least one; with no PDF in your library, the line above the button says to add one. The
  list shows the PDFs of your library's folder, and only these can be indexed: a PDF in a subfolder of it (which
  CohortStudio never writes) is not, even one that bears the name of a selected document. The list decides only
  what is indexed: Document insight sends the PDFs you choose on the Documents page, indexed or not.
- **A document you deselect stays deselected** in your next sessions: the file names of the documents you
  deselected are kept with your preferences, in your workspace on the server (their names only), and a name leaves
  them the next time the list is shown after its document is selected again or removed. With two tabs open, a tab
  that has shown the list keeps its own selection until you reload it, even after you visit other pages:
  **Initialise / reindex** indexes the documents selected in the tab where you click it, and a line under the list
  names any document selected there that you deselected in another tab or session. The tabs share one index in
  each vector database, which one start at a time builds: while a start in another tab or session builds it, the
  Vector database card reads "being built", and a click here is refused until that start ends. An engine that runs
  in another tab answers from no index but the one its own start left: once a start here has rebuilt that index,
  while it rebuilds it, or once it has left it half-way, a search there finds nothing in it and sends nothing of it
  to the chat model (the chat with a document says that the index changed; the AI suggestions of Enrich, the
  renaming suggestions and the Variable map's requests go on without passages of your library, and a line on the
  page says so). That
  engine stops at the next action there, before it is used: its card says why, and **Initialise / reindex** there
  starts it again on the documents selected there. Run the AI engine in one tab at a time.
- **If your preferences cannot be saved or read,** a line under the list says so. If they cannot be saved, look at
  the list in your next session, before **Initialise / reindex**. If they cannot be read, documents you deselected
  before may be selected: check the list before **Initialise / reindex**.
- **Remove a document** (under the list of documents) deletes a PDF from your library, after a confirmation, and
  the document stays removed. The AI engine keeps its current index until it is initialised again.
- **When Initialise / reindex fails,** a red box under its status says why, and what became of an engine that
  ran. A start refused before anything is rebuilt (a key that is missing, an address no longer in CohortStudio's
  list, another start building the index) leaves that engine running as it was. A start that fails later leaves
  no engine running: the AI engine card reads "Not initialised" and the sidebar "AI engine off" until
  **Initialise / reindex** succeeds. Stay on the page until the start ends: opening another page, or using another
  control on this one, stops the start at its next step, and with it an engine that ran (the card then reads "Not
  initialised").

### Choosing the AI provider

Settings > AI engine > **Provider and models** offers local **Ollama** (the default) and four cloud providers, which
need an API key and your explicit confirmation that data may be sent to them: Google Gemini, OpenAI, Mistral AI and
**Anthropic Claude**. Claude answers questions but has no embedding model, so a second choice appears: the
**embedding provider** that indexes your documents. Keep **Ollama** there to index the whole library with your
Ollama service; for a question, only the passages retrieved are then sent to Claude. **Document insight** sends
Claude the text of the document whose graph it extracts, never the file. A server can preselect another provider for
the users who chose none (`CMP_AI_PROVIDER`); a cloud provider preselected this way receives none of your data until you
confirm it, as when you choose it.

Settings > AI engine > **Retrieval** holds *Creativity (temperature)*, which sets how varied the answers are. Claude's
models and most Gemini models decide it by themselves: the slider is then grey, and its value is not used.

For Gemini and Claude, the **Chat model** list is the provider's own once it has been asked: the chat models it lists
for the key in use, CohortStudio's own models first, then the others in the provider's order. The provider is asked
when you type a key and, with the server's key, once you have confirmed that data may be sent to it: the key is sent,
none of your data. Until then, or when the provider gives no list (it may have refused the key, not answered within
ten seconds, or given no list that could be used), the list is CohortStudio's own and a line under it says so; when
the provider gave no list, the line adds that a model in it may be refused. The provider is asked again at your next
action, a minute later at the earliest. When the model selected is not in the list offered, Settings names it under
the list until you choose a model or start the engine, and selects another in its place; a model you chose is
selected again once the provider's list holds it. The model a start would use is named above **Initialise /
reindex**: read it before you start the engine. A model you choose in a list is saved for your next session. When
your saved model is not in the list and the engine starts with the one selected in its place, that one becomes your
saved model: the note under the list says so before the start, and a line under **Initialise / reindex** names the
model it replaced. A start saves no model where you saved none. While Gemini, Claude or your Ollama server has
given no list, a start keeps your saved chat model, and its note stays until the list comes. With Ollama the list
is your server's, or CohortStudio's own while the server gives none, and a model it no longer lists is named in the
same way; one that runs on ollama.com is not selected again by itself: Settings says that it is in the list again,
and you choose it.

Nothing leaves the server with an Ollama on this machine running its own model; an Ollama cloud model (tagged
cloud, or a copy of one) runs on ollama.com, which receives what it is sent, after the same confirmation as a cloud
provider. An Ollama on another machine receives the prompts, the
text of your documents and the column summaries, and the page shows its host:
- **on your network** (a private address, a Docker service name, a .local, .lan or .internal name): no
  confirmation is asked;
- **outside your network** (a public address or name): it may be anywhere, so it needs your confirmation, as a
  cloud provider does;
- an address in **http** crosses the network unencrypted, and the page says so.

An Ollama or a Qdrant server on this machine or on your network is asked straight, never through a proxy named in the
server's environment (`HTTP_PROXY`, `ALL_PROXY`). The requests to a cloud provider follow the administrator's proxy, if
there is one (`HTTPS_PROXY`): they are encrypted, and the proxy learns the provider's address, not what is sent, unless it
is one that opens encrypted connections, which the server must have been set to accept. An Ollama or a Qdrant server
outside your network follows that proxy too: over http, the proxy reads what is sent.

**You choose the Ollama address from the server's list**; you do not type it: on a shared server, a typed address
would let anyone make the server send requests to a machine of its network. The deployment sets the list
(`OLLAMA_BASE_URL`, then `CMP_OLLAMA_ADDRESSES`); an administrator adds and removes addresses for every user under
**Manage Ollama addresses**, below the choice. If your Ollama server is not listed, ask a CohortStudio administrator
to add it. Your choice is kept for your next session; one removed since is named once, and the first address is kept
in its place. An administrator can give an address they add a short name, shown before it in the list, and change or
remove it with **Rename** on its row: it names the service, never a person, and the badge, not the name, says where
the data go. Without sign-in, whoever opens the page is the administrator: run CohortStudio that way only on your own
machine, bound to it (`--server.address=127.0.0.1`). An address is `http` or `https`, written in ASCII (an
international name in its `xn--` form), a host, an optional port and path, with no user name, password or query. A
session with no kept choice starts on the first address. An address you chose that is then removed is replaced by the
first one, and Settings says so; an AI engine started on it stops at its next use.

**What a cloud provider receives about your dataset** (column renaming, the variable map, unit hints, suggested
criteria, the derived variables it finds) is a summary of each column, never a row:
- **every column:** its name and type;
- **numeric columns of more than 10 values:** the 5th, 25th, 50th, 75th and 95th percentiles, rounded to two
  significant digits of the largest (sbp: 100 to 160), never the minimum or the maximum, which can single out one
  participant, and none for a column of fewer than 21 values (its extreme percentiles would be computed from them).
  On visits, one person's rows sit side by side once sorted, so an exact percentile can be that person's value: hence
  the rounding, and a number named as a date (`dob`, `date_of_death`) keeps its name and type only;
- **other columns, and numbers of 10 values or fewer:** their most frequent values with their counts, only values
  shared by at least 5 rows; none for free text, nor for an identifier, a column of more than 30 values most of them
  rare, such as a name, a participant code or a date of birth written on each visit of more than 30 people. Rows are
  counted, not people: a value written on 5 visits of one person is sent, and so is a name in a study of 30 people or
  fewer;
- **date columns, and numbers written as dates (19620115):** the first and the last year.

Your descriptions and criteria, the text of the PDFs you index and your chat messages are sent as you write them; a
passage of a PDF goes with the PDF's name, and a question in Document insight with the names of the PDFs it is about,
never the folder a PDF is in on the server. With Google Gemini, **Document
insight** sends the PDF file itself, under a name the app chooses (never the file's name nor its path, but with the
details the PDF holds, such as its title and author), while its graph is extracted; the app then asks Google to delete
it, also when the extraction fails or Google is still processing the file after five minutes (that PDF is then left
out of the graph). The other providers are sent the text of the first 30 pages that have text of each PDF whose graph
you extract, 35,000 characters at most, whether the PDF is indexed or not. A PDF left out of the graph is named under it, with the reason. A cloud
**embedding provider** of Claude receives the text of the PDFs you index and every search text (your questions,
column names and hints). The **Data sharing** card of Settings lists all of this and names every recipient.

**The confirmation.** The box names the recipients it confirms: with Claude and a cloud embedding provider, both,
together; with a Qdrant server outside your network (below), that server too. A provider confirmed as Claude's
embedding provider is not confirmed to answer on its own, which sends it more (column summaries, descriptions,
criteria): its own box asks again. The confirmation is yours, for this browser tab only: another tab asks again. It
does not replace the approvals of your data-protection framework, and what was already sent stays with each
recipient, under its own terms.

- **Untick it** to withdraw it: every confirmation that names one of these recipients goes, and an engine that
  uses one of them stops at once, so nothing more is sent from this tab. Only your ticking or unticking counts:
  looking at another configuration changes nothing.
- **Withdraw the confirmation and stop**, at the top of the card, does the same whatever provider is selected below;
  the card says which providers the running engine sends data to.
- Your documents stay indexed: tick the box again, then **Initialise / reindex** reuses the index.

The prompts are never sent to a tracing service: at start-up the app switches LangChain's tracing (LangSmith) off,
both its environment variables and LangSmith's own switch, whatever `.env` says. Nor does it follow the variables with
which a provider's own library would send them to another address or write them in the server's log
(`OPENAI_BASE_URL` or `ANTHROPIC_LOG`, say): the server's log names those that were set.

A **Qdrant server** (rather than the embedded Qdrant) stores the text of the indexed passages, each with its PDF's
name (never the folder it is in), and keeps them after the engine stops; it also receives the vector of each search.
Its collection gets a random name, never your account's, and a search sends it the names of the PDFs only. On this
machine or your network it needs no confirmation, as for an Ollama there; **outside your network** (Qdrant Cloud, say)
it needs your confirmation, in the same box as the AI provider, and nothing reaches it before (**Test the connection**
asks it for its list of collections, with the key you typed, or the deployment's key for the deployment's server, and
nothing else; it says what failed in words, a refused key, no answer or a reply that is not Qdrant's, never what the
address answered).

**You choose the Qdrant server from the server's list**, as the Ollama address: **Embedded in your workspace (no
server)** first, then the deployment's server (`CMP_QDRANT_URL`, chosen at first when set), then those an
administrator adds under **Manage Qdrant servers**, in the Vector database card, written with `https://` or `http://`.
If your server is not listed, ask a CohortStudio administrator to add its address as the card writes it: an index you
built there to its end is then found again, and a start reuses it if its documents are still those selected (one that
an earlier version built, or that a start left unfinished, is built again). A server you chose that is then removed is
replaced by the embedded Qdrant, and the card says so; your index stays on that server, nothing more is sent there, and
the card names it with its collection, for that server's administrator to delete. Type the key of a server that asks
for one in **Qdrant API key**, in each session; the deployment's key (`CMP_QDRANT_API_KEY`) goes to the deployment's
server only.

An index that version 2.4.0 or 2.4.1 built on a server is named after your account and gives the folder of each PDF: it
is never reused, the card says so, and the next **Initialise / reindex** rebuilds it, which deletes the old one. A start
of these versions that stopped half-way may have left another collection on a server: where a file of your workspace
still names it, the card does too, and a start that builds your index on that server, without reusing one, deletes it.
These versions could also leave one that no file names. So **if you used a Qdrant server with one of them,** ask whoever
runs it to delete every collection whose name begins with `cmp_`, your account's name and `_chunks_`. The card writes
that beginning for your account where a Qdrant server is chosen, or your workspace knows one (for the account `J.Doe`:
`cmp_j_doe_chunks_`; for `j.smith@example.org`: `cmp_j_smith_example_org_chunks_`; where no one signs in:
`cmp_local_researcher_chunks_`). This version never reuses such a collection, so deleting them loses nothing it needs.

**If you run a Qdrant server that CohortStudio uses,** you can delete every collection named `cmp_`, an account's name,
`_chunks_` and eight characters: it comes from one of these versions, whatever the account, one that was deleted since
included, and this version uses none. Its own are named `cmp_` and 32 characters. An installation that still runs one
of these versions with that server builds an index again, at its next start, when its collection is deleted; two
accounts can share a beginning (`J.Doe` and `j-doe`).

### Choosing the vector database

Settings > AI engine > **Vector database** offers two engines; the app recommends one for your machine and says why
(CPU cores, memory, free disk, size of your library, and whether you chose a Qdrant server):

| Engine | Choose it when |
| --- | --- |
| **LanceDB** (default) | You work on one machine. Nothing to install or run; vectors stay on disk, so memory use stays low even for large libraries. |
| **Qdrant**, embedded | Your library is small to medium (up to about 20 000 chunks) and you prefer Qdrant; every vector is held in memory. |
| **Qdrant**, server | Several people use the app or the library is very large. Choose the server in the list (an administrator adds one under **Manage Qdrant servers**) and type its API key if it asks for one; each user gets their own collection. |

With *Reuse the existing index* on, the index is reused only when it was built, to its end, from the documents
selected as they are now, and still holds as many passages as that build stored: after a document is added,
removed or replaced, **Initialise / reindex** rebuilds it. The index keeps the name of each document, its size and
the time its file was last written, and a document counts as replaced when its size or that time differs. These
are kept with the index's list of documents in your workspace, on the machine that runs CohortStudio: never on a
Qdrant server, and sent nowhere. Another file put in a document's place with the same size and the same time (a
copy made outside CohortStudio that keeps the time of the file it replaces; a PDF you add on the page always gets a
new time) is not told from the one before: turn off *Reuse the existing index* to rebuild then.

The line above the button says which a click does: "reuses the index of ..." or "indexes ...". It reads your
workspace alone and asks no server, so "reuses" ends with "(built again if it is gone or has changed by then)": the
start itself looks at the index, and builds it again if it is gone or holds another number of passages than your
workspace records. It compares that number alone, and reads no passage.

A start that fails or is cut short while it rebuilds the index leaves it unfinished: the card reads "Index:
unfinished", no start reuses the index, and the next **Initialise / reindex** builds it again from the documents
selected. On a Qdrant server, the passages that start stored stay there until a start with that server rebuilds the
index, or until whoever runs the server deletes the collection; the card says so. A start deletes the earlier
collection before it makes the new one: when it cannot, it fails, and the next start with that server tries again.

Changing the engine or the embedding model needs a new index too: turn off *Reuse the existing index* and click
**Initialise / reindex**. The card shows what the current index holds (chunks, documents, embedding model, date).

---

## Document Summariser

Generate structured summaries from each uploaded paper.

### Extracted Fields

| Field | Description |
| --- | --- |
| **Objective** | The paper's stated research goal or hypothesis. |
| **Methods** | Study design, population, and analytical methods used. |
| **Key Findings** | Main results, effect sizes, and statistical significance. |
| **Clinical Significance** | Clinical or scientific implications of the paper. |
| **Top Concepts** | The three to five most important concepts of the paper. |

Summaries are generated with the knowledge graph (**Generate Graph**), with the inferred title and study type, and
displayed in the *Document Summary* tab for quick review.

---

## Knowledge Graph from Documents

Build an interactive knowledge graph from concepts extracted across all uploaded PDFs.

### How It Works

1. **Entity Extraction** — The LLM identifies clinical concepts, variables, and relationships from each document.
2. **Concept Merging** — Similar concepts (e.g. "Heart Failure" and "Heart Failure (HF)") are unified into single nodes with aggregated citations.
3. **Graph Construction** — Nodes represent concepts; edges represent co-occurrence or semantic relationships.
4. **Citation Tracking** — Each node includes page-level citations from all documents where it appears.

### Features

- **Filter by Document** — Show/hide concepts from specific papers.
- **Node Details** — Select a node in the graph (or in the entity list) to view its definition, citations, and connected concepts; toggle *Focus* to show only its neighbourhood.
- **Interactive Layout** — Hierarchical layout rendered by the configured graph engine (offline Plotly by default; yFiles optional). Entities mentioned only inside a relation appear as flagged *Inferred* nodes.

---

## Chat with Documents

Ask questions about the uploaded documents using retrieval-augmented Q&A.

### How It Works

1. Relevant document chunks are retrieved from the vector store based on your question, from the visible documents only.
2. The LLM generates an answer grounded in the retrieved context; when the answer is not in the documents, it says so.
3. Each retrieved chunk is labelled with its source file, so the answer can name it; page numbers are not added to chat answers. For page-level citations, use the node details of the Knowledge Graph tab.
4. If the search of your documents fails (the embedding provider or the vector database does not answer), the answer reads "This question could not be answered. Ask it again; if it fails again, ask a CohortStudio administrator: the server's log names the error." The error's own text stays out of the chat (with LanceDB it holds the server's paths). The server's log is, under Docker, what `docker compose logs cohortstudio` shows; started with `streamlit run`, the terminal where it runs. If the chat model answers with an error (a refused key, a spent quota, a time-out), the chat shows that error in its provider's words (in CohortStudio's own for an Ollama server that cannot be reached or does not answer in time), without API keys.

### Use Cases

- *"What biomarkers are associated with insulin resistance in these papers?"*
- *"Which studies used a cohort design?"*
- *"Summarise the findings about HDL cholesterol across all documents."*

---

## Dataset Coverage Analysis

Check how well your dataset's variables are represented in the uploaded literature.

### Output

| Column | Coverage | Source |
| --- | --- | --- |
| `hdl_cholesterol` | Covered | Paper A (p. 3), Paper B (p. 7) |
| `homa_ir` | Covered | Paper A (p. 5) |
| `patient_id` | Not covered | — |

This helps identify:

- **Well-supported variables** — backed by literature.
- **Gaps** — variables in your dataset not discussed in any uploaded paper.
- **Opportunities** — concepts in the literature not yet captured in your dataset.

---

## Practical Guidance
- Add and index all relevant papers **before** generating the taxonomy on the Variable map page (Knowledge > Variable map) — the RAG system uses them for better variable classification.
- Use the **Chat** feature for quick literature queries instead of manually searching PDFs.
- Indexed documents also ground the **AI Variable Suggestions** of Data > Enrich: a formula taken from one of them is marked *Document*, with its file and pages.
- The **Coverage Analysis** is especially useful when preparing study protocols or grant applications.
