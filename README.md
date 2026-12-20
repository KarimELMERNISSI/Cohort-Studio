<h1 align="center">
  <a href="https://karimelmernissi.github.io/Cohort-Studio/"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/KarimELMERNISSI/Cohort-Studio/main/assets/brand/wordmark_dark.png">
    <img src="assets/brand/wordmark_light.png" alt="CohortStudio" width="380">
  </picture></a>
</h1>

<h3 align="center">Clinical cohort data, from raw file to reproducible evidence.</h3>

<p align="center">
  An open-source, local-first application for observational cohort studies.
</p>

<p align="center">
  <a href="#at-a-glance">Features</a> •
  <a href="#describe-and-visualise-the-data">Plots</a> •
  <a href="#installation--quick-start">Quickstart</a> •
  <a href="documentation/14_Full_Tutorial.md">Tutorial</a> •
  <a href="#complete-documentation-index">Documentation</a> •
  <a href="https://karimelmernissi.github.io/Cohort-Studio/">Website</a>
</p>

<p align="center">
  <img src="docs/assets/shots/tour.webp" width="100%" alt="CohortStudio on the tutorial cohort, in nine steps: the workflow of the Start page; the data quality score; the analysis population with its participant flow; descriptive statistics; a box plot with p-values between groups; the diagnostics of a multiple imputation; survival curves pooled across 10 imputed datasets; a Cox model pooled with Rubin's rules; the Word study dossier.">
</p>

<div align="center">

[![CI](https://github.com/KarimELMERNISSI/Cohort-Studio/actions/workflows/ci.yml/badge.svg)](https://github.com/KarimELMERNISSI/Cohort-Studio/actions/workflows/ci.yml)
[![Python 3.14+](https://img.shields.io/badge/python-3.14%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![DuckDB Version](https://img.shields.io/badge/DuckDB-1.5%2B-fff?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-0ea5e9.svg)](https://karimelmernissi.github.io/Cohort-Studio/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23436094-blue.svg)](https://doi.org/10.5281/zenodo.23436094)

</div>

---

## Executive Overview

**CohortStudio** is built for clinical researchers, biostatisticians and health data scientists who work with observational cohorts, registry databases and clinical trial datasets.

Cohort analyses are often spread across ad-hoc Python or R scripts, unversioned spreadsheets and tools that do not record how the data were changed. CohortStudio brings the steps together in one local-first application built on **Python 3.14+** and **Streamlit 1.65+**: every change of the data is recorded in a replayable trace, every analysis runs on the same declared population, and every result states the data, the population and the N it was computed on.

<p align="center">
  <img src="assets/readme/workflow.webp" width="100%" alt="The workflow map of the Start page: load data, validate, explore and analyse, report and reproduce, with the optional paths to enrich the cohort, learn from your documents and map your variables; ticks mark the steps done on the tutorial cohort.">
</p>

The Start page draws this workflow: three core steps from a raw file to results, and optional paths that branch off when they help. A tick marks each step done on the current data, and a step to run again after the data changed is flagged.

### Core Architecture Pillars

1. **Plain files and per-user workspaces**: each saved version is a complete Parquet file (`name_v1`, `name_v2`, …) written with pyarrow, with a lineage file next to it; DuckDB holds the user accounts, and the cache of dataset statistics is Parquet files in each workspace. Every account works in its own workspace.
2. **Statistics** (`biostats`, in the data and statistics engine): Welch-first group comparisons with effect sizes and confidence intervals ($\text{Hedges' } g$, rank-biserial $r$, $\eta^2$, $\omega^2$), ANCOVA (one outcome, several covariates) with a test of parallel slopes, 2x2 measures with the Haldane-Anscombe correction, Little's MCAR test, diagnostic accuracy (ROC, PPV, NPV, likelihood ratios), survival and regression models, and multiple imputation. Normality and variance checks are diagnostics, never gates.
3. **Data quality**: a score across completeness, uniqueness, consistency, uniformity, the share of values not flagged as outliers (IQR, z-score, quantiles, Isolation Forest, local outlier factor, DBSCAN) and the plausibility rules you declare (domain validity).
4. **Optional AI assistant** (the `ai` group): connectors for local Ollama (the default), Google Gemini, OpenAI, Mistral and Anthropic Claude, for questions on your documents, column-name suggestions, and new variables proposed from the columns of your dataset (standard indices and scores, each with its source and a formula checked against your columns). Cloud providers, an Ollama cloud model, and an Ollama or a Qdrant server outside your network need an explicit confirmation in each browser tab; the suggestions come from the language model and are not checked against a terminology.
5. **Analysis Population, Recorded Lineage & Checked Replay**: Inclusion and exclusion criteria are filters you tick in the sidebar; every page analyses the same population, every result says which population and data it was computed on, and a result computed on other data is not shown as current. Every change of the data goes through one write path and is one step of a hash-chained (tamper-evident) JSON trace that records what it did to the table. The headless engine (`run_trace`) replays the trace, checks every step against the fingerprint recorded for it, and says when the replayed table is exactly the analysed one; a multiple imputation is re-run and its imputed cells are checked; the few steps it cannot recompute (the single imputation adopted from the former multiple-imputation panel) are listed. A Microsoft Word (`.docx`) report documents the trace, and a Word **study dossier** gathers the provenance, the participant flow (STROBE item 13), the data handling, the missing data (with the multiple-imputation items of Sterne et al. 2009) and the results you add to it. Neither is an electronically signed record, and neither certifies compliance with a reporting guideline.

---

## At a Glance

| Area                     | What CohortStudio does                                                                                      |
| :----------------------- | :---------------------------------------------------------------------------------------------------------- |
| **Storage**              | Parquet versions (`name_v1`, `name_v2`, …) with a lineage file, in a workspace per user                      |
| **Analysis population**  | Inclusion, plausibility and outlier criteria ticked in the sidebar; participant flow (STROBE item 13)        |
| **Statistics**           | Welch-first comparisons with effect sizes, 2x2 measures, survival and regression, diagnostic accuracy, agreement |
| **Missing data**         | Little's MCAR test; declared derived variables (a BMI from the weight and the height) checked against the data, filled exactly and recomputed from their imputed inputs; single imputation for exploration or multiple imputation pooled with Rubin's rules |
| **Outliers**             | IQR, z-score, quantiles, Isolation Forest, local outlier factor, DBSCAN                                      |
| **Plausibility rules**   | Bounds and expressions declared in the study configuration, flagging implausible values                     |
| **Reproducibility**      | Hash-chained trace (tamper-evident, not signed), a replay that checks every step, Word report and study dossier |
| **AI (optional)**        | Local Ollama by default; Gemini, OpenAI, Mistral and Claude, an Ollama cloud model, and an Ollama or Qdrant server outside your network, after an explicit confirmation in each browser tab |
| **Knowledge graphs**     | Offline Plotly/NetworkX engine by default, or a static Graphviz one; the proprietary yFiles engine is optional |
| **Deployment**           | Local (uv or pip), Docker or Docker Compose; offline with the default graph engine and a local LLM          |
| **Configuration**        | One settings object, read from the environment and `.env` and checked at start-up; a wrong setting stops it, named without its value |
| **Licence**              | Apache 2.0                                                                                                  |

---

## Describe and Visualise the Data

**Explore > Statistics & correlations** sorts the columns by type and describes them on the analysis population, optionally by group: fill rate, quartiles and normality tests for the quantitative variables, the most frequent values for the qualitative ones, and the correlations between them as a matrix or a network. Every table downloads to Excel.

<p align="center">
  <img src="assets/readme/describe.webp" width="100%" alt="Explore, Statistics and correlations, on the tutorial cohort in three steps: the columns sorted by type; the descriptive statistics of the quantitative variables with fill rates and normality tests; the correlation matrix.">
</p>

**Explore > Visualize** draws 14 plot types in four families: distributions (histogram, box, violin), categorical charts (bar, pie, sunburst, icicle, treemap), time series, and relationships (scatter, correlation matrix, clustermap, Sankey, ROC curve). Box and violin plots can mark the pairwise differences between groups with their p-values (Welch t or Mann-Whitney, with a Bonferroni or Benjamini-Hochberg correction), and the clustermap can tag each variable by its p-value between groups of samples, adjusted over the variables unless you choose otherwise. A line plot of means can draw the confidence interval of each period's mean. Each figure takes a theme and a palette, colour-blind-safe ones included; it downloads as an SVG image from the chart's toolbar, as an interactive HTML file that opens offline, or with the rows behind it (CSV or Excel). These figures come from the tutorial cohort:

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/readme/plots/box.webp" alt="Box plots of left ventricular ejection fraction for NYHA classes II, III and IV, with brackets giving the Bonferroni-adjusted p-value of each pair."><br><sub><b>Box plot</b> with Bonferroni-adjusted p-values between NYHA classes</sub></td>
    <td width="50%" align="center"><img src="assets/readme/plots/clustermap.webp" alt="Clustermap of 12 standardised variables over the patients of the analysis population, clustered both ways, with a colour bar for the NYHA class and a strip marking the variables whose Kruskal-Wallis p-value is below 0.05."><br><sub><b>Clustermap</b>: z-scores clustered both ways, NYHA class on top, each variable tagged by its Kruskal-Wallis p-value</sub></td>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="assets/readme/plots/violin.webp" alt="Violin plots of HbA1c and potassium for patients with and without diabetes, each with the p-value of the difference."><br><sub><b>Violin plots</b> of HbA1c and potassium by diabetes, seaborn theme</sub></td>
    <td width="50%" align="center"><img src="assets/readme/plots/correlation.webp" alt="Spearman correlation matrix of 13 variables, clustered, with dendrograms: the blood pressures, the two LVEF readings and weight with height form blocks."><br><sub><b>Correlation matrix</b> (Spearman), clustered, with dendrograms</sub></td>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="assets/readme/plots/scatter.webp" alt="Systolic blood pressure at 6 months against baseline, one colour and one regression line per arm, with box plots of each variable in the margins."><br><sub><b>Scatter plot</b> with a regression line per arm and box plots in the margins, ggplot2 theme</sub></td>
    <td width="50%" align="center"><img src="assets/readme/plots/sunburst.webp" alt="Sunburst of the patients by arm, then NYHA class, then smoking status."><br><sub><b>Sunburst</b> of arm, NYHA class and smoking status</sub></td>
  </tr>
</table>

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/KarimELMERNISSI/Cohort-Studio/main/assets/readme/architecture-dark.svg">
    <img src="assets/readme/architecture.svg" width="100%" alt="The architecture of CohortStudio in layers, from top to bottom: the interface (app_pages and ui), the only layer that needs Streamlit; the services (manage and graph), with four connector families (identity provider, AI provider, vector database, graph engine); the data work (ingest, enrich, explore and monitor); the data and statistics engine (core, biostats and prompts), with its catalogues; and utils. Imports go down only. The browser enters through the interface; the command line and scripts enter at the services. The services store one workspace per user (Parquet versions with lineage files, hash-chained traces, the study definition, documents and their vector index) and the accounts in DuckDB. Cloud AI providers, an Ollama outside your network or running a cloud model, a Qdrant server outside your network, and the yFiles engine reach outside your network: the AI providers and the Qdrant server only after a confirmation in each browser tab; yFiles once installed and chosen.">
  </picture>
</p>

<p align="center">
  <b>Overview</b>, this section
  &ensp;›&ensp;<a href="documentation/10_Developer_Guide.md#the-layers">Layers &amp; packages</a>
  &ensp;›&ensp;<a href="https://karimelmernissi.github.io/Cohort-Studio/architecture/#/architecture/bricks">Bricks</a>
  &ensp;›&ensp;<a href="https://karimelmernissi.github.io/Cohort-Studio/architecture/#/architecture/modules">Modules</a>
  <br><sub>From this overview to the developer guide's layers, then to the bricks and modules of the
  <a href="https://karimelmernissi.github.io/Cohort-Studio/architecture/">architecture explorer</a>.</sub>
</p>

**Layers.** Each package sits on a layer, and imports only go down; every layer may use `utils` (settings, logging,
optional groups, paths). [`test_layering.py`](tests/test_layering.py) places every module on its layer and checks, on
each push, that:

- no two modules import each other, directly or through others;
- nothing below the interface reaches Streamlit, by any chain of imports, so the engine, the data work and the
  services run without it (a graph engine draws through Streamlit inside its drawing methods only);
- `biostats` imports no other package of the application, so the statistics can be used and tested on their own;
- the libraries of the AI providers are imported in one package only.

No exception is left to these rules. Only `utils.settings` reads the environment, apart from three modules the test
lists with their reasons; that list can only shrink.

**Two ways in.** The browser reaches the pages, the only code built on Streamlit. The command line
(`manage_users.py`, for the accounts) and a script that replays a trace (`run_trace`) enter at the services, below
the interface.

**One writer.** A page never changes the data itself: it asks `AppState`, which applies the change and records it as
one step of the trace. The services write each saved version as a Parquet file with its lineage file, and the replay
recomputes the steps and compares each with the fingerprint recorded for it.

**Connectors.** Four families share one shape ([`core/registry.py`](core/registry.py)): the identity providers
(local accounts, a Better Auth service, or no sign-in), the AI providers (Ollama, Gemini, OpenAI, Mistral, Claude),
the vector databases (LanceDB, Qdrant) and the graph engines (Plotly, Graphviz, yFiles). Each implementation is a
class that says whether it can run here, and why not, and is loaded only when used. The identity provider is the
server's choice; for the others, the session's choice comes first, then the user's saved choice, the server's
setting and the family's order. Settings says why a connector is used and lists those that cannot run here, with the
group to install. One contract test per family checks the same rules for each. A new graph engine is one module and
one registration; a new vector database, AI provider or identity provider also needs its declaration in its family
(the developer guide's recipe says what).

**What leaves your network.** In the scheme, an arrow marks it. A cloud AI provider, an Ollama outside your network
or running a cloud model on ollama.com, and a Qdrant server outside your network are each used only after a
confirmation, in each browser tab, that names it and what it receives. The yFiles engine, once installed and chosen
by a user or by the server's setting, has its code loaded by the browser from yworks.com. A service on your network
(an Ollama, a Qdrant server) receives what it is sent with no confirmation, and so does Better Auth, at whatever
address `CMP_BETTER_AUTH_URL` names: list only services you trust. The
[architecture explorer](https://karimelmernissi.github.io/Cohort-Studio/architecture/#/connectors) draws each
connector where it runs, with what it receives, the optional group it needs and its place in the automatic order.

**Settings and catalogues.** Every setting the application reads is a field of one object
([`utils/settings.py`](utils/settings.py)), read from the environment and `.env` and checked at start-up. Each kind
of trace step is declared once ([`core/steps.py`](core/steps.py)), with its label, whether it changes the data and how
the replay handles it; so are the kinds of criterion ([`core/criteria.py`](core/criteria.py)), of stored analysis
([`biostats/plan.py`](biostats/plan.py)), of check ([`core/verification.py`](core/verification.py)) and of date
format ([`ingest/dates.py`](ingest/dates.py)).

**Storage.** What a user makes is kept in their own workspace, under `<DATA_ROOT>/users/<username>/`: the versions
of their datasets, their traces, the study definition and its revisions, their documents and the vector index built
from them (an index on a Qdrant server is kept on that server), the cache of their dataset statistics (Parquet
files), and their choices in Settings (`preferences.json`: no key or password; the file names of the documents they
deselected). DuckDB holds the accounts.

The scheme is drawn by [`dev_scripts/make_architecture_diagram.py`](dev_scripts/make_architecture_diagram.py); a
test fails when it no longer names every package of the layer table, or when its files are not what the script
builds. The architecture explorer is built from the code by
[`build_explorer.py`](dev_scripts/architecture_explorer/build_explorer.py) and published with the website once CI
has passed on `main`; [`test_architecture_explorer.py`](tests/test_architecture_explorer.py) fails when a module
belongs to no brick, or when its words name a file, module, class or setting the code no longer holds.

---

## Module Breakdown

### 1. Data Import & Persistence

- CSV, TSV and text files, Excel workbooks (`.xlsx`, `.xls`, `.xlsm`) and Parquet; automatic encoding detection (UTF-8, Latin-1, CP1252) and delimiter detection (comma, semicolon, tab, pipe), with a parse report.
- Each saved version is a complete Parquet file (`dataset_v1`, `dataset_v2`, …) written with pyarrow, with a lineage file (fingerprint, parent trace, population) that is checked when the version is loaded.
- DuckDB holds the user accounts; the cache of dataset statistics is Parquet files in each workspace.
- Per-user workspaces: every account has its own workspace under `<DATA_ROOT>/users/<username>/` (datasets, traces, uploads, taxonomies, knowledge graphs, document library, vector store); path inputs are confined to that workspace. Accounts are managed by a role-based IAM module with bcrypt hashing and login lockout.

### 2. Clinical Biostatistics & Epidemiological Testing

- **Normality Diagnostics**: Shapiro-Wilk and D'Agostino-Pearson tests, reported next to the results; they do not decide the test on their own.
- **Two-Group & Multi-Group Inference**: Welch's t-test by default (Student's t optional), Mann-Whitney U with the Hodges-Lehmann shift, Welch ANOVA (default) and one-way ANOVA, Kruskal-Wallis; pairwise comparisons report every pair with raw and adjusted p-values (Games-Howell, Tukey HSD, Dunn with Holm). Effect sizes with confidence intervals: Hedges' g (noncentral t), rank-biserial r, eta and omega squared, bias-corrected Cramer's V. Assumption checks are diagnostics, never gates.
- **2x2 Contingency & Epidemiology**: the measures the study design supports, once it is said ("How did the participants enter the study?"): the Odds Ratio (OR) for every sampling; Risk or Prevalence Ratios (RR, PR) and Differences for cohorts, trials and cross-sectional samples; the number needed to treat for a trial. Haldane-Anscombe zero-cell correction, Wald & logit confidence intervals, and rare-outcome guidance ($OR \approx RR$).
- **Effect Sizes**: Cohen's $d$, Hedges' $g$ (small-sample bias correction), Eta-squared ($\eta^2$), Partial $\eta^2$, and Omega-squared ($\omega^2$).
- **Missingness Diagnostics**: Little's MCAR test on EM estimates of the mean and covariance (Little 1988) and a full-family scan of missingness-versus-observed dependencies, with p-values adjusted over the whole family (Benjamini-Hochberg by default).
- **ANCOVA**: Treatment comparisons of one outcome adjusted for continuous baseline covariates, with a test of homogeneity of regression slopes.
- **Survival & regression**: Kaplan-Meier curves with pointwise Greenwood intervals, log-rank test, Cox proportional hazards (Efron ties, Grambsch-Therneau check with the optional `survival` extra), logistic regression (odds ratios, DeLong AUC) and Poisson / negative-binomial regression with person-time offsets.
- **Diagnostic accuracy & agreement**: ROC curve and AUC (DeLong), sensitivity, specificity, predictive values and likelihood ratios at a cut-off fixed beforehand or found on the data, for a test that rises or falls with the condition; Bland-Altman limits of agreement and intraclass correlations; Cohen's kappa, weighted for ordered grades.
- **Paired, rates & stratified**: paired t and Wilcoxon signed-rank, one-sample tests, exact McNemar, a share against a reference (exact binomial), Mantel-Haenszel odds ratios, and risk or prevalence ratios and differences (Sato's variance) where the study design supports them, each beside its own test that the strata are alike (Woolf, Breslow-Day), and a calculator for incidence rates with exact Poisson intervals, rate ratios with the exact conditional interval (as R's `poisson.test`) and standardised mortality ratios.
- On both tabs one analysis is open at a time, nothing is preselected, a plan says what Run will do, and each result reads the estimate and its interval first and stays with what it was computed on.
- **Multiple imputation (for inference)**: chained equations like R `mice` (predictive mean matching, Bayesian normal regression, logistic and polytomous regression with augmentation, random-forest donors), m independent chains with diagnostics (traces, R-hat, observed against imputed values), fitted on the analysis population. The Survival & regression and Analyze pages pool their analyses over the imputed datasets with Rubin's rules (Barnard-Rubin degrees of freedom, D1/D2 tests of several parameters, log, logit and cloglog scales; three groups or more compared as Welch's ANOVA does, without assuming equal variances) and show the complete-case analysis next to them; an analysis without a pooling rule says why. Pooling matches R `mice` 3.19 and `mitml` 0.4.5 on reference datasets. The imputation is saved with a version, exported for R (`mice` long) and Stata (`flong`), replayed and checked, and comes with a methods paragraph (Sterne et al. 2009).
- **Diagnostic Test Accuracy**: Sensitivity, Specificity, Positive/Negative Predictive Values (PPV/NPV), Diagnostic Odds Ratio, Youden's Index, Likelihood Ratios (LR+, LR-), and ROC AUC.
- **Multiple Testing Corrections**: Holm (the default) and Bonferroni for the family-wise error rate, Benjamini-Hochberg for the false discovery rate.

### 3. Data Quality & Plausibility Profiling

- **Completeness Index**: Total non-missing data ratio with variable-level missingness ranking.
- **Uniqueness Index**: Detection of exact duplicate rows.
- **Outlier-free values**: the share of numeric values not flagged as outliers, by a univariate (IQR, Z-Score, Quantiles) or a multivariate (Isolation Forest, Local Outlier Factor, DBSCAN) method. A flag is a prompt to check a value, not an error.
- **Consistency & Uniformity**: Identification of mis-typed numerical/date strings, trailing whitespace, and capitalization inconsistencies.
- **Plausibility Rules**: Rules that flag implausible values, declared as bounds or expressions (`mask_families` in the study configuration, built on Validate or loaded from a JSON file).

### 4. Advanced Data Enrichment

- **Variables by formula**: A formula editor on the column names (`weight_kg / (height_cm / 100) ** 2`) offers the matching columns as you type, checks the formula, and previews the new variable with its statistics on the analysis population, and the values far outside the others, before it is added. Formulas run in a whitelisted expression language, in a worker process stopped past 30 seconds or 2,048 MB, and a replay recomputes them from the trace.
- **Declared derived variables** (optional): the variables your data compute from others in the same row (a BMI from the weight and the height, a total from its items, a unit conversion), typed or found by the AI engine in one request for the whole dataset. Each definition is checked against the rows where it and its variables are recorded before it is added, fills the missing values its inputs give exactly, is kept out of the imputation model and is recomputed from the imputed inputs (single and multiple imputation); the trace and the dossier record the definitions used.
- **Imputation, in order**: values that other variables determine are imputed first by an exact formula (targeted imputation, typed or suggested by the AI engine; marked exact, they count as observed, without the single-imputation warning), which leaves the statistical imputation fewer cells to estimate; then global single imputation for exploration (mean/median, KNN, chained equations via IterativeImputer, tree-based missForest with LightGBM) or multiple imputation for inference. Single imputation does not propagate the imputation uncertainty, so standard errors and p-values computed on singly-imputed data are too small: the filled cells are remembered (also in saved versions and replays), and every result that uses them says so. Use multiple imputation for inference.
- **Dimensionality Reduction**: t-SNE; Principal Component Analysis (PCA), Factor Analysis of Mixed Data (FAMD) and UMAP with the optional `ml` group.
- **Transformations**: one-hot, label and ordinal encoding; min-max normalisation, z-score standardisation and log(x+1); row-wise statistics across columns (mean, median, sum, minimum, maximum, standard deviation).
- **Population Clustering**: K-Means, DBSCAN and Gaussian mixture models; an elbow and silhouette chart helps choose the number of clusters.

### 5. AI Assistant (optional `ai` group)

- **Provider-Agnostic Interface**: Connectors for local Ollama (the default: prompts and documents stay on your network, except with an Ollama cloud model, which runs on ollama.com and asks for the same confirmation as a cloud provider), Google Gemini, OpenAI, Mistral and Anthropic Claude, with the model chosen in Settings (Claude answers; local Ollama or another provider embeds the documents). Cloud providers are used only after an explicit confirmation in Settings > AI engine, in each browser tab. The server's default is set by `CMP_AI_PROVIDER` (local Ollama unless set), and Settings offers only the providers that can run here.
- **Column-Name Suggestions**: The language model suggests clearer, standardised names for raw columns. The suggestions are not checked against a terminology: UMLS, LOINC and SNOMED CT are not loaded.
- **Variable Suggestions**: From the columns of your dataset, the variable map and your indexed documents, the engine proposes new variables (BMI, eGFR, clinical scores), for a concept you name or by scanning the dataset. Each formula is checked against your columns and shown with its source (a document and its pages, or the model's knowledge); for a missing input, it can look for a proxy or an alternative formula. A suggestion goes to the formula editor, where you preview it before anything is added.
- **Document Intelligence**: Vectorized retrieval over uploaded clinical protocols, biomedical research PDFs, and study documentation, indexed in LanceDB or Qdrant, in your workspace or on a Qdrant server (a server outside your network needs the same confirmation as a cloud provider). What is sent anywhere names each passage by its PDF, never by its folder on the server.
- **Knowledge Graphs**: Automated variable relationship induction into interactive knowledge graphs, rendered through a library-agnostic connector (`graph/`): the offline Plotly/NetworkX engine by default, a static Graphviz engine, and the proprietary yFiles engine as an opt-in extra (`uv sync --extra graph-yfiles`, `CMP_GRAPH_RENDERER=yfiles`; the browser loads its runtime from yworks.com, and yWorks states that it reports anonymised usage data).

Asked for *BSA* on the tutorial cohort, with a review of the body-surface-area formulae indexed (Redlarski et al., *Sci Rep* 2016), the engine proposes formulas mapped onto the height and weight columns, each citing the review. **Apply to Editor** puts one in the formula editor, which computes and previews it before anything is added:

<p align="center">
  <img src="docs/assets/shots/ai-variables.webp" width="100%" alt="Data, Enrich on the tutorial cohort, in three screens: the AI engine asked for the formulas of body surface area (BSA); a suggestion, the Du Bois formula mapped onto the height and weight columns, with the review it comes from; its preview, with statistics on 1,206 rows and five values, computed from entry errors, flagged as far from the others.">
</p>

### 6. Pipeline Reproducibility & Audit Trail

- **Trace Engine**: Logs timestamped steps with function names, serialized parameters, and output snapshot paths.
- **Pipeline Replay**: Replays the recorded steps (enrichment joins, derived variables, targeted formula imputation, single imputation fitted on the recorded population, date conversion, outlier clipping, kept population) headless (`run_trace`) or from the Versions & traces page, checks each step against its recorded fingerprint, re-runs a multiple imputation and checks that it finds the same imputed cells, and lists every step it could not recompute (the single imputation adopted from the former multiple-imputation panel).
- **Analysis Population**: Inclusion, plausibility and outlier criteria are ticked or unticked in the sidebar and filter every analysis without deleting rows; Validate shows the participant flow (rows in, excluded and out per family, per-criterion counts and reasons). Imputation on Enrich is fitted on the population rows only.
- **Integrity**: Trace steps are chained by SHA-256 hashes (tamper-evident, not signed); saved versions carry a lineage file (fingerprint, parent trace, population) checked when they are loaded.
- **Replay Modes**: Fast replay loads the snapshot recorded with each step; Full replay recomputes every step from the source file. Paths are resolved inside the user's workspace, on Windows and Linux.
- **Trace download**: Reproduce > Versions & traces downloads a trace as recorded (JSON), so that its chain can be checked elsewhere.
- **Word Trace Report**: Export a Microsoft Word (`.docx`) report of the recorded steps and their parameters (not an electronically signed record).
- **Participant flow (STROBE item 13)**: a diagram from the records read in the file, through the rows removed by recorded steps and each family of criteria (with the criteria behind each exclusion), to the analysis population and the N of each analysis; click a box for its criteria and their definitions (Validate > Analysis population, Reproduce > Study dossier).
- **Study dossier**: add any result to the dossier with the button under it; Reproduce > Study dossier downloads a Word document with the provenance, the participant flow, the data handling, the missing data and multiple imputation, the results with what they were computed on, and the references. Results computed on other data or another population are left out, or kept and marked.

### 7. Interactive Clinical Visualisation & Figure Export

- **Clinical Plots** (Explore > Visualize): distributions (histogram, box, violin), categorical charts (bar, pie, sunburst, icicle, treemap), time series, scatter plots, correlation matrices, clustermaps, Sankey diagrams and ROC curves. Bland-Altman plots and diagnostic cut-offs are on Analyze > Hypothesis tests & epidemiology > Diagnostic accuracy & agreement.
- **Brackets between groups** (optional): on Analyze, the box plot of the detailed view marks the pairs that the result shown above it gives under 0.05 (its test for two groups, its pairwise table for three or more); on Explore > Visualize, pairwise Welch t-tests or Mann-Whitney U tests from the statistics engine, with the correction you choose (Bonferroni or Benjamini-Hochberg; none unless you choose one).
- **Figure Export**: SVG from the camera icon of each figure, a self-contained interactive HTML file (Plotly.js embedded, so it opens offline) and the Plotly JSON specification (`.json`).
- **Underlying Analytical Data Extraction**: One-click download of the exact plotted subset as raw tabular CSV (`.csv`) or Microsoft Excel (`.xlsx`) datasets.

### 8. Pluggable Modular IAM Architecture

- **Provider Contract**: `BaseIAMProvider` (`manage/iam/base.py`) defines sign-in, account creation, session checks and roles. The application uses two roles, administrator and researcher.
- **Default Provider**: local accounts in DuckDB with bcrypt hashing and login lockout (`LocalDuckDBIAMProvider`); the first administrator comes from `.env` or from a one-time setup token.
- **Other Providers**: a Better Auth adapter (password sign-in and session checks over HTTP, to the Better Auth service at the address `CMP_BETTER_AUTH_URL` names), and a mode without sign-in for a researcher's own machine (`CMP_IAM_PROVIDER=disabled`: every visitor is one administrator, with one workspace).
- **Choice**: the server's setting `CMP_IAM_PROVIDER` (`local`, `better_auth` or `disabled`); any other value stops start-up instead of falling back to local accounts. Admin > Users manages the accounts of the provider in use.

---

## Installation & Quick Start

### Option A: Using `uv` (Recommended)

[`uv`](https://github.com/astral-sh/uv) provides rapid, deterministic dependency resolution on Python 3.14+:

```bash
# Clone the repository
git clone https://github.com/KarimELMERNISSI/Cohort-Studio.git
cd Cohort-Studio

# Sync the virtual environment: the core application (statistics, data pipeline, analysis pages)
uv sync
# ...plus the optional groups you use, or all of them:
#   ai        LLM connectors, document library and chat, vector databases (LanceDB, Qdrant)
#   ml        MissForest imputation (LightGBM), UMAP, FAMD
#   survival  proportional-hazards test and concordance of the Cox model (lifelines)
uv sync --extra all

# Run the application
uv run streamlit run main.py
```

Without an optional group the application still runs: the methods that need it are not offered, and the page says
which group to install.

### Option B: Standard Python Virtual Environment

```bash
# Clone the repository
git clone https://github.com/KarimELMERNISSI/Cohort-Studio.git
cd Cohort-Studio

# Create and activate Python 3.14+ virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies (requirements.txt holds every optional group except the proprietary
# graph-yfiles engine, which is in requirements-yfiles.txt)
pip install -r requirements.txt

# Run the application
streamlit run main.py
```

`requirements.txt` and `requirements-yfiles.txt` are exported from `uv.lock`, so pip installs the same versions as
uv; a workflow exports them again whenever `uv.lock` changes on `main`.

With conda instead of a virtual environment, `environments/environment.yml` installs Python 3.14 from conda-forge
and then `requirements.txt`, so the packages are the same:

```bash
conda env create -f environments/environment.yml
conda activate cohortstudio
streamlit run main.py
```

Run it from your copy of the repository: conda reads `requirements.txt` next to the `environments` folder. After an
update, create the environment again (`conda env remove -n cohortstudio` first): `conda env update` keeps the pip
packages that the lock no longer lists.

On macOS the full install needs Apple silicon, with pip as with conda: some locked packages (LanceDB, numba,
cryptography) ship no wheel for Intel Macs.

Whichever of these starts it, restart the server after an update of its files (`git pull`): it keeps the modules it
has loaded, and until the restart it can run them beside new files (a page opened for the first time, a worker
process). Streamlit's reloading of changed source files is off (`.streamlit/config.toml`); the
[developer guide](documentation/10_Developer_Guide.md#runtime) says how to turn it on for a development run.

### Option C: Containerized Deployment (Docker)

```bash
# Build and start (Docker Compose v2); data, accounts and traces live in ./data
BUILD_COMMIT=$(git rev-parse HEAD) docker compose up -d --build

# First start: the log shows a one-time setup token; the login page asks for it to create the administrator
docker compose logs cohortstudio
```

Without Compose:

```bash
docker build --build-arg BUILD_COMMIT=$(git rev-parse HEAD) -t cohortstudio:latest .
cp .env.example .env       # then fill in what you use
docker run -d -p 8501:8501 -v ${PWD}/data:/app/data --env-file .env --name cohortstudio cohortstudio:latest
docker logs cohortstudio   # the one-time setup token
```

The container runs as uid 1000: on a Linux host, run `chown -R 1000:1000 data` once before the first start.

The image installs every optional group except the proprietary graph-yfiles engine (the build argument
`WITH_YFILES=1` adds it). `BUILD_COMMIT` records the commit the image is built from (the image holds no `.git`), so
that a trace and the study dossier name it; without it they name the code by its fingerprint only. CI builds it on
every push, starts a fresh container and checks its health endpoint, the first-run setup and the commit it names.

---

## Environment Configuration

Copy `.env.example` to `.env` and fill in what you use (the example documents every variable the application reads). Key settings:

```env
# Application storage root (default: ./data)
DATA_ROOT=./data

# First administrator: created on first start when no active administrator exists. Its password has at
# least CMP_MIN_PASSWORD_LENGTH characters (12 by default); one that cannot be used stops the start.
# (alternatively: python manage_users.py create-admin <username>)
CMP_ADMIN_USERNAME=admin
CMP_ADMIN_PASSWORD=choose-a-long-passphrase

# Identity provider: local (default) | better_auth | disabled (no sign-in: every visitor is one administrator,
# with one workspace)
CMP_IAM_PROVIDER=local

# AI providers: Ollama is the default and keeps data on your network (its cloud models run on ollama.com and ask
# for a confirmation). Cloud providers are opt-in
# and require an explicit confirmation in the app, in each browser tab, before any data is sent.
CMP_AI_PROVIDER=auto
OLLAMA_BASE_URL=http://localhost:11434
# Other Ollama addresses users may choose in Settings, after OLLAMA_BASE_URL; administrators add others there
CMP_OLLAMA_ADDRESSES=
GOOGLE_API_KEY=
OPENAI_API_KEY=
MISTRAL_API_KEY=
ANTHROPIC_API_KEY=

# Vector database: auto (recommended for the machine) | lancedb | qdrant; a Qdrant server (empty: embedded)
CMP_VECTOR_STORE=auto
CMP_QDRANT_URL=

# Graph engine: auto (offline Plotly) | plotly | graphviz | yfiles; 1 = never an engine that needs internet
CMP_GRAPH_RENDERER=auto
CMP_OFFLINE=0
```

The application reads its settings from the environment and `.env` only (a `.streamlit/secrets.toml` is not read)
and checks every one at start-up: a wrong value, or a connector name this version does not offer, stops start-up
with the variable's name, never its value. The choices each user makes in Settings (the AI provider and its models,
the vector database, the graph engine, the day-first reading of dates) are kept in their workspace for the next
session; a key, a password or a confirmation never is, and an address only as chosen among those the server offers.

### Administrator accounts and user management

- Accounts created from the sign-in page are **pending** until an administrator activates them. The username `admin` receives no special treatment.
- Bootstrap the first administrator with `CMP_ADMIN_USERNAME` / `CMP_ADMIN_PASSWORD` (or `CMP_ADMIN_PASSWORD_FILE`), or run `python manage_users.py create-admin <username>` (the password is prompted, never passed as an argument).
- Without a configured password, the first start writes a **one-time setup token** to the server log, and the login page creates the administrator with it. Only a hash of the token is stored; it stops working once used. `python manage_users.py setup-token` issues a new one.
- A password set or changed in CohortStudio has at least `CMP_MIN_PASSWORD_LENGTH` characters (12 by default; the setting takes 8 to 64) and at most 72 bytes. A `CMP_ADMIN_PASSWORD` that is set and cannot be used (too short; a file that is missing, empty or not UTF-8 text) stops the start with the reason: no setup token is written in its place. Under Better Auth, a password changed on its own pages follows its own rule.
- Once the administrator exists, remove `CMP_ADMIN_PASSWORD` from `.env`: the start reads it only while no active administrator exists.
- `python manage_users.py list | activate | deactivate | reset-password <username>` covers day-to-day administration; `reset-password` asks for the new password on the terminal.

### The data folder

The application keeps what it stores under `DATA_ROOT`, one workspace per user: datasets, traces and their snapshots, uploads, the document library. (A parallel multiple imputation also writes the table to the system's temporary folder while it runs, and deletes it afterwards.) When the application deletes a file, it is a plain file deletion: copies kept by backups, synchronised folders or the disk itself are not removed. Keep `DATA_ROOT` on an encrypted disk and outside folders synchronised to a cloud service, and remember that backups keep their own copies. Run one CohortStudio server for a data folder: two servers over one `DATA_ROOT` (two instances behind one address, for example) do not keep their starts of the AI engine apart, and two starts at once can leave an index that holds passages of a document set aside, which a later start may reuse and send to the chat model.

---

## Verification & Test Suite

More than 3,400 automated tests cover the statistics engine (reference values from R and the literature), the import engine, per-user workspaces and the expression sandbox, Parquet persistence, lineage and replay, the connector families, what leaves the server for an AI provider, and every page through Streamlit's headless AppTest; a layering test and source-level quality gates guard the architecture. CI runs ruff, pyright and the suite on every push:

```bash
# Install the development tools (pytest, ruff, pyright) and every optional group once
uv sync --extra dev --extra all

# Run the complete test suite
uv run pytest -v

# Run with test coverage analysis
uv run pytest --cov=. --cov-report=term-missing
```

CI fails when the line coverage of the non-test code falls below 70 %, or a package falls below its floor (one per package, about 2 points under its measured coverage, in [`check_coverage_floors.py`](dev_scripts/check_coverage_floors.py)); a package more than 4 points above its floor fails too, until the floor is raised. It checks the formatting of every file but a list that only shrinks, the type errors per file against a baseline that only falls ([`check_type_baseline.py`](dev_scripts/check_type_baseline.py)), and the layers of the code ([`test_layering.py`](tests/test_layering.py)). It also runs the suite in an environment without the optional groups (the AI tests are skipped), builds the Docker image and checks a fresh container, and runs the statistical simulation suites (`pytest -m slow`) every week. Dependabot proposes the dependency updates in `uv.lock` (and the GitHub Actions versions); the requirements files follow automatically.

### What is checked, and where

| Claim | Checked by |
| :-- | :-- |
| Multiple-imputation pooling, the D1 and D2 tests, and the models fitted on R's completed datasets match R `mice` 3.19 and `mitml` 0.4.5 | [`test_mi_r_parity.py`](tests/biostats_layer/test_mi_r_parity.py), against reference values computed in R by [`make_mi_fixtures.R`](tests/reference/r/make_mi_fixtures.R) in the [R reference fixtures](.github/workflows/r-fixtures.yml) workflow |
| Under data missing at random, the imputation is unbiased and its 95 % intervals reach their nominal coverage, while the complete cases are biased | [`test_mi_simulation.py`](tests/biostats_layer/test_mi_simulation.py), 200 simulated samples, run weekly by [`slow.yml`](.github/workflows/slow.yml) |
| The trace is hash-chained: an edited, removed or reordered step is reported | [`core/lineage.py`](core/lineage.py), [`test_lineage.py`](tests/core_layer/test_lineage.py) |
| The ticked criteria drive the imputation, and a replay reproduces the analysed table | [`test_pipeline_integrity.py`](tests/test_pipeline_integrity.py) |
| Imports go down the layers, without cycles; nothing below the interface reaches Streamlit; the engine loads no interface, plotting or AI package | [`test_layering.py`](tests/test_layering.py) |
| Each account works in its own workspace, paths cannot leave it, and expressions run in a whitelisted sandbox | [`test_workspace.py`](tests/core_layer/test_workspace.py), [`test_safe_eval.py`](tests/core_layer/test_safe_eval.py) |
| Each connector family keeps one contract: availability found without a network call, the group to install named, the order of choice, unknown names refused | [`connector_contract.py`](tests/connector_contract.py) |
| A wrong setting stops start-up, named without its value | [`test_startup_config.py`](tests/test_startup_config.py), [`test_settings.py`](tests/test_settings.py) |
| No row, no extreme value and no folder of the server goes to an AI provider, and none of the data goes before the confirmation | [`test_ai_payload.py`](tests/test_ai_payload.py), [`test_rag_consent.py`](tests/test_rag_consent.py) |
| The architecture explorer places every module in one brick and names only files, modules, classes and settings the code holds; the website publishes it only after CI has passed on `main`, or when its workflow is run by hand on `main` | [`test_architecture_explorer.py`](tests/test_architecture_explorer.py), [`deploy-pages.yml`](.github/workflows/deploy-pages.yml) |
| The coverage floors, overall and per package | [`ci.yml`](.github/workflows/ci.yml), [`check_coverage_floors.py`](dev_scripts/check_coverage_floors.py) |

---

## Complete Documentation Index

For in-depth guides and methodological handbooks, consult the [`documentation/`](documentation/) directory:

- [**00_Researcher_Handbook.md**](documentation/00_Researcher_Handbook.md): Methodological workflow, clinical philosophy, and phase-by-phase execution guide.
- [**01_Home.md**](documentation/01_Home.md): The Start page, file import (encoding, delimiter and decimal detection, parse report) and saved versions.
- [**02_Data_Validation.md**](documentation/02_Data_Validation.md): Quality scorecards, plausibility rules, outlier clipping, and version comparisons.
- [**03_Data_Enrichment.md**](documentation/03_Data_Enrichment.md): Merges, derived variables, targeted and global single imputation, multiple imputation for inference, dimensionality reduction, and clustering.
- [**04_Visualization.md**](documentation/04_Visualization.md): Interactive Plotly clinical graphics with integrated statistical significance overlays.
- [**05_Epidemiology.md**](documentation/05_Epidemiology.md): Parametric/non-parametric testing, ANCOVA, power analysis, and epidemiological ratios.
- [**06_Data_Insight.md**](documentation/06_Data_Insight.md): The Variable map: a knowledge graph of the study variables built with the AI engine.
- [**07_Document_Insight.md**](documentation/07_Document_Insight.md): Clinical document summarization, PDF RAG chat, and study coverage analysis.
- [**08_Reproduction.md**](documentation/08_Reproduction.md): Fast and full replay of the trace with verification, the Word report of the trace, and the study dossier.
- [**09_Clustering.md**](documentation/09_Clustering.md): Algorithmic population stratification guidelines.
- [**10_Developer_Guide.md**](documentation/10_Developer_Guide.md): Architecture specifications, plugin connectors, and development guidelines.
- [**11_UI_Style_Guide.md**](documentation/11_UI_Style_Guide.md): Page structure, components and wording rules of the interface.
- [**12_IAM_Architecture_and_BetterAuth_Evaluation.md**](documentation/12_IAM_Architecture_and_BetterAuth_Evaluation.md): Pluggable authentication architecture and the evaluation of a Better Auth service.
- [**13_Audit_Report_2026-10.md**](documentation/13_Audit_Report_2026-10.md): The October 2026 audit and the follow-up programme (M0 to M4).
- [**14_Full_Tutorial.md**](documentation/14_Full_Tutorial.md): From a raw file to a reproducible report, step by step on the tutorial cohort.
- [**Tutorials.md**](documentation/Tutorials.md): Shorter walkthroughs of each page.
- [**developer/**](documentation/developer/): The configuration reference, the graph rendering connector, the process flow and the module reference generated from the code.
- [**Architecture explorer**](https://karimelmernissi.github.io/Cohort-Studio/architecture/): The architecture at four levels of detail, where each connector runs and what it receives, and four calls followed step by step (an interactive page of the website, built from the code).

---

## License & Citation

Distributed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) for full legal text.

If you use CohortStudio in academic or clinical research, please cite it. Each release is archived on Zenodo: the
DOI [10.5281/zenodo.23436094](https://doi.org/10.5281/zenodo.23436094) resolves to the latest version, and the Zenodo
record lists the DOI of each version.

```bibtex
@software{elmernissi2026cohortstudio,
  author  = {El Mernissi, Karim},
  title   = {CohortStudio: Clinical cohort data, from raw file to reproducible evidence},
  year    = {2026},
  version = {2.4.1},
  doi     = {10.5281/zenodo.23436094},
  url     = {https://github.com/KarimELMERNISSI/Cohort-Studio},
  license = {Apache-2.0}
}
```
