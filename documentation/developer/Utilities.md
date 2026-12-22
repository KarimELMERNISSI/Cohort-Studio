# Utility Functions

## _errors.py

_No module description._

### class `MultipleDataTypesError` (_errors.py)

Raised when any column of the input argument `x` has more than one
datatype when calling the function `_validate_single_datatype_features`.

### class `NotFittedError` (_errors.py)

Raised when attempting to call the class method `transform` before the
`MissForest` model has been trained.

---

## _label_encoding.py

_No module description._

**Imports**:
`pandas`

### def `_label_encoding` (_label_encoding.py)

- **Arguments**: `x: pd.DataFrame, mappings: dict`

- **Returns**: `pd.DataFrame`

Performs label encoding on given features and the input mappings.

**Parameters**:

x : pd.DataFrame of shape (n_samples, n_features)
    Dataset (features only) that needs to be encoded.
mappings : dict
    Dictionary that contains the categorical variables as keys and their
    corresponding encodings as values.

**Returns**:

x : pd.DataFrame of shape (n_samples, n_features)
    Label-encoded dataset (features only).

### def `_rev_label_encoding` (_label_encoding.py)

- **Arguments**: `x: pd.DataFrame, rev_mappings: dict`

- **Returns**: `pd.DataFrame`

Performs reverse label encoding on given features and the input
reverse mappings.

**Parameters**:

x : pd.DataFrame of shape (n_samples, n_features)
    Dataset (features only) that needs to be imputed.
rev_mappings : dict
    Dictionary that contains the categorical variables as keys and their
    corresponding encodings as values.

**Returns**:

x : pd.DataFrame of shape (n_samples, n_features)
    Reverse label-encoded dataset (features only).

---

## _metrics.py

_No module description._

**Imports**:
`numpy`, `pandas`

### def `pfc` (_metrics.py)

- **Arguments**: `x_imp_cat_curr: pd.DataFrame, x_imp_cat_prev: pd.DataFrame`

- **Returns**: `float`

Compute and return the proportion of falsely classified (PFC) of two
different categorical imputation matrices.

**Parameters**:

x_imp_cat_curr : pd.DataFrame
    Latest categorical imputation matrix.
x_imp_cat_prev : pd.DataFrame
    Before last categorical imputation matrix.

**Returns**:

float
    Proportion of falsely classified (PFC) of two different categorical
    imputation matrices.

### def `nrmse` (_metrics.py)

- **Arguments**: `x_imp_num_curr: pd.DataFrame, x_imp_num_prev: pd.DataFrame`

- **Returns**: `float`

Compute and return the normalized root mean squared error (NRMSE) two
different numerical imputation matrices.

**Parameters**:

x_imp_num_curr : pd.DataFrame
    Latest numerical imputation matrix.
x_imp_num_prev : pd.DataFrame
    Before last numerical imputation matrix.

**Returns**:

float
    Normalized root mean squared error (NRMSE) two different numerical
    imputation matrices.

---

## _validate.py

_No module description._

**Imports**:
`typing.Any`, `numpy`, `pandas`, `sklearn.base.BaseEstimator`, `utils.miss_forest._errors.MultipleDataTypesError`

### def `_is_estimator` (_validate.py)

- **Arguments**: `estimator: ComplexType`

- **Returns**: `bool`

Checks if the argument `estimator` is an object that implements the
scikit-learn estimator API.

**Parameters**:

estimator : estimator object
    This object is assumed to implement the scikit-learn estimator API.

**Returns**:

bool
    Returns True if the argument `estimator` is None or has class
    methods `fit` and `predict`. Otherwise, returns False.

### def `_validate_single_datatype_features` (_validate.py)

- **Arguments**: `x: pd.DataFrame`

- **Returns**: `None`

Checks if all values in the features belong to the same datatype.

**Parameters**:

x : pd.DataFrame of shape (n_samples, n_features)
    Dataset (features only) that needs to be checked.

**Raises**:

MultipleDataTypesError
    Raised if not all values in the features belong to the same datatype.

---

## analysis_utils.py

_No module description._

**Imports**:
`logging`, `numpy`, `pandas`, `scipy.stats`, `biostats.inference.LEGACY_NAMES`, `biostats.inference.compare_groups`, `biostats.inference.groups_from_frame`, `biostats.inference.recommend`, `biostats.posthoc.default_method`, `biostats.posthoc.pairwise_comparisons`

### def `ordered_groups` (analysis_utils.py)

- **Arguments**: `df, group_col, target`

- **Returns**: `None`

The groups of a numeric comparison in a fixed order, the first the reference: sorted by their labels. In order of
appearance, the difference's sign followed the rows' order (+6.64 in the file's order, -6.64 sorted by arm), and
the summary table and the result card, which each took their own order, could read one comparison in opposite
directions. Both take their groups here.

### def `analyze_variable` (analysis_utils.py)

- **Arguments**: `df, group_col, target, numeric_cols, categorical_cols, binary_cols, manual_test`

- **Returns**: `None`

Analyzes a single variable against the group column, selecting the appropriate test.

For binary outcomes the 2x2 measures use an explicit orientation (audit S1): ``exposure_ref`` is the
reference level of ``group_col`` and ``event_level`` the outcome level counted as the event; both are
auto-detected (0/No/control vs 1/Yes/case) when omitted.

### def `recommend_statistical_test` (analysis_utils.py)

- **Arguments**: `df, group_col, target_col, numeric_cols, categorical_cols, binary_cols`

- **Returns**: `None`

Recommended test and reasoning: Welch-first for numeric outcomes (audit S7); chi-square family otherwise.

### def `compare_variable_result` (analysis_utils.py)

- **Arguments**: `df, group_col, target, manual_test, reference`

- **Returns**: `None`

Full :class:`biostats.TestResult` for a numeric variable (used by the result card): the summary row's groups,
reference and numbers.

### def `perform_post_hoc` (analysis_utils.py)

- **Arguments**: `df, group_col, target_col, test_type, adjust_method`

- **Returns**: `None`

Every pairwise comparison with raw and adjusted p-values; the method follows the omnibus test (audit S7).

### def `compute_cohens_d` (analysis_utils.py)

- **Arguments**: `group1, group2`

- **Returns**: `None`

Compute Cohen's d for two independent groups.

### def `compute_eta_squared` (analysis_utils.py)

- **Arguments**: `groups_data`

- **Returns**: `None`

Compute Eta Squared for ANOVA.

### def `compute_cramers_v` (analysis_utils.py)

- **Arguments**: `confusion_matrix`

- **Returns**: `None`

Bias-corrected Cramer's V (Bergsma 2013) from the Pearson chi-square without Yates correction.

### def `littles_mcar_test` (analysis_utils.py)

- **Arguments**: `df`

- **Returns**: `None`

Little's MCAR test on EM estimates of the mean and covariance (audit S15); see :mod:`biostats.mcar`.

### def `scan_missingness_dependencies` (analysis_utils.py)

- **Arguments**: `df, target_cols, predictor_cols, test_preference, progress_callback, correction, alpha`

- **Returns**: `None`

Deprecated shim over :func:`biostats.missing.scan_missingness_dependencies`.

Returns EVERY performed test (not only p < 0.05, audit S3) so that a multiplicity correction applied by
the caller controls the real family. With ``correction`` set, adjusted p-values are included.

---

## clustering_utils.py

_Clustering and Dimensionality Reduction Utilities

This module provides functions for:
- Dimensionality reduction (PCA, t-SNE, UMAP, FAMD)

- Clustering (K-Means, DBSCAN, Gaussian Mixture)

- Optimal cluster analysis (Elbow, Silhouette)

All heavy imports are done lazily to avoid slowing app startup._

**Imports**:
`typing.Any`, `numpy`, `pandas`

### def `standardize_data` (clustering_utils.py)

- **Arguments**: `df: pd.DataFrame`

- **Returns**: `pd.DataFrame`

Standardize numeric columns to mean=0, std=1.

### def `prepare_data_for_clustering` (clustering_utils.py)

- **Arguments**: `df: pd.DataFrame, numeric_cols: list[str], categorical_cols: ComplexType, handle_missing: str`

- **Returns**: `tuple[ComplexType]`

Prepare data for clustering: handle missing values, standardize.

Returns:
    (prepared_df, valid_indices)

### def `run_pca` (clustering_utils.py)

- **Arguments**: `data: pd.DataFrame, n_components: int`

- **Returns**: `tuple[ComplexType]`

Run PCA on the data.

Returns:
    (embeddings, info_dict with explained_variance)

### def `run_tsne` (clustering_utils.py)

- **Arguments**: `data: pd.DataFrame, n_components: int, perplexity: float, max_iter: int, max_samples: int`

- **Returns**: `tuple[ComplexType]`

Run t-SNE on the data.
Note: t-SNE is slow for large datasets, so we sample if needed.

Returns:
    (embeddings, info_dict)

### def `run_umap` (clustering_utils.py)

- **Arguments**: `data: pd.DataFrame, n_components: int, n_neighbors: int, min_dist: float, max_samples: int`

- **Returns**: `tuple[ComplexType]`

Run UMAP on the data.

Returns:
    (embeddings, info_dict)

### def `run_famd` (clustering_utils.py)

- **Arguments**: `data: pd.DataFrame, n_components: int`

- **Returns**: `tuple[ComplexType]`

FAMD (factor analysis of mixed data) of ``data``, its columns typed as FactoMineR types them: numbers quantitative,
other columns categorical (biostats.reduction; prince alone made an integer column one category per value).

Returns:
    (embeddings, info_dict): ``explained_inertia`` in % per component, ``total_variance_explained`` a fraction

### def `fit_kmeans` (clustering_utils.py)

- **Arguments**: `embeddings: np.ndarray, n_clusters: int`

- **Returns**: `tuple[ComplexType]`

Fit K-Means clustering.

Returns:
    (cluster_labels, info_dict)

### def `fit_dbscan` (clustering_utils.py)

- **Arguments**: `embeddings: np.ndarray, eps: float, min_samples: int`

- **Returns**: `tuple[ComplexType]`

Fit DBSCAN clustering.

Returns:
    (cluster_labels, info_dict) - Note: -1 means noise

### def `fit_gaussian_mixture` (clustering_utils.py)

- **Arguments**: `embeddings: np.ndarray, n_components: int`

- **Returns**: `tuple[ComplexType]`

Fit Gaussian Mixture Model.

Returns:
    (cluster_labels, info_dict with probabilities)

### def `optimal_k_analysis` (clustering_utils.py)

- **Arguments**: `embeddings: np.ndarray, k_range: range`

- **Returns**: `dict[ComplexType]`

Compute elbow and silhouette metrics for different K values.

Returns:
    dict with inertias, silhouette_scores, optimal_k_elbow, optimal_k_silhouette

### def `compute_cluster_profiles` (clustering_utils.py)

- **Arguments**: `df: pd.DataFrame, labels: np.ndarray, numeric_cols: list[str], categorical_cols: ComplexType`

- **Returns**: `pd.DataFrame`

Compute mean/mode of variables per cluster.

Returns:
    DataFrame with cluster statistics

---

## config_loader.py

_No module description._

**Imports**:
`re`, `typing.Any`, `utils.data_paths.get_data_root`

### def `create_empty_config` (config_loader.py)

- **Arguments**: ``

- **Returns**: `dict[ComplexType]`

Create an empty configuration structure.

**Returns**:

dict
    A dictionary containing the default configuration structure for the application,
    including sections for masks, transformations, thresholds, and folder paths.

### def `transform_expression` (config_loader.py)

- **Arguments**: `expression, df_name`

- **Returns**: `None`

Transform a user-friendly expression into a valid Python expression for DataFrame filtering.

**Parameters**:

expression : str
    The input expression (e.g., "Age > 18").
df_name : str, optional
    The name of the dataframe variable to use in the expression (default is 'df').

**Returns**:

str
    The transformed expression executable in Python (e.g., "df['Age'] > 18").

---

## data_paths.py

_Centralized Data Path Configuration

All data paths are configured relative to a single DATA_ROOT environment variable.
This allows Docker deployments to use mounted volumes while keeping local development simple.

Usage:
    from utils.data_paths import get_datasets_dir, get_vectors_dir

Settings (utils.settings):
    DATA_ROOT: Base directory for all data storage (default: "./data")_

**Imports**:
`os`, `utils.settings.get_settings`

### def `get_data_root` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the base data directory.

### def `get_datasets_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the datasets directory path.

### def `get_stats_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the statistics cache directory path.

### def `get_vectors_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Vector indexes outside a signed-in session (one folder per engine, see manage.vectorstores).

### def `get_traces_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the analysis traces directory path.

### def `get_uploads_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the uploads directory path.

### def `get_taxonomy_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the taxonomy directory path.

### def `get_enrichment_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the enrichment input directory path.

### def `get_enriched_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the enriched output directory path.

### def `get_comparisons_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the comparisons directory path.

### def `get_knowledge_graphs_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the knowledge graphs directory path.

### def `get_rag_eval_logs_dir` (data_paths.py)

- **Arguments**: ``

- **Returns**: `str`

Get the RAG evaluation logs directory path.

---

## environment.py

_The software a dataset was loaded and analysed with: CohortStudio's version, its full commit and a fingerprint of its
code, the lock file's checksum, Python and the key libraries. It is recorded in the trace when a dataset is loaded (the
``initial_load`` step) and printed in the study dossier, so that a reader knows which versions produced the results.

A commit names the code only when the code is the commit's: a source checkout with local changes, or an image built
without one, runs code no commit names. The *code fingerprint* names the code that ran, whatever its origin: a SHA-256
over CohortStudio's own Python sources, read with LF line endings (a Windows checkout may hold CRLF), which a
verification recomputes (M8)._

**Imports**:
`__future__.annotations`, `hashlib`, `platform`, `re`, `tomllib`, `functools.cache`, `importlib.metadata.PackageNotFoundError`, `importlib.metadata.version`, `pathlib.Path`

### def `app_version` (environment.py)

- **Arguments**: ``

- **Returns**: `str`

CohortStudio's version: the installed package, else pyproject.toml (a source checkout).

### def `_commit` (environment.py)

- **Arguments**: `text: str`

- **Returns**: `ComplexType`

No description available.

### def `_git_dirs` (environment.py)

- **Arguments**: `root: Path`

- **Returns**: `tuple[ComplexType]`

The checkout's git folder and the folder its refs are kept in: the same, except in a worktree, whose ``.git``
is a file naming its own folder ("gitdir: ..."), which names the common one ("commondir").

### def `git_commit` (environment.py)

- **Arguments**: `root: Path`

- **Returns**: `ComplexType`

The full commit of a source checkout (read from .git, without running git; a worktree's too), else the one an
image was built from (its ``BUILD_COMMIT`` file), else None.

### def `_normalised` (environment.py)

- **Arguments**: `path: Path`

- **Returns**: `bytes`

No description available.

### def `code_fingerprint` (environment.py)

- **Arguments**: `root: Path`

- **Returns**: `ComplexType`

SHA-256 over CohortStudio's own Python sources (its packages and entry points): each file named by its path from
``root`` with forward slashes, its length and its bytes with LF line endings, in the order of the paths. None when
none is found. Computed once per process (about half a second).

### def `lock_checksum` (environment.py)

- **Arguments**: `root: Path`

- **Returns**: `ComplexType`

SHA-256 of ``uv.lock``, the exact versions the installation was resolved to, with LF line endings; None
without it (an installed package).

### def `environment` (environment.py)

- **Arguments**: ``

- **Returns**: `dict[ComplexType]`

CohortStudio, its commit and code fingerprint and lock checksum (when known), Python and the versions of the key
libraries that are installed.

### def `environment_text` (environment.py)

- **Arguments**: ``

- **Returns**: `str`

The environment in one line, for reports: "CohortStudio 2.4.1 (commit abc1234, code 9f3c2a1b), Python 3.14.3,
numpy 2.4, ...".

---

## epidemiology_utils.py

_Epidemiology and Biostatistics Utility Module (legacy entry points).

What is implemented here:
- 2x2 contingency measures (OR with Woolf CI, RR with Katz CI, RD with Newcombe CI, NNT, attributable
  fraction) - delegated to :mod:`biostats.contingency`, which also carries the explicit table orientation

- Cohen's d (pooled SD) with a normal-approximation CI and the Hedges' g small-sample factor (approximate J)

- Eta-squared / omega-squared point estimates for one-way designs

- ANCOVA diagnostics (homogeneity of slopes, residual normality, Breusch-Pagan homoscedasticity)

The accuracy of a test against a reference standard has one engine, :func:`biostats.diagnostic.diagnostic_accuracy`:
none here.

No compliance with reporting guidelines is implied by this module; see documentation/05_Epidemiology.md._

**Imports**:
`logging`, `math`, `typing.Any`, `numpy`, `pandas`, `pydantic.BaseModel`, `pydantic.Field`, `scipy.stats`, `scipy.stats.norm`

### class `ConfidenceInterval` (epidemiology_utils.py)

Container for lower and upper confidence bounds.

### class `Contingency2x2Result` (epidemiology_utils.py)

Complete epidemiological evaluation for 2x2 contingency tables.

### class `EffectSizeResult` (epidemiology_utils.py)

Standardized effect size estimates with confidence intervals.

### class `ANCOVADiagnosticsResult` (epidemiology_utils.py)

Checks of the assumptions of an ANCOVA: what each test found. A flag is None when its test was not run: a
check that did not run once read True, which the page printed as "No evidence against".

### def `calculate_2x2_epidemiology_metrics` (epidemiology_utils.py)

- **Arguments**: `table_or_counts: ComplexType, exposure_label: str, outcome_label: str, alpha: float`

- **Returns**: `Contingency2x2Result`

Calculate comprehensive epidemiological metrics from a 2x2 table.

Format:
             Outcome + (Case)    Outcome - (Control)
Exposed +           a                    b
Exposed -           c                    d

Args:
    table_or_counts: Either a 2x2 matrix/DataFrame or tuple (a, b, c, d).
    exposure_label: Descriptive label for the exposure factor.
    outcome_label: Descriptive label for the health outcome.
    alpha: Significance level for 100*(1-alpha)% confidence intervals.

Returns:
    Contingency2x2Result with OR, RR, RD, NNT, Attributable Fraction, tests, and guidance.

### def `compute_cohens_d_with_ci` (epidemiology_utils.py)

- **Arguments**: `group1: ComplexType, group2: ComplexType, alpha: float`

- **Returns**: `EffectSizeResult`

Compute Cohen's d with Hedges-Olkin 95% Confidence Interval and Hedges' g small-sample bias correction.

Args:
    group1: Observations for reference or exposed group.
    group2: Observations for comparator group.
    alpha: Significance level (default 0.05 for 95% CI).

Returns:
    EffectSizeResult with Cohen's d, CI, Hedges' g, and interpretation.

### def `compute_eta_and_omega_squared` (epidemiology_utils.py)

- **Arguments**: `groups_data: list[ComplexType]`

- **Returns**: `dict[ComplexType]`

Compute Eta-squared (η²) and Omega-squared (ω²) for One-Way ANOVA.
Omega squared is less biased than eta squared as an estimate of the population value.

### def `check_ancova_assumptions` (epidemiology_utils.py)

- **Arguments**: `df: pd.DataFrame, target: str, group: str, covariates: list[str]`

- **Returns**: `ANCOVADiagnosticsResult`

Check three assumptions of an ANCOVA:
1. Homogeneity of regression slopes (Group x Covariates interaction test)
2. Normality of residuals (Shapiro-Wilk or Jarque-Bera)
3. Homoscedasticity of residuals (Breusch-Pagan)

A test that does not reject is no proof of its assumption, and a flag is None where its test was not run (fewer
than 10 complete rows, no covariate, or a test that could not be computed).

Args:
    df: Dataset containing variables.
    target: Continuous dependent variable.
    group: Categorical factor.
    covariates: Continuous covariates adjusted for in the model.

Returns:
    ANCOVADiagnosticsResult with each test's p-value and what it found against the assumptions.

---

## export_utils.py

_Export Utilities.

Functions for exporting DataFrames to various formats (Excel, etc.)_

**Imports**:
`re`, `io.BytesIO`, `typing.Any`, `pandas`

### def `_excel_ready` (export_utils.py)

- **Arguments**: `df: Any`

- **Returns**: `Any`

``df`` (a frame or a series) as a workbook can hold it: a date with a time zone is written as the time shown,
since Excel holds no time zone (it refused the whole file). Columns are taken by position: a frame can repeat a
name.

### def `to_excel` (export_utils.py)

- **Arguments**: `df, index: bool, sheet_name: str`

- **Returns**: `bytes`

Excel bytes for a download button (the one implementation used by every page).

### def `to_excel_sheets` (export_utils.py)

- **Arguments**: `dataframes_dict: dict[ComplexType]`

- **Returns**: `bytes`

Converts multiple DataFrames into an Excel file with separate sheets.

Args:
    dataframes_dict: Dictionary mapping sheet names to pandas DataFrames.

Returns:
    bytes: Multi-sheet Excel workbook as bytes.

### def `to_csv_bytes` (export_utils.py)

- **Arguments**: `df: pd.DataFrame, index: bool`

- **Returns**: `bytes`

Converts a pandas DataFrame to UTF-8 encoded CSV bytes.

Args:
    df: The pandas DataFrame to convert.
    index: Whether to include the DataFrame index column.

Returns:
    bytes: CSV content encoded as UTF-8 bytes.

### def `fig_to_html_str` (export_utils.py)

- **Arguments**: `fig: Any, include_plotlyjs: ComplexType`

- **Returns**: `str`

Exports a Plotly figure object into an interactive HTML page.

Args:
    fig: Plotly Graph Object figure.
    include_plotlyjs: True embeds Plotly.js (a self-contained file of about 4.5 MB that opens offline);
        'cdn' links it from the internet (a small file that needs a connection to open).

Returns:
    str: HTML markup containing the interactive figure.

### def `fig_to_json_str` (export_utils.py)

- **Arguments**: `fig: Any`

- **Returns**: `str`

Exports a Plotly figure object to a JSON specification string.

Args:
    fig: Plotly Graph Object figure.

Returns:
    str: Serialized JSON representation of figure traces and layout.

### def `get_publication_plot_config` (export_utils.py)

- **Arguments**: `filename: str, format_type: str, width: int, height: int, scale: int`

- **Returns**: `dict[ComplexType]`

Generates a Plotly modebar configuration dict for publication-quality exports.

Configures the in-browser camera icon to export vector SVG or 300+ DPI PNG
directly without requiring server-side rendering dependencies.

Args:
    filename: Base filename for downloaded graphic.
    format_type: Image format ('svg', 'png', 'jpeg', 'webp').
    width: Image width in pixels.
    height: Image height in pixels.
    scale: Resolution scaling multiplier (e.g. 3 for publication print quality).

Returns:
    dict: Configuration dictionary for plotly_chart(fig, config=config).

---

## llm_utils.py

_LLM Utilities for Reliable Structured Output.

Provides robust JSON parsing, schema validation, and structured LLM invocation
with retry and repair capabilities._

**Imports**:
`json`, `logging`, `re`, `typing.Any`, `typing.TypeVar`, `pydantic.BaseModel`, `pydantic.ValidationError`, `utils.logging_config.exception_said`, `utils.logging_config.redact_secrets`

### class `ProviderError` (llm_utils.py)

The language model answered with an error instead of a completion (a missing model, a refused key...).

### class `StructuredOutputHelper` (llm_utils.py)

Helper class for managing structured LLM outputs with schemas.

Usage:
    helper = StructuredOutputHelper(llm)
    result, error = helper.invoke_with_schema(prompt, MySchema)

**Methods:**

- **__init__**(`self, llm, max_retries: int`) -> `None`
  > No description available.

- **invoke_with_schema**(`self, prompt: str, schema: type[T], repair_on_fail: bool`) -> `tuple[ComplexType]`
  > Invoke LLM and parse response with schema validation.
  >
  > Args:
  >     prompt: The prompt to send
  >     schema: Pydantic model for validation
  >     repair_on_fail: If True, attempt LLM-based repair on parse failure
  >
  > Returns:
  >     Tuple of (parsed_model, error_message)

- **invoke_json**(`self, prompt: str, default: Any`) -> `tuple[ComplexType]`
  > Invoke LLM and parse as generic JSON without schema.
  >
  > Args:
  >     prompt: The prompt to send
  >     default: Default value if parsing fails
  >
  > Returns:
  >     Tuple of (parsed_json, error_message)

### def `provider_error` (llm_utils.py)

- **Arguments**: `text: Any`

- **Returns**: `ComplexType`

The error a connector answered with instead of a completion, without API keys; None for a completion.

### def `clean_json_response` (llm_utils.py)

- **Arguments**: `text: str`

- **Returns**: `str`

Clean LLM response to extract valid JSON.

Uses multiple strategies:
1. Extract from markdown code blocks
2. Find JSON by brace/bracket matching
3. Return cleaned text

### def `repair_json` (llm_utils.py)

- **Arguments**: `broken_json: str`

- **Returns**: `str`

Attempt to repair common JSON issues.

Fixes:
- Trailing commas

- Single quotes to double quotes (outside of values)

- Missing closing brackets

### def `parse_json_safe` (llm_utils.py)

- **Arguments**: `text: str, default: Any`

- **Returns**: `Any`

Safely parse JSON with multiple fallback strategies.

Args:
    text: Raw text containing JSON
    default: Default value if parsing fails completely

Returns:
    Parsed JSON or default value

### def `validate_and_parse` (llm_utils.py)

- **Arguments**: `text: str, schema: type[T], strict: bool`

- **Returns**: `tuple[ComplexType]`

Parse JSON and validate against Pydantic schema.

Args:
    text: Raw LLM response text
    schema: Pydantic model class to validate against
    strict: If True, raise on validation error

Returns:
    Tuple of (parsed_model, error_message)

### def `create_json_repair_prompt` (llm_utils.py)

- **Arguments**: `broken_json: str, expected_schema: str`

- **Returns**: `str`

Create a prompt to ask LLM to repair broken JSON.

Args:
    broken_json: The malformed JSON string
    expected_schema: Description of expected schema

Returns:
    Prompt for LLM to fix the JSON

### def `extract_json_from_text` (llm_utils.py)

- **Arguments**: `text: str`

- **Returns**: `list[dict]`

Extract all JSON objects from text.

Useful when LLM returns multiple JSON blocks or explanatory text.

Returns:
    List of parsed JSON objects

---

## logging_config.py

_Central logging configuration. Call ``configure_logging()`` once from the application entry point.

Every record is written without API keys (:func:`redact_secrets`): a provider's error can quote the key it refused,
as Google does for a suspended key ("Consumer 'api_key:...' has been suspended").

No record holds an exception's text as Python writes it: an error raised while computing on the data can quote a
cell ("could not convert string to float: 'Jean Dupont'"), and a file's error its path, which names the account.

- A logging call names a caught exception by its kind (``type(exc).__name__`` or :func:`exception_kind`) where the
  failure comes from the data, or whenever it is unsure, and through :func:`exception_said` for a service's error;
  never by the exception itself, its ``str``, or a message built from it beforehand. A quality gate reads the
  logging calls for it (``tests/test_quality_gates.py``).

- Under those calls, :func:`records_without_values` writes every exception that reaches a record as itself by its
  kind alone, whichever logger makes the record. Each entry point installs it through :func:`configure_logging`:
  ``main.py``, every command of ``manage_users.py``, and the test suite._

**Imports**:
`__future__.annotations`, `logging`, `os`, `re`, `threading`, `traceback`, `collections.abc.Mapping`, `http.HTTPStatus`, `typing.Any`, `utils.settings.get_settings`, `utils.settings.secret_values`

### class `RedactSecrets` (logging_config.py)

Rewrites each record without API keys, its traceback included.

**Methods:**

- **filter**(`self, record: logging.LogRecord`) -> `bool`
  > No description available.

### def `redact_secrets` (logging_config.py)

- **Arguments**: `text: str`

- **Returns**: `str`

The text without API keys: the values of the configured secrets (variables named ``*API_KEY``,
``*_SECRET`` or ``*_PASSWORD``, as set and without their surrounding spaces), Google, OpenAI and Anthropic keys,
the credentials of an address (``http://user:password@host``), and the value of an ``api_key: ...``,
``x-api-key: ...`` or ``Authorization: ...`` field.

### def `single_line` (logging_config.py)

- **Arguments**: `value: object`

- **Returns**: `str`

``value`` on one line, for a log entry: a typed name, path or formula cannot forge another entry. Each
character that is not printable is written as its escape (``\n``, ``\x1b``, ``\u2028``): a line break
of another kind (U+2028, U+0085) breaks a line in many log viewers, and a terminal's escape rewrites the
screen of whoever reads the log.

### def `audit_logger` (logging_config.py)

- **Arguments**: ``

- **Returns**: `logging.Logger`

The logger of the record an organisation answers from: who confirmed that study data may go to an AI
recipient, who withdrew it, the confirmations a sign-out ended, and the engines started under one. At INFO
whatever ``CMP_LOG_LEVEL`` says: that setting quiets the rest of the log, and must not silence this record.
The record is the server's log, kept as long as the log is (``.env.example`` says how).

### def `_line_end` (logging_config.py)

- **Arguments**: `text: str, at: int`

- **Returns**: `int`

Where the line that holds ``at`` ends: its line end, or the text's end.

### def `_quoted_hidden` (logging_config.py)

- **Arguments**: `text: str`

- **Returns**: `str`

Every quoted string as "…", by both readings of the text itself: what either takes is hidden, and two takes that
overlap are hidden as one. One reading is never applied to what the other left: the closing quote of a string the
first hid would open a string for the second, and the text between two strings would be the one shown.

A string cut before its closing quote hides the rest of its line: Python cuts a long value there (``int()``
writes the first 200 characters of what it could not read, a cell of free text for a recorded change of type),
and what follows the opening quote is the value. Two forms are read as cut:

- a quote that opens a string and that neither reading closes;

- a string of the first reading whose closing quote follows a backslash, when the reading with the backslash
  takes no string over its opening quote: read as Python writes it, that quote is inside the string, and nothing
  closes it (``'the participants\' diary says "pain" ...``, cut). A folder's path written with its last
  backslash by a writer that adds none has the same form, and the words after it on its line go with it.

A line whose strings are all closed keeps the words around them.

### def `without_values` (logging_config.py)

- **Arguments**: `text: object`

- **Returns**: `str`

An error's text for a record that travels (a replay's error, the log): every quoted string, which may be a cell of
the data ("could not convert string to float: 'Jean Dupont'"), becomes "…", one cut before its closing quote with
the rest of its line, and a path its file name (an absolute path names the account); on one line.

### def `exception_kind` (logging_config.py)

- **Arguments**: `exc: BaseException`

- **Returns**: `str`

An exception for the log by its kind alone: its class's name, and for one of Python's own system errors that
holds an error number the system's words for that number ("OSError: No space left on device"), looked up here
and never read from the exception, whose own words can name the file. Not for a library's subclass, whose
number is not the system's (an ``ssl.SSLError`` holds 1, which would read "Operation not permitted"; a
``socket.gaierror`` its own codes), nor when the system does not know the number. What the cleaning of records
writes for every exception it meets (:func:`records_without_values`), and what a call site writes for a failure
on the data, or whenever it is unsure whose error it is (``type(exc).__name__`` says the same without the
system's words).

### def `status_said` (logging_config.py)

- **Arguments**: `status: int`

- **Returns**: `str`

An HTTP status with its standard phrase ("404 Not Found"), for a log line: never the words a server wrote
beside it, nor its reply.

### def `_answered_status` (logging_config.py)

- **Arguments**: `exc: BaseException`

- **Returns**: `ComplexType`

The HTTP status of the reply an exception was raised for, wherever its library keeps it: ``status_code``
(Anthropic's, OpenAI's and Qdrant's errors), ``code`` (Google's), or the ``status_code`` of its ``response``
(httpx's and requests'). None when no reply came, or none that could be read as HTTP. HTTP libraries let any three
digits through as a status (a gateway's 999); ``code`` is also where other libraries put their own numbers, and is
a status from 100 to 599 alone.

### def `_reply_code` (logging_config.py)

- **Arguments**: `exc: BaseException`

- **Returns**: `str`

The short code of the reply an exception was raised for, where the library keeps it (OpenAI's ``code``, Google's
``status``), when it is one of ``_REPLY_CODES``; "" for any other text.

### def `exception_said` (logging_config.py)

- **Arguments**: `exc: BaseException`

- **Returns**: `str`

An exception for the log, where a call site chooses it for a service's error (an identity or AI provider's
reply, a store's refusal): its kind, then its text without quoted strings and paths (:func:`without_values`).
An error raised for a reply is written by its kind, the HTTP status and, when it is a known one, the provider's
short code ("RateLimitError (HTTP 429 Too Many Requests, credit_balance_exhausted)"): its text is the reply's
words, which can repeat what the service was sent, and a library that quotes them in one version writes them
bare in the next.
Where the failure comes from a computation on the data, log the kind alone (:func:`exception_kind`): a text can
hold a value that no quote surrounds ("KeyError: 990017", "year must be in 1..9999, not 12021").

### def `_traceback_lines` (logging_config.py)

- **Arguments**: `exc: BaseException, lines: list[str], seen: set[int]`

- **Returns**: `None`

No description available.

### def `traceback_without_values` (logging_config.py)

- **Arguments**: `exc: BaseException`

- **Returns**: `str`

The traceback of ``exc`` for the log: the frames of every exception of its chain as Python writes them (the
files, the lines and the code's own text), and each exception by its kind alone, the members of a group
included. Neither its text nor its notes: Python's own last line holds the text whole, and the error is most
often one on the data, whose text can hold a value no quote surrounds.

### def `_kind` (logging_config.py)

- **Arguments**: `value: Any`

- **Returns**: `Any`

No description available.

### def `_without_exception_text` (logging_config.py)

- **Arguments**: `record: logging.LogRecord`

- **Returns**: `None`

No description available.

### def `records_without_values` (logging_config.py)

- **Arguments**: ``

- **Returns**: `None`

Every log record of this process, whichever logger writes it, without the text of an exception: an exception
given as the message or as an argument is written by its kind alone, and so is each exception of a traceback
(:func:`traceback_without_values`), which then leaves the record. This is the net for what the application did
not word itself, above all a page's uncaught error, most often one on the data. Done when the record is made,
not on a handler: Streamlit's loggers have their own handlers and do not propagate, so the traceback of a page's
uncaught error ("Uncaught app execution") never passes the root handlers' filters; a library's logger is covered
the same way. A text already formatted into the message (an f-string, ``str(exc)``) cannot be undone here: the
application's own calls never do it (see the module's docstring), a library's may. Installed once per process
(:func:`configure_logging`); a second call changes nothing.

### def `configure_logging` (logging_config.py)

- **Arguments**: `level: ComplexType`

- **Returns**: `None`

Configure the root logger from ``CMP_LOG_LEVEL`` (default INFO), and every record of the process without an
exception's values (:func:`records_without_values`). Safe to call repeatedly.

---

## missforest.py

_No module description._

**Imports**:
`warnings`, `collections.abc.Iterable`, `copy.deepcopy`, `typing.Any`, `numpy`, `pandas`, `sklearn.base.BaseEstimator`, `tqdm.tqdm`, `biostats._types.RANDOM_STATE`, `utils.miss_forest._errors.NotFittedError`, `utils.miss_forest._label_encoding._label_encoding`, `utils.miss_forest._label_encoding._rev_label_encoding`, `utils.miss_forest._metrics.nrmse`, `utils.miss_forest._metrics.pfc`, `utils.miss_forest._validate._is_estimator`, `utils.miss_forest._validate._validate_single_datatype_features`

### class `MissForest` (missforest.py)

**Attributes**:

classifier : Union[Any, BaseEstimator]
    Estimator that predicts missing values of categorical columns.
regressor : Union[Any, BaseEstimator]
    Estimator that predicts missing values of numerical columns.
initial_guess : str
    Determines the method of initial imputation.
max_iter : int
    Maximum iterations of imputing.
early_stopping : bool
    Determines if early stopping will be executed.
categorical_columns : list
    All categorical columns of given dataframe `x`.
numerical_columns : list
    All numerical columns of given dataframe `x`.
_is_fitted : bool
    A state that determines if an instance of `MissForest` is fitted.

**Methods**:

_get_missing_rows(x: pd.DataFrame)
    Gather the indices of any rows that have missing values.
_get_map_and_rev_map(self, x: pd.DataFrame)
    Gets the encodings and the reverse encodings of categorical variables.
_compute_initial_imputations(self, x: pd.DataFrame,
                                 categorical: Iterable[Any])
    Computes and stores the initial imputation values for each feature
    in `x`.
_initial_impute(x: pd.DataFrame,
                    initial_imputations: Dict[Any, Union[str, np.float64]])
    Imputes the values of features using the mean or median for
    numerical variables; otherwise, uses the mode for imputation.
_add_unseen_categories(x, mappings)
    Updates mappings and reverse mappings based on any unseen categories
    encountered.
fit(self, x: pd.DataFrame, categorical: Iterable[Any] = None)
    Checks if the arguments are valid and initializes different class
    attributes.
transform(self, x: pd.DataFrame)
    Imputes all missing values in `x`.
fit_transform(self, x: pd.DataFrame, categorical: Iterable[Any] = None)
    Calls class methods `fit` and `transform` on `x`.

**Methods:**

- **__init__**(`self, clf: ComplexType, rgr: ComplexType, initial_guess: str, max_iter: int, early_stopping, progress_bar`) -> `None`
  >
  > **Parameters**:
  >
  > clf : estimator object, default=None.
  >     This object is assumed to implement the scikit-learn estimator api.
  > rgr : estimator object, default=None.
  >     This object is assumed to implement the scikit-learn estimator api.
  > max_iter : int, default=5
  >     Determines the number of iteration.
  > initial_guess : str, default=`median`
  >     If `mean`, initial imputation will be the mean of the features.
  >     If `median`, initial imputation will be the median of the features.
  > early_stopping : bool
  >     Determines if early stopping will be executed.
  >
  >
  > **Raises**:
  >
  > ValueError
  >     - If argument `clf` is not an estimator.
  >     - If argument `rgr` is not an estimator.
  >     - If argument `initial_guess` is not a str.
  >     - If argument `initial_guess` is neither `mean` nor `median`.
  >     - If argument `max_iter` is not an int.
  >     - If argument `early_stopping` is not a bool.

- **_get_missing_rows**(`x: pd.DataFrame`) -> `dict[ComplexType]`
  > Gather the indices of any rows that have missing values.
  >
  >
  > **Parameters**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     Dataset (features only) that needs to be imputed.
  >
  >
  > **Returns**:
  >
  > missing_rows : dict
  >     Dictionary containing features with missing values as keys,
  >     and their corresponding indices as values.

- **_get_map_and_rev_map**(`self, x: pd.DataFrame`) -> `ComplexType`
  > Gets the encodings and the reverse encodings of categorical
  > variables.
  >
  >
  > **Parameters**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     Dataset (features only) that needs to be encoded.
  >
  >
  > **Returns**:
  >
  > mappings : dict
  >     Dictionary containing the categorical variables as keys and
  >     their corresponding encodings as values.
  > rev_mappings : dict
  >     Dictionary containing the categorical variables as keys and
  >     their corresponding reverse encodings as values.

- **_compute_initial_imputations**(`self, x: pd.DataFrame, categorical: Iterable[Any]`) -> `dict[ComplexType]`
  > Computes and stores the initial imputation values for each feature
  > in `x`.
  >
  >
  > **Parameters**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     The dataset consisting solely of features that require imputation.
  > categorical : Iterable[Any]
  >     An iterable containing identifiers for all categorical features
  >     present in `x`.
  >
  >
  > **Raises**:
  >
  > ValueError
  >     - Raised if any feature specified in the `categorical` argument
  >     does not exist within the columns of `x`.
  >     - Raised if the `initial_guess` argument is provided and its
  >     value is neither 'mean' nor 'median'.

- **_initial_impute**(`x: pd.DataFrame, initial_imputations: dict[ComplexType]`) -> `pd.DataFrame`
  > Imputes the values of features using the mean or median for
  > numerical variables; otherwise, uses the mode for imputation.
  >
  >
  > **Parameters**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     Dataset (features only) that needs to be imputed.
  > initial_imputations : dict
  >     Dictionary containing initial imputation values for each feature.
  >
  >
  > **Returns**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     Imputed dataset (features only).

- **_add_unseen_categories**(`x, mappings`) -> `ComplexType`
  > Updates mappings and reverse mappings based on any unseen
  > categories encountered.
  >
  >
  > **Parameters**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     The dataset consisting solely of features that require imputation.
  > mappings : dict
  >     A dictionary mapping categorical variables to their encoded
  >     representations.
  >
  >
  > **Returns**:
  >
  > rev_mappings : dict
  >     A dictionary mapping categorical variables to their original
  >     values, effectively serving as the reverse of the `mappings`
  >     parameter.
  > updated_mappings : dict
  >     An updated dictionary reflecting the latest mappings between
  >     categorical variables and their encoded representations,
  >     incorporating any new categories encountered during processing.

- **_is_stopping_criterion_satisfied**(`self, pfc_score: list[float], nrmse_score: list[float]`) -> `bool`
  > Checks if stopping criterion satisfied. If satisfied, return True.
  > Otherwise, return False.
  >
  >
  > **Parameters**:
  >
  > pfc_score : list[float]
  >     Latest 2 PFC scores.
  > nrmse_score : list[float]
  >     Latest 2 NRMSE scores.
  >
  >
  > **Returns**:
  >
  > bool
  >     True, if stopping criterion satisfied.
  >     False, if stopping criterion not satisfied.

- **_update_progress**(`self`) -> `None`
  > No description available.

- **fit**(`self, x: pd.DataFrame, categorical: Iterable[Any]`) -> `None`
  > Checks if the arguments are valid and initializes different class
  > attributes.
  >
  >
  > **Parameters**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     Dataset (features only) that needs to be imputed.
  > categorical : Iterable[Any], default=None
  >     All categorical features of x.
  >
  >
  > **Returns**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     Reverse label-encoded dataset (features only).
  >
  >
  > **Raises**:
  >
  > ValueError
  >     - If argument `x` is not a pandas DataFrame, NumPy array, or
  >       list of lists.
  >     - If argument `categorical` is not a list of strings or NoneType.
  >     - If argument `categorical` is NoneType and has a length of
  >       less than one.
  >     - If there are inf values present in argument `x`.
  >     - If there are one or more columns with all rows missing.

- **transform**(`self, x: pd.DataFrame`) -> `pd.DataFrame`
  > Imputes all missing values in `x`.
  >
  >
  > **Parameters**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     Dataset (features only) that needs to be imputed.
  >
  >
  > **Returns**:
  >
  > pd.DataFrame
  >     - Before last imputation matrix, if stopping criterion is
  >       triggered.
  >     - Last imputation matrix, if all iterations are done.
  >
  >
  > **Raises**:
  >
  > NotFittedError
  >     If `MissForest` is not fitted.
  > ValueError
  >     If there are no missing values in `x`.

- **fit_transform**(`self, x: pd.DataFrame, categorical: Iterable[Any]`) -> `pd.DataFrame`
  > Calls class methods `fit` and `transform` on `x`.
  >
  >
  > **Parameters**:
  >
  > x : pd.DataFrame of shape (n_samples, n_features)
  >     Dataset (features only) that needs to be imputed.
  > categorical : Iterable[Any], default=None
  >     All categorical features of `x`.
  >
  >
  > **Returns**:
  >
  > pd.DataFrame of shape (n_samples, n_features)
  >     Imputed dataset (features only).

### def `default_learners` (missforest.py)

- **Arguments**: ``

- **Returns**: `tuple[ComplexType]`

Deterministic LightGBM learners (audit S16): seeded, single-threaded histogram construction. LightGBM is in the
optional `ml` extra (follow-up programme M4), so it is imported only when MissForest is used.

---

## multipage.py

_Loader entry points used by the pages. Parsing lives in :mod:`ingest.loaders`, the engine the import and the
replay use, so a file read here, by upload or by path, gives the table the replay will read again. Each table
carries the options it was parsed with in ``df.attrs["parse_options"]``, for the step that records it. This module
has no Streamlit dependency (pages render their own messages)._

**Imports**:
`__future__.annotations`, `hashlib`, `logging`, `typing.Any`, `pandas`, `core.state.ParseOptions`, `ingest.loaders.LoadResult`, `ingest.loaders.excel_sheet_names`, `ingest.loaders.file_kind`, `ingest.loaders.read_path`, `ingest.loaders.read_table`, `ingest.loaders.detect_encoding`, `utils.config_loader.create_empty_config`

### def `detect_encoding` (multipage.py)

- **Arguments**: `file_content: bytes, num_lines: int`

- **Returns**: `str`

Encoding of ``file_content`` (UTF-8, then Windows-1252, then charset-normalizer).

### def `_with_options` (multipage.py)

- **Arguments**: `result: LoadResult`

- **Returns**: `pd.DataFrame`

The table, carrying the options it was parsed with (recorded by the step that uses it, for the replay).

### def `load_bytes` (multipage.py)

- **Arguments**: `data: bytes, name: str, options: ComplexType`

- **Returns**: `pd.DataFrame`

The table in ``data``, a file's bytes already read (``name`` gives its kind), read as a file of that name is
read by path (a workbook gives its first sheet): what is checksummed is then what is parsed.

### def `load_dataframe` (multipage.py)

- **Arguments**: `uploaded_file: Any, options: ComplexType`

- **Returns**: `ComplexType`

DataFrame from a Streamlit upload or a file path, read with ``options`` (the ones the user chose in
``ui.components.csv_options``; detected when omitted). A multi-sheet workbook uploaded returns the sentinel
``{"__multi_sheet__": True, "sheet_names": [...]}`` so the caller can ask which sheets to load; a workbook read
by path gives its first sheet, as the replay does. A file that cannot be read by path raises.

### def `_load_excel_with_selection` (multipage.py)

- **Arguments**: `file_bytes: bytes, sheet_names: list, selected_sheets: list, merge_key: ComplexType`

- **Returns**: `ComplexType`

One sheet, or several merged on ``merge_key`` (outer join) or stacked when no key is given.

### def `get_file_hash` (multipage.py)

- **Arguments**: `uploaded_file: Any`

- **Returns**: `str`

MD5 of the upload's content.

---

## numbers.py

_How a number is written in a plan, in a sentence and in a result of the analysis pages, and in the blocks the Word
dossier writes from a result's record: one rule, so that a number is not written two ways on one screen, nor one way
on the screen and another in the document. No Streamlit and no first-party import: the plans
(ui.guidance.measures), the readings (ui.guidance.interpretation) and the screens (app_pages.analysis_layout) write
through it by ``ui.guidance.numbers``, the dossier's blocks (manage.report_tables) from here.

- A number alone: three significant figures for its decimals, thousands grouped, the whole part kept, no exponent.

- An estimate with its interval: the same decimals for the three, those the bounds need, never more than one
  beyond what the estimate needs.

- A half is rounded away from zero, as a reader of the unrounded number expects._

**Imports**:
`__future__.annotations`, `math`, `collections.abc.Sequence`, `decimal.ROUND_HALF_UP`, `decimal.Decimal`, `typing.Any`

### def `known` (numbers.py)

- **Arguments**: `value: Any`

- **Returns**: `bool`

Whether ``value`` is a number with a value: not None, not missing, not infinite.

### def `decimals` (numbers.py)

- **Arguments**: `value: float, digits: int`

- **Returns**: `int`

The decimals that give ``value`` ``digits`` significant figures.

### def `fixed` (numbers.py)

- **Arguments**: `value: Any, places: int`

- **Returns**: `str`

``value`` with ``places`` decimals: thousands grouped, a half rounded away from zero (the built-in rounding goes
to the even digit: 60,962.5 read "60,962" and 1,235.5 "1,236"), and no sign on a zero ("-0.00"). "n/a" without
a value.

### def `number` (numbers.py)

- **Arguments**: `value: Any, digits: int`

- **Returns**: `str`

A number as a plan, a sentence or a result writes it: ``digits`` significant figures for its decimals, "n/a"
when it has no value. Thousands are grouped at any size, the whole part is never rounded (60,962.5 read
"61,000", and two means 1,200 apart read "243,700 to 244,900" beside "a change of 1,230"), and no exponent is
written (0.00001 read "0", 93,656 "+9.37e+04", and a plan said that a score "runs from 174 to 2.802e+04").

### def `together` (numbers.py)

- **Arguments**: `estimates: Sequence[Any], bounds: Sequence[Any], digits: int`

- **Returns**: `int`

The decimals of numbers written together, an estimate and the bounds of its interval: those the bounds need for
``digits`` significant figures, never more than one beyond what the estimate needs. An estimate of 0, or none,
leaves the bounds to decide; without bounds the estimate decides.

With the decimals of the number nearest 0 for all, a result got more digits the nearer it was to "no difference"
or to p = 0.05, which the data do not carry: "-0.0711, 95% CI -0.6941 to 0.5518" (now "-0.071, -0.694 to
0.552"), "0.50000, 95% CI 0.00847 to 9.60453" (now "0.5000, 0.0085 to 9.6045"). Each rounded on its own, a
rate ratio read "3.12, 95% CI 0.996 to 12.935", which stays "3.125".

### def `span` (numbers.py)

- **Arguments**: `lower: Any, upper: Any, digits: int`

- **Returns**: `str`

"0.902 to 0.953": two numbers written with the same decimals, those the one nearer 0 needs for ``digits``
significant figures (each rounded on its own, an interval read "-9 to -7.38"); a percentage with one decimal.

### def `interval` (numbers.py)

- **Arguments**: `ci: Any, digits: int`

- **Returns**: `str`

"95% CI 0.902 to 0.953" from an interval object; "" without one, or without bounds ("95% CI n/a% to n/a%"
stood beside a predictive value that has no value).

### def `with_interval` (numbers.py)

- **Arguments**: `estimate: Any, ci: Any, digits: int`

- **Returns**: `tuple[ComplexType]`

An estimate and its interval written with the same decimals: ("3.125", "95% CI 0.996 to 12.935"). The decimals
are those of :func:`together`, or ``places`` when the three are of a kind that has its own (three for an AUC, a
kappa, an ICC). An estimate or an interval without a value is said for itself.

### def `alike` (numbers.py)

- **Arguments**: ``

- **Returns**: `list[str]`

Numbers that are read together, written with the same decimals (:func:`together`): the first ``estimates`` of
them are estimates, the others the bounds of their intervals. Two limits of agreement read "-8.19 to 20.17" over
"95% CI 19.4 to 21.0", and "20.2" in the figure's legend. A number without a value reads "n/a".

### def `percent` (numbers.py)

- **Arguments**: `value: Any, digits: int`

- **Returns**: `str`

A share as a percentage: "86.1%"; "n/a" without a value.

### def `share_decimals` (numbers.py)

- **Arguments**: `share: Any`

- **Returns**: `int`

The decimals of a share written as a percentage, with its bounds and its reference: those that give two
significant figures to whichever is smaller, the share or its distance to 100%, and one at least. At one decimal,
24 of 50,000 read "0.0%" against a reference of "0.0%" beside p < 0.001, and 9,999 of 10,000 "100.0%". A share
of exactly 0 or 1 leaves ``others`` (its bounds, its reference) to decide.

### def `share_parts` (numbers.py)

- **Arguments**: `value: Any, ci: Any`

- **Returns**: `tuple[ComplexType]`

A share and the bounds of its interval, as percentages with the same decimals: ("40.8%", "34.5% to 47.6%"); ""
for an interval without bounds, "n/a" for a share without a value. One rule for a result's headline, its table
of every measure and the dossier's block: the block read "0.861 | 0.781 to 0.916" under a page that read 86.1%
(95% CI 78.1% to 91.6%).

The decimals are those of :func:`share_decimals`, then those that tell the two bounds apart, and each of the
three from 0% and from 100%, six at most: "100.0% (95% CI 100.0% to 100.0%)" stood for a negative predictive
value at a prevalence of 1 in 2,500, and "more than 99.9% (95% CI 99.9% to 100.0%)" for 9,990 of 9,991, whose
upper bound is 99.998%. Past six decimals, a share below 100% is still never written as 100% nor one above 0 as
0% (the rule of "more than 99 of 100 pairs").

### def `ratio_parts` (numbers.py)

- **Arguments**: `value: Any, ci: Any`

- **Returns**: `tuple[ComplexType]`

A ratio and the bounds of its interval, as a row of measures writes them: the same decimals for the three
(:func:`with_interval`: "0.164", "0.100 to 0.266"; the dossier's block read "0.1 to 0.266"), the ratio alone
without an interval, "n/a" without a value. At a zero cell, the one bound the data leave ("0" stood alone, and
"n/a" for a ratio without an upper bound). An interval whose upper bound is more than ``WIDE`` times its lower
one: three significant figures for each of the three.

### def `area_parts` (numbers.py)

- **Arguments**: `value: Any, ci: Any`

- **Returns**: `tuple[ComplexType]`

An area under the ROC curve and the bounds of its interval, with the same decimals: three ("0.921", "0.897 to
0.946"; "0.073, 95% CI 0.0473 to 0.0981" stood for an area below 0.1), and those that tell each of the three
from 0 and from 1, six at most: an area of 0.9996 read "1.000". "" for an interval without bounds, "n/a" for an
area without a value.

### def `prevalence_text` (numbers.py)

- **Arguments**: `prevalence: float`

- **Returns**: `str`

A prevalence typed, as a percentage with the figures it has: 1 in 2,500 read "0.0%".

### def `p_text` (numbers.py)

- **Arguments**: `p: Any`

- **Returns**: `str`

A p-value as a sentence writes it after "p": "< 0.001", "= 0.017"; "n/a" when it was not computed. Next to 0.05
it takes the decimals that tell it from 0.05: 0.0499 and 0.0501 both read "= 0.050", and 0.04996 "= 0.0500".
A half is rounded away from zero, as every number here: McNemar's exact p of 0.0625 read "= 0.062".

---

## optional.py

_Optional dependency groups (the extras of pyproject.toml, follow-up programme M4): which are installed, and what to
tell the user when a feature needs one that is not.

- ``ai``: LLM connectors, document library and vector databases (variable map, documents, AI suggestions);

- ``ml``: MissForest imputation (LightGBM), UMAP and FAMD (prince);

- ``survival``: the proportional-hazards test and the concordance of the Cox model (lifelines).

The statistics engine, the data pipeline and the analysis pages need none of them._

**Imports**:
`__future__.annotations`, `importlib.util`, `functools.cache`

### def `available` (optional.py)

- **Arguments**: `module: str`

- **Returns**: `bool`

True when ``module`` can be imported (checked without importing it).

### def `extra_installed` (optional.py)

- **Arguments**: `extra: str`

- **Returns**: `bool`

No description available.

### def `method_available` (optional.py)

- **Arguments**: `method: str`

- **Returns**: `bool`

False for a method whose optional library is missing (MissForest, UMAP, FAMD).

### def `available_methods` (optional.py)

- **Arguments**: `methods: list[str]`

- **Returns**: `tuple[ComplexType]`

The methods that can run here, and those left out because their optional library is missing.

### def `missing_message` (optional.py)

- **Arguments**: `feature: str, extra: str`

- **Returns**: `str`

No description available.

### def `missing_methods_message` (optional.py)

- **Arguments**: `methods: list[str]`

- **Returns**: `str`

No description available.

---

## settings.py

_The application's settings: one validated object, read from the environment (M5b, step 3).

Every setting the application reads is a field here, under the name of its environment variable, which does not
change. ``load_settings()`` runs first in ``main.py`` and ``manage_users.py``: it loads ``.env`` into the environment
(a variable already set wins), so that every part of the process sees the same values, the log redaction and the
worker process of a parallel imputation included; then it validates every setting, and stops start-up with the name
of each wrong one, never its value.

``get_settings()`` returns the settings of the current environment. It validates again only when one of their
variables has changed, so that a test that sets one sees it at once. Secrets are ``SecretStr``: printed, they show
``**********``. ``core`` and ``biostats`` never read settings: they receive values as parameters._

**Imports**:
`__future__.annotations`, `functools`, `logging`, `os`, `re`, `threading`, `dataclasses.dataclass`, `pathlib.Path`, `typing.Literal`, `urllib.parse.urlparse`, `pydantic.Field`, `pydantic.SecretStr`, `pydantic.ValidationError`, `pydantic.field_validator`, `pydantic_settings.BaseSettings`, `pydantic_settings.SettingsConfigDict`

### class `SettingsError` (settings.py)

Settings that cannot be used. The message names each wrong variable, never its value.

### class `_Section` (settings.py)

One group of settings, each field read from the environment variable named by its alias.

**Methods:**

- **_strip**(`cls, value: object, info`) -> `object`
  > No description available.

### class `_Names` (settings.py)

A section whose engine and provider names are compared in lower case, as their readers did.

**Methods:**

- **_lower**(`cls, value: object, info`) -> `object`
  > No description available.

### class `PathsSection` (settings.py)

No description available.

### class `LoggingSection` (settings.py)

No description available.

**Methods:**

- **_upper**(`cls, value: object`) -> `object`
  > No description available.

### class `IAMSection` (settings.py)

No description available.

### class `AISection` (settings.py)

No description available.

**Methods:**

- **_address**(`cls, value: str`) -> `str`
  > No description available.

- **_addresses**(`cls, value: str`) -> `str`
  > No description available.

- **ollama_address_list**(`self`) -> `list[str]`
  > The deployment's Ollama addresses, each once: OLLAMA_BASE_URL first, then CMP_OLLAMA_ADDRESSES in order.

- **key**(`self, variable: ComplexType`) -> `ComplexType`
  > The server's API key held by the setting ``variable`` (GOOGLE_API_KEY...: each AI provider declares its own,
  > manage.rag.providers), or None; a setting that is not a key gives None.

### class `VectorStoreSection` (settings.py)

No description available.

**Methods:**

- **_address**(`cls, value: ComplexType`) -> `ComplexType`
  > No description available.

- **qdrant_address_list**(`self`) -> `list[str]`
  > The deployment's Qdrant server (CMP_QDRANT_URL) as offered (https when written without a scheme and the
  > server's key is set, as the client reads it); none when it is not set.

### class `GraphSection` (settings.py)

No description available.

### class `StatisticsSection` (settings.py)

No description available.

### class `SharingSection` (settings.py)

No description available.

### class `FormulasSection` (settings.py)

No description available.

### class `DevelopmentSection` (settings.py)

No description available.

### class `Settings` (settings.py)

No description available.

### def `_parsed` (settings.py)

- **Arguments**: `value: str`

- **Returns**: `None`

``urlparse(value)``, whose own error can quote the address (a full-width "@" leaves a password in it): refused
with a message that never does.

### def `_no_credentials` (settings.py)

- **Arguments**: `value: ComplexType`

- **Returns**: `ComplexType`

An address without a user name or password: it is shown to every user in Settings, and logged.

### def `server_address` (settings.py)

- **Arguments**: `value: ComplexType`

- **Returns**: `str`

The address of a server Settings offers (an Ollama service), as offered: ``http`` or ``https``, a host, an optional
port and path, "http://" when no scheme is written (as Ollama's client reads it), the scheme and the host in lower
case, no "/" at the end. Refused with a ValueError whose message never holds the value (an address may carry a
password): a character outside ASCII (an international name is written in its ``xn--`` form), a space, a user name
or password, a query or fragment, another scheme, no host, a port out of range, more than 200 characters.

### def `qdrant_address` (settings.py)

- **Arguments**: `value: str, api_key: object`

- **Returns**: `str`

A Qdrant server's address as offered, read as qdrant-client reads it: written without a scheme, https when it is
given an API key, else http (manage.vectorstores.qdrant_index.explicit_address); then :func:`server_address`.

### def `_validate` (settings.py)

- **Arguments**: ``

- **Returns**: `Settings`

No description available.

### def `get_settings` (settings.py)

- **Arguments**: ``

- **Returns**: `Settings`

The settings of the current environment, validated again only when one of their variables has changed.

### def `_settings_of` (settings.py)

- **Arguments**: `raw: tuple[ComplexType]`

- **Returns**: `Settings`

The settings validated for one state of their variables (``raw``): two sessions racing only validate twice.

### def `_unread_streamlit_files` (settings.py)

- **Arguments**: `app_folder: ComplexType`

- **Returns**: `list[str]`

Where a Streamlit secrets file exists, named without its path (the path names the server's account).

### def `load_settings` (settings.py)

- **Arguments**: `env_file: ComplexType`

- **Returns**: `Settings`

Start-up: load ``env_file`` (a ``.env``) into the environment, once per process, a variable already set winning;
warn, once, about a ``.streamlit/secrets.toml``, which is not read (the settings have one source); then validate
every setting. Raises SettingsError naming each wrong variable, never its value.

### def `secret_values` (settings.py)

- **Arguments**: `min_length: int`

- **Returns**: `list[str]`

The values of the secret variables of the environment (names ending in API_KEY, _SECRET or _PASSWORD), for the
log redaction: read as they are, never validated, so that a wrong setting cannot stop the redaction.

### def `reset_settings` (settings.py)

- **Arguments**: ``

- **Returns**: `None`

Forget the settings and the .env files already loaded (tests).

---

## statistics_utils.py

_Statistics Utilities.

Functions for statistical analysis including normality tests._

**Imports**:
`datetime`, `numpy`, `pandas`, `pyarrow`, `scipy.stats`

### def `sanitize_dataframe_for_arrow` (statistics_utils.py)

- **Arguments**: `df: ComplexType`

- **Returns**: `ComplexType`

Sanitize a pandas DataFrame so it can be converted to PyArrow without ArrowInvalid errors.

Ensures columns containing mixed types (e.g. numeric values mixed with Timestamp or Timedelta objects)
are safely converted to uniform types (such as strings), while preserving purely numeric and boolean dtypes.

Args:
    df: Input pandas DataFrame to sanitize.

Returns:
    pd.DataFrame | None: Sanitized DataFrame guaranteed to be compatible with PyArrow and Streamlit.

### def `normality_test` (statistics_utils.py)

- **Arguments**: `column, method`

- **Returns**: `None`

Perform specified normality test on a column and return the p-value.

Args:
    column: pandas Series with numeric data
    method: One of 'shapiro', 'dagostino', 'ks', or 'anderson'

Returns:
    float: p-value or np.nan if test fails

---

## visualization_utils.py

_No module description._

**Imports**:
`logging`, `re`, `numpy`, `pandas`, `plotly.colors`, `plotly.figure_factory`, `plotly.graph_objects`, `matplotlib.colors.to_rgba`, `scipy.stats`, `scipy.stats.zscore`, `biostats.descriptive.mean_interval_bounds`, `utils.numbers.p_text`

### def `compute_pairwise_stats` (visualization_utils.py)

- **Arguments**: `data_list, group_labels, test_type, correction_method, alpha`

- **Returns**: `None`

Pairwise comparisons for plot overlays, through the biostats engine so that brackets use the same
family and correction as the summary table (audit S6). Parametric = pairwise Welch t, non-parametric =
pairwise Mann-Whitney; the automatic strategy follows the Welch-first policy.

### def `compute_significant_pairs` (visualization_utils.py)

- **Arguments**: `data_list, test_type, correction_method, alpha, p_value_func`

- **Returns**: `None`

Wrapper for backward compatibility. Returns list of (i, j, p_adj).

### def `create_clustermap_streamlit` (visualization_utils.py)

- **Arguments**: `df, value_cols, sample_col, group_col, row_group_map, transformation, cluster_cols, cluster_rows, show_row_dendrogram, show_col_dendrogram, show_row_labels, show_col_labels, figsize, font_scale, cmap, row_group_title`

- **Returns**: `None`

Generates a clustermap figure for Streamlit using Plotly.
Supports wide format:
- value_cols: List of numeric columns (Features)

- sample_col: Column identifying samples (Columns of heatmap)

- group_col: Column for grouping/coloring samples

- row_group_map: Dict or Series mapping feature names to groups (for row coloring)

- row_group_title: The title of the legend of those groups (lines broken with <br>), or None: what the groups
  are is said once there, so that each entry stays short and the legend leaves the map its width

- figsize: Tuple (width, height) or None for auto-size (interpreted as relative scale for Plotly)

- font_scale: Scaling factor for fonts

- cmap: Colormap name

### def `bracket_levels` (visualization_utils.py)

- **Arguments**: `pairs`

- **Returns**: `None`

Each pair ``(i, j, p)`` with the level its bracket is drawn on: ``(low, high, p, level)``. The shortest spans are
lowest, and two pairs whose spans do not meet share a level (a bracket is drawn 0.1 short of its two boxes, so
the pairs of neighbours a-b and b-c stand side by side, and a-c above them).

### def `too_many_pairs_text` (visualization_utils.py)

- **Arguments**: `pairs, adjusted`

- **Returns**: `None`

What a box or violin plot writes in place of its brackets when the pairs under 0.05 are more than MAX_BRACKETS:
their number, on which p-value, and that they are not drawn. On two short lines: it stands in one plot of a row.

### def `add_significance_annotations` (visualization_utils.py)

- **Arguments**: `fig, data_list, significant_pairs, row, col, plot_height, adjusted`

- **Returns**: `None`

The brackets of the pairs given, each with its p-value above it ("p = 0.012", "p < 0.001"), and the number of
pairs drawn. ``adjusted`` says that the p-values given are adjusted for the number of pairs: each label then
reads "adj. p = 0.012", on the figure itself, which is exported without the page's caption. The lines are in a
colour that reads on the light and on the dark background, and the labels take the figure's own text colour. The
levels (``bracket_levels``) are at least BRACKET_STEP_PX apart in a plot ``plot_height`` pixels high. With more
than MAX_BRACKETS pairs none is drawn and 0 is returned: the figure then says so above its boxes, with the
number of pairs (the sentence was under the figure on the page only, and an exported figure without a bracket
read as no pair under 0.05).

The brackets and their labels were black: on the dark background they could not be seen, so a figure read as
marking no pair. Each pair took a level of its own, 7% of the data's range apart, in the order of the p-values:
with three pairs each label lay on the bracket above it. The stars repeated the p-value beside them.

### def `create_boxplot_with_significance_streamlit` (visualization_utils.py)

- **Arguments**: `df, group_col, value_col, significant_pairs, title, y_label, palette, width, height, font_family, font_size, template, adjusted`

- **Returns**: `None`

Create box plot with significance brackets for Streamlit.
Uses df, group_col, value_col instead of lists.
Significant pairs are pre-computed externally; ``adjusted`` says that their p-values are adjusted ones.

### def `adjust_color_to_rgba` (visualization_utils.py)

- **Arguments**: `color, transparency`

- **Returns**: `None`

Converts a color (hex or rgb format) to an RGBA string with the specified transparency.

### def `get_figure_column_names` (visualization_utils.py)

- **Arguments**: `fig, df`

- **Returns**: `None`

Extracts the column names or data-related attributes from a Plotly figure
and checks if they match any columns in the provided DataFrame (df).

### def `convert_to_datetime_or_timedelta` (visualization_utils.py)

- **Arguments**: `df, col`

- **Returns**: `None`

No description available.

### def `_resample_frequency` (visualization_utils.py)

- **Arguments**: `df, x_col, time_granularity`

- **Returns**: `None`

The pandas frequency of a period of the line plot: of durations, or of dates.

### def `resample_means` (visualization_utils.py)

- **Arguments**: `df, x_col, y_col, color_col, time_granularity, level`

- **Returns**: `None`

The mean of ``y_col`` in each period of ``x_col`` (and in each group of ``color_col``, unless it is "None"), with
the confidence interval of that mean: mean +/- t(1 - alpha / 2, n - 1) x SD / sqrt(n) of the period's own values.
One row per period: ``x_col``, the group, ``y_col`` (the mean), ``n`` (its number of values), ``ci_low`` and
``ci_high``. A period with one value, or whose values are all equal, has a mean and no interval; a period with no
value has neither, and keeps its row, so that the line breaks there. The interval is the one the Analyze page
draws for a group (``biostats.descriptive.mean_interval_bounds``).

The line plot drew, around every point, one band of half-width z x SD(the plotted points) / sqrt(their number):
the standard error of the whole series' mean, which is the interval of no plotted value (for 24 monthly means of 5
values of SD 15 it gave +/- 3.0 where a monthly mean's interval was about +/- 18.6).

### def `mean_interval_figure` (visualization_utils.py)

- **Arguments**: `table, x_col, y_col, color_col, colors, level, title`

- **Returns**: `None`

The line of each period's mean with the confidence interval of that mean as a band, from ``resample_means``. The
band covers each run of periods that have an interval; a period on its own shows it as a vertical line. A period
with a single value, or with values that are all equal, has a point and no interval, which its tooltip says. A
period with no value has no point: the line and the band break there, as the plot without the interval does
(the rows without a value were dropped, and the band ran from March to May over an April with no value).

### def `resample_data` (visualization_utils.py)

- **Arguments**: `df, x_col, y_col, color_col, time_granularity, agg`

- **Returns**: `None`

No description available.

### def `create_qq_plot` (visualization_utils.py)

- **Arguments**: `data, title`

- **Returns**: `None`

Generates a Q-Q plot using Plotly to check for normality.

### def `create_bland_altman_plot` (visualization_utils.py)

- **Arguments**: `df, method1, method2, title`

- **Returns**: `None`

Bland-Altman plot with the bias, the limits of agreement (SD with ddof=1) and their confidence bands (audit S10).

### def `create_roc_curve` (visualization_utils.py)

- **Arguments**: `df, true_col, score_col, pos_label`

- **Returns**: `None`

Generates a ROC Curve.

### def `create_correlation_matrix_streamlit` (visualization_utils.py)

- **Arguments**: `data, cols, method, cmap, triangle, cluster_rows, cluster_cols, show_row_dendrogram, show_col_dendrogram`

- **Returns**: `None`

Generate an interactive correlation matrix using Plotly, with optional triangular masking and clustering.

### def `plot_nullity_matrix` (visualization_utils.py)

- **Arguments**: `df, row_id_col, cluster_cols, cluster_rows, show_dendrograms, show_row_labels, show_col_labels, figsize`

- **Returns**: `None`

Generates a Nullity Matrix (Clustermap style).

- Adapts figure size and font size to data density for readability.

- Zero gaps between components.

- Missing Count bar in %.

---
