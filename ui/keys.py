"""
The session keys that one part of the application writes and another reads (M5b, runtime).

Once only the open tab of a page runs (``st.tabs`` with ``on_change="rerun"``), a key that one tab writes and another
tab, or a later run, reads is how they share state. Each such key is declared here with its owner (the module that
writes it), its lifetime and the other modules that read it, so that the sharing stays visible. The lifetimes decide
what ``AppState`` clears: ``ui.state.DERIVED_KEYS`` and ``KEPT_ON_DATA_CHANGE`` are derived from them. A key the
code writes into the session without a declaration here is counted by a quality gate, and that count only falls.

Lifetimes:

- ``session``: kept for the whole session;
- ``page``: a widget's own state, kept while the user stays on its page (``reset_on_dataset``: also cleared when
  another dataset is loaded);
- ``dataset``: cleared when another dataset is loaded, kept when the same dataset changes;
- ``data_change``: cleared on any change of the data, and when another dataset is loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Lifetime = Literal["session", "page", "dataset", "data_change"]


@dataclass(frozen=True)
class Key:
    name: str
    owner: str  # the module that writes it
    lifetime: Lifetime
    readers: tuple[str, ...] = ()  # the other modules that read it
    note: str = ""
    reset_on_dataset: bool = (
        False  # a page key that AppState also clears when another dataset is loaded
    )


KEYS: tuple[Key, ...] = (
    # the dataset of the session, replaced when another is loaded (AppState.set_dataset), never cleared
    Key(
        "data",
        "ui.state",
        "session",
        (
            "app_pages.data_enrichment",
            "app_pages.data_monitoring",
            "app_pages.epidemiology",
            "app_pages.home",
            "app_pages.rag_sidebar",
            "app_pages.visualization",
            "app_pages.views.survival",
            "ui.progress",
        ),
        "the dataset: every row of the current data",
    ),
    Key(
        "dataset_ref",
        "ui.state",
        "session",
        ("ui.progress",),
        "where the dataset comes from (DatasetRef)",
    ),
    Key(
        "current_dataset_name",
        "ui.state",
        "session",
        ("app_pages.home", "ui.progress"),
        "the dataset's name, with its version",
    ),
    Key(
        "last_uploaded_file_hash",
        "ui.state",
        "session",
        note="the file read last: read again only when it changes",
    ),
    Key(
        "import_default_dayfirst",
        "ui.preferences",
        "session",
        (),
        "the user's saved choice of day-first dates, seeded once per session; read through "
        "ui.preferences.import_dayfirst, day first until the user chooses",
    ),
    Key(
        "study_strip_said",
        "ui.components.study",
        "page",
        note="the study definition strip's message, by strip, shown once after Save, Load or Delete revision",
    ),
    Key(
        "rag_qdrant_url",
        "app_pages.rag_sidebar",
        "page",
        note="Settings: the Qdrant server's address, seeded from the user's kept choice, else the server's setting",
    ),
    Key(
        "rag_upload_box",
        "app_pages.rag_sidebar",
        "session",
        note="Settings: how many times the document library's upload box was left once its files were stored: "
        "the box's key holds it, so that the next run draws an empty box",
    ),
    Key(
        "rag_stored_uploads",
        "app_pages.rag_sidebar",
        "session",
        note="Settings: the uploads of the document library's upload box that were stored, by their ids, so that "
        "each is stored once: a store cut by an error leaves the box its files, and a document removed from the "
        "library does not come back with them",
    ),
    Key(
        "rag_documents_just_stored",
        "app_pages.rag_sidebar",
        "session",
        note="Settings: the names of the documents stored from the upload box that the library's list has not "
        "drawn yet, so that a run cut right after a store still selects them and says so at the next one",
    ),
    Key(
        "rag_documents_shown",
        "app_pages.rag_sidebar",
        "session",
        note="Settings: the documents the library's list has shown in this session, each with whether the user's "
        "preferences hold it as set aside as far as this session knows: a document not shown yet joins the "
        "selection, and only the session's own changes are written to the file",
    ),
    Key(
        "rag_set_aside_tried",
        "app_pages.rag_sidebar",
        "session",
        note="Settings: the change of the documents set aside that the page could not keep in the user's "
        "preferences, so that it is tried once, not at each run of the page",
    ),
    Key(
        "rag_last_start",
        "app_pages.rag_sidebar",
        "session",
        note="Settings: what the last start of the AI engine did (its status, how far it went, the reason of a "
        "failure, the saved models it replaced), kept from the run of the click until the next run that draws "
        "the AI engine card: the page is then drawn from the engine as the start left it, and the outcome is "
        "said once",
    ),
    Key(
        "config",
        "ui.state",
        "session",
        ("app_pages.data_monitoring", "app_pages.data_enrichment"),
        "the study configuration: the criteria definitions (edited on Validate), the enrichments, the folders",
    ),
    Key(
        "_study_privacy",
        "ui.state",
        "session",
        note="a study's privacy choices, as their section, with the id of the study they are of: read for that "
        "study only and dropped when a dataset of another study is loaded; apart from the configuration, which "
        "stays for the next dataset and is written to files",
    ),
    Key(
        "_preferences",
        "ui.preferences",
        "session",
        note="the user's choices kept from the last session (manage.preferences), read once per session",
    ),
    Key(
        "_preferences_seeded",
        "ui.preferences",
        "session",
        note="the user whose preferences seeded this session",
    ),
    Key(
        "validate_tab",
        "app_pages.data_monitoring",
        "page",
        note="the open tab of Validate: only that tab runs",
    ),
    Key(
        "power_import_said",
        "app_pages.epidemiology",
        "data_change",
        note="the Power tab: what its last import of a result did (the result, the calculator opened, the note, "
        "whether the effect size was loaded), said under the import and under the calculator's effect size; gone "
        "with the results it read",
    ),
    # the inputs of the Power tab's calculators that the import of a result fills: each is a widget's own state, and
    # ui.guidance.analysis.power_prefill says which value a result gives it (it names the keys, POWER_KEYS, and
    # reads no session key: it is no reader). The page writes them through a variable (the keys power_prefill
    # returns), which the gate on undeclared keys cannot read: a test holds every key the import can write to this
    # list (tests/test_analysis_guidance.py)
    *(
        Key(
            name,
            "app_pages.epidemiology",
            "page",
            note="the Power tab: an input of a calculator, which the import of a result also fills",
        )
        for name in (
            "es_ttest",
            "ratio_ttest",
            "n1_ttest",
            "es_type_mwu",
            "es_input_Rank-Biserial r",
            "es_input_Cohen's d (approx)",
            "ratio_mwu",
            "n1_mwu",
            "es_type_anova",
            "es_anova",
            "k_anova",
            "n_per_group_anova",
            "es_type_kw",
            "es_kw",
            "k_kw",
            "n_per_group_kw",
            "es_type_chi2",
            "es_chi2_input",
            "n_total_chi2",
            "power_chi2_min_dim",
            "df_chi2",
        )
    ),
    # the two values the chi-square calculator keeps beside its inputs, which mirror them (the effect as Cohen's w,
    # the table's smaller dimension): kept for the session, filled by the import as well
    *(
        Key(
            name,
            "app_pages.epidemiology",
            "session",
            note=note,
        )
        for name, note in (
            ("chi2_w", "the Power tab: the chi-square calculator's effect size, as Cohen's w"),
            (
                "min_dim_chi2",
                "the Power tab: the smaller dimension of the chi-square calculator's table",
            ),
        )
    ),
    Key(
        "rules_earlier",
        "app_pages.data_monitoring",
        "session",
        readers=("ui.state",),  # cleared when the tutorial's configuration replaces the session's
        note="the criteria the session took from a configuration uploaded under the first rules, or stating none: "
        "by id, the version its file stated and the kind and definition loaded, kept while the session holds each "
        "as loaded and until the notice above Validate's tabs is dismissed (a file uploaded before the data is said "
        "once they come)",
    ),
    Key(
        "clean_tab",
        "app_pages.data_cleaning",
        "page",
        note="the open tab of Clean (Categories, Dates): only that tab runs",
    ),
    Key(
        "clean_done",
        "app_pages.clean_categories",
        "page",
        note="what the last recode added, by variable, said once after the rerun (take_done: the Clean page, and "
        "app_pages.clean_dialog under the variable on an analysis page). The dialog also sets the analysis pages' "
        "grouping and covariate widgets, whose keys each page passes it (t_group_col, surv_adjust ...)",
    ),
    Key(
        "clean_column",
        "app_pages.clean_categories",
        "page",
        note="Clean > Categories: the variable open in the editor; its selector is a new widget after each change of "
        "the data, so that its label says what Apply did",
        reset_on_dataset=True,
    ),
    Key(
        "clean_ai",
        "app_pages.clean_categories",
        "dataset",
        note="Clean > Categories: per column, what the AI engine was sent and proposed, the provider and model (the "
        "record names those two when a proposal is ticked); asked again once the column's values change",
    ),
    Key(
        "clean_ai_pending",
        "app_pages.clean_categories",
        "page",
        note="Clean > Categories: a Send just clicked (the values and the recipient previewed), made by the next run "
        "beside the heading, under a spinner, then removed",
        reset_on_dataset=True,
    ),
    Key(
        "clean_manual",
        "app_pages.clean_categories",
        "dataset",
        note="Clean > Categories: each column's choices (clean values, folds put back, what missing means, why a "
        "grouping) until Apply; cleared when another dataset is loaded, so a choice never follows the user there",
    ),
    Key(
        "home_tab",
        "app_pages.home",
        "page",
        note="the open tab of Statistics & correlations: only that tab runs",
    ),
    Key(
        "epi_tab",
        "app_pages.epidemiology",
        "page",
        note="the open tab of Hypothesis tests & epidemiology: only that tab runs; a button of the page opens a tab "
        "by setting it (the orientation, the 2x2 panel's way to the stratified analysis)",
    ),
    Key(
        "epi_map",
        "app_pages.analysis_guidance_ui",
        "page",
        note="the map 'Which tab do I need?' of Hypothesis tests & epidemiology, open or folded: one of its "
        "buttons folds it as it opens an analysis, which then stands in view",
    ),
    Key(
        "agree_cols",
        "app_pages.analysis_diagnostic",
        "page",
        note="Agreement of two measurements: the columns chosen, in the order the differences are taken; Swap turns "
        "the order round, and a column the data no longer hold leaves it",
    ),
    Key(
        "anomaly_check_done",
        "app_pages.data_monitoring",
        "dataset",
        note="Validate: the plausibility check's results stay shown after the click that ran it",
    ),
    Key(
        "inclusion_check_done",
        "app_pages.data_monitoring",
        "dataset",
        note="Validate: the same, for the inclusion criteria",
    ),
    Key(
        "validate_config_uploaded",
        "app_pages.data_monitoring",
        "page",
        note="Validate: what the uploaded configuration gave (loaded, with its notices, or why not), merged once by the "
        "uploader's callback, shown while the file stays in the uploader and dropped once it is empty",
    ),
    Key(
        "validity_outlier_method",
        "app_pages.data_quality_dashboard",
        "dataset",
        note="the outlier detection settings, read by the scorecard above them; kept wherever the data change",
    ),
    Key(
        "validity_outlier_params",
        "app_pages.data_quality_dashboard",
        "dataset",
        note="the parameters of that method",
    ),
    Key(
        "dq_run_under_way",
        "app_pages.data_quality_dashboard",
        "data_change",
        note="Completeness: the run under way (the scan of the whole dataset, or the analysis of one variable), "
        "from its start to its end; a run of the page that finds it knows the run before it did not reach its end "
        "(its Stop button, Streamlit's Stop, any other choice) and says so once; not said over other data",
    ),
    Key(
        "dq_kept_runs",
        "app_pages.data_quality_dashboard",
        "data_change",
        note="Completeness: the last result of the scan of the whole dataset and of the analysis of one variable, "
        "each with the choices it answers: shown while they are those of the page, whatever the correction",
    ),
    *(
        Key(
            control,
            "app_pages.data_quality_dashboard",
            "page",
            note="a control of those settings, read at the top of the dashboard by the scorecard",
            reset_on_dataset=True,
        )
        for control in (
            "validity_detection_method",
            "validity_iqr_mult",
            "validity_zscore_thresh",
            "validity_q_lower",
            "validity_q_upper",
        )
    ),
    Key(
        "rename_dict",
        "app_pages.home",
        "data_change",
        ("app_pages.data_insight",),
        "the renames pending in the Renaming tab, which the AI suggestions add to",
    ),
    Key(
        "epidemiology_results",
        "app_pages.epidemiology",
        "data_change",
        note="written by the Analysis tab, read by the Power tab to prefill it",
    ),
    Key(
        "epidemiology_group_col",
        "app_pages.epidemiology",
        "data_change",
        note="the grouping variable of those results",
    ),
    # the dataset's own state, which follows its trace: kept when it changes, cleared when another is loaded
    Key(
        "working_df",
        "ui.state",
        "dataset",
        (
            "app_pages.data_enrichment",
            "app_pages.data_insight",
            "app_pages.data_monitoring",
            "app_pages.document_insight",
            "app_pages.home",
            "app_pages.rag_sidebar",
        ),
        "the analysis population: the rows that the ticked criteria keep, which the analyses use",
    ),
    Key(
        "enriched_df",
        "ui.state",
        "dataset",
        ("app_pages.data_enrichment",),
        "the Enrich draft, before it is applied to the dataset",
    ),
    Key(
        "_mi",
        "ui.state",
        "dataset",
        note="the multiple imputation (StoredMI): its status follows the rows",
    ),
    Key(
        "_results",
        "ui.results",
        "dataset",
        note="the results: a stamped result goes stale on a change",
    ),
    Key(
        "_report",
        "ui.results",
        "dataset",
        note="the results added to the study dossier, stale like them",
    ),
    Key(
        "_report_typed",
        "ui.results",
        "dataset",
        note="the calculations from numbers typed added to the study dossier (JSON): never stale, gone with it",
    ),
    Key(
        "_held_tables",
        "ui.results",
        "dataset",
        note="the four counts (sorted, no name) of each accuracy result whose table the dossier does not write: a "
        "table typed that copies one is not written either",
    ),
    Key(
        "workflow_marks",
        "ui.progress",
        "dataset",
        note="the steps of the Start page done on this dataset",
    ),
    Key(
        "quality_history",
        "ui.progress",
        "dataset",
        note="the quality scores of this dataset as it changed",
    ),
    Key(
        "loaded_path",
        "app_pages.data_insight",
        "dataset",
        note="Variable map: the file of the saved version that is open, which Overwrite writes",
    ),
    Key(
        "last_enrichment_file_hash",
        "app_pages.data_enrichment",
        "dataset",
        note="Enrich: the enrichment file read last, read again only when it changes",
    ),
    # what a page computed on the data: cleared on any change of the data
    *(
        Key(name, owner, "data_change", note=note)
        for name, owner, note in (
            ("zscore_results", "app_pages.epidemiology", "Hypothesis tests: the z-score results"),
            (
                "zscore_config_key",
                "app_pages.epidemiology",
                "the settings those results were computed with",
            ),
            (
                "mwu_p_xy",
                "app_pages.epidemiology",
                "the Mann-Whitney effect size, for the Power tab",
            ),
            ("last_power_selected_groups", "app_pages.epidemiology", "the Power tab's groups"),
            ("last_power_group_col", "app_pages.epidemiology", "the Power tab's grouping variable"),
            (
                "univariate_cache",
                "app_pages.epidemiology",
                "the univariate tests, by their settings",
            ),
            ("fig_clustermap", "app_pages.visualization", "Visualize: the clustered heat map"),
            (
                "fig_clustermap_error",
                "app_pages.visualization",
                "why that heat map could not be drawn",
            ),
            (
                "preview_new_variable",
                "app_pages.data_enrichment",
                "Enrich: a new variable, before it is added",
            ),
            (
                "imputation_suggestions",
                "app_pages.data_enrichment",
                "Enrich: the AI engine's imputations",
            ),
            (
                "ai_variable_suggestions",
                "app_pages.data_enrichment",
                "Enrich: the AI engine's variables",
            ),
            (
                "ai_suggestions_unsearched",
                "app_pages.data_enrichment",
                "Enrich: whether those variables were drawn without the document library",
            ),
            (
                "ai_domain_analysis",
                "app_pages.data_enrichment",
                "Enrich: the AI engine's reading of the domain",
            ),
            ("ai_renaming_suggestions", "app_pages.home", "Statistics: the AI engine's renames"),
            (
                "ai_renaming_suggestions_unsearched",
                "app_pages.home",
                "Statistics: whether those renames were drawn without the document library",
            ),
            (
                "enrichment_candidates",
                "app_pages.data_insight",
                "Data insight: the files to enrich with",
            ),
            (
                "enrichment_formulas",
                "app_pages.data_insight",
                "Data insight: the formulas suggested with them",
            ),
            (
                "enrichment_unsearched",
                "app_pages.data_insight",
                "Data insight: whether those proposals were drawn without the document library",
            ),
            (
                "clustering_results",
                "app_pages.data_insight",
                "Data insight: the clusters of the rows",
            ),
            (
                "doc_coverage_results",
                "app_pages.document_insight",
                "Document insight: what the documents cover",
            ),
        )
    ),
    # the Variable map's concept suggestions and the note that goes with them: one lifetime for both, so that the
    # suggestions never stay without their note
    Key(
        "refine_suggestions_text",
        "app_pages.data_insight",
        "session",
        note="Variable map: the AI engine's concept suggestions, until one is added to the graph",
    ),
    Key(
        "refine_suggestions_unsearched",
        "app_pages.data_insight",
        "session",
        note="Variable map: whether those suggestions were drawn without the document library",
    ),
    Key(
        "taxonomy_generation",
        "app_pages.data_insight",
        "session",
        note="Variable map: a generation has begun and not ended; the page's next run says that it was stopped",
    ),
    # the taxonomy itself lives the session (offline_taxonomy, and the engine's own): so does its note
    Key(
        "taxonomy_unsearched",
        "app_pages.data_insight",
        "session",
        note="Variable map: whether the open taxonomy was generated without the document library",
    ),
    Key(
        "_services",
        "ui.services",
        "session",
        note="the session's services (manage.services.Services), for the user they were built for",
    ),
    Key(
        "db_manager",
        "ui.services",
        "session",
        ("app_pages.data_enrichment", "app_pages.home"),
        "the dataset store of the session's services, under the key the pages read",
    ),
    Key(
        "transformation_manager",
        "ui.services",
        "session",
        ("app_pages.data_enrichment", "ui.progress", "ui.results"),
        "the trace of the session's services, under the key the pages read",
    ),
    Key(
        "rag_manager",
        "ui.services",
        "session",
        (
            "app_pages.data_enrichment",
            "app_pages.data_insight",
            "app_pages.data_monitoring",
            "app_pages.document_insight",
            "app_pages.home",
            "app_pages.rag_monitoring",
            "app_pages.rag_sidebar",
            "ui.progress",
            "ui.state",
        ),
        "the AI engine, built on first use (ui.services.ai_engine); a page that only uses a running one reads it",
    ),
)

BY_NAME: dict[str, Key] = {key.name: key for key in KEYS}

__all__ = ["BY_NAME", "KEYS", "Key", "Lifetime"]
