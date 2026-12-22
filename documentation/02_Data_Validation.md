# Data Validation & Monitoring

The **Data Validation & Monitoring** page provides a comprehensive data quality framework. It flags implausible values, applies inclusion/exclusion criteria, identifies statistical and ML-based outliers, and compares dataset versions — all tracked through an integrated Data Quality Score.

---

## Completeness

Analyzes missing values and helps diagnose the mechanism of missingness (MCAR, MAR, MNAR).

### Missing Data Analysis

- **Basic Counts**: Bar chart and percentage of missing values per column.
- **Advanced Diagnosis**:
  - **Nullity Matrix**: A clustered heatmap visualizing patterns of missing data. Useful for spotting blocks of missingness across rows or correlations between variables.
  - **Distribution**: Histogram of row missingness (percentage of missing values per row).

### Statistical Diagnosis

- **Little's MCAR Test**: A chi-square test of whether the selected numeric variables are consistent with Missing Completely At Random (MCAR).
  - *p ≥ 0.05*: No evidence against MCAR. This does not prove MCAR (the test has little power in small samples), and the test cannot distinguish MAR from MNAR.
  - *p < 0.05*: Evidence against MCAR: the mechanism is MAR or MNAR (the test cannot tell them apart).
- **MAR Indicator**: tests whether the missingness of a variable is associated with the values, or the missingness,
  of other variables. An association with the values of another variable is evidence against MCAR. Gaps that fall in
  the same rows are not: a visit missed by chance leaves all its measures missing together. Neither shows MAR: a
  dependence on the unobserved values can never be tested. Two ways:
  - *Single variable analysis*: one variable with missing values (the target) against the variables chosen, by
    their values only: do they differ between the rows where the target is missing and those where it is recorded?
    When the smallest p-value (adjusted, unless no correction is asked for) is under 0.05, its variable is drawn by
    group: a number or a date as a box, a category as the share of each value in each group, and a category of more
    than 8 values as a table of those shares. The smallest p-value is the clearest evidence, not necessarily the
    strongest association, which each row's effect size measures on its own scale.
  - *Scan of the whole dataset*: each variable with missing values against each variable chosen, by their values
    as above, and by their gaps: are the two missing in the same rows more often, or less often, than chance would
    give? The gaps of two variables are tested once per pair.

  Both ways run the same tests:
  - a number by Welch's t-test, or by the Mann-Whitney test when a group has fewer than 15 values and one is
    strongly skewed (*Auto-Detect*; one test for every number and date can be asked for instead). A Welch row gives
    Cohen's d and the side of the means, a Mann-Whitney row the rank-biserial r and the side of the ranks;
  - a date as a time, by the same rule, a difference of means said in days. A column of dates held as text is read
    as *Data > Clean > Dates* converts it without asking: a way of writing dates it is sure of, and at most 5% of
    values that do not read as dates. The values it would set to missing (not dates, or placeholder dates such as
    1900-01-01) are left out of the column's value tests, and the note above the table says so; convert the column
    there to keep it as dates;
  - a categorical variable (text, category or True/False) by Pearson's chi-square; a 2x2 table with an expected
    count below 5 by Fisher's exact test; a larger table with an expected count below 1, or more than a fifth of
    the expected counts below 5, by the chi-square with a Monte Carlo p-value (*Chi-square test, Monte Carlo*:
    random tables with the same margins, drawn by Patefield's algorithm from the application's seed and the table's
    counts, so that the same table gives the same p-value whatever the names or order of its levels; never below
    0.0001). The tables are drawn until 500 of them reach the table's chi-square, or 9,999 are drawn (Besag and
    Clifford's sequential p-value). Stopped at its 500th such table, the p-value is 500 over the tables drawn;
    otherwise it is the tables that reach it, plus one, over 10,000. A drawing can stop only where the p-value is
    above 0.05, so a p-value under 0.05 rests on all 9,999 tables. Above 0.05 it rests on the tables drawn until
    the 500th (500 divided by the p-value, which the downloaded file gives unrounded) and is known less finely: a
    standard error of at most 0.017, about 3% of the p-value at 0.5, where all 9,999 tables gave 0.005 at most.
    Such a drawing also ends sooner: with no association, at a fifth of the tables on average;
  - a text with more different values than half its recorded values (an identifier, free text, or numbers written
    as text) is not tested.

  Every test performed is listed, its p-value adjusted over all of them (Benjamini-Hochberg by default; Bonferroni,
  or none, can be chosen). The note above the table names each test not run and why: fewer than 10 recorded
  values, a single value, an identifier, fewer than 5 rows where the target is missing or where it is recorded. The
  variables of one reason are named together, five at most; beyond three reasons, or five names, the list *Tests not
  run*, under the table, names every one. When no test of the values has a p-value (adjusted, unless no correction
  is asked for) under 0.05, the note says that this is no proof of MCAR: with few gaps the tests have little power,
  and a dependence on the unobserved values cannot be tested. On screen, the table reads in the order of a row: the
  two variables and the way (*Values* or *Missingness*), the p-values, the effect and its direction, then the test
  and the counts of rows. The downloaded file is read alone: every row says in full what was compared and by which
  test, whether its p-value (adjusted, unless no correction was asked for) is under 0.05, and which correction was
  made over how many tests. A p-value of 0.05 is not under 0.05: one that is 0.05 on paper can stand in the file as
  0.049999999999999996, as the computer's arithmetic gives it, and reads "No" too. `n_missing` and `n_recorded`
  count the rows a test compares: those where the target is missing, and those where it is recorded (for a test of
  values, among the rows where the other variable is recorded).

  A text variable of thousands of different values, such as a postcode, is slow to test: up to 9,999 random tables
  are drawn for each target, and the more values, the longer each table. When the sparse tables of a run could
  take twenty seconds or more, a line above its button says so before the run: how long the run can take at most
  (counted at 250 values a second for all 9,999 tables, slower than a laptop; a table whose p-value is above 0.05
  takes less), how many tables, and which variables with how many different values. Beyond two minutes the line
  stands in a box. While it runs, the page shows the share of the work done and, beside its button, *Stop the
  scan* or *Stop the analysis*, which ends it: a run that was stopped has no result. Any other choice on the page
  ends it too, as do opening another page and Streamlit's own *Stop*, at the top right. Beside the run's button
  the page then says that the run was stopped; after another page it says so on the way back (the page comes
  back in the mode it was left in), and after Streamlit's own *Stop* at the next click (until then, the share of
  the work done and the run's own *Stop* button stay on screen as they were).

  The last result of each mode stays on the page until the next run of that mode ends, or the data change; a run that
  is stopped leaves it where it was. When you choose other variables or another test, a line in its place says what
  it answers, and *Show the last result* puts its variables and its test back in the lists. Use it too when you come
  back from another page: the lists then open on the page's own choices. The *Multiple Testing Correction* of each
  mode stays as you left it until the session ends, on another page and with other data too; another one is applied
  to the result's p-values at once, without running a test again. Decide on it before you read the p-values, not for
  the number it leaves under 0.05.

---

## Implausible Values

The system checks your dataset for values that domain knowledge says are impossible or very unlikely, such as a
potassium of 25 mmol/L or a discharge before admission, using the plausibility rules of your study configuration;
check the rows they flag at the source. Declare the rules on the **Handle Implausible Values** tab, or load a
configuration file (JSON) from the sidebar (**Action** > *Load Existing Config*); **Download Configuration File**
saves it for a later session.
A loaded file adds the families and rules this session lacks, each whole. A rule this session already holds keeps its
definition here, and the page names those whose definition in the file differs.
For someone else, use **Download for Sharing** (`config_for_sharing.json`). It holds the criteria and the derived
variables, and leaves out what only means something here, naming it under the button:
- the rules that list the ids of the rows they exclude (outliers frozen as rows, by any method), also inside a rule
  "at least k of", and a family counted "at least k of" whole when one of its rules lists rows;
- the notes of the derived variables;
- this installation's settings: its folders and the paths of uploaded files.

The other rules are kept as written, with their descriptions: check that none names a participant (an expression
such as `df['patient_id'] == 'P-0042'`).

### How It Works

1. **Rule Evaluation** — Each rule is checked on the rows holding the values it reads: a plausible range on one
   column (for example potassium outside 2.5–7.0) or an expression (for example `df['BMI'] > 100`). A missing value is
   no check (Completeness counts it). See *Mask Types* below.
2. **Flagging** — Rows with implausible values are flagged, with the broken rule displayed per variable.
3. **Impact Score** — They lower the *Domain Validity* dimension of the Data Quality Score.

### Plausibility Rules

Every plausibility rule belongs to the family of implausible values (operator `any`): a row is flagged when at least
one rule fires. The rules have no severity classes (such as impossible or suspect). In configuration files and traces
the family keeps its id, *clinical_anomalies* (its name in CohortStudio 2.4.1 and before), so files written before
load as they did. A rule that flags plausible values to review (a diagnosis that may be missing) does not belong
here: the quality score counts every declared rule, ticked or not.

---

## Inclusion Criteria

Define inclusion and exclusion criteria, then tick the ones that define your **analysis population**. Criteria are
**filters**: ticking or unticking them changes which rows the analyses use, never the dataset itself. Criteria are
organised into **mask families** — groups of related conditions combined with logical operators.

### Key Concepts

- **Mask Family**: A group of conditions. The page fills three families: *clinical_anomalies* (Handle Implausible
  Values tab), *study_inclusion* (Handle Inclusion Criteria tab) and *outliers* (Handle Outliers tab); a loaded
  configuration file can add others.
- **Mask**: An individual condition within a family (numeric range or expression).
- **Family Operator**: How masks within a family combine — `all` (inclusion: a row must meet every ticked criterion)
  or `any` (exclusion: a row is excluded when a ticked rule fires). A family a tab creates gets the tab's operator; a
  family that a loaded configuration gives another operator, such as "at least 2 rules", keeps it when its tab opens.

### Mask Types

| Type | Example |
| --- | --- |
| **Numeric** | Tick *Is Numeric*; mask name `Age` (the exact column name), lower bound 18, upper bound 90, strategy *include* |
| **Expression** | `df['Sex'] == 'Female'` or `(df['SBP'] > 140) & (df['DBP'] > 90)` |

A numeric mask applies to the column named like the mask. With both bounds, the strategy *include* selects the
values inside the range and *exclude* the values outside it: for an inclusion criterion, use *include* with the
eligible range (age 18–85); for a plausibility rule, use *exclude* with the plausible range (potassium 2.5–7.0 flags 9.8).
With a single bound, the values at or beyond it are selected (lower bound 18: age ≥ 18). In a configuration file, a
single bound with the strategy *exclude* selects the values short of it instead (age < 18), and the participant
flow says so. An expression is a Python condition on `df`; combine conditions with `&` (and) or `|` (or), each in
brackets.

### Workflow

1. Open the tab of the family: **Handle Implausible Values** or **Handle Inclusion Criteria**.
2. Add individual masks (numeric or expression), by hand or with the *AI Assistant* (AI engine required).
3. Run the check to see the flagged and retained rows.
4. Click **Exclude the rows with implausible values from the analysis population** or **Restrict the analysis
   population to these criteria**: the family is ticked in the sidebar (*Population*). You can also tick or untick single criteria there.

### The analysis population

- The sidebar shows the population on every page (for example *928 of 1,206 rows (12 criteria)*), and each analysis
  page repeats it in a banner. Every result says which population it was computed on; a result computed on another
  population is not shown as current.
- Families are applied in the order of the configuration: an exclusion family (operator *any*) excludes a row when a
  ticked rule fires; an inclusion family (operator *all*) excludes a row that fails a ticked criterion. A missing
  value never fires a rule: it is not flagged as implausible and does not meet an inclusion criterion.
- A ticked criterion that cannot be evaluated (a typo in a column name, a text column in a numeric rule) stops the
  analyses with an explanation instead of silently keeping or dropping rows.
- **The checks, the quality dashboard and the population read the rules the same way**, so they count the same rows.
  A rule that cannot be evaluated is shown with its reason on the tab that checks it.
- **Loading a configuration file.** A file that would be read in more than one way is refused, with the list of its
  problems:
  - an unknown family operator (operators are read without regard to case, so `All` is `all`);
  - a threshold that is not a whole number;
  - a family entry that is not a rule;
  - a numeric rule without bounds, with a bound that is not a number (`"18 years"`), or with an unknown strategy;
  - frozen bounds that are not `[lower, upper]` pairs of numbers (or `null`), listed rows that are not
    `[first, last]` pairs of row numbers, and a threshold rule without its rules or with a malformed one;
  - a rule that holds both a numeric range and an expression.

  A rule like these that is already in the session (loaded before this check) is shown as one that cannot be
  evaluated: the pages still open.
- The **Analysis population** tab draws the participant flow (STROBE item 13): the records read in the file,
  the rows removed by recorded steps, the rows excluded by each family of criteria and the analysis population.
  Click a box, or choose it in the menu under the diagram, to see the criteria behind an exclusion, the rows
  each excluded first and their definitions. Each definition says what the criterion does: "Implausible age:
  excluded when df['age'] > 110", or for an inclusion criterion, which is a requirement, "Adult: excluded unless
  18 <= age <= 85". The note under them says how a missing value counts: a participant whose value is missing meets
  no condition on it, so an exclusion criterion keeps them and an inclusion criterion excludes them (in an
  expression, a comparison or a test on a missing value is unknown, as SQL's `WHERE` reads it, however it is
  written: `!=`, `~`, `.ne()`, `== False`; `.isna()` finds missing values, and an expression that gives a missing
  value a value itself decides what it gives: a test's `fillna(True)` or `fillna(False)`, a text test's `na=` and a
  missing value in an `isin` list do so whatever the column's type, while inside `np.where`, a sum or another fill a
  test is read as pandas reads it, which depends on the column's type (a missing number compared gives False, a
  missing Int64 stays missing): there, write the test with `.isna()`). So an inclusion criterion "not pregnant",
  `df['pregnant'] != 'Yes'`, excludes every participant whose pregnancy is not recorded, men included: to keep them,
  write `df['pregnant'].isna() | (df['pregnant'] != 'Yes')`, or the rule as an exclusion criterion,
  `df['pregnant'] == 'Yes'`. The flow counts apart the rows an inclusion criterion excludes for want of a value it
  reads, however it is written, a reason for exclusion of its own (STROBE item 13b): "not pregnant" lacks the same
  values written `!= 'Yes'`, `(... != 'Yes').fillna(False)` or `.notna() & ...`. Below, the tables give the rows
  in, excluded and out for each family, what each criterion excludes (on the whole table, at its step, and as the
  first reason), and the excluded rows with their reasons.
- **Keep only these rows** deletes the excluded rows from the current data (for an export or a hand-over). It is
  the one action that removes rows: it asks for confirmation, it is one step of the trace, saved versions are not
  changed, and the criteria are then unticked.

## Data > Clean

Data > Clean fixes how values are written. Rows are never removed here, and each fix is one step of the trace, which
the replay redoes.

### Categories

The tab lists the text variables of 2 to 200 values, those with values to check first. Free text and identifiers
(more than 200 values) are not listed: correct them with a formula on **Data > Enrich > Create New Variables**, for
example one ending in `.str.strip()` to trim spaces.

- **What is offered, never applied.** A value written with extra spaces takes its spelling with the spaces collapsed
  (`Metz␣` is `Metz`; `␣` marks a hidden space). Everything else is offered under *Check before changing*, in groups:
  - *Written another way*: capitals, variants (accents, British and American spellings) and one-letter codes of a
    longer value (*Female → F*); **Tick all** ticks the group;
  - *Case may name a category*: values that differ only by capitals, which in codes can be two categories (Kell's K
    and k, Rh's CcDee and ccdee), ticked one by one;
  - *Close to a more frequent value*: a likely typo, with both counts;
  - *Codes that may mean missing* (`?`, `unknown`, `NA`), each asked what missing means there;
  - *Proposed by the AI engine*, when you ask it (below).

  Ticking fills the table; the data change only when the copy is added.
- **The table** gives each value as written its clean value, or sets it to missing with what missing means there
  (unknown or not done, not applicable, declined). **Find values** picks at once the values that hold a text (`*`
  stands for any text; tick *Regular expression* for a pattern such as `CKD|kidney`); then **Map** them to one clean
  value, **Set to missing**, or **Keep as written**. *Order* sorts A to Z, case and spaces set aside, or by rows. The
  chart shows the values after (or before) cleaning, each with its rows.
- **Grouping is said.** Merging two categories is a grouping, not a correction: the page asks why under the table
  ("Why group `m` with `M`?") before it adds the copy, and the methods say it.
- **The copy.** **Add `sex_clean` (`sex` kept)** writes the clean values into a new column right after the original,
  which is kept; cleaning again offers **Write `sex_clean` again**, starting from the choices recorded. A copy follows
  its variable while no later step changes the variable's values; after an imputation or the rows of a merge, the page
  says that the variable changed since and offers to write the copy again.
- **Ask the AI engine** (with an engine running) proposes merges such as synonyms or translations. A preview shows
  exactly what is sent: the variable's name and its values as written, without their counts and never a row; a cloud
  recipient receives only values held by at least 5 rows, and nothing from free text or identifiers. Its proposals
  join the offers, each checked by you.
- **Where it is analysed.** Under a list of groups (two-group tests, the pooled comparison, the power analysis) and in
  Survival & regression's plan, a variable whose values differ only by spaces or capitals is offered **Clean `site`
  here**: the same editor opens in a window, so that the analysis page keeps its choices. Once the copy is added, the
  page offers to group by it, or to use it in the variable's place; a copy behind its variable is cleaned again first.
  The window closes through its own buttons: **Close, keeping my choices**, or **Discard my choices**.

The Data Quality Dashboard scores a variable cleaned into a copy that follows it through the copy (see *Uniformity*
below).

### Dates

The tab lists the text columns that look like dates, each read with one format detected from the shape of its values:
day and month in either order, two-digit years with a pivot year, Excel serial numbers only when you accept them.
When no value shows whether the day or the month comes first, the order of the import's day-first setting is
proposed, or the one that spreads the dates over the months (dates completed to the 1st); the page says what each
reading gives. The table counts, for each column, the values that cannot be read, the partial dates (a month and a
year: never completed, left missing), the ambiguous ones, two-digit years, dates with a time, dates before 1900 and
after the extraction date, with the earliest and the latest. Placeholder dates (01/01/1900, 31/12/9999 ...) are set to
missing while their box is ticked. **Convert** turns the columns into dates in place, one step of the trace that
records each column's format, which the replay reads again the same way. The columns already dates are checked the
same way.

---

## Outlier Detection & Handling

Detect and manage outliers using six methods spanning statistical and machine learning approaches.

### Detection Methods

| Method | Type | Key Parameter | Description |
| --- | --- | --- | --- |
| **Z-Score** | Statistical | `threshold` (default 3.0) | Flags values beyond ±N standard deviations from the mean. |
| **IQR** | Statistical | `multiplier` (default 1.5) | Flags values outside Q1 − k·IQR and Q3 + k·IQR. |
| **Quantile** | Statistical | `lower` / `upper` percentiles (default 0.01 / 0.99) | Flags values below or above specified percentiles (linear interpolation). |
| **Local Outlier Factor** | ML | `n_neighbors` (default 50), `contamination` | Density-based, flags points in sparse regions. |
| **Isolation Forest** | ML | `n_estimators`, `max_samples` | Tree-based, isolates anomalous points via random partitions (seeded). |
| **DBSCAN** | ML | `eps`, `min_samples` | Clustering-based, flags noise points not assigned to any cluster. |

**The same rows on every screen.** This tab, the quality dashboard's *Outliers* tab and the *Outlier-free values* score
use one detector (`biostats/outliers.py`) with the same defaults, so they flag the same rows for the same method
and parameters.
- **Statistical methods** analyse the continuous columns: numeric, nullable integers included, with more than two
  values. A 0/1 column has no outliers, and the page lists the columns it did not analyse.
- **ML methods** use the rows that are complete on the chosen columns: numbers standardised, categories one-hot
  encoded, identifier-like text columns left out. A row with a missing value is not assessed, and the page says
  how many. Missing values are not imputed first, because imputed values would then decide which rows are
  flagged: impute them on Enrich if you want those rows assessed.

### Handling Strategies

| Strategy | Available For | Description |
| --- | --- | --- |
| **None** | All methods | Detect only — no modification. |
| **Remove** | All methods | The impact analysis shows the statistics without the flagged rows; the action excludes those rows from the analysis population (no row is deleted). |
| **Clip** | Z-Score, IQR, Quantile | The impact analysis shows the values capped at the detection bounds, exactly as the action clips them in the dataset (and as the replay of the trace does). |
| **Tag** | All methods | Flags the rows without changing the statistics; the action is the same as for Remove. |

### Impact Analysis

After applying a handling strategy, the system reports the impact on each variable using selectable measures:

- **Flat** — Absolute change in mean, std, min, max.
- **% of Initial Value** — Percentage change relative to original value.
- **% of IQR** — Change normalised by the interquartile range.

### Outlier Visualisation

A 2-D projection scatter plot overlays detected outliers onto a reduced representation of the data. Supported projection methods:
- PCA, FAMD, t-SNE, UMAP

Outlier points are colour-coded for easy visual inspection.

### Acting on the outliers

- **Remove** or **Tag**: *Exclude these outlier rows from the analysis population* adds the flagged rows as a
  criterion of the *outliers* family (the row ids are frozen when you add it, so the criterion keeps meaning the
  same rows) and ticks it. No row is deleted, and the criterion can be unticked in the sidebar.
- **Clip** (z-score, IQR, quantile): *Clip the values in the dataset* sets the values outside the method's bounds
  to the bounds, as one step of the trace that records the bounds and is replayed with them.

---

## Dataset Comparison

Compare two dataset versions side by side. Data sources include:

- **Current Session Data** — the dataset loaded in the application.
- **Upload File** — CSV, Excel, or Parquet upload.
- **Enter File Path** — direct path to a file on disk.
- **Select from History** — pick a snapshot from past trace sessions.

A text file, uploaded or given by its path, is read with the detected delimiter and decimal separator. **How the
file is read** lets you choose others, as on the Import page.

The comparison highlights differences in shape, column overlap, and value-level changes.

---

## Conformity & Consistency

Checks for data structure and formatting issues beyond simple value errors.

### Uniqueness

Detects **Duplicate Rows** in the dataset.

- **Metric**: Percentage of unique rows.
- **Action**: Review and remove duplicates that may skew analysis.

### Type Consistency

Identifies columns with **mixed data types**, specifically text (Object) columns that appear to contain numeric or datetime data.

- **Goal**: Ensure variables are cast to their correct types for accurate analysis.

### Uniformity

Detects specific string formatting issues in text columns:

- **Whitespace**: Leading or trailing spaces.
- **Capitalization**: Inconsistent casing (e.g., "Male" vs "male").

A variable cleaned on **Data > Clean > Categories** is scored through its copy, as long as the copy still follows it:
the original, kept beside it, no longer counts against the score, and the Uniformity panel names each pair. The advice
says what each flagged column needs:

- a variable Clean lists (2 to 200 values): clean it into a copy beside it;
- a variable whose copy was written before a later step changed it (an imputation, the rows of a merge): clean it
  again;
- a copy whose cleaning kept some values apart (*F* and *f*): clean its original again to merge them;
- free text or an identifier (more than 200 values), which Clean does not list: write a corrected copy with a formula
  on **Data > Enrich > Create New Variables** (a formula ending in `.str.strip()` trims the spaces).

## Data Quality Dashboard

The Data Quality Score aggregates results from all validation checks into a single overview:

| Scorecard | What It Measures |
| --- | --- |
| **Completeness** | Percentage of non-missing values across the dataset. |
| **Outlier-free values** | Share of numeric values not flagged as outliers by the method chosen (with a multivariate method: share of complete rows). It follows the method as much as the data: a flag is not an error. |
| **Domain Validity** | Share of the plausibility checks that pass: each rule you declare is checked on the rows holding the values it reads, never on a missing or imputed value (Completeness counts those); a bounds rule makes one check per column. Each check counts once, so a rule that never fails raises the score: the scorecard and the Domain Validity tab say how many rows break a rule, and the tab lists them. A failing check never reads 100 % (the score stops at 99.99). |
| **Consistency** | Percentage of columns with correct data type definitions. |
| **Uniformity** | Percentage of text values with consistent formatting (case, whitespace). |
| **Uniqueness** | Percentage of unique (non-duplicate) rows. |

The **global score** is the weighted mean of the dimensions (Score Weights Configuration; domain validity counts
double by default, and is left out when no plausibility rule is declared). It is drawn as three linked charts:

- **The ring** — each coloured segment is one dimension, sized by its weight; the grey gap after a segment is the
  points that dimension loses, so the score in the centre is 100 minus the gaps. Hover a segment for its score,
  weight, points added and points lost. Under the score: the change since the previous check of this dataset.
- **Where the score loses points** — one bar per dimension that loses points, the most costly on top. Click a bar to
  list where the points go: the columns with empty cells, the columns with outliers (or the rows flagged by a
  multivariate method), the text columns that hold numbers or dates, the columns with spacing or capitalisation
  issues, the duplicated rows, or the plausibility rules that flag rows.
- **Score across the checks of this dataset** — one point per version of the data: as loaded, then after each change
  (merge, computed or transformed variable, imputation, renamed column, date conversion, kept population). The line
  uses the current weights; click a
  dimension in the legend to add its own line. Loading another dataset starts a new history.

> **Tip**: Focus on resolving high-impact issues first — the top bar of "Where the score loses points" — then come
> back after each change to see its effect on the score.

**Recommendations & best practices**, under the score, lists what each dimension that loses points suggests. With
derived variables declared (Data > Enrich > Handle Missing Data > Derived variables), it also checks each one against
every row of the dataset, as Kahn et al. (2016) describe computational conformance: the rows where the recorded value
is not the one its formula gives (probable entry errors, or another unit when a published factor explains them), the
missing values its formula can compute (Fill exactly computes those of the analysis population), and a formula that
cannot be used, cannot be checked (too few rows, or a variable taking one value) or that the data disagree with, also
for one value of a code or text variable, which it does not name. It names the variables and counts the rows, never
shows a row's value, and does not compare the values an imputation filled. Its link opens the Derived variables tab.
It is advice only: the score does not change.
