# Full tutorial: from a raw file to a reproducible report

This tutorial walks through every step of CohortStudio with the **tutorial cohort**: a synthetic, randomised
heart-failure study run at 4 sites (Luxembourg, Esch-sur-Alzette, Ettelbruck, Metz). There are 1,200 participants
in 1,206 rows, because 6 participants were entered twice. There are 41 variables, and errors and gaps were planted
in the data on purpose. No real patient is involved. Each step says what you should see, so you can check that you are on track.

**Time needed:** about 45 minutes. **AI engine:** not needed except for the optional step 7.

## The tutorial files

| File | What it is | Where it is used |
| --- | --- | --- |
| `tutorial_cohort.csv` | The cohort (1,206 rows, 41 columns, dates in dd/mm/yyyy) | Step 1 |
| `tutorial_config.json` | The study configuration: 8 plausibility rules and 4 inclusion criteria | Step 2 |
| `tutorial_followup_labs.csv` | The 6-month laboratory visit (1,017 participants), to merge on `patient_id` | Step 3 |
| `tutorial_dictionary.md` | The data dictionary and the list of planted problems | Throughout |

Download them from **Start > Tutorial cohort > Tutorial files**. They are also in `assets/tutorial/` in the repository.

---

## Step 1 - Load the cohort and its configuration

1. On **Start**, in the *Tutorial cohort* card, click **Load the tutorial cohort**. This loads the cohort **and**
   its study configuration.
2. The sidebar shows `tutorial_cohort`, **1,206 rows · 41 columns**. On the workflow map, *Load data* is ticked and
   *Validate* is the suggested next step.

*Doing it by hand instead:* go to **Data > Import**, upload `tutorial_cohort.csv` and tick *day first* (the dates are
dd/mm/yyyy). Then, on **Data > Validate**, choose *Load Existing Config* in the sidebar and upload
`tutorial_config.json`.

---

## Step 2 - Validate the data

Open **Data > Validate**.

### 2.1 Data Quality Dashboard

The global score is about **98/100**. Hover the segments of the ring, then click the bars of
**Where the score loses points**:

- **Uniqueness 99.5%**: 6 rows are exact duplicates of another row.
- **Domain Validity 99.83%**: the 8 plausibility rules make 9,593 checks on the rows that hold their values (the
  height rule skips the 55 rows without `height_cm`); 16 fail, on 16 rows.
- **Uniformity**: the `sex` column mixes codes (*male*, *Female*, *f*, *M* with a trailing space, ...) and 8 `site`
  values end with a space. You will clean both in step 2.6. Until then, the lists of groups on Analyze show such a
  space as ␣ (*Luxembourg␣*), and warn that these groups differ only by spaces or capitals.
- **Completeness**: the cells missing in `hba1c_pct`, `nt_probnp_pg_ml`, `sbp_6m`, `ldl_mmol_l` and `height_cm`, and in
  three variables computed from others: `bmi_kg_m2`, `egfr_ml_min_1_73m2` and `hf_phenotype` (see 2.5).

### 2.2 Implausible values

1. Open the **Handle Implausible Values** tab. Under *Declared Plausibility Rules* you will find the 8 rules of the
   configuration, one box each, titled with its name and its kind; open one to see what makes it fire, in the words
   of the participant flow. Six are
   expression rules, such as `df['dbp_baseline'] >= df['sbp_baseline']`. Two are numeric range rules, on `lvef_pct`
   and `potassium_mmol_l`: with *exclude*, values outside the range are flagged ("lvef_pct < 5 or lvef_pct > 85").
2. Expand *Check the Data Against the Plausibility Rules* and click **Run the Plausibility Check**.
   **16 rows** are flagged:

| Rule | Rows |
| --- | --- |
| Implausible age (212, -3) | 2 |
| Height not in centimetres (typed in metres) | 3 |
| Implausible weight (0, 350 kg) | 2 |
| Diastolic above systolic (fields swapped) | 3 |
| `lvef_pct` outside 5-85% (155) | 1 |
| `potassium_mmol_l` outside 2.5-7.0 (9.8, 0.9) | 2 |
| Negative follow-up | 1 |
| Last contact before enrolment | 2 |

3. In *Results*, click **Exclude the rows with implausible values from the analysis population**. Criteria are
   filters: the 8 rules are now ticked in the sidebar (*Population*), and every analysis uses the **1,190 rows**
   they keep. The dataset itself still has its 1,206 rows, and you can untick a rule at any time. In a real study
   you would correct these values at the source; here, excluding them keeps the tutorial simple.
4. **Add your own rule.** In *New Plausibility Rule*, create an expression rule named *Possible undiagnosed
   diabetes*: `(df['diabetes'] == 'No') & (df['hba1c_pct'] >= 6.5)`. Run the check again: **32 rows** are flagged,
   the 16 of the 8 rules and **16 participants** this rule flags. Their values are plausible: the recorded diagnosis may
   be incomplete, so they are participants to review clinically, not data-entry errors, and such a rule does not belong
   among the plausibility rules. **Leave it unticked** in the sidebar. As long as it is declared, the dashboard
   counts it: Domain Validity reads 99.70% instead of 99.83% (the rule fails on 16 of the 940 rows recording both
   values), and the rule leads the list of rules broken.

### 2.3 Inclusion criteria

1. Open **Handle Inclusion Criteria**. It lists the 4 criteria: written consent; `age` from 18 to 85 (a numeric
   rule with *include*); NYHA class II to IV; creatinine of 265 umol/L or less.
2. Expand *Apply Data Validation based on Inclusion Criteria* and click **Run Inclusion Criteria Check**. On the
   1,190 rows, **928 meet every criterion** and 262 do not:

| Criterion not met | Rows |
| --- | --- |
| Written consent | 14 |
| Age 18 to 85 (3 minors, older participants) | 71 |
| Symptomatic heart failure (NYHA II-IV) | 183 |
| No severe kidney disease | 8 |

A participant can fail several criteria, so the rows do not add up to 262.

3. Click **Restrict the analysis population to these criteria**. With the plausibility rules, 12 criteria are
   ticked and the analysis set has **928 participants**: 462 Control and 466 Intervention. The sidebar shows *928 of
   1,206 rows*, and every analysis page shows the same population in a banner.
4. Open the **Analysis population** tab: it shows the participant flow (1,206 rows, 16 excluded by the plausibility
   rules, 1,190, 262 excluded by the inclusion criteria, 928), what each criterion excludes, and the excluded rows
   with their reasons. *Keep only these rows* would delete the excluded rows from the dataset; you do not need it,
   because the criteria already filter every analysis.

### 2.4 Outliers

In **Handle Outliers**, run the IQR method on `nt_probnp_pg_ml`. Many high values are flagged because NT-proBNP is
strongly right-skewed. These are real participants, not errors: **do not exclude them** from the analysis population
(the button would add them as an *outliers* criterion) and analyse NT-proBNP on a log scale.

### 2.5 Missing data

The dashboard's missing-data views show these documented patterns:

| Variable | Missing | Pattern |
| --- | --- | --- |
| `ldl_mmol_l` | about 6% | completely at random (MCAR) |
| `hba1c_pct` | about 22% | depends on `diabetes`: rarely measured in participants without diabetes (MAR) |
| `nt_probnp_pg_ml` | about 15% | depends on NYHA class: less often measured in mild disease (MAR) |
| `sbp_6m` | about 16% | **structural**: the participant died or left before the 6-month visit |
| `height_cm` | about 5% | depends on `age`: less often measured in older participants (MAR); a few heights were measured but not transcribed |
| `bmi_kg_m2`, `egfr_ml_min_1_73m2`, `hf_phenotype` | 3 to 7% | not transcribed, no BMI without a height, no eGFR under 18: each is **computed from other variables**, which can fill most of them (step 3.3) |

Finally, save a version with **Save** in the sidebar. Validate is now ticked on the Start page.

### 2.6 Clean the categories

On **Data > Clean**, the *Categories* tab lists the text variables with values to check. Each fix writes a copy
beside the variable; the original is kept.

1. Choose **`site`**. Four of its eight values are sites written with a trailing space (`Metz␣`): they take their
   spelling without it, with nothing to check. Click **Add site_clean (site kept)**: *Added site_clean beside site:
   4 values instead of 8.*
2. Choose **`sex`**. Under *Check before changing*, *Written another way* offers **Female → F**, **MALE → male**,
   **female → Female** and **male → M**: click **Tick all 4**. *Case may name a category* offers **f → F** and
   **m → M**: in some codes, capitals name two categories (Kell's K and k), so these are ticked one by one; here they
   mean the same sex, so tick both. Merging categories is a grouping: answer the two questions under the table,
   *Why group m with M?* and *Why group f with F?* (for example "the same code in lower case"). The chart shows
   **F 493** and **M 713**. Click **Add sex_clean (sex kept)**: *Added sex_clean beside sex: 2 values instead of 10.*

Each is one step of the trace. Back on **Data > Validate**, the dashboard's *Uniformity* reads **100%**: `site` and
`sex` are scored through their copies. On Analyze, a list of groups that still differ by spaces or capitals offers to
clean the variable there, in a window, without leaving the page.

---

## Step 3 - Enrich the cohort

Open **Data > Enrich**.

### 3.1 Merge the 6-month laboratory visit

Changes made on this page go into the **Enrich draft**: a banner at the top of the page lists them, and they reach
the analyses when you click **Apply to the dataset** (each becomes one step of the trace). If the data change while
a draft is open, the banner offers to redo the changes on the new data instead.

In **Import External Data**, upload `tutorial_followup_labs.csv`. Choose to add *Columns*, the *left* join and a
*Common Row Identifier* on `patient_id`. This adds `visit_6m_date`, `nt_probnp_6m_pg_ml` and
`creatinine_6m_umol_l`. **778 of the 928 participants** of the analysis population have a 6-month visit; the others
keep empty cells.

### 3.2 Derive variables

In **Create New Variables > Variable Computation**, add these one at a time. Formulas use column names directly:
as you type, the editor offers the matching column names, and **Compute & Preview** shows the new variable next to
its source columns, with its statistics on the analysis population, before **Confirm & Add Variable to Dataset**.

| New variable | Formula |
| --- | --- |
| `egfr_6m` (CKD-EPI 2021, at the 6-month visit) | `np.where(age >= 18, 142 * np.minimum(creatinine_6m_umol_l / 88.4 / np.where(sex_clean == 'F', 0.7, 0.9), 1) ** np.where(sex_clean == 'F', -0.241, -0.302) * np.maximum(creatinine_6m_umol_l / 88.4 / np.where(sex_clean == 'F', 0.7, 0.9), 1) ** -1.2 * 0.9938 ** age * np.where(sex_clean == 'F', 1.012, 1.0), np.nan)` |

The BMI and the eGFR at enrolment are already in the file, with gaps: step 3.3 declares how they are computed rather
than computing them a second time.

With the AI engine on, you can also start from **AI Variable Suggestions (RAG)** above the editor: search for
*eGFR*, read the formula and its source, and **Apply to Editor** puts it in the editor, to check against the formula
above before you compute it.

`egfr_6m` uses `sex_clean`, written in step 2.6. It averages about 68 mL/min/1.73 m2 in the 778 participants with a
6-month visit; `np.where(age >= 18, ..., np.nan)` keeps this adult equation away from
minors. Apply the draft. On the Start page, *Enrich* is ticked and *Validate* turns amber with **run again**: the
data changed, so check the quality once more (step 2.1).

### 3.3 Missing values

In **Handle Missing Data**, start with the **Derived variables** tab. Three variables of the file are computed from
others: `bmi_kg_m2` from the weight and the height, `egfr_ml_min_1_73m2` (CKD-EPI 2021) from creatinine, age and sex,
and `hf_phenotype` (ESC 2021) from the ejection fraction. Declaring them is optional. The app then checks each formula
against the rows where the variable and all its variables are recorded, and you know which gaps a formula can fill
rather than an imputation. Under **Add a definition**, add:

| Variable | Formula |
| --- | --- |
| `bmi_kg_m2` | `weight_kg / (height_cm / 100) ** 2` |
| `egfr_ml_min_1_73m2` | `np.where(age >= 18, 142 * np.minimum(creatinine_umol_l / 88.4 / np.where(sex_clean == 'F', 0.7, 0.9), 1) ** np.where(sex_clean == 'F', -0.241, -0.302) * np.maximum(creatinine_umol_l / 88.4 / np.where(sex_clean == 'F', 0.7, 0.9), 1) ** -1.2 * 0.9938 ** age * np.where(sex_clean == 'F', 1.012, 1.0), np.nan)` |
| `hf_phenotype` | `np.where(lvef_pct <= 40, 'HFrEF', np.where(lvef_pct <= 49, 'HFmrEF', 'HFpEF'))` |

- `bmi_kg_m2` **agrees**: it gives the recorded value in **1,101 of 1,106 rows** (±0.05). Open *The 5 rows that
  disagree*: they are the 3 heights typed in metres and the weights of 0 and 350 kg found in step 2.2. Then **Add
  an inverse** for `height_cm`, `100 * (weight_kg / bmi_kg_m2) ** 0.5`: it recovers a height from the BMI and the
  weight, and agrees too.
- `egfr_ml_min_1_73m2` agrees in **1,143 of 1,144 rows**: the one that disagrees has the age 212. The
  `np.where(age >= 18, ...)` keeps the adult equation away from the 3 minors, whose eGFR the laboratory did not
  report. With `sex` instead of `sex_clean`, the 4 women typed *Female*, *f*, *F* with a trailing space and *female*
  disagree too: clean the codes first.
- `hf_phenotype` agrees in **1,171 of 1,172 rows**: the one that disagrees is the ejection fraction of 155%. Try the
  ESC 2016 cut-off instead, `lvef_pct < 40` for HFrEF: it only **mostly agrees**, because the 39 participants at
  exactly 40% are HFmrEF in 2016 and HFrEF in 2021.

Data > Validate's dashboard repeats these checks on every row among its recommendations, with a link back to this tab.

The line of each definition says how many missing values of the analysis population its formula can compute:
**34** BMIs, **49** eGFRs and **30** phenotypes. Under **2. Fill exactly**, the table adds the **10** heights the
inverse recovers; each fill is counted as observed (exact) and rounded as its variable is written. Click **Fill 123
values**: four steps join the draft, each recorded with the definition it used, so that a replay computes the same
values. Apply the draft. 24 participants have neither a height nor a BMI: an imputation below gives them a height, and
their BMI is then computed from it. With the AI engine on, **Find them with the AI engine**
proposes definitions from the column names and their typical values, each checked in the same way: if it proposes
both CKD-EPI equations, only the 2021 one agrees. The definitions are saved with the criteria, in the configuration
downloaded from Data > Validate.

Then:

- `ldl_mmol_l` is missing completely at random: single imputation (KNN or MICE) is acceptable for exploration.
  The imputation is fitted on, and fills, the 928 rows of the analysis population only; the excluded participants
  keep their missing values. Every result computed on the filled values then shows a warning, because the
  analyses treat them as observed. With the derived variables declared, keep **Compute the declared derived
  variables' missing values from the imputed values** ticked: the BMI, the one still missing, is kept out of the
  imputation, and its 24 missing values are computed from the imputed heights, single-imputed as those heights are. If you plan inferential analyses, skip
  this and use the multiple imputation below for every incomplete variable.
- **Do not impute `sbp_6m`.** Its values are missing because the participant died or left. Analyse the participants who
  have the measurement and say so.
- For inferential models with MAR variables (`hba1c_pct`, `nt_probnp_pg_ml`), use **multiple imputation** on
  the **Multiple imputation (for inference)** tab:
  1. Step 1 shows the 928 rows of the analysis population, the share of incomplete rows and the suggested
     number of imputations.
  2. Step 2 keeps the variables of the planned analyses in the model, outcomes included (`death`, `fu_days`,
     `hf_hospitalisation`): leaving an outcome out would bias its associations towards zero. Set the method of
     `sbp_6m` to *do not impute*: its values are missing because the participant died or left. Keep **Compute the
     declared derived variables in each imputed dataset from its imputed values** ticked: `bmi_kg_m2` leaves the
     methods table and each imputed dataset computes its 24 missing BMIs from its own imputed heights, instead of
     imputing a BMI that would not be the weight over the height squared. Once filled exactly,
     `egfr_ml_min_1_73m2` and `hf_phenotype` have no missing value left in the analysis population.
  3. In step 3, keep the suggested m (the percentage of incomplete rows: about half of them miss at least one
     value), tick the planned Cox model with time `fu_days` and event `death`, and use several processor
     cores.
  4. Run it. In step 4 the chain traces should mix without a trend. The imputed HbA1c values are lower than the
     observed ones: HbA1c is mostly missing in participants without diabetes, whose values are lower.
  5. Step 5 saves the imputation with a version, exports it for R or Stata, and writes a methods paragraph.

  The dataset itself is unchanged: the analyses use the imputed datasets when you choose **Analysis data:
  Imputed** in the sidebar (step 6.1).

---

## Step 4 - Explore

Open **Explore > Statistics & correlations**. The table and plots show the descriptive statistics by variable
type, the distribution of each variable and the correlation network. Expect, for example, ejection fraction
falling as NYHA class rises, and NT-proBNP rising with it. Open **Explore > Visualize** to compare `sbp_baseline`
and `sbp_6m` across arms.

---

## Step 5 - Hypothesis tests and epidemiology

Open **Analyze > Hypothesis tests & epidemiology**. Leave **Guidance** on: before each run the page shows the
test it will use, and why.

### 5.1 Compare the arms

On the **Analysis** tab:

1. Set **Select Grouping Variable** to `arm` and **Select Variables to Test** to `sbp_6m`, `hf_hospitalisation`,
   `n_hospital_visits` and `age`.
2. Read **Before you run: the plan**. Each numeric variable gets Welch's t-test, `hf_hospitalisation` gets a
   Pearson chi-square test, and Holm is the suggested correction for 4 tests.
3. Click **Run analysis**.
4. In the detailed view, choose `hf_hospitalisation`. Set the reference group to *Control*, the event level to
   *Yes*, and **How did the participants enter the study?** to *Followed over time, groups formed by chance
   (randomised trial)*: risks, their ratio and difference and the number needed to treat are read once the design
   says the shares are risks.

| Measure (Intervention vs Control) | Value |
| --- | --- |
| Risk of HF hospitalisation | 27.7% vs 37.4% |
| Risk ratio | 0.74 |
| Odds ratio | 0.64 |
| Risk difference | -9.8 percentage points (NNT about 10) |
| p-value (Pearson chi-square) | 0.0015 |

### 5.2 Adjust for the baseline (ANCOVA)

Switch **Analysis type** to *Multivariate (ANCOVA/Regression)*. Set the target to `sbp_6m`, the group to `arm` and
the covariate to `sbp_baseline`. The *Model check* reports enough observations per parameter.

**Result:** the adjusted difference is **-5.9 mmHg** (95% CI -7.2 to -4.7) for Intervention. Adjusting for the
baseline makes this estimate more precise than the crude difference of 128.2 vs 134.8 mmHg.

### 5.3 Paired data and stratified analysis

On the **Paired, rates & stratified** tab, **Question** opens one analysis at a time. Nothing is chosen for you:
pick the columns, read the plan, then **Run analysis**.

- **Paired measurements**, *A number*: first measurement `sbp_baseline`, second `sbp_6m`. The plan says that 778 of
  the 928 rows hold both. The mean change is **-5.0 mmHg** (95% CI -5.7 to -4.3, p < 0.001).
- **Paired measurements**, *Yes or no*: `smoker_baseline` and `smoker_6m`. **58 participants quit and none
  started** (p < 0.001): the share of smokers falls by 6.2 points.
- **Stratified (Mantel-Haenszel)**: outcome `hf_hospitalisation` (event *Yes*), compare by `arm` with the reference
  group *Control*, adjust for **`site_clean`**. With the study design not stated, the result gives what every
  design supports: the adjusted odds ratio is about **0.64**, and Breslow-Day p = 0.33: no evidence that the sites
  differ. Set **How did the participants enter the study?** to *Followed over time, groups formed by chance
  (randomised trial)* to read the adjusted risk ratio beside it (the line on the strata then reads Woolf's test of
  the risk ratios). If you choose `site` instead, the uncleaned names give 7 strata: that is why you created
  `site_clean`.

### 5.4 Diagnostic accuracy and agreement

On the **Diagnostic accuracy & agreement** tab:

- **Accuracy of a test:** reference standard `mi_adjudicated` (the condition present when it is *Yes*), test
  `troponin_ng_l`, the condition more likely when the test is *higher*. **Run analysis**: **AUC about 0.93**. Then
  set the cut-off to *Found on these data* and run again to read the sensitivity and specificity at 30.9 ng/L. A
  cut-off found on the data it is judged on is optimistic: the page says so, and a value fixed beforehand is the
  one to report. Then set **How did the participants enter the study?** to *As they came, before the condition
  was known (a series, consecutive or random)* and run again: the trial took its participants whether or not they
  went on to have a myocardial infarction, so the share with one (10.9%) is a prevalence, and the predictive values
  are read at it (positive about 41%, negative about 98%). Had the participants been sampled by their condition,
  the page would read them only at a prevalence you give. To read the 2x2 table of a paper the same way, choose
  *Positive or negative*, then *Numbers I type*, and type its four counts: with those of the table at 30.9 (test
  positive: 87 with the condition and 126 without; test negative: 14 and 701), the calculator gives the same
  sensitivity (86.1%) and specificity (84.8%), with no Run; with *As they came*, the predictive values too.
- **Agreement of two measurements:** office `sbp_baseline` and `sbp_ambulatory`. Office readings are about
  **6 mmHg higher** (the white-coat effect), with limits of agreement of about -8 to +20 mmHg. The same Run gives
  the ICC. For two echo readers, choose `lvef_pct` and `lvef_reader2_pct` (reader 2 about 1 point higher): the ICC
  is about 0.94.
- **Agreement of two raters (kappa):** `nyha_class` (investigator) against `nyha_class_central` (central
  committee). Kappa is about **0.71** (substantial agreement by the Landis & Koch benchmark). The classes are
  ordered: with *Ordered grades*, the linearly weighted kappa is about **0.76**.

### 5.5 Power

On the **Power & Sample Size** tab, choose *Chi-Square* with *Expected event proportions* `0.33, 0.28`. That is
roughly the observed 2-year mortality by arm. About **2,660 participants** would be needed for 80% power. The study
has 928, so the mortality question in step 6 was always going to be inconclusive.

---

## Step 6 - Survival and regression

Open **Analyze > Survival & regression**. The page starts from the outcome: **Time to event** is selected.

- **Time to event:** follow-up time `fu_days`, event `death`, **Compare by** `arm`, nothing to adjust for. The plan
  above the button says what will run, on how many rows. **Run analysis** draws the Kaplan-Meier curves and fits the
  Cox model in one click. The hazard ratio comes first: **about 0.88 (95% CI 0.70 to 1.10)**, with the log-rank
  **p = 0.25**; the curves separate a little. This result is inconclusive, not "no effect": the interval includes
  both a 30% reduction and a 10% increase (see the power calculation in 5.5).
- **Binary (yes/no):** outcome `hf_hospitalisation` (event *Yes*), compare by `arm`, adjust for `age`, `diabetes`
  and `nyha_class`. The adjusted odds ratio of the arm comes first; every term of the model is under *Model
  details*.
- **Count or rate:** count `n_hospital_visits`, person-time `fu_days`, compare by `arm`. The incidence rate ratio is
  about **0.80**.

### 6.1 With multiple imputation

In the sidebar, set **Analysis data** to *Imputed*. The banner says that the analyses pool the imputed datasets
of the 928 rows. Back on **Time to event**, compare by `arm` and adjust for `age`, `diabetes` and `hba1c_pct`, then
**Run analysis**:

- under *Model details*, each hazard ratio comes with its 95% CI, the Barnard-Rubin df, the fraction of missing
  information (FMI) and the relative increase in variance (RIV); `hba1c_pct` has the largest FMI;
- *Complete-case analysis, for comparison: Cox model* fits the same model on the participants with every value: about
  a fifth fewer participants and wider intervals.

On **Hypothesis tests & epidemiology**, compare `hba1c_pct` between the arms: the Welch t-test is pooled, and
the Mann-Whitney test is listed as not poolable, with the reason. Untick a criterion in the sidebar: the pages
say that the imputation no longer fits the population and analyse the observed data until you run it again.

---

## Step 7 - Knowledge (optional, needs the AI engine)

Configure the AI engine in **Settings > AI engine**. Then:

- **Knowledge > Variable map** builds a taxonomy of the variables, with definitions, units and derived
  formulas. eGFR from creatinine is one of them.
- **Knowledge > Documents** lets you add guidelines or papers about heart failure, chat with them and extract a
  knowledge graph.

---

## Step 8 - Reproduce and report

Open **Reproduce > Versions & traces**. The trace of the session is marked *integrity verified*: its steps are
chained by hashes, so a later modification would show. It lists every step, in order:

1. the load;
2. the analysis population (the 12 ticked criteria and the counts of each step), recorded when a result or a
   version first used it;
3. the merge;
4. the derived variables;
5. any imputation, with the population it was fitted on;
6. the multiple imputation, with its settings and a fingerprint of the imputed cells. A full replay re-runs it
   and checks that it finds the same cells, and the Word report gives its methods paragraph.

Replay a step: the engine recomputes the data and checks it against the fingerprint recorded for every step, and
says when the replayed table is exactly the one you analysed.

Then build the study dossier. Under the Cox model of step 6 (and any other result you want to report), click
**Add to the study dossier**. Open **Reproduce > Study dossier**: the participant flow goes from the 1,206
records of `tutorial_cohort.csv` to 1,190 after the implausible values (16 excluded) and 928 after the inclusion
criteria (262 not meeting them), with a box per analysis below. Click the *Not meeting: study inclusion* box to
see how many participants each criterion excluded first. **Download the Word dossier**: it has the provenance, the
flow figure, the criteria, the missing data and the multiple imputation with its methods paragraph, your
results and the references. Download the **Word report**: it documents the whole
pipeline with what each step did to the table. On **Start**, every core step is now ticked.

---

## What the tutorial cohort contains

The data dictionary (`tutorial_dictionary.md`, also in **Start > Tutorial files**) describes every column and
every planted problem. The cohort is generated by `dev_scripts/make_tutorial_cohort.py` (seed 2027). The numbers
in this chapter are checked by `tests/test_tutorial_pack.py`, so they stay true if the generator changes.
