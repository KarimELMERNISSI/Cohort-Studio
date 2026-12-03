# Epidemiology & Hypothesis Testing

The **Epidemiology & Hypothesis** page provides a complete statistical analysis toolkit — from univariate tests to multivariate modelling, power calculations, and Z-score standardisation. The system auto-recommends appropriate tests based on your data characteristics.

## Guidance on this page

The **Guidance** switch at the top of the page (on by default) adds help where decisions are made; turn it off once
you know the page.

- **Which tab do I need?** — a map from your question to the analysis that answers it. Each button opens its tab,
  and on *Diagnostic accuracy & agreement* and *Paired, rates & stratified* the analysis it names. It also links
  to the *Which test?* chooser, whose recommendation opens its analysis the same way (a signed-rank test opens on
  its own summary, not on the mean).
- **Every parameter is explained** — hover the help icon of any input: what it means, typical values and what
  changes when you change it.
- **Before you run: the plan** — once the groups and variables are chosen, the page shows, for each variable,
  the test that will run and why (the same rules as the engine: Welch's test by default, a rank test for small
  and strongly skewed groups, Fisher's exact test for sparse 2x2 tables), the group sizes, missing data, and
  warnings: very small or unbalanced groups, many groups, variables with 20% or more missing values, and tests
  run without a multiple-testing correction. It suggests a correction (none for one test, Holm up to 9 tests,
  Benjamini-Hochberg for screens of 10 or more) and applies it in one click.
- **Detailed view** — choosing a test by hand shows what that test assumes. The result card lists its
  **assumption checks**, which are diagnostics, not gates: the test runs regardless. Each line names the group it
  concerns (*Normality, diabetes = No (n = 506)*), gives the finding with its test and p-value, and says what it
  means for the test that ran:
  - unequal variances are not required by Welch's test, but undermine Student's t-test and the one-way ANOVA;
  - non-normality matters for a test of means only in small groups (fewer than 30 values), and never for a rank
    test.
- **Figures of the detailed view** — four figures in a two-column grid, one colour per group throughout:
  - the box plot with n and brackets on the pairs that the result above it gives under 0.05 (its test for two
    groups; for three or more the adjusted p-values of its pairwise table, labelled "adj. p");
  - the mean of each group with its 95% CI;
  - the histograms as the percentage of each group, so that groups of different sizes compare;
  - a normal Q-Q plot of each group, standardised within the group, which matches the normality lines of the
    card.
- **ANCOVA model check** — complete observations per model parameter (at least 10, better 20), rows excluded
  for missing values, covariates largely explained by the group (possible mediators or collinearity), and a
  reminder of how to choose covariates.
- **Power & sample size** — a four-step plan; the effect can be given directly or from what you expect in the
  outcome's own terms (two means and an SD, several group means and an SD, or event proportions per group);
  results are written as a sentence ("To detect ... with 80% power ... you need ... participants") with a
  reminder to add a dropout margin, and achieved power is put in context (below 50%, below the 80% target).

---

## Hypothesis Testing

### Test Selection

The application guides test selection based on the analysis configuration:

| Factor | Options |
| --- | --- |
| **Outcome Variable** | Continuous or categorical. |
| **Comparison Variable** | Binary, multi-group, or continuous. |
| **Parametric / Non-Parametric** | Welch's test by default (Welch's t-test for two groups, Welch ANOVA for more). A rank test (Mann-Whitney U, Kruskal-Wallis) when you force the non-parametric route, or when the groups are very small (n < 15) and strongly skewed. Normality and equal variances are reported as diagnostics; they do not choose the test. |

### Available Statistical Tests

#### Univariate

| Test | When Used |
| --- | --- |
| **Welch's t-test** | Two-group comparison of means (the default; does not assume equal variances). |
| **Student's t-test** | Two-group comparison of means assuming equal variances (chosen by hand in the detailed view). |
| **Mann-Whitney U** | Two-group comparison (non-parametric). |
| **Welch ANOVA** | Multi-group comparison of means (the default; does not assume equal variances). |
| **One-way ANOVA** | Multi-group comparison of means assuming equal variances (chosen by hand in the detailed view). |
| **Kruskal-Wallis** | Multi-group comparison (non-parametric). |
| **Pearson chi-square** | Categorical vs categorical association (without continuity correction). A test family forced for the numeric variables does not change a table's test. |
| **Fisher's Exact** | A 2x2 table with an expected count below 5 (chosen automatically), or chosen by hand in the detailed view. The 2x2 panel always gives its p-value beside Pearson's and the Yates-corrected one. |
| **Pearson Correlation** | Linear relationship between two continuous variables. |
| **Spearman Correlation** | Monotonic relationship (non-parametric). |

#### Post-hoc & Corrections

| Method | Description |
| --- | --- |
| **Games-Howell** | Post-hoc pairwise comparison after Welch ANOVA (the default route). |
| **Tukey HSD** | Post-hoc pairwise comparison after ANOVA. |
| **Dunn's Test** | Post-hoc after Kruskal-Wallis (tie-corrected, Holm-adjusted). |
| **Holm** | Family-wise error rate correction; the default (*Holm (recommended)*). |
| **Bonferroni** | Conservative multiple testing correction. |
| **FDR (Benjamini-Hochberg)** | False discovery rate correction. |

### Effect Size Interpretation

| Measure | Applies To |
| --- | --- |
| **Hedges' g** | Two-group mean differences (Welch or Student t-test). |
| **Rank-biserial r** | Mann-Whitney U. Its interval is DeLong's, on the logit scale. |
| **Eta-squared (η²)** | ANOVA / multi-group comparisons. |
| **Cramér's V** | Chi-squared / categorical associations. |

Results include effect size magnitude labels (small / medium / large) based on standard thresholds.

The Mann-Whitney test comes with the **Hodges-Lehmann shift** (the median of the differences between every value of
one group and every value of the other) and its 95% interval. The interval is computed from the ordered differences
and the distribution of the Mann-Whitney statistic, as R's `wilcox.test(conf.int = TRUE)` does (exact below 50 per
group without ties, a normal approximation otherwise). Nothing is drawn at random: the same data give the same
interval. To read it:

- It holds the shifts that the test does not reject, and its two ends. With tied values (whole numbers, scores) an
  end can be a shift that the test itself rejects: the interval can then touch 0 beside p < 0.05, and the result
  says so. The rank-biserial r gives the size of the difference in that case.
- The estimate is the median of the differences. R reports another point between the two middle differences when
  their number is even and the groups are large or tied; the two ends are R's.
- Like the test, it assumes two distributions of the same shape. When the spreads differ and the groups are of
  unequal size it is too narrow if the smaller group is the more spread (87% for a nominal 95%) and too wide the
  other way round; the result says which. The rank-biserial r and its interval do not assume it.
- Groups of 3 and 3 or 3 and 4 values are too small for a 95% interval: none is given.

The Wilcoxon signed-rank test comes with the **pseudo-median** of the differences and its interval, built the same
way. The pairs without a difference are left out of the test, by its rule, and so of the pseudo-median and of its
interval: the result says how many. Five differences are too few for a 95% interval.

---

## Multivariate Analysis (ANCOVA)

Analysis of Covariance adjusts group comparisons for confounding variables.

### Configuration

1. **Outcome Variable** — the dependent variable (continuous).
2. **Group Variable** — the independent factor (categorical).
3. **Covariates** — continuous variables to control for.

### Output
- Adjusted group means.
- F-statistic, p-value, and partial η² for the group effect.
- Covariate coefficients and their significance.
- Residual diagnostics.

---

## Power & Sample Size Analysis

Estimate the sample size needed to detect a meaningful effect, or the power of your current sample.

### Parameters

| Parameter | Description |
| --- | --- |
| **Effect Size** | The smallest effect worth detecting: Cohen's d, f or w directly, or computed from expected means and SD, group means, or event proportions per group. |
| **Alpha (α)** | Significance level (default 0.05). |
| **Power (1 − β)** | Desired statistical power (default 0.80). |
| **Number of Groups** | For multi-group comparisons. |

### Outputs

- **Required sample size** — reported **per group and in total** (the one-way ANOVA and Kruskal-Wallis
  calculators follow statsmodels' convention where the sample size is the total over all groups; the
  Kruskal-Wallis figure divides the ANOVA requirement by the asymptotic relative efficiency, 0.955 for
  normal data or the 0.864 worst case).
- **Achieved power** given the current per-group sample size.
- **Chi-square** — the calculator takes the degrees of freedom, (rows − 1) × (columns − 1), of the
  contingency table (df = 1 for a 2×2 table).

---

## Z-Score Standardisation

Convert raw variable values into Z-scores relative to a reference population or the sample itself.

### Modes

| Mode | Description |
| --- | --- |
| **Whole cohort** | Z-scores computed from the dataset's own mean and standard deviation. |
| **Internal control group** | Mean and SD of a reference group of the cohort (for example controls or the placebo arm); groups coded 0/False are supported. |
| **Manual reference values** | Mean and SD entered per variable (published population norms). |

### Output
- A summary per variable: the reference mean and SD, the mean, SD and range of the Z-scores, and the number and share of values with |Z| > 2.
- Plots: mean Z-scores by group (forest plot), a heatmap across samples and an individual profile.
- **Download Z-Score Data** (the data with one `<variable>_Z` column per variable) and **Download Summary Table** (Excel). The Z-scores are not added to the dataset.

---

## Methodological Guidance
- Use the **Which test?** page (Analyze > Which test?) to identify the most appropriate test: four questions give the recommended analysis, the effect size to report and where to run it.
- **Normality** tests (Shapiro-Wilk) are reported as diagnostics, not used to choose the test: Welch's tests are the default, and a rank test suits very small, strongly skewed groups.
- For multiple comparisons, always apply a correction method to control false positives.
- Power analysis should be performed **before** data collection when possible (a priori).

---

## Survival & regression (Analyze > Survival & regression)

The page starts from the outcome. Choose **Time to event**, **Binary (yes/no)** or **Count or rate** at the top; the
page then asks two rows of questions:

1. **The outcome:** the follow-up time and the event; the binary variable and the level counted as the event; or the
   count, its person-time (optional) and the model, Poisson or negative binomial.
2. **The comparison:** **Compare by**, the exposure or group you compare (a treatment arm, a risk factor), and
   **Adjust for**, the variables measured at or before the start of follow-up that may confound the comparison. Both
   are optional, but a model needs at least one variable.

With **Guidance** on (the default), a box under the questions gives the plan before anything runs: what Run will do,
on how many rows and events, and what to check first. It names:

- codes other than 0 and 1 in the event, and negative follow-up times;
- the rows a model leaves out for a missing value;
- fewer than 10 events per estimated term;
- a variable left with one value in the rows used (the model leaves it out);
- one value written several ways ("F", "F␣", "female"), each a group of its own: clean the variable first on
  Data > Clean > Categories, into a copy beside it (`sex_clean`), and use the copy;
- a level without an event (logistic: where every row or none has it), whatever its size: its ratio goes to 0 or
  to infinity and cannot be estimated (monotone likelihood, separation). Clean spelling variants first; merge a level
  only with one it belongs with on subject-matter grounds, chosen without looking at the outcome; a real level without
  events needs Firth's penalised likelihood, not available here;
- levels with fewer than 10 events (logistic: events or rows without one), whose ratios may be imprecise;
- variables that are exact combinations of one another (all of them named), or strongly collinear (variance
  inflation above 10; for a categorical variable, the generalised VIF of Fox and Monette on the same scale), named as
  a set: when the comparison is among them, its own ratio is imprecise; when it is not, only the adjustment terms'
  ratios are, which are not read, and the comparison's ratio is not affected;
- a count model without person-time.

It advises; what runs is what you chose. After the fit, terms with an extreme estimate (a ratio near 0 or infinite,
an interval without bound) are flagged, and a fit that did not converge says so. A Cox model with no finite estimate
stops with that reason rather than showing a table of missing values, and one whose covariates are exact combinations
of others (a variable in two units) is refused before the fit.

**Run analysis** runs it. For a time-to-event outcome, one click draws the Kaplan-Meier curves (by the comparison
when it is a grouping variable, with the log-rank test) and fits the Cox model of the comparison and the adjustment;
**Analyses** keeps either or both.

The result reads in this order:

- **the effect:** the comparison's ratio for each level against the first (or per unit of a numeric variable), with
  its 95% interval and p-value; the log-rank test; the events; what the model is adjusted for;
- **the figure:** the Kaplan-Meier curves with their bands and the numbers at risk under the time axis, or the
  model's ratios on a log scale, the comparison's terms filled and in colour, the adjustment terms hollow and grey;
- **the warnings** of the fit;
- **Model details:** every term of the model, the reference levels and the method;
- **Checks:** events per term, the proportional-hazards test per term and the concordance (Cox), the apparent AUC
  and the pseudo-R² (logistic), the dispersion (Poisson) or alpha (negative binomial), and the AIC.

The ratios of the variables you adjust for are adjustment terms, not effects to interpret: each is adjusted for the
others, not for its own confounders (the "Table 2 fallacy"). Leave **Compare by** empty to read every term of a model
alike. Each outcome keeps its choices while another is open.

| Method | What it gives | Reference |
| --- | --- | --- |
| Kaplan-Meier | survival curve per group with pointwise 95% Greenwood (log-log) intervals, median survival | Kaplan & Meier 1958 |
| Log-rank test | chi-square test of equal survival across groups | Mantel 1966 |
| Cox proportional hazards | hazard ratios with Wald intervals (Efron ties); Grambsch-Therneau proportional-hazards test and concordance when the `survival` extra (lifelines) is installed | Cox 1972 |
| Logistic regression | adjusted odds ratios with Wald intervals, pseudo-R2, the apparent (in-sample) DeLong AUC, which overstates the discrimination in new participants; warns below 10 events per parameter | Hosmer et al. 2013 |
| Poisson / negative binomial | incidence-rate ratios with an optional person-time offset; over-dispersion check | Cameron & Trivedi 2013 |

Categorical covariates are one-hot coded with their first (alphabetical) level as reference; the page states it.

The event indicator must read 1 (event) or 0 (censored): numbers 0 and 1, booleans, or words such as Yes/No,
Dead/Alive and Event/Censored. Any other code is refused with a message rather than guessed. A coding of 1 =
censored and 2 = event (as in R's survival package) must be recoded first, and a competing event needs its own
analysis.

## Diagnostic accuracy & agreement, and Paired, rates & stratified (Analyze > Hypothesis tests & epidemiology)

Both tabs follow the pattern of Survival & regression. **Question**, at the top of the tab, opens one analysis at a
time; each keeps its choices and its result while another is open.

- **Nothing is chosen for you.** Every column starts empty, and the list of a second column puts first the columns
  whose name resembles the first (`sbp_baseline`, then `sbp_6m`). A value typed for one column (a cut-off, a
  reference value) is cleared when the column changes.
- **Before you run: the plan** (Guidance on) says what Run will do and on how many rows, then what to check first:
  rows left out for a missing value, a direction the data contradict, two columns that do not hold the same values, a
  reference equal to the data's own mean. It advises; **Run analysis** is disabled only while nothing can be computed,
  and its help then says what is missing (with Guidance off as well).
- **The result** reads the estimate with its 95% interval first, then the test (p written `< 0.001`, never
  `1.5e-43`), then the counts, and one sentence saying what was compared and in which direction. The statistic, the
  effect sizes, the assumption checks and the method are folded under **Details**. An estimate and its interval
  are written with the same decimals, those the interval needs; a half is rounded away from zero, in a
  p-value too. **How to read this** closes
  each result with what is to know of the analysis whatever the data; one Run that gives two results (*Agreement
  of two measurements*) names each in its first figure and has one reading, after the last.
- **A result stays** while its choices are unchanged, with the line saying what it was computed on, and can be added
  to the study dossier. After a change, the page says which choices the last result belongs to.
- **With imputed data selected**, each analysis says what it reads: pooled over the imputed datasets, or which
  observed rows. The plan of a pooled test counts the rows the imputed datasets give it and the values imputed;
  a column left out of the imputation is named, with the rows that lack it.

### Diagnostic accuracy & agreement

| Question | You choose | What it gives |
| --- | --- | --- |
| **Accuracy of a test** | the reference standard and the value that means the condition is present; whether the test's result is **a number** (a score or a marker) or **positive or negative**; for a number, whether the condition is more likely when it is **higher** or **lower**, and the cut-off; for a yes/no test, its column and the value that means a positive test, or the four counts of a 2x2 table you type; **how the participants entered the study** | for a score, the ROC curve and its AUC with the DeLong interval (the area alone when a group holds one participant, when the two groups do not overlap or when the score holds one value: the interval would mislead there, and a warning says why); with a cut-off, or for a yes/no test, the 2x2 table, sensitivity and specificity (Wilson intervals), predictive values where the sampling allows, likelihood ratios and the diagnostic odds ratio |
| **Agreement of two measurements** | two or more numeric columns measuring the same quantity; which analyses; what counts as agreement for the ICC | Bland-Altman mean difference and limits of agreement with their intervals (two columns), and the intraclass correlation, ICC(2,1) absolute agreement or ICC(3,1) consistency, with the Shrout-Fleiss interval; one Run gives both |
| **Agreement of two raters (kappa)** | the two raters' columns; whether the categories are names or ordered grades, and for grades their order and how a near miss counts | the share put in the same category, Cohen's kappa (weighted, linear or quadratic, for ordered grades) with its interval, and the cross-table |

- **The cut-off** has three settings. *None* (the default) gives the curve and its AUC only. *A value fixed
  beforehand* is the one to report. *Found on these data* (Youden's J) is exploratory: sensitivity and specificity
  read at a cut-off chosen on the same data are optimistic, and the page says so with the result.
- **The direction is asked, not assumed.** For a marker that falls with the condition (a low ejection fraction),
  choose **lower**: the test is then positive *at most* the cut-off. The plan shows the median of the test with and
  without the condition, and warns when the direction chosen contradicts them.
- **A yes/no test** (positive or negative, read from a column of two values) is assessed from the 2x2 table of
  the test against the reference standard, on the rows where both are recorded. The value that means a positive
  test is offered when one reads so (*Positive*, *Yes*, 1 beside 0, *Detected*), and both values are named in the
  plan before Run. A yes/no test has one sensitivity and one specificity: no curve, no AUC, no cut-off.
- **The 2x2 table of a paper** (*Counts from: Numbers I type*) is a calculator. Its four fields are laid out as
  the table: the test's result in the rows, the condition by the reference standard in the columns (a paper's
  table may be the other way round). Once the four counts are typed, their margins are written under them, to
  compare with the source's, and the result follows the numbers: no plan, no Run, and the analysis population and
  the imputation do not apply. How the participants entered the study and the prevalence where the test will be
  used are asked as for a test of the dataset, and kept apart from its answers. A table without participants with
  the condition, or without it, is refused, and so is a test that is always positive or always negative. A test
  positive more often without the condition than with it *points the other way*: its two rows, or its two columns,
  may be exchanged. A table typed the other way round (the condition in its rows) is not flagged by any measure:
  compare the totals written under the grid with the paper's. With fewer than 10 participants on a side, the page
  says that the study dossier will write the table without its counts and measures (see below).
  The table is taken as counting each participant once: counts of lesions, segments or readings, several
  per participant, give intervals that are too narrow. A table has no ROC curve, and nothing can be said from it of
  who the participants were, or of a reference standard done for some of them only.
- **Indeterminate results.** A column with a third value (indeterminate, not done) is not offered. To read the
  test on its definite results, make that value missing in a copy (Data > Clean). Then read it again with that
  value counted as positive, and as negative (two more copies): in use, an indeterminate result is acted on one
  way or the other, so the accuracy without them is not the test's. Counted as positive, specificity can only
  fall; counted as negative, sensitivity can only fall. Report the three readings, and how many indeterminate
  results there were (Shinkins et al. 2013, BMJ 346:f2778; STARD item 15).
- **In the Word dossier** the 2x2 table and the measures of a test are written, small cells included, unless fewer
  than 10 participants have the condition, or are without it; a cut-off found on the data that calls fewer than 10
  participants to one side is not written either. A line then says that the page shows them. A cut-off typed
  beforehand that calls fewer than 10 participants to one side is written with its table and its measures, without
  its value: typed among the largest scores, it is one of theirs. A 2x2 table you type follows the rule of a table
  of the dataset, its counts being counted as participants': with fewer than 10 on a side of the reference
  standard, the dossier writes its title and its source, and neither its four counts nor a measure. Nor does it
  write a table typed that holds the four counts, in any order, of a table it does not write: the table of an
  accuracy result computed on this dataset since it was loaded, or another table typed that is held back (the same
  counts typed again with rows and columns exchanged).
- **Predictive values follow how the participants entered the study.** *As they came* (a series): every
  participant eligible in a period, or a random sample of them, taken before anyone knew who had the condition; the
  share with the condition is then the setting's prevalence, and predictive values are read at it. *Sampled apart*
  (two-gate): a group known to have the condition and a group known not to; that share was set by the sampling,
  and the result says that sensitivity and specificity may read higher than where the test will be used (clearer
  cases, healthier participants without the condition; Lijmer et al. 1999). A
  test of sensitivity 85% and specificity 90%, read on 100 participants with the condition and 100 without, gives
  a positive predictive value of 89.5%; where 2% have the condition, it is 14.8%. The question starts at *Not
  stated*, which reads no predictive value at the share in the data. The prevalence where the test will be used
  (strictly between 0 and 1), typed beside the question, gives them at it whatever the sampling, with an interval
  carried from the likelihood ratio's (Mercaldo's logit interval), the prevalence taken as known. A prevalence
  is written with the figures typed (1 in 2,500 reads "0.04%").
- **At a zero cell** a likelihood ratio is 0, or has no upper bound: the result gives the one bound the data leave
  (Koopman's score interval), for example "LR- 0, at most 0.142" when none of 30 participants with the condition
  tested negative (and 24 of 30 without it did). Elsewhere the interval is Simel's, the one published tables give.
  The diagnostic odds ratio then adds 0.5 to every cell, and says so. When the test calls no one positive, or
  everyone, there is no likelihood ratio, and no predictive value at a prevalence: the result everyone has says
  nothing beyond the prevalence.
- **Partial verification.** When those who tested positive had the reference standard more than 1.25 times as
  often as those who tested negative (or less than 0.8 times), the plan and the result say so with the counts: if
  the reference standard followed the test result, sensitivity reads too high and specificity too low when those
  who tested positive had it more often, and the other way round when those who tested negative did (Begg & Greenes
  1983). The likelihood ratios and the predictive values at a prevalence given are read from them, and err with
  them. The predictive values among those who had the reference standard do not, if it followed the test result
  alone; their share with the condition is then not the prevalence, even in a series. With few participants the
  result adds that the difference may be chance. When one test result never had the reference standard (biopsies
  after a positive screen only), sensitivity and specificity cannot be read from the data, and the plan says so.
- **Kappa** is computed on the participants rated by both, with the same categories on both sides of the table, so
  that the diagonal is agreement even when one rater never uses a category. Numbers are compared by value (2 and
  2.0 are one grade), and so are texts beside a column of numbers ("2.0" against 2: the plan says which writings
  were read as numbers). Two columns of texts are compared as written: "250.0" and "250.00", "01" and "1" are
  two codes, which the plan names, with the column to clean if they are one grade. For ordered grades the order is offered
  when the grades themselves say it (numbers, Roman numerals); grades written in words ("low", "medium", "high")
  are placed by you, lowest first, before Run: their alphabetical order is no scale. Its benchmark (Landis & Koch) is read on
  the interval and given for the unweighted kappa only; the ICC's (Koo & Li) is read on its interval too.

### Paired, rates & stratified

| Question | You choose | What it gives |
| --- | --- | --- |
| **Paired measurements**, a number | the first and the second measurement; the summary of the change | the mean change (paired t-test) or the typical change (Wilcoxon signed-rank, pseudo-median from the ordered averages of every pair of differences, as R's `wilcox.test`) with its 95% interval, Cohen's d_z or the matched-pairs rank-biserial r |
| **Paired measurements**, yes or no | two columns holding the same two values; the value whose share is counted | the change in that share, in points, with its interval; who changed, and which way; McNemar's exact test on the pairs that changed |
| **One group against a reference**, a mean | the measurement; a reference value fixed beforehand; the summary | the mean (or typical value) with its interval, and its difference from the reference: one-sample t-test or Wilcoxon signed-rank |
| **One group against a reference**, a share | a yes/no variable and the value counted, read from the dataset, or two numbers you type; the reference share | the share with its Wilson interval and the exact binomial test |
| **Stratified (Mantel-Haenszel)** | a yes/no outcome and its event; what is compared and its **reference group**; one variable of 2 to 8 groups to adjust for; **how the participants entered the study** | the odds ratio (Robins-Breslow-Greenland interval) adjusted for that variable and, when the design allows, the risk or prevalence ratio (Greenland-Robins) and difference (Sato's variance), beside the unadjusted ones; each stratum's table and ratios; whether the strata differ (Woolf for the risk or prevalence ratios, Breslow-Day for the odds ratios) |
| **Rates (from counts)** | one rate, two rates, or observed against expected events; the numbers | events per person-time with exact Poisson intervals; the rate ratio with the exact conditional interval (Clopper-Pearson, the interval of R's `poisson.test`) and a test that agrees with it (twice the smaller tail; R's own p-value is computed another way and can differ): the interval excludes 1 exactly when p < 0.05; the standardised ratio (SMR or SIR) with its exact Poisson interval and the test that agrees with it (twice the smaller tail; R's `poisson.test` computes its p-value another way and can differ) |

- **Rates is a calculator.** It reads the numbers you type, not the dataset: its fields start empty, it has no Run
  button, and its result follows the numbers and says where they came from. The analysis population and the
  imputation do not apply to it. The typed share of *One group against a reference* and the typed table of
  *Accuracy of a test* work the same way.
- **A calculator's result can go into the study dossier.** Under the result, the line *From the numbers typed*
  writes them with their names, and **Add to the study dossier** keeps the calculation. *Where the numbers come
  from (optional)* takes a publication and its table, a report, a count of your own and its date: it is written
  with the calculation, as you type it (a publication's authors may be named; never a participant). The same numbers
  are one item: a source typed after adding is written in its place with **Update the source in the study
  dossier**; another number is another calculation, and the dossier keeps the earlier one as it was. A calculation
  read no data: it is never stale, the participant flow does not count it, and the Word dossier writes it in a
  section of its own, *Calculations from numbers typed by hand*, computed again from its numbers when the document
  is built. It is written as typed: the dossier's rules for small groups read the results of the dataset, not
  numbers you type, with one exception, the 2x2 table of *Accuracy of a test* (see above). A calculation stays
  with the dataset loaded: loading another clears it, as it clears the results.
- **How the participants entered the study.** The stratified analysis and the 2x2 panel ask it, once the outcome
  is chosen, and show only what the design supports. *Not stated* (where they start) gives the odds ratio only:
  it means the same whatever the sampling. *Followed over time* (a cohort, or a randomised trial whose groups were
  formed by chance) gives risks, their ratio and their difference, and the number needed to treat for a trial
  only. *At one point in time* (cross-sectional) gives prevalences, their ratio and difference. *By their outcome*
  (case-control) gives the odds ratio only: the share with the outcome was set by the sampling. The design is part
  of the result's settings, and the dossier writes it.
- **From the 2x2 panel.** The button *Adjust for one variable (Mantel-Haenszel)* of the 2x2 panel (Analysis tab)
  opens the stratified analysis with the panel's outcome, its event, its two groups, its reference group and its
  study design already chosen: only the variable to adjust for is left to choose, and the plan shows the rest
  before Run.
- **The strata.** One combined ratio sums the strata up only when their ratios are alike. The result says so in three
  ways: no evidence that they differ (which is no proof that they are alike: the test has little power in small
  strata), they differ (said beside the combined ratio: report the ratio of each stratum), or not tested (fewer
  than two strata hold both groups and both outcomes, or the combined odds ratio is 0 or has no value). When no
  stratum holds both groups and both outcomes, the plan refuses the analysis: nothing can be compared. A stratum
  with an empty cell can have an odds ratio without an upper bound: the table says so, and the sentence on the
  strata names it. A stratum that holds one group only, or one outcome only,
  has no odds ratio of its own: it adds nothing to the combined odds ratio, and the two tests (the
  Cochran-Mantel-Haenszel test of the association, the Breslow-Day test that the strata are alike) read the
  others; the result says how many. The risk ratio reads every stratum. Each test that the strata are alike stands
  beside its own measure: Woolf's for the risk (prevalence) ratios, Breslow-Day's for the odds ratios. Woolf's test
  reads the strata with an event in both groups: a stratum with events in one group only (a risk ratio of 0, or
  without an upper bound) is counted beside its verdict, and when Breslow-Day reads it and finds that the strata
  differ, or when Woolf's test cannot run, Breslow-Day's line stands in. With a common outcome and baseline risks
  that differ between the strata, the odds ratios differ between strata whose risk ratios do not, and the other way
  round: when the two tests part so, the result says why, with the reference group's risks; at one baseline risk
  they part by chance or by power, and the strata are to be read one by one. The adjusted risk difference stands
  beside the strata's own: with a common risk ratio and baseline risks that differ, their differences differ. How
  much the variable adjusted for mattered is read on the risk ratio, adjusted against unadjusted: an odds ratio can
  move without any distortion. In a randomised trial a difference between the two is chance, not confounding. In a
  cross-sectional sample the odds ratio is a prevalence odds ratio; the page keeps one name for it in every design.
  To adjust for several variables at once, use a logistic model (Survival & regression, Binary).
- **A change within one group** is not the effect of a treatment: time, regression to the mean and who stayed also
  move it. To compare groups, adjust for the first measurement (Analysis tab, Multivariate).

**Known limits of these two tabs**

- **A share against a reference:** the exact binomial test and the Wilson interval are two methods. Next to the
  reference they can part (3 of 10 against 10%: p = 0.070 beside an interval from 10.8% to 60.3%); the result then
  says so, with the end of the interval that stands next to the reference. McNemar's exact test and the interval
  of the change (Wald, with 0.5 added to each of the two cells of the pairs that changed) can disagree the same
  way, more often, and the result says so too.
- **The matched-pairs rank-biserial r** of a signed-rank test is given as a size, without a sign: read the
  direction on the typical change.
- **The AUC's interval** (DeLong) is cut at 0 and at 1: next to 1 its upper end reads 1.000.
- **Accuracy of a test** takes the reference standard as right: where it errs, sensitivity and specificity measure
  agreement with it. Two tests on the same participants are compared on their pairs, not as two results side by
  side: *Paired measurements, Yes or no* on the participants with the condition (a criterion) gives the difference
  in sensitivity, and on those without it the difference in specificity. Samples of clear cases and healthy
  controls flatter a test (Lijmer et al. 1999). The index test and the reference standard are each to be read
  without knowing the other's result (STARD items 13a and 13b), and a reference standard that differs by test
  result (differential verification) cannot be seen from the data. An ordered result in words (negative, equivocal, positive) is not
  offered: code it as numbers to read it as a score. A 2x2 table from a paper cannot be typed in this version.
- **The study design is said in each analysis.** The 2x2 panel and its pooled detail share it, the panel's button
  carries it to the stratified analysis, and another outcome starts at *Not stated*. An individually matched
  case-control study needs a conditional analysis (McNemar's test for pairs), not this one.
- **Rates are typed.** Rates read from the dataset are those of a count model (Survival & regression, Count or
  rate). A calculator's result follows the numbers typed. Nothing links those numbers to the study's data: if they
  were read from it, a calculation kept in the dossier is not updated when the data change.

## Analyses with multiply imputed data

Run the multiple imputation on **Data > Enrich > Handle missing data > Multiple imputation (for inference)**
(chapter 3). The sidebar then offers **Analysis data**: *Observed* or *Imputed (m = ...)*. With *Imputed*, the
analysis pages run each analysis on every imputed dataset of the analysis population and combine the results
with Rubin's rules (van Buuren 2018). The complete-case analysis is shown under each pooled result.

| Page | Pooled analyses |
| --- | --- |
| Survival & regression | Kaplan-Meier curves (pooled on the log(-log) scale, median read from the pooled curve), log-rank test (D2), Cox, logistic and count models (ratios pooled on the log scale, D1 test of each factor) |
| Hypothesis tests > Analysis | Welch t-test (two groups); group means with each group's own variance and Welch's degrees of freedom, tested by D1 (three or more groups); odds ratio, risk ratio and risk difference (binary variable); chi-square test of independence (D2); ANCOVA (Type II tests by D1, adjusted means, R2 by Harel's method) |
| Hypothesis tests > Paired, rates & stratified | paired and one-sample t-tests |

**Test selection.** The group comparison pooled over the imputed datasets uses the recommended analysis by
default. Neither recommended analysis of a numeric variable assumes equal variances, as on the observed data:

- **two groups:** Welch's t-test;
- **three groups or more:** the group means compared as Welch's ANOVA compares them on the observed data, which
  has no pooling rule. Each group keeps its own variance (s²/n), and each pooled quantity has Welch-type degrees
  of freedom: n − 1 for a group mean, Satterthwaite's for a difference, Welch's (1951) for the D1 test of the
  group effect, which also takes Welch's second-order correction. When the imputations agree, the pooled
  statistic is Welch's F. Below the pooled result, the complete cases show their group means and Welch's ANOVA.
  - Each group needs two values or more: deselect or merge a group of one value. Below 5 values, a group's own
    variance is estimated poorly, and the page warns that the test can reject too often.
  - The pooled test only sees the differences in variance that the imputations keep: when the groups' variances
    may differ, impute within each group (*Impute separately within*, chapter 3).
  - When the variances are in fact equal, the pooled test rejects somewhat less often than its nominal level: the
    price of the smallest df over the imputations and of Welch's correction.

With *Choose the method*, a numeric variable in two groups can be compared with Student's t-test instead, and three
groups or more with the equal-variance linear model (a one-way ANOVA), each pooled the same way. The page then
warns that the recommended analysis does not assume equal variances, and remains approximately valid when they
are equal (Delacre 2017 for Welch's test). The summary and the study dossier mark the analysis as chosen.
Categorical variables have a single pooled analysis, and rank tests and Fisher's exact test have no pooling rule:
run them on the observed data.

How to read a pooled table:

- **df**: Barnard-Rubin degrees of freedom. They are small when the imputed datasets disagree.
- **FMI**, the fraction of missing information: the share of the information about the estimate that the
  missing values cost. A large FMI with a small m calls for more imputations (White, Royston & Wood 2011).
- **RIV**: the relative increase in variance due to the missing values.
- **D1** tests several coefficients at once (a factor) with a pooled Wald test. **D2** combines chi-square
  statistics; it is approximate.

Not pooled: rank tests (Mann-Whitney, Kruskal-Wallis, Wilcoxon), Fisher's exact test, Hodges-Lehmann shifts
and bootstrap intervals give no estimate with a variance to combine; the ICC and Bland-Altman limits have no
established pooling rule; z-scores and min-max scaling depend on each imputed dataset. The page gives the reason
and the alternative. McNemar, Mantel-Haenszel, the share read from the dataset, diagnostic accuracy and kappa analyse
the observed data in this version, and each says so beside its Run.

**Zero cells in a 2x2 table.** A zero cell gets the +0.5 (Haldane-Anscombe) correction in its own imputed
dataset only. When that happens in some imputed datasets but not all, their ratios measure different things, so
they are not pooled: the summary and the dossier give the pooled chi-square test (D2), the detail the risk (or
prevalence) difference where the study design supports one, and the page says why.
- The option *Zero cells: add 0.5 to every cell of every 2x2 table* applies the correction everywhere, so that the
  ratios can be pooled.
- Report that run as a sensitivity analysis; the page and the dossier label it so.

An imputation is used only while it fits the analysis population. After a change of the ticked criteria or
of the imputed variables, the pages say why the imputed data are not used and analyse the observed data until
the imputation is run again.

Values filled by **single imputation** (Global imputation, formula imputation) are treated as observed by
every analysis. A result that uses them shows a warning: its standard errors and p-values are too small.
