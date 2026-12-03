"""
What the application's texts may not claim. A statistical sweep of the application (30 November 2026) found texts
that said more than their method supports: a test that does not reject read as proof ("the adjusted means are
statistically valid"), a quality index read as a verdict ("Excellent: ready for analysis."), a z-score read as a
clinical rule, a p-value called "Kolmogorov-Smirnov" that was Lilliefors', an option "Auto-Detect (Robust)" that
detected nothing. They were corrected; this gate keeps them from coming back.

It reads the text the code can show: every string constant of the application's packages and entry points, the
parts of an f-string included, docstrings left out; and the chapters the Handbook page renders, line by line. A
wording that is gone is refused in both. A wording that still stands in texts not yet corrected has a ceiling, which
only falls: the count may not rise, and once a text is corrected its ceiling is lowered with it.

What it does not read: a text built by joining constants with "+" across a watched wording (none today), the README
and the website (the documents' own claims tests read those).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "app_pages",
    "ui",
    "explore",
    "utils",
    "enrich",
    "monitor",
    "manage",
    "biostats",
    "core",
    "graph",
    "ingest",
)
ENTRY_POINTS = ("main.py", "manage_users.py")
# the chapters of documentation/ that the Handbook page does not show (app_pages/views/handbook.py: HIDDEN)
HIDDEN_CHAPTERS = frozenset(
    {"13_Audit_Report_2026-10", "12_IAM_Architecture_and_BetterAuth_Evaluation"}
)

# Wordings that are gone from the application: none may come back.
REFUSED: dict[str, str] = {
    "ready for analysis": r"(?i)\bready for (the )?(analysis|inference)\b",
    "statistically valid": r"(?i)\b(statistically|clinically) valid\b|\bANCOVA validity\b|\bis valid across\b",
    "a check that 'holds'": r"\b(assumption|slopes?|normality|variances?)\b[^.]{0,60}\b(holds|is met|are met|and met|satisfied)\b",
    "a violation 'detected'": r"(?i)\b(violation|heteroscedasticity)\b[^.]{0,40}\bdetected\b",
    "a mechanism found": r"\b(MAR|MNAR)( or MNAR)? detected\b|(?i:\blikely (not )?MCAR\b)",
    "praise for the data": r"\bGreat job\b|\blooks clean\b",
    "Auto-Detect (Robust)": r"\bAuto-Detect \(Robust\)",
    "a clinical rule from a z-score": (
        r"\bClinical Decision Rules\b|\bAbnormal(ly)?\b|\bnormal limits\b|\bBorderline\b"
        r"|(?i:\boutside (the )?normal range\b|\b(potentially )?abnormal (values?|range)\b)"
    ),
    "a pre-test that decides": r"→ (Non-)?Normal\b|(?i:\bvariances are (un)?equal\b)",
    "a minimum size given as a fact": r"\bn\s*(≥|>=|>|<)\s*30\b|\bCLT\b",
    "Sig / Not Sig": r"\bNot Sig\b|\bSig \(",
    "a band named for another quantity": r"\bAdd Confidence Interval\b|\bLine Plot with Confidence Interval\b",
    "an odds ratio read as a cause": (
        r"(?i)\bdoes not affect (the )?outcome\b|\bExposure (\*\*)?(increases|decreases)"
    ),
    "adjusted, when nothing was": r"\bsignificant dependencies\b",
    "the outlier share named a validity": r"(?i)\bstatistical validity\b",
    "a result said to prove": r"(?i)(?<!not )(?<!no )(?<!n't )\bprov(es|ed|en)\b",
    # the missing-data scan's "Direction" read "distribution of X differs when Y is missing" on every row
    "a difference on every row": r"\bdiffers when\b",
    # the single-variable mode headlined "Top Influencer", and the panel read "influenced by the values"
    "an association read as an influence": r"\bInfluencer\b|\binfluenced by\b",
    "a normality flag": r"\bNot Normal\b",
    "Lilliefors named Kolmogorov-Smirnov": r"\bKolmogorov-Smirnov p-value\b",
    # not a statistical claim, but a word with one meaning in a study: consent is the participants'; what the
    # researcher gives before data go to a cloud AI recipient is a confirmation ("written consent" stays)
    "the researcher's confirmation called consent": (
        r"(?i)\b(data[- ]sharing|cloud|AI) consent\b|\bconsent (box|card|notices?)\b"
        r"|\bconsent to send\b|\byour consent\b|\bafter (an )?explicit consent\b"
    ),
}

# Wordings that still stand in texts left for a later round (the sweep's Medium and Low findings: the ANCOVA result
# cards, the summary table's column, the single-variable mode and Little's test panel of the missing-data tab, the
# dashboard's best-practice box, the clustering tab). Each count is the number of string constants that hold the
# wording today. It only falls: a text corrected lowers its ceiling in the same commit.
CEILINGS: dict[str, tuple[str, int]] = {
    # three of the nine are "Significant (Adj)", the summary table's column, which its Excel file holds too:
    # correcting it renames a column of an exported file
    "significant as a verdict": (
        r"\b(No|Not) [Ss]ignificant\b|\bSignificant (Group|\(Adj\)|\?)|(?i:\bstatistically significant\b)"
        r"|\bclinically (significant|meaningful)\b",
        9,
    ),
    # the green title of two Visualize figures, and the reading of a diagnostic that does not reject
    "a title that says Significant": (r"\(Significant\)", 2),
    "a check read as met": (r"\band met\b", 1),
    "confounding controlled": (
        r"\bconfounding (is )?controlled\b|\bcontrolling for confounding\b",
        2,
    ),
    "a mechanism read from a test": (r"\bmechanism is (MAR|MNAR)\b", 2),
    "a share to aim for": (r"\bAim for\b", 2),
    "patients for participants": (r"\bpatients?\b", 2),
    # what the trace's hash chain and a path are said to be ("integrity verified", "Path Verified"), and a change
    # "validated" on the Validate page. Read in texts only (TEXTS_ONLY): "verified" alone is the stored status of a
    # trace and a key of a study's sampling, which the code compares and no reader sees. An icon's name and a
    # sentence that denies the claim ("does not certify", "cannot be verified") are not counted
    "validated, verified, certified": (
        r"(?<!:material/)(?<!not )(?<!cannot be )\b(?i:validated|verified|certif\w+|compliant|guarantee\w*)\b",
        5,
    ),
}
# The ceilings read in texts only: a constant of one word is an id the code stores or compares, not a wording.
TEXTS_ONLY = frozenset({"validated, verified, certified"})
# The same wordings in the chapters the Handbook page renders, counted by line (a wording not named here has none):
# they only fall as well. Among them are lines that are right as they stand ("No real patient is involved", the
# style guide's "never 'confirmed' or 'validated'"): the count holds what is there, so that one more is seen.
CHAPTER_CEILINGS: dict[str, int] = {
    "a mechanism read from a test": 1,
    "patients for participants": 8,
    "validated, verified, certified": 5,
}

# Where a refused wording is rightly written, and only as these values: the Start page computes and caches its
# statistics under these column names, which the statistics cache of a workspace holds, and shows them under other
# names (app_pages.home.shown_statistics).
STORED_NAMES: dict[str, frozenset[str]] = {
    "a normality flag": frozenset(
        {"Not Normal (Shapiro-Wilk)", "Not Normal (D'Agostino K²)", "Not Normal (KS)"}
    ),
    "Lilliefors named Kolmogorov-Smirnov": frozenset({"Kolmogorov-Smirnov p-value"}),
}
STORED_IN = "app_pages/home.py"


def _docstrings(tree: ast.AST) -> set[int]:
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    found.add(id(body[0].value))
    return found


def texts(packages: tuple[str, ...] = PACKAGES) -> list[tuple[str, int, str]]:
    """Every string constant of the application's code that is not a docstring: (file, line, text on one line)."""
    rows: list[tuple[str, int, str]] = []
    paths = [path for package in packages for path in sorted((ROOT / package).rglob("*.py"))]
    paths += [ROOT / name for name in ENTRY_POINTS]
    for path in paths:
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        skip = _docstrings(tree)
        name = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in skip
            ):
                rows.append((name, node.lineno, " ".join(node.value.split())))
    return rows


def chapter_lines() -> list[tuple[str, int, str]]:
    """Every line of the chapters the Handbook page renders: (file, line, text on one line)."""
    rows: list[tuple[str, int, str]] = []
    for path in sorted((ROOT / "documentation").glob("*.md")):
        if path.stem in HIDDEN_CHAPTERS:
            continue
        name = path.relative_to(ROOT).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            rows.append((name, number, " ".join(line.split())))
    return rows


def found(pattern: str, name: str, rows: list[tuple[str, int, str]]) -> list[str]:
    regex = re.compile(pattern)
    stored = STORED_NAMES.get(name, frozenset())
    return [
        f"{file}:{line}: {text[:120]}"
        for file, line, text in rows
        if regex.search(text)
        and not (file == STORED_IN and text in stored)
        and not (name in TEXTS_ONLY and " " not in text)
    ]


@pytest.fixture(scope="module")
def rows() -> list[tuple[str, int, str]]:
    return texts()


def test_the_reader_sees_the_parts_of_an_f_string_and_no_docstring(tmp_path: Path) -> None:
    source = (
        '"""A module that would be ready for analysis."""\n'
        "def f(p):\n"
        '    """Great job, says the docstring."""\n'
        '    return f"Excellent: ready for analysis (p = {p})." + "Great job"\n'
    )
    tree = ast.parse(source)
    skip = _docstrings(tree)
    seen = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip
    ]
    assert any("ready for analysis" in text for text in seen) and "Great job" in seen
    assert not any("docstring" in text or "A module" in text for text in seen)


def test_a_stored_name_is_allowed_as_itself_and_an_id_is_not_a_text() -> None:
    """The cache's column names pass in the one file that holds them, as whole values; a sentence that holds one
    does not. A word that is an id passes a ceiling read in texts; an icon's name and a denial pass it too."""
    name = "a normality flag"
    rows = [
        (STORED_IN, 1, "Not Normal (KS)"),
        (STORED_IN, 2, "This column is Not Normal (KS)"),
        ("app_pages/other.py", 3, "Not Normal (KS)"),
    ]
    assert [hit.split(":")[1] for hit in found(REFUSED[name], name, rows)] == ["2", "3"]
    name = "validated, verified, certified"
    rows = [
        ("core/lineage.py", 1, "verified"),
        ("app_pages/x.py", 2, ":material/verified: Kept"),
        ("manage/dossier.py", 3, "It does not certify compliance with a guideline."),
        ("core/lineage.py", 4, "integrity cannot be verified"),
        ("app_pages/x.py", 5, "Integrity verified: 3 chained steps"),
        ("app_pages/x.py", 6, "The model was validated on the cohort."),
    ]
    assert [hit.split(":")[1] for hit in found(CEILINGS[name][0], name, rows)] == ["5", "6"]


def test_the_chapters_read_are_those_the_handbook_shows() -> None:
    tree = ast.parse((ROOT / "app_pages" / "views" / "handbook.py").read_text(encoding="utf-8"))
    hidden = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "HIDDEN" for target in node.targets)
    )
    assert set(hidden) == set(HIDDEN_CHAPTERS)
    assert len({file for file, _, _ in chapter_lines()}) >= 10


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_claim_that_was_removed_does_not_come_back(
    name: str, rows: list[tuple[str, int, str]]
) -> None:
    """A sentence that denies the wording is refused as well ("the index does not say that the data are ready for
    analysis"): the reader of a screen meets the words, so the sentence is worded another way."""
    hits = found(REFUSED[name], name, rows)
    assert not hits, (
        f"{name} (a sentence that denies it is refused too: word it another way): {hits[:5]}"
    )


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_the_handbook_does_not_bring_a_removed_claim_back(name: str) -> None:
    """The Handbook page renders the chapters of documentation/: a wording removed from the screens was still in two
    of them ("Statistical Validity"), corrected by hand."""
    hits = found(REFUSED[name], name, chapter_lines())
    assert not hits, f"{name}: {hits[:5]}"


@pytest.mark.parametrize("name", sorted(CEILINGS))
def test_a_claim_left_for_later_only_becomes_rarer(
    name: str, rows: list[tuple[str, int, str]]
) -> None:
    pattern, ceiling = CEILINGS[name]
    hits = found(pattern, name, rows)
    assert len(hits) <= ceiling, f"{name}: {len(hits)} texts (ceiling {ceiling}): {hits[:5]}"
    # a ceiling left above the count would let the wording come back: lower it with the texts corrected
    assert len(hits) == ceiling, f"{name}: {len(hits)} texts, lower the ceiling from {ceiling}"


@pytest.mark.parametrize("name", sorted(CEILINGS))
def test_a_claim_left_for_later_only_becomes_rarer_in_the_handbook(name: str) -> None:
    """The ceilings were counted in the code alone: the chapters held fourteen lines with these wordings, and one
    more could join them unseen."""
    hits = found(CEILINGS[name][0], name, chapter_lines())
    ceiling = CHAPTER_CEILINGS.get(name, 0)
    assert len(hits) <= ceiling, f"{name}: {len(hits)} lines (ceiling {ceiling}): {hits[:5]}"
    assert len(hits) == ceiling, (
        f"{name}: {len(hits)} lines, lower the chapters' ceiling from {ceiling}"
    )


def test_the_chapters_ceilings_name_wordings_of_the_gate() -> None:
    assert set(CHAPTER_CEILINGS) <= set(CEILINGS)
