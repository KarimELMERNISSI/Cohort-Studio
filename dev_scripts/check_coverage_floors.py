"""
Per-package coverage floors, checked in CI after the test run.

Reads the ``coverage.xml`` written by pytest-cov (the same measurement as ``--cov-fail-under``; the
``.coverage`` data file can miss lines run in Streamlit AppTest threads) and fails when a package falls
under its floor. Every package has one (tests/test_quality_gates.py). Floors sit about 2 points under the
measured values, and only rise: a package more than ``MARGIN`` points above its floor fails too, until the
floor is raised.

Usage: python dev_scripts/check_coverage_floors.py [coverage.xml]
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Measured 2026-10-20 (M5b): app_pages 53.2, biostats 95.0, core 94.3, enrich 69.9, explore 77.0, graph 93.7,
# ingest 90.7, manage 74.3, monitor 8.3 (it needs tests), prompts 87.0, ui 84.9, utils 63.2 (72.4 overall).
# app_pages raised to 54 at 56.3 measured, when the smoke test began opening every tab of the lazy pages; utils to 64
# at 67.0 in CI, with the settings module and its tests (M5b step 3); app_pages to 56, enrich to 70 and manage to 74 at
# 58.4, 72.5 and 76.0, with the one reading of formulas and the trials of the AI engine's suggestions (2026-10-21).
# enrich to 73 at 75.4 with the formula tests of the reviews' follow-ups (2026-10-21); to 75 at 77.3 with the tests of
# the row-wise check and of the exact formulas (2026-10-21); to 78 at 80.9 with the derived variables' check.
# ui to 85 at 87.0 with the connector choice control and its tests (M5b step 4, 2026-10-27).
# manage to 76 at 78.4 with the tests of the Qdrant server's confirmation and folders (2026-10-27).
# core to 94 at 95.8 with the catalogue of criterion kinds and its tests (M5b step 6, 2026-10-28).
# app_pages to 60 at 62.2, with the tests of the Date checks tab and of the missingness clustering, and the smoke test
# opening the new tab; enrich to 83 at 85.0 and manage to 77 at 79.8, which were at the margin (M6, 2026-10-29).
# app_pages to 62 at 64.7 in CI, with the tests of the Enrich page with a draft, the merge's question on the first or
# last row, and the Date checks tab's columns already dates and extraction date (M6, 2026-10-30).
# enrich to 85 at 87.7 with the tests of the recoding (Data > Clean), explore to 77 at 79.1 with those of Domain
# Validity's checks (M6, 2026-10-30, measured locally: CI stopped at two failing tests before its floors).
# enrich to 87 at 89.2 with the tests of the fold rule and of the AI proposals' guard, explore to 80
# at 82.9 with those of Domain Validity's severity and rows on recorded values (M6, 2026-10-31).
# app_pages to 64 at 66.0 with the tests of the Categories page's table, AI popover and corrected records (M6,
# 2026-11-02).
# explore to 82 at 84.2 with the tests of Uniformity's cleaned copies and of what each flagged column needs (2026-11-04).
# ui to 87 at 89.0 with the tests of the warnings' words, Settings' silent server and the plans (2026-11-04).
# manage to 79 at 81.1 with the tests of the server address lists and the Qdrant store's errors (2026-11-09).
# app_pages to 66 at 68.1 with the tests of the kept and named addresses and of the dossier's survival blocks
# (2026-11-09).
# utils to 66 at 68.3 with the tests of the environment's commit, code fingerprint and lock checksum (2026-11-10).
# app_pages to 68 at 70.9 with the tests that drive the tabs Diagnostic accuracy & agreement and Paired, rates &
# stratified through the page (2026-11-12).
# app_pages to 70 at 72.1, and utils to 72 at 74.1, with the tests of the dossier's cut-off, the z-score file, the
# clustermap's hidden labels, the density curves and the record of the AI confirmations (2026-11-14).
# manage to 81 at 83.0 with the tests of the calculations from numbers typed: their blocks, their words and the
# dossier's section (2026-11-17).
# utils to 74 at 76.0 with the test of the legend of Visualize's ROC curve (2026-11-18).
# manage to 82 at 84.9, which was at the margin, with the tests of the package's command line (2026-11-23).
# app_pages to 72 at 74.5, explore to 86 at 89.0 and utils to 78 at 80.6, with the tests of the statistical texts:
# the missing-data scan, the group figures, the brackets and the mean's interval, the table's tests and the quality
# score's sentences; explore also by the auditor's three unused methods removed (2026-12-01).
# ingest to 90 at 92.9, which was at the margin (653 of 703 statements, none to spare under 93), with the tests of
# the dates the missing-data scan reads without asking (2026-12-04).
# app_pages to 73 at 75.8, which was at the margin (9,839 of 12,979 statements, 25 to spare under 76), with the tests
# of the document library on the Settings page (2026-12-16).
# manage to 83 at 85.9, which was at the margin (7,761 of 9,030 statements, 4 to spare under 86), with the tests of
# the searches of an index another start has changed (2026-12-21).
# app_pages to 75 at 77.5, which was past the margin (10,134 of 13,078 statements, 64 over 77), with the page tests of
# the suggestions drawn without the document library, the Variable map's among them (2026-12-21).
# app_pages to 77 at 79.9, manage to 87 at 89.3, prompts to 89 at 91.0 and utils to 81 at 83.3, each past the margin
# (by 117, 212, 2 and 31 statements), with the tests of a taxonomy opened, saved and stopped, of the places that say
# when the document library was not searched, and of a provider's errors (2026-12-22).
FLOORS: dict[str, float] = {
    "app_pages": 77.0,
    "biostats": 93.0,
    "core": 94.0,
    "enrich": 87.0,
    "explore": 86.0,
    "graph": 92.0,
    "ingest": 90.0,
    "manage": 87.0,
    "monitor": 6.0,
    "prompts": 89.0,
    "ui": 87.0,
    "utils": 81.0,
}
MARGIN = 4.0  # a package more than this above its floor fails until the floor is raised


def package_coverage(xml_path: Path) -> dict[str, tuple[int, int]]:
    """Covered and total statements per top-level package."""
    totals: dict[str, tuple[int, int]] = {}
    for cls in ET.parse(xml_path).getroot().iter("class"):
        lines = cls.find("lines")
        if lines is None:
            continue
        package = cls.get("filename", "").replace("\\", "/").split("/", 1)[0]
        covered = sum(1 for line in lines if line.get("hits") != "0")
        done, total = totals.get(package, (0, 0))
        totals[package] = (done + covered, total + len(lines))
    return totals


def check(
    xml_path: Path, floors: dict[str, float] = FLOORS, *, annotate: bool = False
) -> list[str]:
    """
    Print one line per package and return the packages under their floor or too far above it. ``annotate`` also
    prints each of those as a GitHub annotation, which the public API shows (a job's log needs admin rights).
    """
    coverage = package_coverage(xml_path)
    failures = []
    for package, floor in floors.items():
        covered, total = coverage.get(package, (0, 0))
        percent = 100.0 * covered / total if total else 0.0
        if percent < floor:
            verdict = "UNDER THE FLOOR"
        elif percent > floor + MARGIN:
            verdict = f"RAISE THE FLOOR to {int(percent) - 2}"
        else:
            verdict = "ok"
        print(f"{package:10s} {percent:5.1f} %  (floor {floor:.0f} %)  {verdict}")
        if verdict != "ok":
            failures.append(package)
            if annotate:
                print(
                    f"::error title=Coverage floor::{package} {percent:.1f} % (floor {floor:.0f} %): {verdict}"
                )
    return failures


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "coverage.xml")
    sys.exit(1 if check(path, annotate=os.environ.get("GITHUB_ACTIONS") == "true") else 0)
