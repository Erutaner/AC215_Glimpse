"""Summarize per-service test results and coverage, and enforce the MS4 floor.

Reads the artifacts uploaded by the CI test matrix (one folder per service,
named coverage-<service>, holding coverage.xml and junit.xml), writes a table
to the GitHub job summary, and fails if API/backend line coverage, summed over
the backend services, is below --min percent. Standard library only.
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def coverage_counts(path: Path) -> tuple[int, int]:
    root = ET.parse(path).getroot()
    return int(root.get("lines-covered", 0)), int(root.get("lines-valid", 0))


def test_counts(path: Path) -> dict[str, int]:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    keys = ("tests", "failures", "errors", "skipped")
    return {k: sum(int(s.get(k, 0)) for s in suites) for k in keys}


def pct(covered: int, valid: int) -> float:
    return 100.0 * covered / valid if valid else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--min", type=float, default=50.0)
    parser.add_argument("--backend", default="", help="comma-separated backend services")
    args = parser.parse_args()
    backend = [s for s in args.backend.split(",") if s]

    rows, missing = [], []
    found = {p.name.removeprefix("coverage-"): p for p in args.reports.glob("coverage-*") if p.is_dir()}
    for service in sorted(set(found) | set(backend)):
        folder = found.get(service)
        cov = folder / "coverage.xml" if folder else None
        junit = folder / "junit.xml" if folder else None
        if not cov or not cov.exists():
            missing.append(service)
            continue
        covered, valid = coverage_counts(cov)
        tests = test_counts(junit) if junit and junit.exists() else {}
        rows.append((service, service in backend, covered, valid, tests))

    lines = [
        "## Tests and coverage",
        "",
        "| Service | Scope | Tests | Failed | Skipped | Lines covered | Coverage |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for service, is_backend, covered, valid, t in rows:
        failed = t.get("failures", 0) + t.get("errors", 0)
        lines.append(
            f"| {service} | {'API/backend' if is_backend else 'data science'} | {t.get('tests', '-')} "
            f"| {failed} | {t.get('skipped', '-')} | {covered}/{valid} | {pct(covered, valid):.1f}% |"
        )

    b_cov = sum(r[2] for r in rows if r[1])
    b_val = sum(r[3] for r in rows if r[1])
    total = pct(b_cov, b_val)
    ok = not missing and total >= args.min
    lines += [
        "",
        f"**API/backend coverage: {total:.1f}%** ({b_cov}/{b_val} lines), floor {args.min:.0f}%: "
        + ("PASS" if ok else "FAIL"),
    ]
    if missing:
        lines.append(f"Missing coverage report for: {', '.join(missing)}")

    report = "\n".join(lines)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
