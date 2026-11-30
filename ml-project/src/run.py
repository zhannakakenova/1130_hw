"""Regenerate the original-file audit, experiment, and Korean report."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv" / "mpl-cache"))

from audit import audit_workbook
from experiment import run_experiment
from report import create_report
from teaching_data import generate, history_windows, verify_history


def github_url(explicit):
    raw = explicit
    if not raw:
        result = subprocess.run(["git", "-C", str(ROOT), "remote", "get-url", "origin"],
                                capture_output=True, text=True, check=False)
        raw = result.stdout.strip()
    match = re.fullmatch(
        r"(?:https?://github\.com/|git@github\.com:|ssh://git@github\.com/)"
        r"([\w.-]+/[\w.-]+?)(?:\.git)?/?", raw or "",
    )
    if explicit and not match:
        raise ValueError("Use the GitHub repository URL, including owner and repository.")
    return "https://github.com/" + match[1] if match else None


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path,
                        default=ROOT / "references" / "synthetic_listeria_weather_3x.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--github-url")
    parser.add_argument("--font", type=Path, default=Path("/Library/Fonts/Arial Unicode.ttf"))
    args = parser.parse_args()
    repository = github_url(args.github_url)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    audit = audit_workbook(args.workbook)
    save_json(out / "workbook_audit.json", audit)
    records, signals = generate()
    windows = history_windows(records.date, signals)
    verify_history(records, signals, windows)
    records.to_csv(out / "teaching_records.csv", index=False)
    signals.to_csv(out / "teaching_history.csv")
    result, predictions = run_experiment(records, windows)
    save_json(out / "experiment.json", result)
    predictions.to_csv(out / "test_predictions.csv", index=False)
    report = create_report(audit, records, result, predictions, out, args.font, repository)
    print(report)


if __name__ == "__main__":
    main()
