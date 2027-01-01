"""Check the offline viewer against saved evidence without executing model code."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPT = HERE.parent / "results/2026/11-13/embedding-study-v2-attempt-1.json"
DIGEST = "e57e51ebc0d03e1695c3a1aa932fae3208489eeaaccbcfdfd915e74b59b530d7"


def check():
    raw = RECEIPT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Frozen report bytes changed")
    source = json.loads(raw)["comparisons"]
    html = (HERE / "index.html").read_text(encoding="utf-8")
    demo, _ = json.JSONDecoder().raw_decode(html.split("const runs = ", 1)[1])
    if set(demo) != {"v2", "v3"}:
        raise ValueError("Expected exactly two candidate profiles")
    for profile, data in demo.items():
        report = source[profile]["value"]
        rows = [
            {
                "task": task["id"],
                "metric": case["metric"],
                "values": case["values"],
                "thresholds": case["thresholds"],
                "loss": case["qualifying_loss"],
                "recovered": case["recovered"],
                "ref": case["reference_regression_exceeded"],
                "quant": case["quantized_regression_exceeded"],
            }
            for task in report["tasks"]
            for case in task["cases"]
        ]
        expected = {
            "size": report["models"]["candidate"]["size"],
            "acceptance": report["acceptance"],
            "cases": rows,
        }
        if len(rows) != 16 or data != expected:
            raise ValueError(f"{profile} display data differ from the frozen report")
        print(f"{profile}: all 16 cases, thresholds, sizes and verdict fields match")


if __name__ == "__main__":
    check()
