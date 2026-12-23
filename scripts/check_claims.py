"""Check every claim of the paper against results/summary.json.

    python scripts/check_claims.py

claim_manifest.json lists each claim with the section it appears in, the files that support it and a Python expression over the summary
``S`` that must be true. The script fails if one is not.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    S = json.loads((ROOT / "results" / "summary.json").read_text())
    bad = 0
    for c in json.loads((ROOT / "claim_manifest.json").read_text())["claims"]:
        missing = [f for f in c["evidence"] if not (ROOT / f).exists()]
        ok = not missing and all(eval(e, {"S": S, "min": min, "max": max, "abs": abs, "all": all, "any": any, "len": len, "sum": sum, "set": set}) for e in c.get("checks", []))
        bad += not ok
        print("ok  " if ok else "FAIL", c["id"], c["claim"], f"(missing {missing})" if missing else "")
    return bad


if __name__ == "__main__":
    sys.exit(main())
