"""The claim manifest: every number of the paper with the committed file that it comes from and the command that computes it again."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "Each claim: id (LaTeX macro), text, value, source (committed file), command (recomputes it), status."


def register(command, claims, manifest="claim_manifest.json"):
    """Replaces the entries of ``command`` by ``claims``, a list of (id, value, text, source).  Entries of other commands stay.  An id belongs to one command only."""
    f = Path(manifest) if Path(manifest).is_absolute() else ROOT / manifest
    d = json.loads(f.read_text()) if f.exists() else dict(schema=SCHEMA, phase_two_manifest="paper/phase_two/claim_manifest.json", claims=[])
    rest = [c for c in d["claims"] if c["command"] != command]
    new = [dict(id=i, text=t, value=v, source=s, command=command, status="verified") for i, v, t, s in claims]
    ids = [c["id"] for c in rest + new]
    assert len(set(ids)) == len(ids), f"used twice: {sorted({i for i in ids if ids.count(i) > 1})}"
    f.write_text(json.dumps(d | dict(claims=rest + new), indent=1) + "\n")
