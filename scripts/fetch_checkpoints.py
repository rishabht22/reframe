"""Download the released DPPO / DSRL checkpoints and verify every file against the recorded SHA-256 and size.

Sources and hashes: docs/environment/CHECKPOINTS.md.  Files go to ``reframe.paths.CKPT_ROOT`` (git-ignored).  A file
that does not match its recorded hash is moved aside as ``*.mismatch`` and the script exits with an error.

    python scripts/fetch_checkpoints.py            # Can and Square (needed by the experiments)
    python scripts/fetch_checkpoints.py --all      # also Lift
"""
import argparse
import sys

from reframe.generators.diffusion_mlp import sha256_file
from reframe.generators.registry import _SQ_TD100
from reframe.paths import CKPT_ROOT

# relative path -> (Google Drive file id, size in bytes, SHA-256)
FILES = {
    "dppo_drive/can/can_state_5000.pt": ("1L1ZLD1u1Y1YJmRLGzScXbQ02wGS-_cWo", 4613419, "61851045e6b516807826e3bda4270c9e4a086023f2dd85af00eadb59d9b98a1b"),
    "dppo_drive/can/can_state_8000.pt": ("1_3-QcDrWCH6cPRPLuVnYQt25ymvBYHgn", 4613419, "f2960563eb8260d4432bae2d276bf60d2dd01978975408b5b1fb7c24e187c37b"),
    "dppo_drive/norm_can/normalization.npz": ("14FxHk9zQ-5ulAO26a6xrdvc-gRkL36FR", 1498, "a4bb04c498625bfad0ee6faae21674c0a06879cd9f9614bbd2da41a7d0dc1c1a"),
    "dppo_drive/square/square_state_8000.pt": ("1lP9mNe2AxMigfOywcaHOOR7FxQ-KR_Ee", 18454123, "368ce587294896b224eb549ba5f3a41cde3ebd249a1f6625eadd6926695c14b1"),
    "dppo_drive/norm_square/normalization.npz": ("1FFMqWVv0145OJjbA_iglkWywmdK22Za-", 1498, "68ec0abfd989d5f0121f0e9a1dd074b49f859c167ff941c70d2eff8006074ff3"),
    _SQ_TD100: ("1ELIyYgqlXabq5Mx3qAHT0PSnsVx_xjTk", 18454562, "e4b391aedc33e8a94bb5cbe25fc737159b64963f51bec22c5e3e104dc1e32373"),
    "dsrl_drive/robomimic/square/normalization.npz": ("11FU3rRlXotAzNiFy_jWltHS6ZSDm2JMr", 1498, "68ec0abfd989d5f0121f0e9a1dd074b49f859c167ff941c70d2eff8006074ff3"),
}
LIFT = {
    "dppo_drive/lift/lift_state_5000.pt": ("1Ngr-DNxoB9XNCZ2O-NF5p60NzmYlzmWG", 4597035, "019af475a958577d51fb59350598740606404832fabbc92745473e3dd414efd1"),
    "dppo_drive/lift/lift_state_8000.pt": ("1IyXa6CEXO16mmCCHgNfFTnmvAhA3PVxQ", 4597035, "5feb20188cdbe58f1e033c65daea2a58a3a9a0b7a919d2518b661616173c0d39"),
    "dppo_drive/norm_lift/normalization.npz": ("1d3WjwRds-7I5bBFpZuY27OT9ycb8r_QM", 1434, "efb4f8faf17849b24ffc6a9e375370a7429346d92fc28494680623e77298984c"),
}


def verify(path, size, sha):
    return path.exists() and path.stat().st_size == size and sha256_file(path) == sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="also fetch the Lift files")
    a = ap.parse_args()
    bad = []
    for rel, (fid, size, sha) in {**FILES, **(LIFT if a.all else {})}.items():
        p = CKPT_ROOT / rel
        if verify(p, size, sha):
            print("ok (present)", rel)
            continue
        import gdown
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        try:
            gdown.download(id=fid, output=str(tmp), quiet=True)
        except Exception as e:
            print("FAILED", rel, type(e).__name__, str(e).splitlines()[0][:200]); bad.append(rel); continue
        if verify(tmp, size, sha):
            tmp.rename(p); print("ok (downloaded)", rel)
        else:
            tmp.rename(p.with_suffix(p.suffix + ".mismatch")); print("HASH MISMATCH", rel); bad.append(rel)
    sys.exit(f"{len(bad)} file(s) missing: {bad}" if bad else 0)


if __name__ == "__main__":
    main()
