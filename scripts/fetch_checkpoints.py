"""Download the released DPPO and DSRL policy files from their public Google Drive locations and verify their SHA-256.

    python scripts/fetch_checkpoints.py [--root DIR]      # default: $REFRAME_CKPT_ROOT or ./checkpoints

The Drive ids and hashes are those recorded in docs/environment/CHECKPOINTS.md. A file with another hash is rejected.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

SQ = "dsrl_drive/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint"
FILES = {
    "dppo_drive/lift/lift_state_5000.pt": ("1Ngr-DNxoB9XNCZ2O-NF5p60NzmYlzmWG", "019af475a958577d51fb59350598740606404832fabbc92745473e3dd414efd1"),
    "dppo_drive/lift/lift_state_8000.pt": ("1IyXa6CEXO16mmCCHgNfFTnmvAhA3PVxQ", "5feb20188cdbe58f1e033c65daea2a58a3a9a0b7a919d2518b661616173c0d39"),
    "dppo_drive/can/can_state_5000.pt": ("1L1ZLD1u1Y1YJmRLGzScXbQ02wGS-_cWo", "61851045e6b516807826e3bda4270c9e4a086023f2dd85af00eadb59d9b98a1b"),
    "dppo_drive/can/can_state_8000.pt": ("1_3-QcDrWCH6cPRPLuVnYQt25ymvBYHgn", "f2960563eb8260d4432bae2d276bf60d2dd01978975408b5b1fb7c24e187c37b"),
    "dppo_drive/square/square_state_8000.pt": ("1lP9mNe2AxMigfOywcaHOOR7FxQ-KR_Ee", "368ce587294896b224eb549ba5f3a41cde3ebd249a1f6625eadd6926695c14b1"),
    f"{SQ}/state_3000.pt": ("1ELIyYgqlXabq5Mx3qAHT0PSnsVx_xjTk", "e4b391aedc33e8a94bb5cbe25fc737159b64963f51bec22c5e3e104dc1e32373"),
    "dppo_drive/norm_lift/normalization.npz": ("1d3WjwRds-7I5bBFpZuY27OT9ycb8r_QM", "efb4f8faf17849b24ffc6a9e375370a7429346d92fc28494680623e77298984c"),
    "dppo_drive/norm_can/normalization.npz": ("14FxHk9zQ-5ulAO26a6xrdvc-gRkL36FR", "a4bb04c498625bfad0ee6faae21674c0a06879cd9f9614bbd2da41a7d0dc1c1a"),
    "dppo_drive/norm_square/normalization.npz": ("1FFMqWVv0145OJjbA_iglkWywmdK22Za-", "68ec0abfd989d5f0121f0e9a1dd074b49f859c167ff941c70d2eff8006074ff3"),
    "dsrl_drive/robomimic/square/normalization.npz": ("11FU3rRlXotAzNiFy_jWltHS6ZSDm2JMr", "68ec0abfd989d5f0121f0e9a1dd074b49f859c167ff941c70d2eff8006074ff3"),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import gdown
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("REFRAME_CKPT_ROOT", "checkpoints")))
    root = ap.parse_args().root
    bad = []
    for rel, (fid, want) in FILES.items():
        p = root / rel
        if not (p.exists() and sha(p) == want):
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".part")
            try:
                gdown.download(id=fid, output=str(tmp), quiet=True)
                got = sha(tmp) if tmp.exists() else "missing"
            except Exception as e:
                got = f"download failed: {type(e).__name__}"
            if got != want:
                tmp.unlink(missing_ok=True)
                bad.append(rel)
                print("FAILED", rel, got)
                continue
            tmp.rename(p)
        print("ok    ", rel)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
