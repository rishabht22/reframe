"""Download the released DPPO / DSRL checkpoints and verify every file against the recorded SHA-256 and size.

Sources and hashes: docs/environment/CHECKPOINTS.md.  Files go to ``reframe.paths.CKPT_ROOT`` (git-ignored).  A file
that does not match its recorded hash is moved aside as ``*.mismatch`` and the script exits with an error.

    python scripts/fetch_checkpoints.py            # Can and Square (needed by the experiments)
    python scripts/fetch_checkpoints.py --all      # also Lift, Transport, one-step chunks, U-Nets and locomotion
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

MORE = {                                                   # added on 2026-12-25 for the second paper phase
    "dppo_drive/lift/lift_unet.pt": ("1T-NGgBmT-UmcVWADygXj873IyWLewvsU", 5300623, "8cd052c3c98553ec227bc2156be3af0cdb6144bd75ae60a93d79591441a360c0"),
    "dppo_drive/can/can_unet.pt": ("1s346KCe2aar_tXX7u8rzjRF3kpwVpH5c", 5331343, "365b3d84a27e841f27b50d2ae304b234514ae31970e056f777d668f27f7de4df"),
    "dppo_drive/square/square_unet.pt": ("11IEgQe0LFI23hn1Cwf6Z_YfJdDilVc0z", 13100111, "ae2f31de0f5be4fee92690eb4a4020a86041b9dd7f5dced5fe3e48f9f59944d3"),
    "dppo_drive/transport/transport_unet.pt": ("1MNGT8j9x1uudugGUcia-xwP_7f7xVY4K", 13567567, "4637f59a86ecf8c8c647107700e09a283b226f560ecf41ad379d5cd15937d966"),
    "dppo_drive/transport/transport_mlp.pt": ("1240FmcDPg_VyXReEtePjBN4MML-OT21C", 19425707, "141e0178b2b31d4c0fce505f0e62ab3e59efe7e924ff3d492a9f59ea2afb7485"),
    "dppo_drive/can/can_ta1_ph.pt": ("1Ze86hw2E0jJinn3Vx683JQ10Gq5FIJad", 4441698, "1bb0372265658d2d2d2c463636cab87130db03c591db5502583481e8858439a0"),
    "dppo_drive/can/can_ta1_mh.pt": ("1pEs1cK1x5obAtJA9pFSN1CWG79gNhH24", 4441698, "71ae98667f9681a2b48b27dace9c55973fac4acb01785d8f839bc8fff16ea3b6"),
    "dppo_drive/square/square_ta1_ph.pt": ("1_Jnz14ySxqbtZa9IIEWkXqy5_-EwJLBw", 18110370, "31a2cf7626cd8cc92c0b48d7ffc66926f39cbadef4717b74a7be2e8d4202babc"),
    "dppo_drive/square/square_ta1_mh.pt": ("1ks1PnUBvFVWPnpGnYL8_eIfLNeGZbv1p", 18110370, "aa6c0500f65a7d37007c26a6d698fcca3367b07f85dbfa00333eeb4d645c3d80"),
    "dppo_drive/norm_transport/normalization.npz": ("1EmC80gIgLoqQ8kRPH5r0mDVqX6NqHO3p", 2186, "f6b893bdee28ab798c1d4293d7de565db61680c57d8909d5c046771a027e5296"),
    "dppo_drive/norm_can_ph/normalization.npz": ("1y04FAEXgK6UlZuDiQzTumS9lz-Ufn47B", 1133, "fb81411e83124a3072efaba223d23428f8c692a8f4f2699f2156aef8d8605473"),
    "dppo_drive/norm_square_ph/normalization.npz": ("1_75UM0frCZVtcROgfWsdJ0FstToZd1b5", 1136, "b6a2bedc7cd4bc40129c51e531eec12f948339472b4f04e1d00fedf34bf2f4a3"),
    "dppo_drive/gym/hopper.pt": ("1uV3beg2YuBRh11t7jnRsyd_M9bsFGOkA", 4442859, "9a5839d3d172d1e24b5bed0831d49bb3116a7e62fafa223c57c322f4bc7e9121"),
    "dppo_drive/gym/walker2d.pt": ("1StopetttozWba4l9u0VT_JW1rYe6kJx2", 4565995, "1a650d5d882c78cfef1d753c532c0bdbced054738b0076efe6ce29d088681fa0"),
    "dppo_drive/gym/halfcheetah.pt": ("1o9ryyeZQAsaB4ffUTCJkIaGCi0frL3G4", 4565995, "ec1169d29e2d0e006f0c2477ee8bc976b2f9b04b2c209df5bce9f36dd42596b8"),
    "dppo_drive/gym/hopper.npz": ("1HHZ2X6r5io6hjG-MHVFFoPMJV2fJ3lis", 1130, "d05b2943bc39772f7f770dfc0a4df2a9f205cb1e05ae74b585cd0dd382a0742e"),
    "dppo_drive/gym/walker2d.npz": ("1NSX7t3DFKaBj5HNpv91Oo5h6oXTk0zoo", 1202, "7d103b793b591081947fca807ae13c2752bd6964621374101f5a89a19346ae16"),
    "dppo_drive/gym/halfcheetah.npz": ("1LlwCMfy1b5e8jSx99CV3lWhcrQWrI2Jm", 1202, "1bc71a75b5cde71bb699cdbb4d169de9309a714b87c08bf88bd9c6c10a963e2a"),
}


IMAGES = {                                                 # added on 2026-12-27: policies that see through a camera
    "dppo_drive/img/lift_mlp.pt": ("19hqNicwKKKDrlS5UMr-FLRu51EAW8Z51", 8547243, "8d19834f7b6198822572357e6768ffc119c87413a6730f45d251de4cd9501b15"),
    "dppo_drive/img/can_mlp.pt": ("1siIKDGVHld3ZH8vDqgu9iE5H9KoaYq_Z", 8547243, "70a180f383c3ebd6a62b7169ae0a423b11f4c90185ab9368a62bc0570d72bc9c"),
    "dppo_drive/img/square_mlp.pt": ("1miud5SX41xjPoW8yqClRhaFx0Q7EWl3V", 14257067, "ff97595730ad9863e818fb48c8cf5c6b87659baf491f3e6aa6aadb4d142077a1"),
    "dppo_drive/img/lift_norm.npz": ("15GnKDIK8VasvUHahcvEeK_uEs1J9i0ja", 1274, "0bf66fad72f7bf8463d4c3ac71ea5ccf44445e1d04df5da65b5e19971e7f7781"),
    "dppo_drive/img/can_norm.npz": ("1APAB6W10ECaNVVL72F0C2wC6oJhhbjWX", 1274, "2d9db6c681ed6b54d2bf7083f7879eca3b0b9c6c6ab9389361b7d0796fd56323"),
    "dppo_drive/img/square_norm.npz": ("1jq5atfHdu-ZMQ8YaFjwcctbJESBYDgP8", 1274, "15eb8c018169a73dfaa8d108cbc692535215c65ed79a33bda29a3ca3ce25be62"),
}


def verify(path, size, sha):
    return path.exists() and path.stat().st_size == size and sha256_file(path) == sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="also fetch the Lift, Transport, one-step and U-Net policies")
    ap.add_argument("--images", action="store_true", help="also fetch the image policies and split them (reframe/generators/image_policies.py)")
    a = ap.parse_args()
    bad = []
    for rel, (fid, size, sha) in {**FILES, **({**LIFT, **MORE} if a.all else {}), **(IMAGES if a.images else {})}.items():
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
    if a.images and not bad:
        from reframe.generators.image_policies import CAMERA, split
        for name in CAMERA:
            split(name)
    sys.exit(f"{len(bad)} file(s) missing: {bad}" if bad else 0)


if __name__ == "__main__":
    main()
