"""The frozen map of the go/no-go selection (D-037) loads exactly, is used as x = T(z) with z ~ N(U mu, I), and the
log-probabilities live in steering coordinates.  Reads only freeze.json of the probe data (hashes), never the data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from reframe.steering import load_steering
from reframe.steering.policy import gaussian_logp, load_selection_map

SEL = Path("/ICONAS/users/rishabh/reframe/runs/gonogo_real/selection")
FREEZE = Path("/ICONAS/users/rishabh/reframe/data/probes/ext_can_e5000_v1/freeze.json")
pytestmark = pytest.mark.skipif(not (SEL / "map.pt").exists(), reason="selection missing")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_files_match_freeze_json():
    fz = json.loads(FREEZE.read_text())
    assert sha(SEL / "map.pt") == fz["maps_sha256"]
    assert sha(SEL / "U.npy") == fz["bases_sha256"]
    assert sha(SEL / "U_other.npy") == fz["other_basis_sha256"]
    assert sha(SEL / "settings.json") == fz["settings_sha256"]
    assert sha(SEL / "selection.json") == fz["selection_sha256"]


def test_loaded_map_reproduces_the_audit():
    T, h = load_selection_map(SEL / "map.pt")
    assert h == json.loads(FREEZE.read_text())["maps_sha256"] and T.variant == "tuned_seq_p8/adapted_sequential"
    T.double()
    z = torch.randn(400000, 28, dtype=torch.float64, generator=torch.Generator().manual_seed(5))   # as in freeze_audit.py
    with torch.no_grad():
        x = T(z)
        back = T.inverse(x)
    assert (back - z).abs().max() < 1e-12                                   # audit: inverse error ~1e-14
    assert (x.norm(dim=1) - z.norm(dim=1)).abs().max() < 1e-12              # radius preserved
    assert abs(float(((x - z) ** 2).mean() ** .5) - 0.3862) < 1e-3          # audit: moved rms
    C = np.cov(x.numpy().T)
    assert np.abs(C - np.eye(28)).max() < 0.02 and x.mean(0).abs().max() < 0.01   # still N(0, I) at mu = 0


def test_a_map_file_that_is_not_the_frozen_one_is_refused(tmp_path):
    for n in ("selection.json", "settings.json", "U.npy"):
        (tmp_path / n).write_bytes((SEL / n).read_bytes())
    blob = torch.load(SEL / "map.pt", weights_only=True)
    blob["state"] = {k: v + 1e-3 if v.dtype.is_floating_point else v for k, v in blob["state"].items()}
    torch.save(blob, tmp_path / "map.pt")
    with pytest.raises(ValueError):
        load_selection_map(tmp_path / "map.pt")


def test_native_noise_is_T_of_z_and_logp_is_in_steering_coordinates():
    st = load_steering(28, SEL / "U.npy", SEL / "map.pt")
    assert st.k == 8 and st.T is not None and st.T_sha256 == sha(SEL / "map.pt") and st.U_sha256 == sha(SEL / "U.npy")
    g = torch.Generator().manual_seed(0)
    mu = 0.7 * torch.randn(64, 8, generator=g)
    eps = torch.randn(64, 28, generator=g)
    ls = torch.zeros(8)
    z, y = st.compose(mu, ls, eps)
    assert torch.equal(z, eps + mu @ st.U.T)                               # z = eps + U mu, unit covariance
    assert torch.allclose(y, z @ st.U) and torch.allclose(y - mu, eps @ st.U, atol=1e-6)    # y - mu = U^T eps ~ N(0, I_8)
    x = st.native(z)
    with torch.no_grad():
        assert torch.equal(x, st.T(z))
        z_back = st.T.double().inverse(x.double()).float()
    st.T.float()
    assert (z_back - z).abs().max() < 1e-4                                  # the decoder sees x = T(z); T^{-1}(x) = z
    logp = gaussian_logp(y, mu, ls)
    ref = torch.distributions.Normal(mu, torch.ones(8)).log_prob(y).sum(-1)    # density of y in R^8, not of x in R^28
    assert torch.allclose(logp, ref, atol=1e-5)
    assert torch.allclose(gaussian_logp(z_back @ st.U, mu, ls), logp, atol=1e-3)   # same value when recomputed from x


def test_act_hands_T_of_z_to_the_decoder(tmp_path):
    from reframe.experiments.adapt import AdaptConfig, AdaptRun
    from reframe.steering import PPOConfig
    from tests.experiments.toy import ToyGenerator

    class Capture(ToyGenerator):
        def decode(self, s, x):
            self.last = x.clone()
            return super().decode(s, x)

    gen = Capture(ds=3, da=7, H=4)
    gen.env_kwargs.update(da=7, H=4)
    st = load_steering(28, SEL / "U.npy", SEL / "map.pt")
    cfg = AdaptConfig(ckpt="toy", budget_steps=100, n_envs=2, backend="serial", env_factory="tests.experiments.toy:make_env",
                      generator_factory="x:y", ppo=PPOConfig(decisions_per_update=32, minibatch=16), seed_version=2)
    run = AdaptRun(cfg, tmp_path / "r", generator=gen, steering=st, log=lambda m: None)
    eps = torch.randn(5, 28, generator=torch.Generator().manual_seed(1))
    obs = np.zeros((5, 3))
    _, mu, ls, y, logp, chunks = run._act(obs, eps)
    z, y2 = st.compose(mu, ls, eps)
    assert torch.equal(gen.last, st.T(z)) and torch.equal(y, y2)
    assert not torch.allclose(gen.last, eps)                                  # the map really moves the noise (mu = 0 here)
