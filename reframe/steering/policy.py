"""Mean-shift sampling in steering coordinates, exact Gaussian log-probabilities and KLs, and (U, T) loading.

One code path serves every method; only the frozen pair (U, T) differs (full mean: U = I, k = D).

Sampling (PDF p.3 eq. 2, p.8, p.16):  eps ~ N(0, I_D),
    z = eps + (mu + (sigma - 1) * (U^T eps)) U^T  = U (mu + sigma * U^T eps) + (I - U U^T) eps,
so with unit covariance (sigma = 1, the default) z = eps + U mu, and at mu = 0 z == eps bit for bit for every
(U, k).  The stored quantity is y = U^T z (k-vector); PPO likelihoods are N(y; mu, diag(sigma^2)) in these
coordinates.  Neither U nor T carries gradients, and the decoder is only ever called under ``no_grad``.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

LOG2PI = math.log(2.0 * math.pi)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ------------------------------------------------------------------ distribution
def gaussian_logp(y: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """log N(y; mu, diag(exp(log_std)^2)) summed over the k steered coordinates. [B]"""
    return (-0.5 * ((y - mu) / log_std.exp()) ** 2 - log_std - 0.5 * LOG2PI).sum(-1)


def kl_gauss(mu_p, ls_p, mu_q, ls_q) -> torch.Tensor:
    """KL(N(mu_p, e^{2 ls_p}) || N(mu_q, e^{2 ls_q})) per row, summed over coordinates. [B]
    For unit covariances this is ||mu_p - mu_q||^2 / 2 (exact)."""
    vp, vq = (2 * ls_p).exp(), (2 * ls_q).exp()
    return (ls_q - ls_p + (vp + (mu_p - mu_q) ** 2) / (2 * vq) - 0.5).sum(-1)


def kl_to_prior(mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """KL(pi(.|s) || prior) per state.  The unsteered complement contributes zero, so this equals the
    latent KL from N(0, I_D): ||mu||^2/2 for unit covariance (PDF p.5 Proposition 2)."""
    return kl_gauss(mu, log_std.expand_as(mu), torch.zeros_like(mu), torch.zeros_like(mu))


# ------------------------------------------------------------------ steering coordinates
class LatentSteering:
    """Frozen basis U [D, k] (orthonormal columns) and frozen map T (or None = identity)."""

    def __init__(self, U: torch.Tensor, T: Optional[torch.nn.Module] = None, device="cpu",
                 U_sha256: str = "identity", T_sha256: str = "identity", U_name: str = "identity", T_name: str = "identity"):
        U = U.detach().to(torch.float32).to(device)
        D, k = U.shape
        err = (U.T.double() @ U.double() - torch.eye(k, dtype=torch.float64, device=U.device)).abs().max().item()
        if err > 1e-5:
            raise ValueError(f"U must have orthonormal columns (max |U^T U - I| = {err:.2e})")
        self.U, self.D, self.k, self.device = U, D, k, device
        self.T = T
        if T is not None:
            T.to(device).float().eval()
            for p in T.parameters():
                p.requires_grad_(False)
        self.U_sha256, self.T_sha256, self.U_name, self.T_name = U_sha256, T_sha256, U_name, T_name

    @classmethod
    def identity(cls, D: int, device="cpu"):
        return cls(torch.eye(D), None, device)

    def compose(self, mu: torch.Tensor, log_std: torch.Tensor, eps: torch.Tensor):
        """Return (z, y) with y = U^T z.  ``log_std`` is [k] (zeros = unit covariance)."""
        e_k = eps @ self.U                                   # U^T eps ~ N(0, I_k), independent of the complement
        delta = mu + (log_std.exp() - 1.0) * e_k
        z = eps + delta @ self.U.T
        return z, z @ self.U

    def native(self, z: torch.Tensor, obs_norm: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x = T(z) (identity when no map)."""
        if self.T is None:
            return z
        with torch.no_grad():
            if getattr(self.T, "obs_dim", 0):
                return self.T(z, obs_norm)
            return self.T(z)

    def manifest(self) -> dict:
        return dict(D=self.D, k=self.k, U_sha256=self.U_sha256, T_sha256=self.T_sha256, U_file=self.U_name, T_file=self.T_name)


# ------------------------------------------------------------------ files
def save_basis(path, U) -> str:
    np.save(path, np.asarray(U, dtype=np.float64))
    return file_sha256(path)


def save_map(path, module, kwargs: dict) -> str:
    """Save a GaussianPairMap as {'type', 'kwargs', 'state_dict'}; kwargs are the constructor arguments."""
    torch.save({"type": "gaussian_pair_map", "kwargs": dict(kwargs), "state_dict": module.state_dict()}, path)
    return file_sha256(path)


def load_basis(path, device="cpu") -> tuple[torch.Tensor, str]:
    p = Path(path)
    U = np.load(p) if p.suffix == ".npy" else np.load(p)["U"]
    return torch.as_tensor(U, dtype=torch.float32), file_sha256(p)


def load_map(path):
    from reframe.transforms import GaussianPairMap
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("type") != "gaussian_pair_map":
        raise ValueError(f"unknown map file type {blob.get('type')!r}")
    m = GaussianPairMap(**blob["kwargs"])
    m.load_state_dict(blob["state_dict"], strict=True)
    return m, file_sha256(path)


def load_selection_map(path, U_path=None):
    """Load the frozen map of a go/no-go selection directory (map.pt = {'state', 'variant'}), rebuilt as in
    docs/design/checks/freeze_audit.py from the sibling settings.json and the sibling U.npy (or ``U_path``).
    Returns (module, sha256 of map.pt).  The hash of map.pt, settings.json and the basis are checked against
    selection.json of the same directory."""
    import json
    from reframe.experiments.source_fit import make_map
    p = Path(path)
    d = p.parent
    sel = json.loads((d / "selection.json").read_text())
    for key, name in (("map_file_sha256", p.name), ("settings_file_sha256", "settings.json")):
        if sel[key] != file_sha256(d / name):
            raise ValueError(f"{name} does not match selection.json ({key})")
    Up = Path(U_path) if U_path is not None else d / "U.npy"
    if file_sha256(Up) != sel["U_file_sha256"]:
        raise ValueError("the basis file is not the selection's U.npy")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    s, kind = ck["variant"].split("/", 1)
    c = json.loads((d / "settings.json").read_text())["settings"][s]
    T = make_map(kind, 28, seed=c.get("seed", 0), hidden=c["hidden"], shared=c["shared"], U=np.load(Up))
    T.load_state_dict(ck["state"], strict=True)
    T.variant = ck["variant"]
    return T.eval(), file_sha256(p)


def load_steering(D: int, U_path=None, T_path=None, device="cpu") -> LatentSteering:
    """U_path None -> U = I (full mean).  T_path None -> T = identity.  Files are hashed (SHA-256) and frozen."""
    if U_path is None:
        U, uh, un = torch.eye(D), "identity", "identity"
    else:
        U, uh = load_basis(U_path)
        un = str(U_path)
        if U.shape[0] != D:
            raise ValueError(f"U has {U.shape[0]} rows, expected D={D}")
    T, th, tn = None, "identity", "identity"
    if T_path is not None:
        if "variant" in torch.load(T_path, map_location="cpu", weights_only=True):
            T, th = load_selection_map(T_path, U_path)
        else:
            T, th = load_map(T_path)
        tn = str(T_path)
        if T.dim != D:
            raise ValueError(f"T has dim {T.dim}, expected D={D}")
    return LatentSteering(U, T, device, uh, th, un, tn)
