"""Source-only selection of conditional coordinate reflections.

The mixed reward ``a0 + sign(a2) a1`` has a linear term in one coordinate and a
sign interaction in two others. A reflection that sends ``z_i`` to ``-z_i``
when ``z_c < 0`` is an involution. Off the hyperplane ``z_c = 0`` its Jacobian
determinant has absolute value 1, and it preserves the standard Gaussian
because ``z_i`` is symmetric and independent of ``z_c``.

The coordinates are not given to the procedure. It estimates
``E[b z_i sign(z_c)]`` on source rewards, protects coordinates that already
carry a linear signal, and accepts a reflection only when a held-out half of
the states shows both a large statistic and an increase in accessible energy.
If nothing clears those bars, the procedure returns the identity.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch

from reframe.examples.controlled import kl_from_start, kl_step


def reflect(z: torch.Tensor, flips: Sequence[tuple[int, int]]) -> torch.Tensor:
    """Apply each ``(i, c)`` reflection to the original ``z``.

    Flipped coordinates are distinct, and none of them is also a condition.
    That keeps the map an involution: each flipped coordinate is multiplied by
    a sign that does not depend on a flipped coordinate, so a second application
    restores the input and the coordinates stay uncorrelated.
    """
    flipped = [i for i, _ in flips]
    conditions = [c for _, c in flips]
    if len(set(flipped)) != len(flipped):
        raise ValueError("a coordinate is reflected more than once")
    if set(flipped) & set(conditions):
        raise ValueError("a reflected coordinate cannot also be a condition")
    out = z.clone()
    for i, c in flips:
        sign = torch.where(z[..., c] < 0, -torch.ones_like(z[..., c]), torch.ones_like(z[..., c]))
        out[..., i] = sign * z[..., i]
    return out


def _centered(reward: torch.Tensor) -> torch.Tensor:
    return reward - reward.mean(dim=1, keepdim=True)


def interaction_stats(z: torch.Tensor, reward: torch.Tensor):
    """Per-coordinate linear coefficients and sign-interaction scores.

    ``z`` is ``[S, N, D]`` and ``reward`` is ``[S, N]``. Scores are means over
    states of within-state means. Standard errors are the state-level standard
    deviation divided by ``sqrt(S)``.
    """
    if z.ndim != 3 or reward.shape != z.shape[:2]:
        raise ValueError("expected z [S, N, D] and reward [S, N]")
    b = _centered(reward)
    alpha_s = (b.unsqueeze(-1) * z).mean(1)
    sign = torch.where(z < 0, -torch.ones_like(z), torch.ones_like(z))
    score_s = torch.einsum("sn,sni,snc->sic", b, z, sign) / z.shape[1]
    scale = math.sqrt(z.shape[0])
    return {
        "alpha": alpha_s.mean(0),
        "score": score_s.mean(0),
        "se_alpha": alpha_s.std(0, unbiased=True) / scale,
        "se_score": score_s.std(0, unbiased=True) / scale,
    }


def reflect_plane(z: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Flip the coordinate along ``u`` when ``v · z < 0``.

    ``u`` and ``v`` are orthonormal. Off the hyperplane ``v · z = 0`` the
    Jacobian determinant has absolute value 1. The map is an involution, and it
    preserves the standard Gaussian because ``u · z`` is symmetric and
    independent of ``v · z``.
    """
    if z.shape[-1] != u.shape[-1] or u.shape != v.shape:
        raise ValueError("u and v must match the ambient dimension")
    if abs(float((u * u).sum()) - 1) > 1e-4 or abs(float((v * v).sum()) - 1) > 1e-4:
        raise ValueError("u and v must be unit vectors")
    if abs(float((u * v).sum())) > 1e-4:
        raise ValueError("u and v must be orthogonal")
    coord = (z * u).sum(dim=-1)
    negative = (z * v).sum(dim=-1) < 0
    shift = torch.where(negative, -2 * coord, torch.zeros_like(coord))
    return z + shift.unsqueeze(-1) * u


def _flatten_reward(z: torch.Tensor, reward: torch.Tensor):
    if reward.shape != z.shape[:2]:
        raise ValueError("reward must have shape [S, N]")
    return z.reshape(-1, z.shape[-1]), _centered(reward).reshape(-1)


def directional_scores(z: torch.Tensor, reward: torch.Tensor, directions: torch.Tensor,
                       protect: torch.Tensor | None = None):
    """For each unit row of ``directions``, the score ``E[b sign(v·z) z]`` with ``v`` removed.

    If ``protect`` is a unit vector, that direction is removed as well. Returns
    the orthogonal feature ``[M, D]`` and its norm ``[M]``.
    """
    flat, b = _flatten_reward(z, reward)
    if directions.ndim != 2 or directions.shape[1] != flat.shape[1]:
        raise ValueError("directions must have shape [M, D]")
    sign = torch.where(flat @ directions.T < 0, -torch.ones(flat.shape[0], directions.shape[0], dtype=flat.dtype, device=flat.device),
                       torch.ones(flat.shape[0], directions.shape[0], dtype=flat.dtype, device=flat.device))
    feature = ((b.unsqueeze(1) * sign).T @ flat) / flat.shape[0]
    feature = feature - (feature * directions).sum(dim=-1, keepdim=True) * directions
    if protect is not None:
        # Remove the part of protect orthogonal to each direction, then remove
        # that axis. Doing it in this order leaves the feature orthogonal to
        # both, including when protect is not perpendicular to the direction.
        residual = protect.unsqueeze(0) - (protect.unsqueeze(0) * directions).sum(dim=-1, keepdim=True) * directions
        length = residual.norm(dim=-1, keepdim=True)
        usable = length.squeeze(-1) > 1e-8
        unit = residual / length.clamp_min(1e-12)
        feature = feature - (feature * unit).sum(dim=-1, keepdim=True) * unit * usable.unsqueeze(-1)
    return feature, feature.norm(dim=-1)


def select_direction(z: torch.Tensor, reward: torch.Tensor, n_random: int = 2048,
                     energy_margin: float = 0.25, val_fraction: float = 0.5,
                     se_mult: float = 5.0, refine_rounds: int = 6, refine_scale: float = 0.2,
                     refine_scale_late: float | None = None, refine_samples: int = 32,
                     min_ratio: float | None = None,
                     generator: torch.Generator | None = None) -> dict:
    """Search unit directions for one sign reflection. Source pairs only.

    The population target for ``r = q0·z + sign(q2·z)(q1·z)`` is ``v = q2``,
    where ``E[r sign(v·z) z] = q1``. A candidate is kept only when the
    reflection raises held-out energy by ``energy_margin``. Otherwise the
    result is the identity.
    """
    if reward.shape != z.shape[:2]:
        raise ValueError("reward must have shape [S, N]")
    n_states = z.shape[0]
    n_val = int(round(n_states * val_fraction))
    n_train = n_states - n_val
    if n_train < 2 or n_val < 2:
        raise ValueError("need at least two training and two validation states")
    zt, zv = z[:n_train], z[n_train:]
    rt, rv = reward[:n_train], reward[n_train:]
    dim = z.shape[-1]
    alpha = ( _centered(rt).unsqueeze(-1) * zt).mean(dim=(0, 1))
    alpha_state = (_centered(rt).unsqueeze(-1) * zt).mean(dim=1)
    se_alpha = alpha_state.std(dim=0, unbiased=True).norm() / math.sqrt(n_train)
    protect = None
    if float(alpha.norm()) > se_mult * float(se_alpha):
        protect = alpha / alpha.norm()
    eye = torch.eye(dim, dtype=z.dtype, device=z.device)
    random = torch.randn(n_random, dim, dtype=z.dtype, device=z.device, generator=generator)
    random = random / random.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    directions = torch.cat([eye, random], dim=0)
    _, train_norm = directional_scores(zt, rt, directions, protect)
    shortlist = torch.topk(train_norm, k=min(16, directions.shape[0])).indices
    best_v = directions[shortlist]
    best_score = train_norm[shortlist]
    for round_index in range(refine_rounds):
        scale = refine_scale_late if refine_scale_late is not None and round_index >= max(refine_rounds // 2, 1) else refine_scale
        noise = torch.randn(best_v.shape[0], refine_samples, dim, dtype=z.dtype, device=z.device, generator=generator)
        noise = noise - (noise * best_v.unsqueeze(1)).sum(dim=-1, keepdim=True) * best_v.unsqueeze(1)
        trial = best_v.unsqueeze(1) + scale * noise
        trial = trial / trial.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        flat_trial = trial.reshape(-1, dim)
        _, trial_norm = directional_scores(zt, rt, flat_trial, protect)
        trial_norm = trial_norm.reshape(best_v.shape[0], refine_samples)
        choice = trial_norm.argmax(dim=1)
        improved = trial_norm[torch.arange(best_v.shape[0], device=z.device), choice] > best_score
        picked = trial[torch.arange(best_v.shape[0], device=z.device), choice]
        best_v = torch.where(improved.unsqueeze(-1), picked, best_v)
        best_score = torch.where(improved, trial_norm[torch.arange(best_v.shape[0], device=z.device), choice], best_score)
    feature, val_norm = directional_scores(zv, rv, best_v, protect)
    order = torch.argsort(val_norm, descending=True)
    identity = accessible_energy(zv, rv, [])
    chosen = None
    for index in order.tolist():
        norm = float(val_norm[index])
        if norm < 1e-8:
            continue
        v = best_v[index]
        u = feature[index] - torch.dot(feature[index], v) * v
        if protect is not None:
            axis = protect - torch.dot(protect, v) * v
            if float(axis.norm()) > 1e-8:
                axis = axis / axis.norm()
                u = u - torch.dot(u, axis) * axis
        if float(u.norm()) < 1e-8:
            continue
        u = u / u.norm()
        mapped = reflect_plane(zv, u, v)
        energy = float((_centered(rv).unsqueeze(-1) * mapped).mean(dim=(0, 1)).pow(2).sum())
        bar = identity + energy_margin
        if min_ratio is not None:
            bar = max(bar, identity * min_ratio)
        if energy > bar:
            chosen = {
                "u": u.detach(),
                "v": v.detach(),
                "val_energy": energy,
                "val_score": norm,
            }
            break
    return {
        "direction": None if chosen is None else (chosen["u"], chosen["v"]),
        "protected": [] if protect is None else [int(torch.argmax(protect.abs()))],
        "val_energy": identity if chosen is None else chosen["val_energy"],
        "identity_val_energy": identity,
        "val_score": 0.0 if chosen is None else chosen["val_score"],
    }


def accessible_energy(z: torch.Tensor, reward: torch.Tensor, flips: Sequence[tuple[int, int]]) -> float:
    """Plug-in ``||E[b T(z)]||^2`` from the observed pairs ``(z, b)``.

    For an involutive Gaussian-preserving map this equals ``||E[r(T(z)) z]||^2``,
    which is the mean-shift gradient, and it does not re-query the reward.
    """
    b = _centered(reward)
    zt = reflect(z, flips)
    g = (b.unsqueeze(-1) * zt).mean(dim=(0, 1))
    return float((g * g).sum())


def select_reflections(z: torch.Tensor, reward: torch.Tensor, se_mult: float = 5.0,
                       energy_margin: float = 0.25, val_fraction: float = 0.5) -> dict:
    """Choose reflections from the first states and accept them on the rest.

    ``reward`` is the source sample, one scalar per draw of ``z``. It is not a
    reward function and is never evaluated at a transformed point.
    A coordinate is protected when its training linear coefficient exceeds
    ``se_mult`` of its state-level standard error. A candidate ``(i, c)`` must
    agree in sign across the split, clear ``se_mult`` standard errors on the
    held-out states, and raise held-out energy by at least ``energy_margin``.
    """
    if reward.shape != z.shape[:2]:
        raise ValueError("reward must have shape [S, N]")
    n_states = z.shape[0]
    n_val = int(round(n_states * val_fraction))
    n_train = n_states - n_val
    if n_train < 2 or n_val < 2:
        raise ValueError("need at least two training and two validation states")
    zt, zv = z[:n_train], z[n_train:]
    rt, rv = reward[:n_train], reward[n_train:]
    train = interaction_stats(zt, rt)
    val = interaction_stats(zv, rv)
    protected = train["alpha"].abs() > se_mult * train["se_alpha"]
    candidates = []
    dim = z.shape[-1]
    for i in range(dim):
        if bool(protected[i]):
            continue
        for c in range(dim):
            if c == i:
                continue
            st = train["score"][i, c]
            sv = val["score"][i, c]
            if float(st * sv) <= 0.0:
                continue
            if float(sv.abs()) < se_mult * float(val["se_score"][i, c]):
                continue
            candidates.append((float(sv.abs()), i, c))
    def legal(i, c, chosen_flips):
        flipped = {prev_i for prev_i, _ in chosen_flips}
        conditions = {prev_c for _, prev_c in chosen_flips}
        return i not in flipped and i not in conditions and c not in flipped and c != i

    # Rank by the held-out energy of the reflection itself. The raw score of
    # (c, i) can be large when (i, c) is the true pair, and accepting both
    # would correlate the coordinates.
    ranked = []
    for _, i, c in candidates:
        if not legal(i, c, []):
            continue
        gain = accessible_energy(zv, rv, [(i, c)]) - accessible_energy(zv, rv, [])
        ranked.append((gain, i, c))
    ranked.sort(reverse=True)
    chosen: list[tuple[int, int]] = []
    base = accessible_energy(zv, rv, chosen)
    identity_energy = base
    for gain, i, c in ranked:
        if gain < energy_margin or not legal(i, c, chosen):
            continue
        trial = chosen + [(i, c)]
        energy = accessible_energy(zv, rv, trial)
        if energy > base + energy_margin:
            chosen = trial
            base = energy
    return {
        "flips": chosen,
        "protected": [i for i in range(dim) if bool(protected[i])],
        "n_candidates": len(candidates),
        "train_energy": accessible_energy(zt, rt, chosen),
        "val_energy": base,
        "identity_val_energy": identity_energy,
    }


def crossfit_gradient(reward: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    n = reward.shape[0]
    half = n // 2
    centered = torch.empty_like(reward)
    centered[:half] = reward[:half] - reward[half:].mean()
    centered[half:] = reward[half:] - reward[:half].mean()
    return (eps * centered.unsqueeze(-1)).mean(0)


def run_adapt(reward_of, dim: int, n_updates: int, delta: float, batch: int, seed: int, eval_batch: int):
    """KL-target full-space mean shift.

    ``reward_of`` maps a native-noise batch ``[B, D]`` to a reward tensor ``[B]``.
    """
    mu = torch.zeros(dim, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    values, spent = [], []
    eps0 = torch.randn(eval_batch, dim, generator=generator, dtype=torch.float64)
    values.append(float(reward_of(eps0).mean()))
    for _ in range(n_updates):
        eps = torch.randn(batch, dim, generator=generator, dtype=torch.float64)
        reward = reward_of(eps + mu)
        if reward.shape != (eps.shape[0],):
            raise ValueError("reward_of must return one reward per draw")
        g = crossfit_gradient(reward, eps)
        mu, step_kl = kl_step(mu, g, delta)
        eps_e = torch.randn(eval_batch, dim, generator=generator, dtype=torch.float64)
        values.append(float(reward_of(eps_e + mu).mean()))
        spent.append(step_kl)
    return {"J": values, "step_kl": spent, "final_kl": kl_from_start(mu)}
