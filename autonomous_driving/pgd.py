"""Observation-space PGD on existing neighbours' x/y/vx/vy measurements."""
import torch
from torch.nn import functional as F


def _feature_vector(values, x, name):
    vector = torch.as_tensor(values, dtype=x.dtype, device=x.device)
    if vector.shape != (4,) or not torch.isfinite(vector).all() or (vector < 0).any():
        raise ValueError(f"{name} must contain four finite, nonnegative values: x y vx vy")
    return vector


def neighbour_bounds(x, epsilon):
    """Return a box with ego, presence, padding and vehicle ordering fixed.

    x has shape (..., 25). Epsilon has four entries in normalized units.
    The maximum perturbable indices are 6..9, 11..14, 16..19 and 21..24.
    Empty neighbour slots have no perturbable entries.
    """
    if x.shape[-1:] != (25,) or not x.is_floating_point():
        raise ValueError("Expected floating-point observations with last dimension 25")
    eps = _feature_vector(epsilon, x, "epsilon")
    obs = x.reshape(*x.shape[:-1], 5, 5)
    mask = torch.zeros_like(obs, dtype=torch.bool)
    mask[..., 1:, 1:] = obs[..., 1:, :1] == 1
    radii = torch.cat((eps.new_zeros(1), eps))
    lower = torch.where(mask, (obs - radii).clamp(-1, 1), obs)
    upper = torch.where(mask, (obs + radii).clamp(-1, 1), obs)
    if not torch.isfinite(x).all() or (lower > obs).any() or (upper < obs).any():
        raise ValueError("Nominal observations must be finite and inside the normalized box")
    return lower.reshape_as(x), upper.reshape_as(x)


def pgd_attack(model, x, y, epsilon, step_size, steps=10, restarts=1, random_start=True):
    """Maximize CE against the nominal teacher label, retaining attack successes.

    Includes the clean input and every iterate when selecting each sample's
    candidate. Misclassification takes priority, then cross-entropy. Only input
    gradients are requested; parameter gradients and the model mode are preserved.
    This function also works inside a validation torch.no_grad() context.
    """
    if x.ndim != 2 or y.shape != x.shape[:1]:
        raise ValueError("Expected x shaped (batch, 25) and y shaped (batch,)")
    if steps < 1 or restarts < 1:
        raise ValueError("PGD steps and restarts must be positive")
    x = x.detach()
    lower, upper = neighbour_bounds(x, epsilon)
    alpha = _feature_vector(step_size, x, "step_size")
    alpha = torch.cat((alpha.new_zeros(1), alpha)).repeat(5)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            best = x.clone()
            logits = model(best)
            best_loss = F.cross_entropy(logits, y, reduction="none")
            best_failed = logits.argmax(1) != y

        def retain(candidate):
            nonlocal best, best_loss, best_failed
            with torch.no_grad():
                logits = model(candidate)
                loss = F.cross_entropy(logits, y, reduction="none")
                failed = logits.argmax(1) != y
                better = (failed & ~best_failed) | ((failed == best_failed) & (loss > best_loss))
                best = torch.where(better[:, None], candidate.detach(), best)
                best_loss = torch.where(better, loss, best_loss)
                best_failed = torch.where(better, failed, best_failed)

        for _ in range(restarts):
            adv = lower + torch.rand_like(x) * (upper - lower) if random_start else x.clone()
            retain(adv)
            for _ in range(steps):
                with torch.enable_grad():
                    adv = adv.detach().requires_grad_(True)
                    loss = F.cross_entropy(model(adv), y)
                    gradient, = torch.autograd.grad(loss, adv)
                with torch.no_grad():
                    adv = torch.maximum(lower, torch.minimum(upper, adv + alpha * gradient.sign()))
                retain(adv)
        return best.detach()
    finally:
        model.train(was_training)
