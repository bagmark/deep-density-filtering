import math

import torch

class ConfinedSMC():
    """
    Adaptive tempered SMC sampler confined to the region D = {(x - m)^T Q^{-1} (x - m) <= d tau^2}
    Tempers from N(m, Q) restricted to D to the target restricted to D
    With random-walk Metropolis moves
    Works in whitened coordinates x = m + L z, Q = L L^T
    Pools independent runs
    """
    def __init__(self, n_particles=4096, n_runs=4, tau=2.0, cess_fraction=0.8, resample_fraction=0.5,
                 rwm_moves=3, target_acceptance=0.234, max_temperatures=512):
        self.n_particles = n_particles
        self.n_runs = n_runs
        self.tau = tau
        self.cess_fraction = cess_fraction
        self.resample_fraction = resample_fraction
        self.rwm_moves = rwm_moves
        self.target_acceptance = target_acceptance
        self.max_temperatures = max_temperatures

    def estimate(self, log_target, mean, chol):
        """
        log_target: unnormalized log-density, (B, d) -> (B,)
        mean: (d,), chol: (d, d) lower Cholesky factor of Q
        returns: log of the target's integral over D and mean on D
        """
        results = [self._run(log_target, mean, chol) for _ in range(self.n_runs)]
        log_zs = torch.stack([log_z for log_z, _ in results])
        means = torch.stack([m for _, m in results])

        log_z = torch.logsumexp(log_zs, dim=0) - math.log(self.n_runs)
        weights = torch.softmax(log_zs, dim=0)
        return log_z, torch.sum(weights[:, None] * means, dim=0)

    def _run(self, log_target, mean, chol):
        d = mean.shape[0]
        n = self.n_particles
        radius2 = d * self.tau**2
        logdet = chol.diagonal().log().sum()

        def log_ratio(z):
            return log_target(mean + z @ chol.t()) + logdet - _log_standard_normal(z)

        z = _sample_truncated_normal(n, d, radius2, mean.device)
        log_weights = torch.full((n,), -math.log(n), device=mean.device, dtype=torch.float64)
        log_z = torch.special.gammainc(torch.tensor(d / 2, dtype=torch.float64), torch.tensor(radius2 / 2, dtype=torch.float64)).log().to(mean.device)
        beta = 0.0
        step_size = 2.38 / math.sqrt(d)

        for _ in range(self.max_temperatures):
            ratio = log_ratio(z)
            if not torch.isfinite(ratio).all():
                raise FloatingPointError("Nonfinite SMC log-density ratio")

            next_beta = self._next_beta(log_weights, ratio, beta)
            log_weights = log_weights + (next_beta - beta) * ratio
            log_z = log_z + torch.logsumexp(log_weights, dim=0)
            log_weights = log_weights - torch.logsumexp(log_weights, dim=0)
            beta = next_beta

            if _ess(log_weights) < self.resample_fraction * n:
                indices = _systematic_resample(log_weights.exp())
                z, ratio = z[indices], ratio[indices]
                log_weights = torch.full((n,), -math.log(n), device=mean.device, dtype=torch.float64)

            z, step_size = self._rwm(log_ratio, z, ratio, beta, radius2, step_size)

            if beta >= 1.0 - 1e-14:
                break
        else:
            raise RuntimeError("Confined SMC exceeded the maximum number of temperatures")

        weights = log_weights.exp()
        return log_z, torch.sum(weights[:, None] * (mean + z @ chol.t()), dim=0)

    def _next_beta(self, log_weights, ratio, beta):
        """ Largest temperature increment keeping the conditional ESS above its threshold, by bisection """
        target = self.cess_fraction * self.n_particles
        remaining = 1.0 - beta
        if _conditional_ess(log_weights, ratio, remaining) >= target:
            return 1.0

        low, high = 0.0, remaining
        for _ in range(60):
            midpoint = 0.5 * (low + high)
            if _conditional_ess(log_weights, ratio, midpoint) >= target:
                low = midpoint
            else:
                high = midpoint
        if low <= 1e-13:
            raise RuntimeError("Adaptive temperature increment collapsed")
        return beta + low

    def _rwm(self, log_ratio, z, ratio, beta, radius2, step_size):
        """ Random-walk Metropolis moves for the tempered density, proposals outside D are rejected """
        current = _log_standard_normal(z) + beta * ratio
        acceptances = []

        for _ in range(self.rwm_moves):
            proposal = z + step_size * torch.randn_like(z)
            inside = proposal.square().sum(1) <= radius2

            proposed = torch.full_like(current, -torch.inf)
            if inside.any():
                proposed[inside] = _log_standard_normal(proposal[inside]) + beta * log_ratio(proposal[inside])

            accepted = torch.rand_like(current).log() < torch.clamp(proposed - current, max=0.0)
            z = torch.where(accepted[:, None], proposal, z)
            current = torch.where(accepted, proposed, current)
            acceptances.append(accepted.double().mean())

        acceptance = torch.stack(acceptances).mean().item()
        step_size = min(100.0, max(1e-4, step_size * math.exp(0.5 * (acceptance - self.target_acceptance))))
        return z, step_size

def _log_standard_normal(z):
    return -0.5 * (z.shape[1] * math.log(2 * math.pi) + z.square().sum(1))

def _sample_truncated_normal(n, d, radius2, device):
    """ Rejection sampling of N(0, I) restricted to the ball of squared radius radius2 """
    accepted, remaining, proposed = [], n, 0
    while remaining > 0:
        draw = torch.randn((remaining, d), device=device, dtype=torch.float64)
        proposed += remaining
        keep = draw[draw.square().sum(1) <= radius2][:remaining]
        accepted.append(keep)
        remaining -= keep.shape[0]
        if proposed > 1000 * n:
            raise RuntimeError("Truncated normal rejection sampler failed")
    return torch.cat(accepted, dim=0)

def _ess(log_weights):
    return torch.exp(-torch.logsumexp(2 * log_weights, dim=0)).item()

def _conditional_ess(log_weights, ratio, delta):
    log_first = torch.logsumexp(log_weights + delta * ratio, dim=0)
    log_second = torch.logsumexp(log_weights + 2 * delta * ratio, dim=0)
    return ratio.numel() * torch.exp(2 * log_first - log_second).item()

def _systematic_resample(weights):
    n = weights.numel()
    positions = (torch.rand((), device=weights.device, dtype=torch.float64) + torch.arange(n, device=weights.device, dtype=torch.float64)) / n
    cumulative = torch.cumsum(weights, dim=0)
    cumulative[-1] = 1.0
    return torch.searchsorted(cumulative, positions)
