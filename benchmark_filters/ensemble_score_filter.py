import math

import torch

from benchmark_filters.ensemble_kalman_filter import EnsembleKalmanFilter

class EnsembleScoreFilter(EnsembleKalmanFilter):
    """
    Ensemble score filter (Bao et al. 2024), training-free
    The predictive score is a Monte Carlo estimate over a fixed random subset of the forecast ensemble per reverse particle
    Forward diffusion: alpha = 1 - tau (1 - eps_alpha), beta^2 = eps_beta + tau (1 - eps_beta)
    """
    def __init__(self, problem, times, obs_indices, ensemble_size=1000, n_partners=128, reverse_steps=500,
                 eps_alpha=0.5, eps_beta=0.05, time_grid="uniform", score_clip=1000.0, state_bounds=(-50.0, 50.0),
                 bound_reverse=False):
        super().__init__(problem, times, obs_indices, ensemble_size)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.times = self.times.to(self.device)
        self.obs_indices = self.obs_indices.to(self.device)

        self.n_partners = n_partners
        self.eps_alpha = eps_alpha
        self.eps_beta = eps_beta
        self.score_clip = score_clip
        self.state_bounds = state_bounds
        self.bound_reverse = bound_reverse

        if time_grid == "uniform":
            self.tau = torch.linspace(1, 0, reverse_steps + 1, dtype=torch.float64)
        elif time_grid == "logit": # Equally spaced in log(tau / (1 - tau)), avoiding both endpoints
            bound = math.log((1 - 1e-5) / 1e-5)
            self.tau = torch.sigmoid(torch.linspace(bound, -bound, reverse_steps + 1, dtype=torch.float64))

    def _bound(self, X):
        return torch.clamp(X, min=self.state_bounds[0], max=self.state_bounds[1])

    def filter(self, obs):
        """ obs: (n_obs, d') """
        self.obs = obs.to(self.device)
        N = self.ensemble_size

        X = self.problem.sample_p0(N, self.device).double()
        self.ensemble = torch.zeros((self.n_times, N, self.state_dim), device=self.device)
        self.ensemble[0] = X

        with torch.no_grad():
            for k in range(self.n_times - 1):
                deltat = self.times[k + 1] - self.times[k]
                deltaW = torch.randn((N, self.state_dim), device=self.device, dtype=torch.float64) * torch.sqrt(deltat)

                drift_term = self.problem.drift_batch(X) * deltat
                diffusion_term = torch.einsum('ijk,ik->ij', self.problem.diffusion_batch(X).double(), deltaW)
                X = self._bound(X + drift_term + diffusion_term)

                if (k + 1) in self.obs_indices:
                    idx = torch.where(self.obs_indices == k + 1)[0][0]
                    X = self._reverse(X, self.obs[idx, :])

                self.ensemble[k + 1] = X

        self.X = self.ensemble[-1]

    def _likelihood_score(self, z, y):
        with torch.enable_grad():
            x = z.detach().to(torch.get_default_dtype()).requires_grad_(True)
            loglikelihood = self.problem.obs_loglikelihood(x, y.expand(x.shape[0], -1))
            return torch.autograd.grad(loglikelihood.sum(), x)[0].to(z.dtype)

    def _reverse(self, X, y):
        """ Posterior ensemble by reverse diffusion from standardized Gaussian draws """
        N = self.ensemble_size
        partners = X[torch.randint(N, (N, self.n_partners), device=self.device)]
        norms = partners.square().sum(-1)

        z = torch.randn((N, self.state_dim), device=self.device, dtype=torch.float64)
        z = (z - z.mean(0)) / z.std(0)

        for t, t_next in zip(self.tau[:-1].tolist(), self.tau[1:].tolist()):
            alpha = 1 - t * (1 - self.eps_alpha)
            variance = self.eps_beta + t * (1 - self.eps_beta)
            rate = -(1 - self.eps_alpha) / alpha
            sigma2 = (1 - self.eps_beta) - 2 * rate * variance
            dt = t - t_next

            # Kernel-weighted mean of the partners, the |z|^2 term cancels in the softmax
            logits = (alpha * torch.einsum('npd,nd->np', partners, z) - 0.5 * alpha**2 * norms) / variance
            center = torch.einsum('np,npd->nd', torch.softmax(logits, dim=-1), partners)
            score = (alpha * center - z) / variance

            z_lik = self._bound(z) if self.bound_reverse else z
            score = score + (1 - t) * self._likelihood_score(z_lik, y)
            if self.score_clip is not None:
                score = score.clamp(-self.score_clip, self.score_clip)

            z = z - dt * (rate * z - sigma2 * score) + math.sqrt(dt * sigma2) * torch.randn_like(z)
            if self.bound_reverse:
                z = self._bound(z)

        return z
