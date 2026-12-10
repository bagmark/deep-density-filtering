import math

import torch
import torch.nn as nn

from benchmark_filters.ensemble_kalman_filter import EnsembleKalmanFilter

# GaussianFourierProjection and ScoreNet are adapted from https://github.com/zezhongzhang/Score-based-Filter
# MIT License, Copyright (c) 2023 zezhongzhang

class GaussianFourierProjection(nn.Module):
    """ Fixed random Fourier features of the pseudo-time """
    def __init__(self, embed_dim, scale=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(embed_dim // 2) * scale, requires_grad=False)

    def forward(self, t):
        t_proj = t[:, None] * self.W[None, :] * 2 * math.pi
        return torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1)

class ScoreNet(nn.Module):
    def __init__(self, state_dim, std, width=400, n_blocks=2, fourier_scale=30.0):
        super().__init__()
        self.std = std
        self.embed = nn.Sequential(GaussianFourierProjection(width, fourier_scale), nn.Linear(width, width))
        self.input = nn.Linear(state_dim, width)
        self.blocks = nn.ModuleList([nn.Linear(width, width) for _ in range(n_blocks)])
        self.output = nn.Linear(width, state_dim)
        self.act = nn.SiLU()

    def forward(self, x, t):
        embed = self.act(self.embed(t))
        h = self.input(x)
        for block in self.blocks:
            h = h + self.act(block(h)) + embed
        return self.output(h) / self.std(t)[:, None]

class ScoreBasedFilter(EnsembleKalmanFilter):
    """
    Score-based filter (Bao et al. 2024) with the variance-exploding diffusion alpha = 1, beta^2 = (sigma^(2 tau) - 1) / (2 log sigma)
    The network is fitted once to prior samples and reused to initialize every observation history
    Networks and reverse sampling operate on (x - state_center) / state_scale
    """
    def __init__(self, problem, times, obs_indices, ensemble_size=1000, sigma=25.0, width=400, n_blocks=2, fourier_scale=30.0,
                 online_updates=5000, batch_size=1000, lr=1e-4, lr_milestones=(), prior_samples=50000, prior_updates=10000,
                 reverse_steps=1000, score_norm_clip=50.0, state_bounds=(-50.0, 50.0), likelihood_floor=None,
                 state_center=0.0, state_scale=1.0, initial_ensemble="reverse", terminal="centered"):
        super().__init__(problem, times, obs_indices, ensemble_size)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.times = self.times.to(self.device)
        self.obs_indices = self.obs_indices.to(self.device)

        self.log_sigma = math.log(sigma)
        self.online_updates = online_updates
        self.batch_size = min(batch_size, ensemble_size)
        self.lr = lr
        self.lr_milestones = lr_milestones # (update, learning rate) pairs
        self.reverse_steps = reverse_steps
        self.score_norm_clip = score_norm_clip
        self.state_bounds = state_bounds
        self.likelihood_floor = likelihood_floor
        self.state_center = state_center
        self.state_scale = state_scale
        self.initial_ensemble = initial_ensemble # "reverse": prior network without likelihood, "prior": draws from p0
        self.terminal = terminal # "centered": N(0, beta^2), "moment_matched": forecast mean and variance plus beta^2

        self.prior_samples = prior_samples
        self.prior_updates = prior_updates

        self.model = ScoreNet(self.state_dim, self._std, width, n_blocks, fourier_scale).to(self.device)
        self.prior_state = None

    def _fit_prior(self):
        """ Prior network, full batches, fitted at the first call to filter """
        data = self._normalize(self.problem.sample_p0(self.prior_samples, self.device))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        for _ in range(self.prior_updates):
            self._fit_step(data[torch.randperm(len(data), device=self.device)], optimizer)
        self.prior_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

    def _variance(self, t):
        return torch.expm1(2 * self.log_sigma * t) / (2 * self.log_sigma)

    def _std(self, t):
        return self._variance(t).sqrt()

    def _diffusion_variance(self, t):
        return torch.exp(2 * self.log_sigma * t)

    def _normalize(self, x):
        return (x - self.state_center) / self.state_scale

    def _physical(self, z):
        return self.state_center + self.state_scale * z

    def _bound(self, X):
        if self.state_bounds is None:
            return X
        return torch.clamp(X, min=self.state_bounds[0], max=self.state_bounds[1])

    def _fit_step(self, z, optimizer):
        """ Denoising score matching """
        t = torch.rand(z.shape[0], device=self.device) * (1 - 1e-5) + 1e-5
        noise = torch.randn_like(z)
        std = self._std(t)[:, None]
        loss = torch.mean(torch.sum((self.model(z + std * noise, t) * std + noise)**2, dim=1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def _fit(self, z):
        """ Online fit to the forecast ensemble, the optimizer is restarted at every fit """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.model.train()
        update = 0
        while update < self.online_updates:
            perm = torch.randperm(len(z), device=self.device)
            for start in range(0, len(z) - self.batch_size + 1, self.batch_size):
                for milestone, lr in self.lr_milestones:
                    if update == milestone:
                        for group in optimizer.param_groups:
                            group['lr'] = lr
                self._fit_step(z[perm[start:start + self.batch_size]], optimizer)
                update += 1
                if update == self.online_updates:
                    break

    def _likelihood_score(self, z, y):
        """ Likelihood score in normalized coordinates, the log-likelihood is continued linearly below the floor """
        x = self._physical(z)
        if self.likelihood_floor is not None:
            x = x.clamp(min=self.likelihood_floor)
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            loglikelihood = self.problem.obs_loglikelihood(x, y.expand(x.shape[0], -1))
            return self.state_scale * torch.autograd.grad(loglikelihood.sum(), x)[0]

    def _reverse(self, y=None, forecast=None):
        """ Euler-Maruyama for the reverse diffusion on 0.999 > tau > 0.001, returns physical states """
        N = self.ensemble_size
        grid = torch.linspace(0.999, 0.001, self.reverse_steps + 1, dtype=torch.float64).tolist()
        terminal_variance = self._variance(torch.tensor(grid[0], device=self.device))
        if self.terminal == "moment_matched" and forecast is not None:
            mean, variance = forecast.mean(0), forecast.var(0) + terminal_variance
        else:
            mean, variance = torch.zeros(self.state_dim, device=self.device), terminal_variance
        z = mean + variance.sqrt() * torch.randn((N, self.state_dim), device=self.device)

        self.model.eval()
        with torch.no_grad():
            for t, t_next in zip(grid[:-1], grid[1:]):
                dt = t - t_next
                score = self.model(z, torch.full((N,), t, device=self.device))
                if y is not None:
                    score = score + (1 - t) * self._likelihood_score(z, y)
                if self.score_norm_clip is not None: # Rescale scores with large root-mean-square component norm
                    norm = score.square().mean(1, keepdim=True).sqrt()
                    score = score * torch.clamp(self.score_norm_clip / norm, max=1.0)
                g2 = self._diffusion_variance(torch.tensor(t, device=self.device))
                z = z + g2 * score * dt + torch.sqrt(g2 * dt) * torch.randn_like(z)

        return self._physical(z)

    def filter(self, obs):
        """ obs: (n_obs, d') """
        self.obs = obs.to(self.device)
        N = self.ensemble_size
        if self.prior_state is None:
            self._fit_prior()
        self.model.load_state_dict(self.prior_state)

        if self.initial_ensemble == "reverse":
            X = self._reverse()
        else:
            X = self.problem.sample_p0(N, self.device)
        self.ensemble = torch.zeros((self.n_times, N, self.state_dim), device=self.device)
        self.ensemble[0] = X

        for k in range(self.n_times - 1):
            with torch.no_grad():
                X = self._bound(X)
                deltat = self.times[k + 1] - self.times[k]
                deltaW = torch.randn((N, self.state_dim), device=self.device) * torch.sqrt(deltat)

                drift_term = self.problem.drift_batch(X) * deltat
                diffusion_term = torch.einsum('ijk,ik->ij', self.problem.diffusion_batch(X), deltaW)
                X = self._bound(X + drift_term + diffusion_term)

            if (k + 1) in self.obs_indices:
                idx = torch.where(self.obs_indices == k + 1)[0][0]
                forecast = self._normalize(X)
                self._fit(forecast)
                X = self._reverse(self.obs[idx, :], forecast)

            self.ensemble[k + 1] = X

        self.X = X
