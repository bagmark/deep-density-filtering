import torch

from benchmark_filters.particle_filter import ParticleFilter
from benchmark_filters.localized_ensemble_kalman_filter import localization_weights

def systematic_resample(weights):
    """ weights: (N,) normalized, returns resampled indices (N,) """
    N = weights.shape[0]
    u = (torch.arange(N, device=weights.device) + torch.rand(1, device=weights.device)) / N
    cdf = torch.cumsum(weights, dim=0)
    cdf[-1] = 1.0
    return torch.clamp(torch.searchsorted(cdf, u), max=N - 1)

class LocalParticleFilter(ParticleFilter):
    """
    Local particle filter with serial assimilation of scalar observations and a
    localized first- and second-moment merge (Poterjoy 2016; Poterjoy et al. 2019)
    Assumes coordinate-selection observations given by problem.obs_indices
    """

    def __init__(self, problem, times, obs_indices, n_particles, localization_radius=None, alpha=1.0, clip=500.0):
        super().__init__(problem, times, obs_indices, n_particles)
        self.alpha = alpha
        self.clip = clip
        self.loc = localization_weights(problem, localization_radius)
        self.obs_coords = problem.obs_indices.cpu().tolist()

    def _clip(self, X):
        return X if self.clip is None else torch.clamp(X, min=-self.clip, max=self.clip)

    def filter(self, obs):
        """ obs: (n_obs, d') """
        self.obs = obs.to(self.device)
        N = self.n_particles

        self.states = torch.zeros((self.n_times, N, self.state_dim), device=self.device)
        self.weights = torch.ones((self.n_times, N), device=self.device) / N

        X = self.problem.sample_p0(N, self.device)
        self.states[0] = X

        with torch.no_grad():
            for k in range(self.n_times - 1):
                deltat = self.times[k + 1] - self.times[k]
                deltaW = torch.randn((N, self.state_dim), device=self.device) * torch.sqrt(deltat)

                drift_term = self.problem.drift_batch(X) * deltat
                diffusion_term = torch.einsum('ijk,ik->ij', self.problem.diffusion_batch(X), deltaW)
                X = self._clip(X + drift_term + diffusion_term)

                if (k + 1) in self.obs_indices:
                    idx = torch.where(self.obs_indices == k + 1)[0][0]
                    X = self._clip(self._update(X, self.obs[idx, :]))

                self.states[k + 1] = X

        return self.states, self.weights

    def _update(self, X, y):
        N = self.n_particles
        variance = self.problem.obs_noise_std**2

        for m, j in enumerate(self.obs_coords):
            q = N * torch.softmax(-0.5 * (y[m] - X[:, j])**2 / variance, dim=0)
            alpha_loc = self.alpha * self.loc[m]

            resample_idx = systematic_resample((self.alpha * q + 1 - self.alpha) / N)
            w = (alpha_loc * q.unsqueeze(1) + 1 - alpha_loc) / N

            mean = torch.sum(w * X, dim=0)
            var = torch.sum(w * (X - mean)**2, dim=0)

            active = alpha_loc >= 1e-12
            c = (1 - alpha_loc[active]) / alpha_loc[active]
            U = X[resample_idx][:, active] - mean[active] + c * (X[:, active] - mean[active])
            D2 = torch.sum(U**2, dim=0) / (N - 1)

            X = X.clone()
            X[:, active] = mean[active] + torch.sqrt(var[active] / torch.clamp(D2, min=1e-12)) * U

        return X
