import torch

from benchmark_filters.ensemble_kalman_filter import EnsembleKalmanFilter

def gaspari_cohn(z):
    """ Gaspari–Cohn taper of normalized distances z, zero for z >= 2 """
    w = torch.zeros_like(z)
    a = z < 1
    b = (z >= 1) & (z < 2)
    za, zb = z[a], z[b]
    w[a] = -za**5 / 4 + za**4 / 2 + 5 * za**3 / 8 - 5 * za**2 / 3 + 1
    w[b] = zb**5 / 12 - zb**4 / 2 + 5 * zb**3 / 8 + 5 * zb**2 / 3 - 5 * zb + 4 - 2 / (3 * zb)
    return w

def localization_weights(problem, radius):
    """
    Returns the weights (d', d) between observed and state coordinates on a periodic ring
    radius: localization half-width, None turns localization off
    """
    d = problem.state_dim
    obs_coords = problem.obs_indices.cpu()
    if radius is None:
        return torch.ones((len(obs_coords), d), device="cpu")

    diff = torch.abs(obs_coords.unsqueeze(1) - torch.arange(d, device="cpu").unsqueeze(0))
    dist = torch.minimum(diff, d - diff).float()
    return gaspari_cohn(dist / radius)

class LocalizedEnsembleKalmanFilter(EnsembleKalmanFilter):
    """ Stochastic EnKF with multiplicative inflation and Gaspari–Cohn covariance localization """

    def __init__(self, problem, times, obs_indices, ensemble_size=100, localization_radius=None, inflation=1.0, clip=500.0):
        super().__init__(problem, times, obs_indices, ensemble_size)
        self.inflation = inflation
        self.clip = clip

        L = localization_weights(problem, localization_radius)
        self.L_xy = L.T
        self.L_yy = L[:, problem.obs_indices.cpu()]

    def _clip(self, X):
        return X if self.clip is None else torch.clamp(X, min=-self.clip, max=self.clip)

    def filter(self, obs):
        """ obs: (n_obs, d') """
        self.obs = obs.to(self.device)
        N = self.ensemble_size
        R = self.problem.obs_noise_std**2 * torch.eye(self.obs_dim, device=self.device)

        X = self.problem.sample_p0(N, self.device)
        self.ensemble = torch.zeros((self.n_times, N, self.state_dim), device=self.device)
        self.ensemble[0] = X

        with torch.no_grad():
            for k in range(self.n_times - 1):
                deltat = self.times[k + 1] - self.times[k]
                deltaW = torch.randn((N, self.state_dim), device=self.device) * torch.sqrt(deltat)

                drift_term = self.problem.drift_batch(X) * deltat
                diffusion_term = torch.einsum('ijk,ik->ij', self.problem.diffusion_batch(X), deltaW)
                X = self._clip(X + drift_term + diffusion_term)

                if (k + 1) in self.obs_indices:
                    idx = torch.where(self.obs_indices == k + 1)[0][0]
                    y = self.obs[idx, :]

                    X = X.mean(dim=0, keepdim=True) + self.inflation * (X - X.mean(dim=0, keepdim=True))
                    Y = self.problem.obs_batch(X)

                    dX = X - X.mean(dim=0, keepdim=True)
                    dY = Y - Y.mean(dim=0, keepdim=True)
                    P_xy = self.L_xy * (dX.T @ dY) / (N - 1)
                    P_yy = self.L_yy * (dY.T @ dY) / (N - 1)
                    K = torch.linalg.solve(P_yy + R, P_xy.T).T

                    eps = torch.randn((N, self.obs_dim), device=self.device) * self.problem.obs_noise_std
                    X = self._clip(X + (y + eps - Y) @ K.T)

                self.ensemble[k + 1] = X

        self.X = X
