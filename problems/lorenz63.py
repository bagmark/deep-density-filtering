import torch

from problems.problem import Problem

# Stochastic Lorenz–63 system with full observations
# dX = [s (X_2 - X_1), X_1 (r - X_3) - X_2, X_1 X_2 - b X_3] dt + sigma dW
# y_k = X_{t_k} + r_k,  r_k ~ N(0, obs_noise_std^2 I)

class Lorenz63(Problem):
    def __init__(self, s=10.0, r=28.0, b=8/3, sigma=1.0, obs_noise_std=1.0, m0=1.0):
        self.identifier = "L63"
        self.state_dim = 3
        self.obs_dim = 3

        self.s = float(s)
        self.r = float(r)
        self.b = float(b)
        self.sigma = float(sigma)
        self.obs_noise_std = float(obs_noise_std)
        self.m0 = float(m0)

    def drift_batch(self, X):
        """
        X: (B, 3)
        """
        x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
        return torch.stack([self.s * (x2 - x1), x1 * (self.r - x3) - x2, x1 * x2 - self.b * x3], dim=1)

    def diffusion_batch(self, X):
        """
        X: (B, 3) -> (B, 3, 3)
        """
        sigma = self.sigma * torch.eye(self.state_dim, device=X.device, dtype=X.dtype)
        return sigma.unsqueeze(0).expand(X.shape[0], -1, -1)

    def obs_batch(self, X):
        return X

    def get_obs_jacobian(self, X):
        """
        X: (B, 3) -> (B, 3, 3)
        """
        H = torch.eye(self.obs_dim, device=X.device, dtype=X.dtype)
        return H.unsqueeze(0).expand(X.shape[0], -1, -1)

    def sample_p0(self, N_simulations, device):
        return torch.randn((N_simulations, self.state_dim), device=device) + self.m0

    def p0(self, x):
        return torch.exp(self.log_p0(x))

    def log_p0(self, x):
        """
        x: (B, 3)
        """
        P0 = torch.eye(self.state_dim, dtype=x.dtype, device=x.device)
        m0 = torch.full((self.state_dim,), self.m0, dtype=x.dtype, device=x.device)
        mvn = torch.distributions.MultivariateNormal(loc=m0, covariance_matrix=P0)
        return mvn.log_prob(x).unsqueeze(1)

    def p0_grad(self, x):
        return self.log_p0_grad(x) * self.p0(x)

    def log_p0_grad(self, x):
        return -(x - self.m0)

    def get_prior_moments(self, device):
        m0 = torch.full((self.state_dim,), self.m0, device=device)
        P0 = torch.eye(self.state_dim, device=device)
        return m0, P0

    def get_kf_params(self, deltat, device):
        raise NotImplementedError("Kalman filter parameters are not defined for nonlinear Lorenz–63. Use EKF/EnKF.")

    def get_ekf_update_params(self, x, r):
        device = x.device

        R = torch.eye(self.obs_dim, device=device) * (self.obs_noise_std ** 2)
        Hx = torch.eye(self.obs_dim, self.state_dim, device=device)
        Hr = torch.eye(self.obs_dim, device=device)
        return R, Hx, Hr

    def _jacobian_drift(self, x):
        """
        x: (3,) -> (3, 3)
        """
        x1, x2, x3 = x[0].item(), x[1].item(), x[2].item()
        return torch.tensor([[-self.s, self.s, 0.0],
                             [self.r - x3, -1.0, -x1],
                             [x2, x1, -self.b]], device=x.device, dtype=x.dtype)

    def get_ekf_pred_params(self, x, q, deltat):
        """
        x_k = x + mu(x) dt + sigma q,  q ~ N(0, dt I)
        x: (3,), q: (3,)
        """
        I = torch.eye(self.state_dim, device=x.device, dtype=x.dtype)

        f = x + self.drift_batch(x.unsqueeze(0))[0] * deltat + self.sigma * q
        Fx = I + self._jacobian_drift(x) * deltat
        Fq = self.sigma * I
        Q = I * deltat
        return f, Q, Fx, Fq

    def get_deep_filter_params(self, X):
        B, d = X.shape
        a1 = torch.zeros((B, d, d), device=X.device, dtype=X.dtype)
        a2 = torch.zeros((B, d, d), device=X.device, dtype=X.dtype)
        a3 = torch.tensor([-self.s, -1.0, -self.b], device=X.device, dtype=X.dtype).expand(B, d)
        a4 = self.drift_batch(X)
        return a1, a2, a3, a4
