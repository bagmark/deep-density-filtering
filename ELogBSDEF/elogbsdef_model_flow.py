import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class ELogBSDEFModelFlow(nn.Module):
    """
    Normalizing-flow potential U(s, x, o) = -log q(x | s, o) for one observation interval
    Local time s in [0, 1] runs backwards over the interval: s = 0 is the prediction time
    """
    def __init__(self, model_params, problem, n_obs, reference):
        super().__init__()
        self.model_type = "Flow"
        self.model_params = model_params
        self.problem = problem
        self.n_obs = n_obs
        self.state_dim = problem.state_dim
        self.obs_dim = problem.obs_dim

        self.hidden_dim = model_params['hidden_dim']
        self.n_layers = model_params['n_layers']
        self.condition_center = model_params.get('condition_center', 0.0)
        self.condition_scale = model_params.get('condition_scale', 1.0)
        scale_bound = model_params.get('scale_bound', 0.5)
        shift_bound = model_params.get('shift_bound', 3.0)

        # Observed coordinates first, h(x) must select them
        means = reference['means']
        device = means.device
        if self.obs_dim == self.state_dim:
            observed = torch.arange(self.state_dim, device=device)
        else:
            observed = problem.obs_indices.to(device=device, dtype=torch.long)
        mask = torch.ones(self.state_dim, dtype=torch.bool, device=device)
        mask[observed] = False
        order = torch.cat((observed, torch.arange(self.state_dim, device=device)[mask]))
        self.register_buffer("order", order)
        self.set_reference(reference)

        condition_dim = 1 + self.n_obs * self.obs_dim
        self.observed_couplings = nn.ModuleList([
            AffineCoupling(self.obs_dim, condition_dim, self.hidden_dim, i % 2, scale_bound, shift_bound)
            for i in range(self.n_layers)
        ])
        self.conditional_couplings = nn.ModuleList([
            AffineCoupling(self.state_dim - self.obs_dim, condition_dim + self.obs_dim, self.hidden_dim, i % 2, scale_bound, shift_bound)
            for i in range(self.n_layers if self.obs_dim < self.state_dim else 0)
        ])

    def set_reference(self, reference):
        """
        Gaussian reference nodes in local time, Cholesky factors are interpolated linearly
        reference: 'means' (M+1, d) and 'covariances' (M+1, d, d), node 0 at the prediction time
        """
        means = reference['means']
        cov = reference['covariances'].double()[:, self.order][:, :, self.order]
        chol = torch.linalg.cholesky(0.5 * (cov + cov.transpose(-1, -2)))
        self.register_buffer("ref_means", means[:, self.order].clone())
        self.register_buffer("ref_chol", chol.to(means.dtype))
        self.n_ref_intervals = len(means) - 1

    def _reference(self, s):
        """ s: (N,) local times -> means (N, d), Cholesky factors (N, d, d) in observed-first order """
        position = s * self.n_ref_intervals
        left = position.floor().long().clamp(min=0, max=self.n_ref_intervals - 1)
        frac = (position - left).unsqueeze(-1)
        mean = self.ref_means[left] * (1 - frac) + self.ref_means[left + 1] * frac
        frac = frac.unsqueeze(-1)
        chol = self.ref_chol[left] * (1 - frac) + self.ref_chol[left + 1] * frac
        return mean, chol

    def _condition(self, s, obs):
        """ s: (B, 1), obs: (B, n_obs, d') """
        obs_flat = obs.reshape(obs.shape[0], -1)
        return torch.cat((2 * s - 1, (obs_flat - self.condition_center) / self.condition_scale), dim=1)

    def _log_prob_grid(self, x, s, obs):
        """
        Log-density of B states at N common local times
        x: (B, N, d) in the original coordinate order, s: (N,), obs: (B, n_obs, d')
        returns: (B, N)
        """
        B, N, d = x.shape
        n = self.obs_dim

        mean, chol = self._reference(s)
        centered = x[:, :, self.order] - mean.unsqueeze(0)
        white = torch.linalg.solve_triangular(chol, centered.permute(1, 2, 0), upper=False).permute(2, 0, 1)
        white = white.reshape(B * N, d)

        cond = self._condition(s.view(1, N, 1).expand(B, N, 1).reshape(B * N, 1),
                               obs.unsqueeze(1).expand(B, N, -1, -1).reshape(B * N, self.n_obs, self.obs_dim))

        z_obs, logdet = _apply_couplings(self.observed_couplings, white[:, :n], cond, inverse=True)
        z = z_obs
        if n < d:
            z_unobs, logdet_unobs = _apply_couplings(self.conditional_couplings, white[:, n:], torch.cat((cond, white[:, :n]), dim=1), inverse=True)
            z = torch.cat((z_obs, z_unobs), dim=1)
            logdet = logdet + logdet_unobs

        ref_logdet = chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
        log_prob = -0.5 * z.square().sum(1) - 0.5 * d * math.log(2 * math.pi) + logdet[:, 0]
        return log_prob.reshape(B, N) - ref_logdet.unsqueeze(0)

    def log_prob(self, x, obs, s=0.0):
        """
        Normalized log-density of the flow at local time s
        x: (B, d), obs: (B, n_obs, d')
        returns: (B, 1)
        """
        s = torch.full((1,), float(s), device=x.device, dtype=x.dtype)
        return self._log_prob_grid(x.unsqueeze(1), s, obs)

    def observed_log_prob(self, x_obs, obs, s=0.0):
        """
        Normalized log-density of the observed-coordinate marginal at local time s
        x_obs: (B, d') observed coordinates, obs: (B, n_obs, d')
        returns: (B, 1)
        """
        n = self.obs_dim
        s = torch.full((1,), float(s), device=x_obs.device, dtype=x_obs.dtype)
        mean, chol = self._reference(s)
        chol = chol[0, :n, :n]
        white = torch.linalg.solve_triangular(chol, (x_obs - mean[0, :n]).t(), upper=False).t()
        cond = self._condition(s.expand(x_obs.shape[0], 1), obs)
        z, logdet = _apply_couplings(self.observed_couplings, white, cond, inverse=True)
        return -0.5 * z.square().sum(1, keepdim=True) - 0.5 * n * math.log(2 * math.pi) + logdet - chol.diagonal().log().sum()

    def reference_moments(self, s=0.0):
        """ Gaussian reference mean and covariance of the observed coordinates at local time s """
        n = self.obs_dim
        mean, chol = self._reference(torch.full((1,), float(s), device=self.ref_means.device, dtype=self.ref_means.dtype))
        chol = chol[0, :n, :n]
        return mean[0, :n], chol @ chol.t()

    def potential(self, x, obs, s=0.0):
        return -self.log_prob(x, obs, s)

    def predict(self, state, obs):
        """ Prediction density """
        with torch.no_grad():
            return torch.exp(self.log_prob(state, obs))

    def filter_unnorm(self, state, obs):
        """ Unnormalized filtering density """
        return torch.exp(self.logfilter_unnorm(state, obs))

    def logfilter_unnorm(self, state, obs):
        """ Unnormalized logfiltering density, obs: (B, n_obs + 1, d') """
        logpred = self.log_prob(state, obs[:, :-1, :])
        loglikelihood = self.problem.obs_loglikelihood(state, obs[:, -1, :]).unsqueeze(1)
        return logpred + loglikelihood

    def observed_logfilter_unnorm(self, x_obs, obs):
        """ Unnormalized logfiltering density of the observed coordinates, obs: (B, n_obs + 1, d') """
        logpred = self.observed_log_prob(x_obs, obs[:, :-1, :])
        variance = self.problem.obs_noise_std**2
        diff = x_obs - obs[:, -1, :]
        loglikelihood = -0.5 * diff.square().sum(1, keepdim=True) / variance - 0.5 * self.obs_dim * math.log(2 * math.pi * variance)
        return logpred + loglikelihood

    def forward(self, state, obs, deltaW, nodes, dt, create_graph=True):
        """
        Remaining-path predictions of the terminal value from every time node
        state: (B, N+1, d), obs: (B, n_obs, d'), deltaW: (B, N, d), nodes: (N+1,), dt: (N,)
        returns: (B, N)
        """
        x = state[:, :-1, :].detach().requires_grad_(True)
        B, N, d = x.shape

        u = -self._log_prob_grid(x, nodes[:-1], obs)
        v = torch.autograd.grad(u.sum(), x, create_graph=create_graph)[0]

        x_flat = x.reshape(B * N, d)
        v_flat = v.reshape(B * N, d)
        f = self.problem.log_bsdef_f(x_flat, u.reshape(B * N, 1), v_flat).reshape(B, N)
        z = torch.einsum("bij,bi->bj", self.problem.diffusion_batch(x_flat), v_flat)
        martingale = (z * deltaW.reshape(B * N, d)).sum(1).reshape(B, N)

        increments = -dt.unsqueeze(0) * f + martingale
        return u + increments.flip(1).cumsum(1).flip(1)

    def init_from_previous(self, previous):
        """ Warm start from the previous interval's model, zero weights for the new observation input """
        if previous.n_obs + 1 != self.n_obs:
            raise ValueError("Warm start requires the immediately preceding model")
        with torch.no_grad():
            for name in ("observed_couplings", "conditional_couplings"):
                for block, prev_block in zip(getattr(self, name), getattr(previous, name)):
                    new, old = block.conditioner, prev_block.conditioner
                    pivot = len(prev_block.fixed_indices) + 1 + previous.n_obs * self.obs_dim
                    new.linear_in.weight.zero_()
                    new.linear_in.weight[:, :pivot].copy_(old.linear_in.weight[:, :pivot])
                    new.linear_in.weight[:, pivot + self.obs_dim:].copy_(old.linear_in.weight[:, pivot:])
                    new.linear_in.bias.copy_(old.linear_in.bias)
                    new.linear_hidden.load_state_dict(old.linear_hidden.state_dict())
                    new.linear_out.load_state_dict(old.linear_out.state_dict())

class SmoothConditioner(nn.Module):
    """ Two SiLU hidden layers and a zero-initialized output layer (identity coupling at start) """
    def __init__(self, dim_in, dim_out, hidden_dim):
        super().__init__()
        self.linear_in = nn.Linear(dim_in, hidden_dim)
        self.linear_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.linear_out = nn.Linear(hidden_dim, dim_out)
        nn.init.zeros_(self.linear_out.weight)
        nn.init.zeros_(self.linear_out.bias)

    def forward(self, x):
        x = F.silu(self.linear_in(x))
        x = F.silu(self.linear_hidden(x))
        return self.linear_out(x)

class AffineCoupling(nn.Module):
    """ Bounded affine transform of one coordinate parity, conditioned on the other parity """
    def __init__(self, dim, condition_dim, hidden_dim, parity, scale_bound=0.5, shift_bound=3.0):
        super().__init__()
        self.register_buffer("fixed_indices", torch.arange(parity, dim, 2, dtype=torch.long))
        self.register_buffer("changed_indices", torch.arange(1 - parity, dim, 2, dtype=torch.long))
        if len(self.fixed_indices) == 0 or len(self.changed_indices) == 0:
            raise ValueError("Affine coupling requires at least two coordinates")
        self.scale_bound = scale_bound
        self.shift_bound = shift_bound
        self.conditioner = SmoothConditioner(len(self.fixed_indices) + condition_dim, 2 * len(self.changed_indices), hidden_dim)

    def forward(self, x, condition, inverse=False):
        raw_scale, raw_shift = self.conditioner(torch.cat((x[:, self.fixed_indices], condition), dim=1)).chunk(2, dim=1)
        log_scale = self.scale_bound * torch.tanh(raw_scale)
        shift = self.shift_bound * torch.tanh(raw_shift)

        out = x.clone()
        if inverse:
            out[:, self.changed_indices] = (x[:, self.changed_indices] - shift) * torch.exp(-log_scale)
            return out, -log_scale.sum(1, keepdim=True)
        out[:, self.changed_indices] = x[:, self.changed_indices] * torch.exp(log_scale) + shift
        return out, log_scale.sum(1, keepdim=True)

def _apply_couplings(blocks, x, condition, inverse=False):
    logdet = torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype)
    for block in (reversed(blocks) if inverse else blocks):
        x, ld = block(x, condition, inverse=inverse)
        logdet = logdet + ld
    return x, logdet
