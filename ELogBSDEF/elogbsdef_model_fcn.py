import torch
import torch.nn as nn

class ELogBSDEFModelFCN(nn.Module):
    """
    Fully connected potential U(s, x, o) for one observation interval, unnormalized
    Local time s in [0, 1] runs backwards over the interval: s = 0 is the prediction time
    """
    def __init__(self, model_params, problem, n_obs):
        super().__init__()
        self.model_type = "FCN"
        self.model_params = model_params
        self.problem = problem
        self.n_obs = n_obs
        self.state_dim = problem.state_dim
        self.obs_dim = problem.obs_dim

        self.hidden_dim = model_params['hidden_dim']
        self.n_hidden = model_params['n_hidden']
        self.state_center = model_params.get('state_center', 0.0)
        self.state_scale = model_params.get('state_scale', 1.0)
        self.condition_center = model_params.get('condition_center', 0.0)
        self.condition_scale = model_params.get('condition_scale', 1.0)

        layers = [nn.Linear(self.state_dim + 1 + self.n_obs * self.obs_dim, self.hidden_dim), nn.SiLU()]
        for _ in range(self.n_hidden - 1):
            layers += [nn.Linear(self.hidden_dim, self.hidden_dim), nn.SiLU()]
        layers += [nn.Linear(self.hidden_dim, 1)]
        self.network = nn.Sequential(*layers)

    def potential(self, x, obs, s=0.0):
        """
        x: (B, d), obs: (B, n_obs, d'), s: float or (B, 1)
        returns: (B, 1)
        """
        if not torch.is_tensor(s):
            s = torch.full((x.shape[0], 1), float(s), device=x.device, dtype=x.dtype)
        obs_flat = obs.reshape(x.shape[0], self.n_obs * self.obs_dim)
        inputs = torch.cat(((x - self.state_center) / self.state_scale, 2 * s - 1, (obs_flat - self.condition_center) / self.condition_scale), dim=1)
        return self.network(inputs)

    def log_prob(self, x, obs, s=0.0):
        """ Unnormalized prediction log-density """
        return -self.potential(x, obs, s)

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

    def forward(self, state, obs, deltaW, nodes, dt, create_graph=True):
        """
        Remaining-path predictions of the terminal value from every time node
        state: (B, N+1, d), obs: (B, n_obs, d'), deltaW: (B, N, d), nodes: (N+1,), dt: (N,)
        returns: (B, N)
        """
        x = state[:, :-1, :].detach().requires_grad_(True)
        B, N, d = x.shape

        x_flat = x.reshape(B * N, d)
        s = nodes[:-1].view(1, N, 1).expand(B, N, 1).reshape(B * N, 1)
        obs_exp = obs.unsqueeze(1).expand(B, N, -1, -1).reshape(B * N, self.n_obs, self.obs_dim)
        u = self.potential(x_flat, obs_exp, s).reshape(B, N)
        v = torch.autograd.grad(u.sum(), x, create_graph=create_graph)[0]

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
        new, old = self.network.state_dict(), previous.network.state_dict()
        for name in new:
            if name == '0.weight':
                new[name].zero_()
                new[name][:, :old[name].shape[1]].copy_(old[name])
            else:
                new[name].copy_(old[name])
        self.network.load_state_dict(new)
