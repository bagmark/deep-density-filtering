import torch

from utils.utils import *

from benchmark_filters.extended_kalman_filter import ExtendedKalmanFilter
from utils.confined_smc import ConfinedSMC
from utils.problem_simulator import ProblemSimulator

# Class with methods for normalizing densities

class Normalizer():
    def __init__(self, params):

        self.params = params
        self.method = params['method']

        self.problem = params['problem']
        self.state_dim = self.problem.state_dim
        self.times = params['times']
        self.obs_indices = params['obs_indices']
        self.n_obs = len(self.obs_indices)

        self.smallest_log = torch.tensor(1e-200)

        self.encode_all_first = params.get('encode_all_first', False)

        if (self.method == "I-EKF") or (self.method == "I-G"):
            self.import_variance = params.get("importance_variance", 1)
            self.n_samples = self.params['n_samples']

        if self.method == "I-EKF":
            self.importance_ekf_timestep = params.get("importance_ekf_timestep", 2)
            self.times_ekf = torch.linspace(self.times[0], self.times[-1], self.n_obs*self.importance_ekf_timestep + 1)
            self.obs_ind_ekf = torch.arange(self.importance_ekf_timestep, len(self.times), self.importance_ekf_timestep)

        elif self.method == "I-G":
            self.importance_mean = params.get("importance_mean", torch.zeros((self.n_obs, self.problem.state_dim)))

        elif self.method == "I-M":
            self.n_samples = self.params['n_samples']
            self.history_batch = params.get("history_batch", 8)
            self.sample_batch = params.get("sample_batch", 1024)

        elif self.method == "SMC":
            self.smc = ConfinedSMC(
                n_particles=params.get("n_particles", 4096),
                n_runs=params.get("n_runs", 4),
                tau=params.get("tau", 2.0),
            )

            # Unconditional moments at the observation times define the confinement region
            moment_steps = params.get("moment_steps", 512)
            times = torch.linspace(self.times[0], self.times[-1], self.n_obs*moment_steps + 1)
            obs_indices = torch.arange(moment_steps, len(times), moment_steps)
            simulator = ProblemSimulator(self.problem, times, obs_indices)
            means, covs = simulator.simulate_moments(params.get("n_moment_paths", 16384), chunk_size=params.get("moment_chunk_size", 256))
            self.moment_means, self.moment_covs = means[obs_indices], covs[obs_indices]

        elif self.method == "Quad":
            self.x_min = self.params['x_min']
            self.x_max = self.params['x_max']
            self.n_points = self.params['n_points']

            points = [torch.linspace(self.x_min, self.x_max, self.n_points) for _ in range(self.state_dim)]
            mesh = torch.meshgrid(*points, indexing='ij')
            self.x = torch.vstack([dimension.ravel() for dimension in mesh]).T
            self.dx = ((self.x_max - self.x_min) / (self.n_points - 1))**self.state_dim
            self.n_points_tot = self.n_points ** self.state_dim

    def _get_nc_quad(self, density, obs, encode=None):

        batch_size = obs.shape[0]
        norm_consts = torch.zeros((batch_size, 1))

        if self.encode_all_first: # Use that encoder can be run once per observation irrespective of state value x
            emb = encode(obs)

        for i in range(batch_size):
            if self.encode_all_first:
                emb_spec = emb[i]
                emb_spec_exp = emb_spec.unsqueeze(0).expand(self.n_points_tot, -1)

                obs_last = obs[i, -1, :]
                obs_last_exp = obs_last.unsqueeze(0).expand(self.n_points_tot, -1)

                dens_values = density(self.x, emb_spec_exp, obs_last_exp)
            else:
                obs_spec = obs[i, :, :]
                obs_spec_exp = obs_spec.unsqueeze(0).expand(self.n_points_tot, -1, -1)
                
                dens_values = density(self.x, obs_spec_exp)

            norm_consts[i] = torch.sum(dens_values) * self.dx

        return norm_consts
    
    def _get_nc_i_ekf(self, density, obs, encode=None, get_fm=False):
        """
        Importance sampling from ekf filter distribution
        Optional calculation of first moment
        """
        
        batch_size = obs.shape[0]
        norm_consts = torch.zeros((batch_size, 1))
        if get_fm:
            means = torch.zeros((batch_size, self.problem.state_dim))

        ekf = ExtendedKalmanFilter(self.problem, self.times_ekf, self.obs_ind_ekf)

        if self.encode_all_first: # Use that encoder can be run once per observation irrespective of state value x
            emb = encode(obs)

        for i in range(batch_size):
            # Filter to get importance density
            ekf.filter(obs[i], n_obs=obs.shape[1])
            idx = ekf.obs_indices[obs.shape[1]-1]
            m = ekf.m[idx, :].to(obs.device)
            P = _make_pd(self.import_variance*ekf.P[idx, :, :].to(obs.device))
        
            samples, importance_correction = _gaussian_importance(m, P, self.n_samples)

            if self.encode_all_first:
                emb_spec = emb[i]
                emb_spec_exp = emb_spec.unsqueeze(0).expand(self.n_samples, -1)

                obs_last = obs[i, -1, :]
                obs_last_exp = obs_last.unsqueeze(0).expand(self.n_samples, -1)

                log_density = torch.log(density(samples, emb_spec_exp, obs_last_exp))
            else:
                obs_spec_exp = obs[i].unsqueeze(0).expand(self.n_samples, -1, -1)
                log_density = torch.log(density(samples, obs_spec_exp))

            predictions = torch.exp(log_density - importance_correction)

            norm_consts[i] = torch.mean(predictions)
            if get_fm:
                means[i, :] = torch.mean(predictions * samples, dim=0) / norm_consts[i]

        if get_fm:
            return norm_consts, means
        else:
            return norm_consts

    def _get_nc_i_g(self, density, obs, encode=None, get_fm=False):
                
        batch_size = obs.shape[0]
        obs_index = obs.shape[1]
        norm_consts = torch.zeros((batch_size, 1))
        if get_fm:
            means = torch.zeros((batch_size, self.problem.state_dim))

        m = self.importance_mean[obs_index-1].to(obs.device) 
        P = self.import_variance*torch.eye(self.state_dim).to(obs.device)

        samples, importance_correction = _gaussian_importance(m, P, self.n_samples)

        if self.encode_all_first:
            emb = encode(obs)

        for i in range(batch_size):
            if self.encode_all_first:
                emb_spec = emb[i]
                emb_spec_exp = emb_spec.unsqueeze(0).expand(self.n_samples, -1)

                obs_last = obs[i, -1, :]
                obs_last_exp = obs_last.unsqueeze(0).expand(self.n_samples, -1)

                log_density = torch.log(density(samples, emb_spec_exp, obs_last_exp))
            else:
                obs_spec_exp = obs[i].unsqueeze(0).expand(self.n_samples, -1, -1)
                log_density = torch.log(density(samples, obs_spec_exp))

            predictions = torch.exp(log_density - importance_correction)
            norm_consts[i] = torch.mean(predictions)
            if get_fm:
                means[i, :] = torch.mean(predictions * samples, dim=0) / norm_consts[i]

        if get_fm:
            return norm_consts, means
        else:
            return norm_consts

    def _get_log_nc_i_ekf(self, log_density, obs, encode=None, get_fm=False):
        
        batch_size = obs.shape[0]
        lognorm_consts = torch.zeros((batch_size, 1))
        if get_fm:
            means = torch.zeros((batch_size, self.problem.state_dim))

        ekf = ExtendedKalmanFilter(self.problem, self.times_ekf, self.obs_ind_ekf)

        if self.encode_all_first:
            emb = encode(obs)

        for i in range(batch_size):
            ekf.filter(obs[i], n_obs=obs.shape[1])
            idx = ekf.obs_indices[obs.shape[1]-1]
            m = ekf.m[idx, :].to(obs.device)
            P = _make_pd(self.import_variance * ekf.P[idx, :, :].to(obs.device))

            samples, importance_correction = _gaussian_importance(m, P, self.n_samples)

            if self.problem.identifier == "schlogel":
                samples = torch.clamp(samples, min=1e-6)
                mvn = torch.distributions.MultivariateNormal(m, P)
                importance_correction = mvn.log_prob(samples).view(-1, 1)

            if self.encode_all_first:
                emb_spec = emb[i]
                emb_spec_exp = emb_spec.unsqueeze(0).expand(self.n_samples, -1)

                obs_last = obs[i, -1, :]
                obs_last_exp = obs_last.unsqueeze(0).expand(self.n_samples, -1)

                logfiltervalue = log_density(samples, emb_spec_exp, obs_last_exp)
            else:
                obs_spec_exp = obs[i].unsqueeze(0).expand(self.n_samples, -1, -1)
                logfiltervalue = log_density(samples,obs_spec_exp)

            weights = logfiltervalue - importance_correction
            max_weight = torch.max(weights)

            log_NC = -torch.log(torch.tensor(self.n_samples)) + max_weight + torch.log(torch.sum(torch.exp(weights - max_weight)))
            lognorm_consts[i] = log_NC

            if get_fm:
                new_weights = torch.exp(weights - max_weight)
                new_weights = new_weights/torch.sum(new_weights,dim=0)
                means[i, :] = torch.sum(new_weights * samples, dim=0)

        if get_fm:
            return lognorm_consts, means
        else:
            return lognorm_consts

    def _get_log_nc_i_g(self, log_density, obs, encode=None, get_fm=False):

        batch_size = obs.shape[0]
        obs_index = obs.shape[1]
        lognorm_consts = torch.zeros((batch_size, 1))
        if get_fm:
            means = torch.zeros((batch_size, self.problem.state_dim))

        if self.encode_all_first:
            emb = encode(obs)

        m = self.importance_mean[obs_index-1].to(obs.device) 
        P = self.import_variance*torch.eye(self.state_dim).to(obs.device)
        
        samples, importance_correction = _gaussian_importance(m, P, self.n_samples)

        for i in range(batch_size):
            if self.encode_all_first:
                emb_spec = emb[i]
                emb_spec_exp = emb_spec.unsqueeze(0).expand(self.n_samples, -1)

                obs_last = obs[i, -1, :]
                obs_last_exp = obs_last.unsqueeze(0).expand(self.n_samples, -1)

                logfiltervalue = log_density(samples, emb_spec_exp, obs_last_exp)
            else:
                obs_spec_exp = obs[i].unsqueeze(0).expand(self.n_samples, -1, -1)
                logfiltervalue = log_density(samples,obs_spec_exp)

            weights = logfiltervalue - importance_correction
            max_weight = torch.max(weights)

            log_NC = -torch.log(torch.tensor(self.n_samples)) + max_weight + torch.log(torch.sum(torch.exp(weights - max_weight)))
            lognorm_consts[i] = log_NC

            if get_fm:
                new_weights = torch.exp(weights - max_weight)
                new_weights = new_weights/torch.sum(new_weights,dim=0)
                means[i, :] = torch.sum(new_weights * samples, dim=0)

        if get_fm:
            return lognorm_consts, means
        else:
            return lognorm_consts

    def _get_log_nc_i_m(self, log_density, obs, proposal_moments):

        batch_size, n_hist, n = obs.shape
        m, P = proposal_moments
        variance = torch.tensor(self.problem.obs_noise_std**2, device=obs.device, dtype=obs.dtype)
        two_pi = torch.tensor(2 * torch.pi, device=obs.device, dtype=obs.dtype)
        eye = torch.eye(n, device=obs.device, dtype=obs.dtype)

        gain = torch.linalg.solve(P + variance * eye, P).t()
        post = P - gain @ P
        chol_post = torch.linalg.cholesky(0.5 * (post + post.t()))
        log_const_post = -0.5 * n * two_pi.log() - chol_post.diagonal().log().sum()
        log_const_lik = -0.5 * n * (two_pi * variance).log()

        lognorm_consts = torch.zeros((batch_size, 1), device=obs.device, dtype=obs.dtype)

        for start in range(0, batch_size, self.history_batch):
            obs_spec = obs[start:start + self.history_batch]
            h = obs_spec.shape[0]
            y = obs_spec[:, -1, :]
            post_mean = m + (y - m) @ gain.t()
            log_sum = torch.full((h,), -torch.inf, device=obs.device, dtype=obs.dtype)

            for sample_start in range(0, self.n_samples, self.sample_batch):
                size = min(self.sample_batch, self.n_samples - sample_start)
                z = torch.randn((h, size, n), device=obs.device, dtype=obs.dtype)
                from_post = torch.rand((h, size, 1), device=obs.device) < 0.5
                x = torch.where(from_post, post_mean[:, None, :] + z @ chol_post.t(), y[:, None, :] + variance.sqrt() * z)

                obs_exp = obs_spec[:, None].expand(h, size, n_hist, n).reshape(h * size, n_hist, n)
                logfilter = log_density(x.reshape(h * size, n), obs_exp).reshape(h, size)

                log_lik = log_const_lik - 0.5 * (x - y[:, None, :]).square().sum(-1) / variance
                white = torch.linalg.solve_triangular(chol_post, (x - post_mean[:, None, :]).reshape(-1, n).t(), upper=False).t()
                log_post = log_const_post - 0.5 * white.square().sum(-1).reshape(h, size)

                weights = logfilter - torch.logaddexp(log_post, log_lik) + torch.log(torch.tensor(2.0, device=obs.device, dtype=obs.dtype))
                log_sum = torch.logaddexp(log_sum, torch.logsumexp(weights, dim=1))

            lognorm_consts[start:start + h, 0] = log_sum - torch.log(torch.tensor(float(self.n_samples), device=obs.device, dtype=obs.dtype))

        return lognorm_consts

    def _get_log_nc_smc(self, log_density, obs, get_fm=False):
        """
        Confined tempered SMC, the region is the unconditional Gaussian at the current time conditioned on the latest observation
        Integrals and means are over the region
        """
        batch_size = obs.shape[0]
        lognorm_consts = torch.zeros((batch_size, 1), device=obs.device, dtype=obs.dtype)
        means = torch.zeros((batch_size, self.state_dim), device=obs.device, dtype=obs.dtype)

        for i in range(batch_size):
            mean, chol = self.region(obs[i])

            def log_target(x):
                obs_exp = obs[i].unsqueeze(0).expand(x.shape[0], -1, -1)
                return log_density(x.to(obs.dtype), obs_exp).view(-1).double()

            log_z, filter_mean = self.smc.estimate(log_target, mean, chol)
            lognorm_consts[i, 0] = log_z
            means[i, :] = filter_mean

        if get_fm:
            return lognorm_consts, means
        else:
            return lognorm_consts

    def region(self, obs):
        """
        Center and Cholesky factor of the SMC confinement region for one history
        obs: (l, d')
        """
        m = self.moment_means[obs.shape[0] - 1].to(obs.device)
        P = self.moment_covs[obs.shape[0] - 1].to(obs.device)
        R, H, _ = self.problem.get_ekf_update_params(m.to(obs.dtype), None)
        R, H = R.to(obs.device, torch.float64), H.to(obs.device, torch.float64)

        gain = torch.linalg.solve(H @ P @ H.t() + R, H @ P).t()
        rem = torch.eye(self.state_dim, device=obs.device, dtype=torch.float64) - gain @ H
        post = rem @ P @ rem.t() + gain @ R @ gain.t()
        return m + gain @ (obs[-1].double() - H @ m), torch.linalg.cholesky(0.5 * (post + post.t()))

    def in_region(self, x, obs):
        """
        Whether the points lie in the SMC confinement region of the history
        x: (B, d), obs: (l, d')
        returns: (B,) boolean
        """
        mean, chol = self.region(obs)
        z = torch.linalg.solve_triangular(chol, (x.double() - mean).t(), upper=False)
        return z.square().sum(0) <= self.state_dim * self.smc.tau**2

    def get_nc(self, density, obs, encode=None, get_fm=False):
        """
        Calculates normalization constant and optionally first moment
        density: callable function representing unnormalized density
        obs: (B, l, d')
        returns: (B, 1) normalization constants
        """

        if self.method == "Quad":
            return self._get_nc_quad(density, obs, encode) # No fm calculation for quad
        elif self.method == "I-EKF":
            return self._get_nc_i_ekf(density, obs, encode, get_fm=get_fm)
        elif self.method == "I-G":
            return self._get_nc_i_g(density, obs, encode, get_fm=get_fm)

    def get_log_nc(self, logdensity, obs, encode=None, get_fm=False, proposal_moments=None):
        """
        Calculates normalization constant in log-version and optionally first moment
        Optimized for high-dimensional problems - used in Log-versions of the filters
        density: callable function representing unnormalized log-density
        obs: (B, l, d')
        proposal_moments: prediction moments of the observed coordinates (I-M only, no first moment)
        returns: (B, 1) normalization constants
        """

        if self.method == "Quad":
            if self.encode_all_first:
                def exp_density(state, emb, obs_last):
                    return torch.exp(logdensity(state, emb, obs_last))
            else:
                def exp_density(x,obs):
                    return torch.exp(logdensity(x,obs))
            return torch.log(self._get_nc_quad(exp_density, obs, encode)) # No fm calculation for quad
        elif self.method == "I-EKF":
            return self._get_log_nc_i_ekf(logdensity, obs, encode, get_fm)
        elif self.method == "I-G":
            return self._get_log_nc_i_g(logdensity, obs, encode, get_fm)
        elif self.method == "I-M":
            return self._get_log_nc_i_m(logdensity, obs, proposal_moments) # No fm calculation for I-M
        elif self.method == "SMC":
            return self._get_log_nc_smc(logdensity, obs, get_fm)

def _gaussian_importance(mean, cov, n_samples):
    """
    Utility function to sample from a Gaussian importance distribution
    """
    mean = mean
    cov = cov
    mvn = torch.distributions.MultivariateNormal(mean, cov)
    samples = mvn.sample((n_samples,))

    importance_correction = mvn.log_prob(samples).view(-1, 1)

    return samples, importance_correction

def _make_pd(cov, eps=1e-5):
    """
    Symmetrizes cov and adds a small diagonal term to ensure positive definiteness
    """
    cov = 0.5 * (cov + cov.t())
    return cov + eps * torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)