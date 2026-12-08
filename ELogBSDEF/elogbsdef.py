import os
import sys

import torch

from logging import getLogger
from utils.utils import *

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from ELogBSDEF.elogbsdef_model_flow import ELogBSDEFModelFlow
from ELogBSDEF.elogbsdef_model_fcn import ELogBSDEFModelFCN
from ELogBSDEF.elogbsdef_trainer import ELogBSDEFTrainer
from utils.problem_simulator import ProblemSimulator

from torch.optim import Adam as Optimizer

class ELogBSDEF():
    def __init__(self, model_type, params, problem, times, obs_indices, normalizer):
        self.problem = problem
        self.times = times
        self.normalizer = normalizer

        self.simulator = ProblemSimulator(problem, times, obs_indices)

        self.n_obs = len(obs_indices)
        self.obs_indices = obs_indices

        self.params = params
        self.model_type = model_type

        # Placeholder Gaussian reference, simulated before training and stored with the models
        self.models = []
        for n_obs in range(self.n_obs):
            start, end = self._interval(n_obs)
            reference = {
                'means': torch.zeros((end - start + 1, problem.state_dim)),
                'covariances': torch.eye(problem.state_dim).repeat(end - start + 1, 1, 1)
            }
            if model_type == "Flow":
                self.models = self.models + [ELogBSDEFModelFlow(self.params, problem, n_obs, reference)]
            elif model_type == "FCN":
                self.models = self.models + [ELogBSDEFModelFCN(self.params, problem, n_obs)]

    def _interval(self, n_obs):
        start = 0 if n_obs == 0 else int(self.obs_indices[n_obs - 1])
        return start, int(self.obs_indices[n_obs])

    def train(self, trainer_params, optimizer_params):
        self.logger = getLogger(name='trainer')

        if self.model_type == "Flow":
            self.logger.info("Simulating the Gaussian reference")
            means, covs = self.simulator.simulate_moments(trainer_params['n_reference_paths'])

        for i, model in enumerate(self.models):
            self.logger.info(f"Training model {i + 1}:")

            # Local time runs backwards over the interval
            if self.model_type == "Flow":
                start, end = self._interval(i)
                model.set_reference({
                    'means': means[start:end + 1].flip(0).to(torch.get_default_dtype()),
                    'covariances': covs[start:end + 1].flip(0)
                })

            if i == 0:
                prev_model = None
            else:
                prev_model = self.models[i - 1]
                prev_model.eval()
                if trainer_params['copy_prev_network']:
                    model.init_from_previous(prev_model)

            optimizer = Optimizer(model.parameters(), lr=optimizer_params['lr'], weight_decay=optimizer_params['weight_decay'])

            model.train()
            trainer = ELogBSDEFTrainer(trainer_params, self.simulator, model, prev_model, optimizer, self.normalizer, self.problem)
            trainer.train_model()

            self.save_checkpoint(model, optimizer, i, trainer_params['save_folder'])

        self.logger.info('=================================================================')
        self.logger.info("***Training Done***")

    def filter(self, obs):
        pass

    def evaluate_logfilter_pdf(self, obs_idx, x, obs):
        """
        Evaluates the logarithmic filter pdf (unnormalized) in x given obs
        x: (B, d)
        obs: (n_obs, d')
        return: (B)
        """
        model = self.models[obs_idx]
        model.eval()

        obs_spec = obs[:(model.n_obs+1), :]
        obs_spec_exp = obs_spec.unsqueeze(0).expand(x.shape[0], (model.n_obs+1), -1)

        with torch.no_grad():
            logfilter_unnorm = model.logfilter_unnorm(x, obs_spec_exp)
            return logfilter_unnorm.view(-1)

    def get_filter_pdfs(self, obs, device, x_min = -5, x_max = 5, n_points = 1000):
        """
        Returns the filter pdfs evaluated on a grid for all observation times
        obs: (n_obs, d')
        returns: (n_obs, n_points)
        """

        points = [torch.linspace(x_min, x_max, n_points) for _ in range(self.problem.state_dim)]
        mesh = torch.meshgrid(*points, indexing='ij')
        x = torch.vstack([dimension.ravel() for dimension in mesh]).T

        dx = ((x_max - x_min) / (n_points - 1))**self.problem.state_dim
        n_points_tot = n_points ** self.problem.state_dim
        density = torch.zeros((self.n_obs, n_points_tot))

        for i, model in enumerate(self.models):
            model.eval()

            with torch.no_grad():
                obs_spec = obs[:(model.n_obs+1), :]
                obs_spec_exp = obs_spec.unsqueeze(0).expand(n_points_tot, (model.n_obs+1), -1)

                filter_unnorm = model.filter_unnorm(x, obs_spec_exp)
                filter_norm = filter_unnorm / (torch.sum(filter_unnorm) * dx)
                density[i, :] = filter_norm[:, 0]

        return density, x

    def get_filter_means(self, obs, device, x_min = -5, x_max = 5, n_points = 1000):
        """
        Returns the filter means for all observation times (evaluation via quadrature)
        obs: (n_obs, d')
        returns: (n_obs, d)
        """

        points = [torch.linspace(x_min, x_max, n_points) for _ in range(self.problem.state_dim)]
        mesh = torch.meshgrid(*points, indexing='ij')
        x = torch.vstack([dimension.ravel() for dimension in mesh]).T

        n_points_tot = n_points ** self.problem.state_dim
        means = torch.zeros((self.n_obs, self.problem.state_dim))

        for i, model in enumerate(self.models):
            model.eval()

            with torch.no_grad():
                obs_spec = obs[:(model.n_obs+1), :]
                obs_spec_exp = obs_spec.unsqueeze(0).expand(n_points_tot, (model.n_obs+1), -1)

                filter_unnorm = model.filter_unnorm(x, obs_spec_exp)
                filter_mean = torch.sum(x * filter_unnorm, dim=0) / (torch.sum(filter_unnorm))
                means[i, :] = filter_mean

        return means

    def get_filter_means_and_logconsts(self, obs):
        """
        Returns the normalization constants and means for all observation times
        obs: (n_obs, d')
        returns: (n_obs, 1) normalization constants and (n_obs, d) means
        """
        lognorm_consts = torch.zeros((self.n_obs, 1))
        means = torch.zeros((self.n_obs, self.problem.state_dim))

        for i, model in enumerate(self.models):
            model.eval()

            with torch.no_grad():
                obs_spec = obs[:(model.n_obs+1), :]
                lognorm_const, mean = self.normalizer.get_log_nc(model.logfilter_unnorm, obs = obs_spec.unsqueeze(0), get_fm=True)
                means[i, :] = mean
                lognorm_consts[i, :] = lognorm_const

        return lognorm_consts, means

    def save_checkpoint(self, model, optimizer, model_index, folder_name):
        folder_path = os.path.join(current_dir, "saved_models", folder_name)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }

        filepath = os.path.join(folder_path, f"Model_states_{model_index + 1}")
        torch.save(checkpoint, filepath)

    def load_checkpoint(self, model, model_index, folder_name, optimizer=None):
        folder_path = os.path.join(current_dir, "saved_models", folder_name)
        if not os.path.exists(folder_path):
            raise ValueError("The specified directory does not exist. Cannot load models")

        filepath = os.path.join(folder_path, f"Model_states_{model_index + 1}")

        checkpoint = torch.load(filepath)

        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
