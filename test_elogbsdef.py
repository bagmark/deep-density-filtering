import os

import torch

import logging
from utils.utils import create_logger

from problems.lorenz63 import Lorenz63
from problems.lorenz96 import Lorenz96
from problems.schlogel import Schlogel

from ELogBSDEF.elogbsdef import ELogBSDEF
from utils.normalizer import Normalizer

from benchmark_filters.kalman_filter import KalmanFilter
from benchmark_filters.particle_filter import ParticleFilter
from benchmark_filters.extended_kalman_filter import ExtendedKalmanFilter
from benchmark_filters.ensemble_kalman_filter import EnsembleKalmanFilter
from benchmark_filters.localized_ensemble_kalman_filter import LocalizedEnsembleKalmanFilter
from benchmark_filters.local_particle_filter import LocalParticleFilter
from benchmark_filters.ensemble_score_filter import EnsembleScoreFilter
from benchmark_filters.score_based_filter import ScoreBasedFilter

from utils.metric_evaluator import MetricEvaluator

default_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.set_default_tensor_type('torch.cuda.FloatTensor')
    torch.cuda.set_device(default_device)


##############################
### Problem specifications ###

problem = Lorenz63()
#problem = Lorenz96(dim=20, sigma=torch.eye(20), F=8.0, obs_noise_std=2.0, obs_every=4)

T_0 = 0
T_N = 1
n_obs = 10
n_steps = 32

n_steps_reference = 128
n_steps_benchmarks = 32

model_type = "Flow"

elogbsdef_params = {
    'hidden_dim': 256,
    'n_layers': 4,
    'condition_center': 1.0, # 8.0 for Lorenz-96
    'condition_scale': 10.0, # 8.0 for Lorenz-96
}

normalizer_params = {
    'method': "SMC", # Confined tempered SMC
    'n_particles': 4096,
    'n_runs': 4, 
    'tau': 2.0, # Radius of the confinement region
    'n_moment_paths': 16384, 
    'moment_steps': 512, 
}

tester_params = {
    'model_folder': "Test_elogbsdef",
    'save_folder': "Test_elogbsdef", # Where to save results
    'metrics': ["MSE", "FME", "KLD", "NLL"], # MSE, FME, LinfLinf, L2Linf, KLD, NLL
    'n_samples': 1*10 ** 2,
    "Grid-based": False, # How to calculate metrics
    "Integration range": [-5, 5], # grid-based evaluation
    "Integration points": 1 * 10 ** 3, # grid-based evaluation
    "MC samples": 1 * 10 ** 3 # grid-free evaluation
}

ensf_params = {} # Defaults are the Lorenz settings
sf_params = {} # Defaults are the Lorenz settings

'''
# Comment out for Schlogel: FCN potential, metrics by quadrature
problem = Schlogel()
n_steps = 128
model_type = "FCN"

elogbsdef_params = {
    'hidden_dim': 256,
    'n_hidden': 3,
    'state_center': 250.0,
    'state_scale': 100.0,
    'condition_center': 5.5,
    'condition_scale': 1.0,
}

normalizer_params = {
    'method': "Quad",
    'x_min': 1,
    'x_max': 1000,
    'n_points': 5000,
}

tester_params["Grid-based"] = True
tester_params["metrics"] = ["MSE", "FME", "KLD"] # NLL requires grid-free evaluation
tester_params["Integration range"] = [1, 1000]
tester_params["Integration points"] = 5000

ensf_params = {
    'reverse_steps': 2000,
    'eps_alpha': 0.0,
    'eps_beta': 0.0,
    'time_grid': "logit",
    'score_clip': None,
    'state_bounds': (0.1, None),
    'bound_reverse': True,
}

sf_params = {
    'score_norm_clip': None,
    'state_bounds': None,
    'likelihood_floor': 0.1,
    'state_center': 250.0,
    'state_scale': 100.0,
    'initial_ensemble': "prior",
    'terminal': "moment_matched",
    'lr_milestones': ((2500, 3e-5), (4000, 1e-5)),
}
'''

logger_params = {
    'log_file': {
        'filename': 'run_log'
    }
}

##########################
timepoints_reference = torch.linspace(T_0, T_N, n_obs*n_steps_reference + 1)
obs_indices_reference = torch.arange(n_steps_reference, len(timepoints_reference), n_steps_reference)
timepoints_benchmarks = torch.linspace(T_0, T_N, n_obs*n_steps_benchmarks + 1)
obs_indices_benchmarks = torch.arange(n_steps_benchmarks, len(timepoints_benchmarks), n_steps_benchmarks)
##########################

reference = ParticleFilter(problem, timepoints_reference, obs_indices_reference, 100000)
reference_name = "pf_100000"

# Benchmark filters
pf_1000 = ParticleFilter(problem, timepoints_benchmarks, obs_indices_benchmarks, 1000)
ekf = ExtendedKalmanFilter(problem, timepoints_benchmarks, obs_indices_benchmarks)
enkf_100 = EnsembleKalmanFilter(problem, timepoints_benchmarks, obs_indices_benchmarks, 100)
ensf_1000 = EnsembleScoreFilter(problem, timepoints_benchmarks, obs_indices_benchmarks, 1000, **ensf_params)
sf_1000 = ScoreBasedFilter(problem, timepoints_benchmarks, obs_indices_benchmarks, 1000, **sf_params) # Online training, slow

benchmark_filters = {
    "pf_1000": pf_1000,
    "ekf": ekf,
    "enkf_100": enkf_100,
    "ensf_1000": ensf_1000,
    "sf_1000": sf_1000
}

'''
# Comment out for Lorenz-96: localized filters
benchmark_filters["lenkf_1000"] = LocalizedEnsembleKalmanFilter(problem, timepoints_benchmarks, obs_indices_benchmarks, 1000, localization_radius=None, inflation=1.0)
benchmark_filters["lpf_1000"] = LocalParticleFilter(problem, timepoints_benchmarks, obs_indices_benchmarks, 1000, localization_radius=2.0, alpha=1.0)
'''

### Specifications end ###
#########################################################################################

def main():
    logger_params['folder'] = os.path.join("results", tester_params['save_folder'])
    create_logger(**logger_params)

    _print_config()

    filters = benchmark_filters.copy()

    timepoints = torch.linspace(T_0, T_N, n_obs*n_steps + 1)
    obs_indices = torch.arange(n_steps, len(timepoints), n_steps)

    normalizer_params['problem'] = problem
    normalizer_params['times'] = timepoints
    normalizer_params['obs_indices'] = obs_indices

    normalizer = Normalizer(normalizer_params)

    filter = ELogBSDEF(model_type, elogbsdef_params, problem, timepoints, obs_indices, normalizer)

    for model_index in range(n_obs):
        filter.load_checkpoint(filter.models[model_index], model_index, tester_params['model_folder'])

    filters["ELogBSDEF"] = filter

    evaluator = MetricEvaluator(tester_params, filters, reference, problem)

    evaluator.evaluate_metrics(tester_params['n_samples'])
    evaluator.save_metric_results(tester_params['save_folder'])


def _print_config():
    logger = logging.getLogger('root')
    logger.info('CUDA_DEVICE_NUM: {}'.format(default_device))
    logger.info('Deep Filter: {}'.format("ELogBSDEF"))
    logger.info('Problem identifier: {}'.format(problem.identifier))
    logger.info('T0: {}'.format(T_0))
    logger.info('TN: {}'.format(T_N))
    logger.info('n_obs: {}'.format(n_obs))
    logger.info('n_steps_reference: {}'.format(n_steps_reference))
    logger.info('n_steps_benchmarks: {}'.format(n_steps_benchmarks))
    logger.info('reference_name: {}'.format(reference_name))
    logger.info('benchmarks: {}'.format(benchmark_filters.keys()))
    logger.info('elogbsdef_params: {}'.format(elogbsdef_params))
    logger.info('tester_params: {}'.format(tester_params))

##########################################################################################

if __name__ == "__main__":
    main()
