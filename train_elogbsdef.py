import os

import torch

import logging
from utils.utils import create_logger

from problems.lorenz63 import Lorenz63
from problems.lorenz96 import Lorenz96
from problems.schlogel import Schlogel

from ELogBSDEF.elogbsdef import ELogBSDEF
from utils.normalizer import Normalizer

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

model_type = "Flow"

elogbsdef_params = {
    'hidden_dim': 256,
    'n_layers': 4,
    'condition_center': 1.0, # Fixed affine scaling of the observations, 8.0 for Lorenz-96
    'condition_scale': 10.0, # 8.0 for Lorenz-96
}

normalizer_params = {
    'method': "I-M", # Importance sampling with a Gaussian mixture proposal
    'n_samples': 20000,
}

trainer_params = {
    'epochs': 160,
    'samples_per_epoch': 1000*1024,
    'batch_size': 1024,
    'n_bsde_steps': 32, # Time steps over each observation interval
    'grid': "triangular", # triangular or cosine
    'n_histories': 262144, # Observation histories with precomputed normalization constants
    'n_reference_paths': 65536, # Paths for the Gaussian reference moments
    'ema_decay': 0.999,
    'copy_prev_network': True,
    'save_folder': "Test_elogbsdef"
}

optimizer_params = {
        'lr': 1e-4,
        'weight_decay': 1e-30,
}

'''
# Comment out for Schlogl: FCN potential, quadrature normalization and cosine grid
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
    'x_max': 700,
    'n_points': 5000,
}

trainer_params['n_bsde_steps'] = 128
trainer_params['grid'] = "cosine"
'''

logger_params = {
    'log_file': {
        'filename': 'run_log'
    }
}

### Specifications end ###
#########################################################################################

def main():
    logger_params['folder'] = os.path.join("ELogBSDEF", "saved_models", trainer_params['save_folder'])
    create_logger(**logger_params)

    _print_config()

    timepoints = torch.linspace(T_0, T_N, n_obs*n_steps + 1)
    obs_indices = torch.arange(n_steps, len(timepoints), n_steps)

    normalizer_params['problem'] = problem
    normalizer_params['times'] = timepoints
    normalizer_params['obs_indices'] = obs_indices

    normalizer = Normalizer(normalizer_params)

    filter = ELogBSDEF(model_type, elogbsdef_params, problem, timepoints, obs_indices, normalizer)
    filter.train(trainer_params, optimizer_params) # Automatically saves models after they are trained

def _print_config():
    logger = logging.getLogger('root')
    logger.info('CUDA_DEVICE_NUM: {}'.format(default_device))
    logger.info('Problem identifier: {}'.format(problem.identifier))
    logger.info('T0: {}'.format(T_0))
    logger.info('TN: {}'.format(T_N))
    logger.info('n_obs: {}'.format(n_obs))
    logger.info('n_steps: {}'.format(n_steps))
    logger.info('elogbsdef_params: {}'.format(elogbsdef_params))
    logger.info('normalizer_params: {}'.format(normalizer_params))
    logger.info('trainer_params: {}'.format(trainer_params))
    logger.info('optimizer_params: {}'.format(optimizer_params))

##########################################################################################

if __name__ == "__main__":
    main()
