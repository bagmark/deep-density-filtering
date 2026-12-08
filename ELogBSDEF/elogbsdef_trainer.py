import torch

from logging import getLogger

class ELogBSDEFTrainer():
    def __init__(self, trainer_params, simulator, model, prev_model, optimizer, normalizer, problem):
        self.simulator = simulator
        self.model = model
        self.prev_model = prev_model
        self.normalizer = normalizer
        self.problem = problem
        self.optimizer = optimizer

        self.epochs = trainer_params['epochs']
        self.training_samples = trainer_params['samples_per_epoch']
        self.batch_size = trainer_params['batch_size']
        self.n_steps = trainer_params['n_bsde_steps']
        self.grid = trainer_params.get('grid', "triangular")
        self.n_histories = trainer_params['n_histories']
        self.ema_decay = trainer_params.get('ema_decay', 0.999)
        self.chunk_size = trainer_params.get('chunk_size', 4096)

        self.logger = getLogger(name='trainer')

        # Uniform prefix from t_0 to the start of the interval, then a triangular or cosine grid over the interval
        times = simulator.times
        start = 0 if model.n_obs == 0 else int(simulator.obs_indices[model.n_obs - 1])
        end = int(simulator.obs_indices[model.n_obs])
        self.prefix_dt = times[1:start + 1] - times[:start]

        j = torch.arange(self.n_steps + 1, device=times.device, dtype=times.dtype)
        if self.grid == "triangular":
            self.nodes = j * (j + 1) / (self.n_steps * (self.n_steps + 1))
        elif self.grid == "cosine":
            self.nodes = 0.5 * (1 - torch.cos(torch.pi * j / self.n_steps))
        self.dt = (times[end] - times[start]) * (self.nodes[1:] - self.nodes[:-1])

        self.ema = {name: p.detach().clone() for name, p in model.named_parameters()}

    def train_model(self):
        self.logger.info('=================================================================')

        if self.model.n_obs > 0:
            self._build_history_bank()

        for epoch in range(self.epochs):
            loss_mean_epoch = self._train_one_epoch()
            self.logger.info(f"Epoch: {epoch + 1} - Average Loss: {loss_mean_epoch}")

        # The final EMA parameters are kept
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                p.copy_(self.ema[name])

    def _train_one_epoch(self):
        remaining_samples = self.training_samples
        loss_mean_epoch = 0

        while remaining_samples > 0:
            batch_size = min(self.batch_size, remaining_samples)
            remaining_samples -= batch_size

            loss_mean = self._train_one_batch(batch_size)
            loss_mean_epoch += loss_mean * batch_size / self.training_samples

        return loss_mean_epoch

    def _build_history_bank(self):
        """ Observation histories o_{1:k} simulated from the model, with log-evidence of the previous filter """
        self.logger.info(f"Simulating {self.n_histories} observation histories and their normalization constants")

        bank = []
        for start in range(0, self.n_histories, self.chunk_size):
            size = min(self.chunk_size, self.n_histories - start)
            _, obs, _ = self.simulator.simulate_state_and_obs(size, self.model.n_obs)
            bank.append(obs.clone())
        self.bank = torch.cat(bank, dim=0)

        self.prev_model.eval()
        log_nc = []
        with torch.no_grad():
            for start in range(0, self.n_histories, self.chunk_size):
                obs = self.bank[start:start + self.chunk_size]
                if self.normalizer.method == "I-M":
                    log_nc.append(self.normalizer.get_log_nc(self.prev_model.observed_logfilter_unnorm, obs, proposal_moments=self.prev_model.reference_moments()))
                else:
                    log_nc.append(self.normalizer.get_log_nc(self.prev_model.logfilter_unnorm, obs))
        self.bank_log_nc = torch.cat(log_nc, dim=0)

    def _simulate_paths(self, batch_size):
        """ Euler-Maruyama paths from q0 (or the prior) over the prefix and then over the interval grid """
        dt = torch.cat((self.prefix_dt, self.dt))
        n_prefix = len(self.prefix_dt)

        q0 = getattr(self.problem, 'sample_q0', self.problem.sample_p0)
        X = q0(batch_size, device=dt.device)
        states = torch.zeros((batch_size, self.n_steps + 1, self.problem.state_dim), device=X.device, dtype=X.dtype)
        deltaW = torch.zeros((batch_size, self.n_steps, self.problem.state_dim), device=X.device, dtype=X.dtype)

        for i in range(len(dt)):
            if i == n_prefix:
                states[:, 0, :] = X
            dW = torch.randn_like(X) * torch.sqrt(dt[i])
            X = X + self.problem.drift_batch(X) * dt[i] + torch.einsum("bij,bj->bi", self.problem.diffusion_batch(X), dW)
            if i >= n_prefix:
                states[:, i - n_prefix + 1, :] = X
                deltaW[:, i - n_prefix, :] = dW

        return states, deltaW

    def _train_one_batch(self, batch_size):
        states, deltaW = self._simulate_paths(batch_size)
        X_end = states[:, -1, :]

        with torch.no_grad():
            if self.model.n_obs == 0:
                obs = torch.zeros((batch_size, 0, self.problem.obs_dim), device=states.device, dtype=states.dtype)
                labels = -self.problem.log_p0(X_end)
            else:
                idx = torch.randperm(len(self.bank), device=self.bank.device)[:batch_size]
                obs = self.bank[idx]
                labels = -self.prev_model.logfilter_unnorm(X_end, obs) + self.bank_log_nc[idx]

        predictions = self.model(states, obs, deltaW, self.nodes, self.dt)

        # Residual from the initial node plus the average residual over the remaining nodes
        residuals = (predictions - labels).square()
        loss = 0.5 * residuals[:, 0].mean() + 0.5 * residuals[:, 1:].mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        with torch.no_grad():
            for name, p in self.model.named_parameters():
                self.ema[name].mul_(self.ema_decay).add_(p.detach(), alpha=1 - self.ema_decay)

        return loss.item()
