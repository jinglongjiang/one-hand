"""Training-only supervision for the learned future-token encoder."""
import json
import math

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3.common.utils import explained_variance

from crowd_nav.algorithms.kinematicrl import KinematicRL
from crowd_nav.utils.utils import kl_diag_gaussians
from .diagnostic_long import LoggedPPO, METRICS
from .future_supervision import auxiliary_loss, expert_lookup, rollout_labels

# Displacement MSE is in square metres; 0.1 keeps a 1 m error at 0.1 loss,
# comparable to, but smaller than, the native value and action objectives.
AUX_WEIGHT = 0.1


class FutureKinematicRL(KinematicRL):
    def set_expert_labels(self, observations):
        self.future_index, self.future_targets, self.future_mask = expert_lookup(observations)

    def expert_loss(self, obs):
        indices = [self.future_index.get(row.tobytes(), -1) for row in obs.detach().cpu().numpy()]
        present = np.array(indices) >= 0
        selected = np.maximum(indices, 0)
        target = torch.as_tensor(self.future_targets[selected], device=obs.device)
        mask = torch.as_tensor(self.future_mask[selected] & present[:, None], device=obs.device)
        return auxiliary_loss(self.model.policy.features_extractor, obs, target, mask)

    def kl_learning(self, obs, targets, criterion, optimizer, projection_type='M-Projection', vf_coef=0.5):
        assert projection_type in ('I-Projection', 'M-Projection')
        obs = obs.to(self.device)
        action, std, value = [x.to(self.device).float() for x in targets]
        model = self.model.policy.to(self.device)
        features = model.extract_features(obs)
        pi, vf = model.mlp_extractor(features)
        mean, model_std = model.action_net(pi), torch.ones_like(action) * model.log_std.exp()
        if projection_type == 'I-Projection':
            loss = kl_diag_gaussians(ref_mean=mean, ref_std=model_std, mean=action, std=std)
        else:
            loss = kl_diag_gaussians(ref_mean=action, ref_std=std, mean=mean, std=model_std)
        loss = loss + criterion(value, model.value_net(vf)) * vf_coef + AUX_WEIGHT * self.expert_loss(obs)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if not getattr(self, '_future_bc_logged', False):
            print('future BC update complete', flush=True)
            self._future_bc_logged = True
        return loss.item()

    def imitation_learning(self, obs, deterministic, targets, criterion, optimizer, vf_coef=0.5):
        obs = obs.to(self.device)
        action, _, value = [x.to(self.device) for x in targets]
        predicted_action, predicted_value = self.forward(obs, deterministic)
        loss = criterion(predicted_action, action) + vf_coef * criterion(predicted_value, value)
        loss = loss + AUX_WEIGHT * self.expert_loss(obs)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        return loss.item()


class FutureLoggedPPO(LoggedPPO):
    def train(self):
        # RolloutBuffer is still time-major until its first get(); labels use the same flattening order.
        buf = self.rollout_buffer
        if buf.generator_ready:
            raise RuntimeError('Expected a fresh time-major PPO rollout')
        targets, masks = rollout_labels(buf.observations, buf.episode_starts)
        targets, masks = buf.swap_and_flatten(targets), buf.swap_and_flatten(masks)
        original = buf._get_samples
        def sample(indices, env=None):
            self.future_targets = torch.as_tensor(targets[indices], device=self.device)
            self.future_mask = torch.as_tensor(masks[indices], device=self.device)
            return original(indices, env)
        buf._get_samples = sample
        try:
            self._future_train()
        finally:
            buf._get_samples = original
            del self.future_targets, self.future_mask

    def _future_train(self):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)
        entropy_losses, pg_losses, value_losses, clip_fractions, aux_losses = [], [], [], [], []
        continue_training = True
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for data in self.rollout_buffer.get(self.batch_size):
                actions = data.actions.long().flatten() if isinstance(self.action_space, gym.spaces.Discrete) else data.actions
                values, log_prob, entropy = self.policy.evaluate_actions(data.observations, actions)
                values = values.flatten()
                advantages = data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = torch.exp(log_prob - data.old_log_prob)
                policy_loss = -torch.min(advantages * ratio, advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)).mean()
                pg_losses.append(policy_loss.item())
                clip_fractions.append(torch.mean((torch.abs(ratio - 1) > clip_range).float()).item())
                values_pred = values if self.clip_range_vf is None else data.old_values + torch.clamp(values - data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = F.mse_loss(data.returns, values_pred)
                value_losses.append(value_loss.item())
                entropy_loss = -torch.mean(-log_prob) if entropy is None else -torch.mean(entropy)
                entropy_losses.append(entropy_loss.item())
                aux = auxiliary_loss(self.policy.features_extractor, data.observations, self.future_targets, self.future_mask)
                aux_losses.append(aux.item())
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + AUX_WEIGHT * aux
                with torch.no_grad():
                    log_ratio = log_prob - data.old_log_prob
                    approx_kl_div = torch.mean((torch.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1: print(f'Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}')
                    break
                self.policy.optimizer.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training: break
        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        for key, val in (('entropy_loss',np.mean(entropy_losses)), ('policy_gradient_loss',np.mean(pg_losses)),
                         ('value_loss',np.mean(value_losses)), ('approx_kl',np.mean(approx_kl_divs)),
                         ('clip_fraction',np.mean(clip_fractions)), ('loss',loss.item()),
                         ('explained_variance',explained_var), ('future_loss',np.mean(aux_losses))):
            self.logger.record('train/'+key, val)
        if hasattr(self.policy, 'log_std'): self.logger.record('train/std', torch.exp(self.policy.log_std).mean().item())
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')
        self.logger.record('train/clip_range', clip_range)
        if self.clip_range_vf is not None: self.logger.record('train/clip_range_vf', clip_range_vf)
        row = {key:float(self.logger.name_to_value['train/'+key]) for key in METRICS}
        row['future_loss'] = float(np.mean(aux_losses))
        if not all(math.isfinite(value) for value in row.values()): raise ValueError('Non-finite PPO metric')
        row.update(timesteps=int(self.num_timesteps), updates=int(self._n_updates), learning_rate=float(self.policy.optimizer.param_groups[0]['lr']))
        with open(self.metric_path, 'a', encoding='utf-8') as stream: stream.write(json.dumps(row, allow_nan=False)+'\n')
