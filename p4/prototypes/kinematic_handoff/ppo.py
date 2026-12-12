"""A critic-gated correction to KinematicRL's PPO proposal at the IL handoff."""

import math

import torch
from stable_baselines3 import PPO


def executed_log_prob(normal, action, low, high):
    """Log mass on saturated coordinates, log density on the open interval."""
    lower_mass = torch.special.log_ndtr((low - normal.loc) / normal.scale)
    upper_mass = torch.special.log_ndtr((normal.loc - high) / normal.scale)
    score = torch.where(action <= low, lower_mass, normal.log_prob(action))
    return torch.where(action >= high, upper_mass, score).sum(dim=-1)


def gated_erosion(old_odds, proposal_odds, teacher_better):
    return (old_odds - proposal_odds).relu() * teacher_better


@torch.no_grad()
def correct_proposal(parameters, violation, proposal_norm):
    """Minimum Euclidean correction for the linearized mean hinge, with a cap."""
    grads = [p.grad for p in parameters if p.grad is not None]
    norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item() if grads else 0.0
    if not all(math.isfinite(x) for x in (norm, violation, proposal_norm)):
        raise FloatingPointError("Nonfinite handoff update")
    if norm == 0 or violation == 0 or proposal_norm == 0:
        return 0.0
    step = min(violation / norm, proposal_norm)
    for p in parameters:
        if p.grad is not None:
            p.add_(p.grad, alpha=-step / norm)
    return step


class HandoffPPO(PPO):
    def _odds(self, pair, indices):
        dist = self.policy.get_distribution(pair["obs"][indices]).distribution
        bounds = pair["low"][indices], pair["high"][indices]
        return (executed_log_prob(dist, pair["teacher_action"][indices], *bounds)
                - executed_log_prob(dist, pair["student_action"][indices], *bounds))

    @torch.no_grad()
    def _target(self, pair, indices, who):
        value = self.policy.predict_values(pair[who + "_next"][indices]).flatten()
        return pair[who + "_reward"][indices] + self.gamma * (~pair[who + "_terminal"][indices]) * value

    def train(self):
        data = self.get_env().pop_pairs()
        count = self.n_steps * self.n_envs
        if not data or any(len(values) != count for values in data.values()):
            raise ValueError("Expected one matched action pair per PPO transition")
        pair = {
            name: torch.as_tensor(values, device=self.device,
                                  dtype=torch.bool if name.endswith("_terminal") else torch.float32)
            for name, values in data.items()
        }
        chunks = [slice(i, min(i + self.batch_size, count)) for i in range(0, count, self.batch_size)]
        self.policy.set_training_mode(False)
        with torch.no_grad():
            old_odds = torch.cat([self._odds(pair, i) for i in chunks])
            gaps = torch.cat([self._target(pair, i, "teacher") - self._target(pair, i, "student") for i in chunks])
            if not torch.isfinite(old_odds).all() or not torch.isfinite(gaps).all():
                raise FloatingPointError("Nonfinite teacher ranking before PPO")
            gate = (gaps > 0) & (pair["teacher_action"] != pair["student_action"]).any(dim=1)
            params = list(self.policy.parameters())
            before = [p.detach().clone() for p in params]

        super().train()

        # The published encoder has dropout. Score both sides of the correction
        # with the behavior-time policy mode, leaving the PPO objective intact.
        self.policy.set_training_mode(False)
        try:
            with torch.no_grad():
                proposal_norm = torch.linalg.vector_norm(torch.stack([(p - b).norm() for p, b in zip(params, before)])).item()
            self.policy.optimizer.zero_grad(set_to_none=True)
            n_eroded, violation = 0, 0.0
            for i in chunks:
                erosion = gated_erosion(old_odds[i], self._odds(pair, i), gate[i])
                loss = erosion.sum() / count
                violation += loss.item()
                n_eroded += int((erosion > 0).sum())
                if (erosion > 0).any():
                    loss.backward()
            correction_norm = correct_proposal(params, violation, proposal_norm)
            with torch.no_grad():
                after = torch.cat([gated_erosion(old_odds[i], self._odds(pair, i), gate[i]) for i in chunks])
                if not torch.isfinite(after).all():
                    raise FloatingPointError("Nonfinite odds after handoff correction")
            self.last_handoff = dict(
                pairs=count, teacher_better=int(gate.sum()), eroded=n_eroded,
                mean_violation_before=violation, mean_violation_after=after.mean().item(),
                ppo_displacement=proposal_norm, correction_norm=correction_norm,
            )
            for key, value in self.last_handoff.items():
                self.logger.record("handoff/" + key, value)
        finally:
            self.policy.optimizer.zero_grad(set_to_none=True)
            self.policy.set_training_mode(True)
