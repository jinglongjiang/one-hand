"""P4 direction D: pooling over people in the KinematicRL spatial encoder.

The upstream encoder (third_party, kept byte-identical) mean-pools the spatial-attention outputs.
Each variant changes one thing and nothing else: max, smax (signed max), lse (learned-temperature
LogSumExp), pma (robot-state query with sparsemax attention), sgmax (sparsemax-gated channel max) replace
the pooling; ts runs the
temporal block per person before spatial attention and mean pooling; tsmax is ts with max pooling. Construction consumes the
same RNG stream as the mother, so every mother parameter keeps its seed-stream initial value.
"""

import importlib
import math

import torch
import torch.nn.functional as F
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy

from crowd_nav.algorithms.kinematicrl.gated_transformer import KinematicRLPolicy, SpatialTemporalEncoder


def masked_max(features, mask):
    """(B, h, f) features, (B, h) bool mask (True = valid) -> (B, f); rows with no valid slot pool to 0."""
    pooled = features.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
    return torch.where(mask.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))


class MaxPoolEncoder(SpatialTemporalEncoder):
    pooling = "max"

    def _masked_mean_pooling(self, features, mask):
        # upstream forward_varying_humans calls this name; the override makes that path max-pool too
        return masked_max(features, mask)

    def forward_fixed_human(self, obs):
        # upstream forward_fixed_human with .mean(dim=1) replaced by .max(dim=1)
        obs = self._reshape_obs_fixed_human(obs)
        b, n, h, f_in = obs.shape
        robot_states = obs[:, -1, 0, -self.polar_robot_state_dims :]
        obs = obs.view(b * n, h, f_in)
        embedded = self.embedding(obs)
        spatial_features = self.spatial_encoder(embedded)
        spatial_features = spatial_features.max(dim=1).values.view(b, n, -1)
        temporal_input = self.positional_encoding(spatial_features)
        temporal_causal_mask = torch.triu(torch.ones((n, n), device=obs.device), diagonal=1).bool()
        temporal_features = self.temporal_encoder(temporal_input, attn_mask=temporal_causal_mask)
        temporal_features = temporal_features[:, -1, :]
        return self.output_layer(torch.cat([temporal_features, robot_states], dim=-1))


class MaxPoolPolicy(KinematicRLPolicy):
    def __init__(self, *args, **kwargs):
        configs = self.configure(kwargs.pop("policy_config"))
        ActorCriticPolicy.__init__(self, *args, **kwargs, features_extractor_class=MaxPoolEncoder,
                                   features_extractor_kwargs=configs)


def signed_max(features, mask):
    """Per channel, the value (with its sign) of the valid slot with the largest |value|; empty rows give 0."""
    idx = features.abs().masked_fill(~mask.unsqueeze(-1), -1.).argmax(dim=1, keepdim=True)
    picked = features.gather(1, idx).squeeze(1)
    return torch.where(mask.any(dim=1, keepdim=True), picked, torch.zeros_like(picked))


def masked_lse(features, mask, tau):
    """tau*log(mean over valid slots of exp(z/tau)), per channel; tau->inf gives the mean, tau->0 the max.

    Stable form tau*(c + log sum exp(z/tau - c) - log N_valid) with c the valid max (any constant c gives
    the same value and gradient, so it is detached); rows with no valid slot give 0 with finite gradients.
    """
    scaled = (features / tau).masked_fill(~mask.unsqueeze(-1), float("-inf"))
    nonempty = mask.any(dim=1, keepdim=True)
    top = torch.where(nonempty, scaled.max(dim=1).values, 0.).detach()
    total = torch.exp(scaled - top.unsqueeze(1)).sum(dim=1)
    count = mask.sum(dim=1, keepdim=True).clamp(min=1).to(features.dtype)
    pooled = tau * (top + torch.log(torch.where(nonempty, total, 1.)) - torch.log(count))
    return torch.where(nonempty, pooled, 0.)


def sparsemax(logits, mask):
    """Sparsemax (Martins & Astudillo 2016) over the valid slots of each row; invalid slots and empty rows get 0."""
    nonempty = mask.any(dim=-1, keepdim=True)
    top = torch.where(nonempty, logits.masked_fill(~mask, float("-inf")).max(dim=-1, keepdim=True).values, 0.)
    # the threshold is >= max - 1, so an invalid slot set to max - 2 is never in the support
    z = torch.where(mask, logits, top.detach() - 2.)
    ordered = z.sort(dim=-1, descending=True).values
    k = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
    cumulative = ordered.cumsum(dim=-1)
    support = (1 + k * ordered > cumulative).sum(dim=-1, keepdim=True)
    threshold = (cumulative.gather(-1, support - 1) - 1) / support
    return torch.where(mask & nonempty, torch.clamp(z - threshold, min=0.), 0.)


class PooledEncoder(SpatialTemporalEncoder):
    """Upstream encoder with the mean over people replaced by self.pool(features, mask, robot)."""

    def forward_fixed_human(self, obs):
        # upstream forward_fixed_human with .mean(dim=1) replaced by self.pool over all five people
        obs = self._reshape_obs_fixed_human(obs)
        b, n, h, f_in = obs.shape
        robot_states = obs[:, -1, 0, -self.polar_robot_state_dims :]
        embedded = self.embedding(obs.view(b * n, h, f_in))
        spatial_features = self.spatial_encoder(embedded)
        everyone = torch.ones((b * n, h), dtype=torch.bool, device=obs.device)
        robot = obs[:, :, 0, -self.polar_robot_state_dims :].reshape(b * n, -1)
        spatial_features = self.pool(spatial_features, everyone, robot).view(b, n, -1)
        temporal_input = self.positional_encoding(spatial_features)
        temporal_causal_mask = torch.triu(torch.ones((n, n), device=obs.device), diagonal=1).bool()
        temporal_features = self.temporal_encoder(temporal_input, attn_mask=temporal_causal_mask)
        temporal_features = temporal_features[:, -1, :]
        return self.output_layer(torch.cat([temporal_features, robot_states], dim=-1))

    def forward_varying_humans(self, obs):
        # shortcut: upstream handle_pad_obs path is unused here (evaluation uses varying.encode_varying); add if needed
        raise NotImplementedError("Use varying.encode_varying for masked observations")


class SignedMaxEncoder(PooledEncoder):
    pooling = "smax"

    def pool(self, features, mask, robot):
        return signed_max(features, mask)


class LSEEncoder(PooledEncoder):
    pooling = "lse"

    def __init__(self, observation_space, **kwargs):
        super().__init__(observation_space, **kwargs)
        # tau_d = softplus(rho_d) + 1e-3 starts at exactly 1; a constant fill draws no random numbers
        self.lse_rho = nn.Parameter(torch.full((self.embedding.out_features,), math.log(math.expm1(1 - 1e-3))))

    def pool(self, features, mask, robot):
        return masked_lse(features, mask, F.softplus(self.lse_rho) + 1e-3)


class RobotQueryEncoder(PooledEncoder):
    """Single-query attention pooling: the query is a linear map of the frame's polar robot state (the five
    robot dims every token also carries); keys/values are linear maps of the spatial features; sparsemax over
    the valid people replaces softmax, so a person can get exactly zero weight."""
    pooling = "pma"

    def __init__(self, observation_space, **kwargs):
        super().__init__(observation_space, **kwargs)
        d = self.embedding.out_features
        with torch.random.fork_rng():  # own draws: the global stream, hence every mother parameter, is unchanged
            torch.manual_seed(torch.initial_seed() + 1)
            layers = nn.Linear(self.polar_robot_state_dims, d), nn.Linear(d, d), nn.Linear(d, d)
        # plain parameters, not nn.Linear: SB3 ortho_init would redraw Linear weights and shift the stream
        self.pma = nn.ParameterList([nn.Parameter(t.detach().clone()) for m in layers for t in (m.weight, m.bias)])

    def pool(self, features, mask, robot):
        qw, qb, kw, kb, vw, vb = self.pma
        query = F.linear(robot, qw, qb)
        logits = (F.linear(features, kw, kb) @ query.unsqueeze(-1)).squeeze(-1) / math.sqrt(query.shape[-1])
        return (sparsemax(logits, mask).unsqueeze(-1) * F.linear(features, vw, vb)).sum(dim=1)


class SparseGatedMaxEncoder(PooledEncoder):
    """Sparse-gated extreme pooling: pma's gate (robot-state query, linear keys, sparsemax over the valid people)
    scales each person's features by alpha_i / max_j alpha_j, then the per-channel max is taken over the people
    with nonzero gate only; no value map. A person with zero gate cannot affect the pooled features."""
    pooling = "sgmax"

    def __init__(self, observation_space, **kwargs):
        super().__init__(observation_space, **kwargs)
        d = self.embedding.out_features
        with torch.random.fork_rng():  # own draws, as in RobotQueryEncoder: every mother parameter is unchanged
            torch.manual_seed(torch.initial_seed() + 1)
            layers = nn.Linear(self.polar_robot_state_dims, d), nn.Linear(d, d)
        self.sgmax = nn.ParameterList([nn.Parameter(t.detach().clone()) for m in layers for t in (m.weight, m.bias)])

    def pool(self, features, mask, robot):
        qw, qb, kw, kb = self.sgmax
        query = F.linear(robot, qw, qb)
        logits = (F.linear(features, kw, kb) @ query.unsqueeze(-1)).squeeze(-1) / math.sqrt(query.shape[-1])
        alpha = sparsemax(logits, mask)
        gate = alpha / (alpha.max(dim=1, keepdim=True).values + 1e-6)
        return masked_max(gate.unsqueeze(-1) * features, mask & (alpha > 0))


class GroupLocalEncoder(SpatialTemporalEncoder):
    """Direction G: local groups replace the spatial block over everyone plus the mean over people.

    The people valid in the last frame are sorted by their last-frame distance to the robot and cut into groups
    of group_size (5 -> 2, 2, 1); every frame uses that partition. Spatial attention is block diagonal (a person
    attends only to the members of its group present in that frame), each group's token is the masked mean of
    its members, and a robot-state query (softmax over the frame's nonempty groups, no value map) merges the
    group tokens into the frame vector fed to the unchanged temporal block. Deterministic, no random draws.
    """
    pooling = "group"
    group_size = 2

    def __init__(self, observation_space, **kwargs):
        super().__init__(observation_space, **kwargs)
        d = self.embedding.out_features
        with torch.random.fork_rng():  # own draws, as in RobotQueryEncoder: every mother parameter is unchanged
            torch.manual_seed(torch.initial_seed() + 1)
            query, key = nn.Linear(self.polar_robot_state_dims, d), nn.Linear(d, d, bias=False)
        # no key bias: it adds the same bk.q to every group's logit, and softmax ignores that shift
        self.group = nn.ParameterList([nn.Parameter(t.detach().clone()) for t in (query.weight, query.bias, key.weight)])

    def forward_fixed_human(self, obs):
        obs = self._reshape_obs_fixed_human(obs)
        everyone = torch.ones(obs.shape[:3], dtype=torch.bool, device=obs.device)
        return self.group_encode(self.embedding(obs), everyone, obs[..., 0], obs[:, :, 0, -self.polar_robot_state_dims :])

    def forward_varying_humans(self, obs):
        raise NotImplementedError("Use varying.encode_varying for masked observations")

    def group_encode(self, embedded, mask, distance, robot):
        """embedded (b, n, h, d); mask (b, n, h) bool, True = valid; distance (b, n, h) polar distance to the robot;
        robot (b, n, 5) per-frame polar robot state. Slots are treated as the same person across frames."""
        b, n, h, d = embedded.shape
        now = mask[:, -1]
        # rank of each slot by last-frame distance; slots absent in the last frame rank after everyone present
        rank = distance[:, -1].masked_fill(~now, float("inf")).argsort(dim=1, stable=True).argsort(dim=1)
        group = rank // self.group_size  # (b, h)
        member = mask & now.unsqueeze(1)  # (b, n, h)
        allowed = (group.unsqueeze(2) == group.unsqueeze(1)).unsqueeze(1) & member.unsqueeze(3) & member.unsqueeze(2)
        blocked = ~(allowed | torch.eye(h, dtype=torch.bool, device=embedded.device))  # self kept: no all-masked row
        blocked = blocked.reshape(b * n, h, h).repeat_interleave(self.num_heads, dim=0)
        spatial = self.spatial_encoder(embedded.reshape(b * n, h, d), attn_mask=blocked).view(b, n, h, d)
        assign = F.one_hot(group, -(-h // self.group_size)).bool().unsqueeze(1) & member.unsqueeze(-1)  # (b, n, h, G)
        assign = assign.to(spatial.dtype)
        count = assign.sum(dim=2)  # (b, n, G)
        tokens = assign.transpose(2, 3) @ spatial / count.clamp(min=1).unsqueeze(-1)  # (b, n, G, d)
        qw, qb, kw = self.group
        query = F.linear(robot, qw, qb)
        logits = (F.linear(tokens, kw) @ query.unsqueeze(-1)).squeeze(-1) / math.sqrt(d)
        valid = count > 0
        # empty frames get finite logits so softmax stays NaN-free; their weights are then zeroed
        logits = torch.where(valid.any(dim=-1, keepdim=True), logits.masked_fill(~valid, float("-inf")), 0.)
        pooled = ((torch.softmax(logits, dim=-1) * valid).unsqueeze(-1) * tokens).sum(dim=2)  # (b, n, d)
        causal = torch.triu(torch.ones((n, n), device=embedded.device), diagonal=1).bool()
        temporal = self.temporal_encoder(self.positional_encoding(pooled), attn_mask=causal)[:, -1, :]
        return self.output_layer(torch.cat([temporal, robot[:, -1]], dim=-1))


class TimeFirstEncoder(SpatialTemporalEncoder):
    """Order ts: the temporal block runs over each person's own n_past tokens, then spatial attention over
    the people of the last frame and masked mean pooling. Same modules, shapes and parameters as the mother."""
    order = "ts"

    def forward_fixed_human(self, obs):
        obs = self._reshape_obs_fixed_human(obs)
        return self.time_then_space(self.embedding(obs), None, obs[:, -1, 0, -self.polar_robot_state_dims :], obs[:, -1, :, :5])

    def forward_varying_humans(self, obs):
        raise NotImplementedError("Use varying.encode_varying for masked observations")

    def time_then_space(self, embedded, mask, robot, current=None):
        """embedded (b, n, h, d); mask (b, n, h) bool, None = everyone valid; robot (b, 5) last-frame polar state.

        A slot's frames where it is empty are no keys for later frames (each frame still attends to itself, so
        no attention row is fully masked); only people present in the last frame enter the spatial block, and a
        last frame with nobody pools to 0. Slots are treated as the same person across frames.
        """
        b, n, h, d = embedded.shape
        # contiguous: the upstream block calls .view on its input, and with b == 1 the reshape is a strided view
        tokens = self.positional_encoding(embedded.transpose(1, 2).reshape(b * h, n, d).contiguous())
        causal = torch.triu(torch.ones((n, n), device=embedded.device), diagonal=1).bool()
        if mask is None:
            last = self.temporal_encoder(tokens, attn_mask=causal)[:, -1, :].reshape(b, h, d).contiguous()
            pooled = self.space_pool(last, None, current)
        else:
            valid = mask.transpose(1, 2).reshape(b * h, n)
            blocked = (causal | ~valid.unsqueeze(1)) & ~torch.eye(n, dtype=torch.bool, device=embedded.device)
            blocked = blocked.repeat_interleave(self.num_heads, dim=0)  # (b*h*heads, n, n) as MultiheadAttention wants
            last = self.temporal_encoder(tokens, attn_mask=blocked)[:, -1, :].view(b, h, d)
            now = mask[:, -1, :]
            rows = now.any(dim=1)
            pooled = last.new_zeros((b, d))
            if rows.any():
                pooled[rows] = self.space_pool(last[rows], now[rows], None if current is None else current[rows])
        return self.output_layer(torch.cat([pooled, robot], dim=-1))

    def space_pool(self, last, now, current):
        spatial = self.spatial_encoder(last, key_padding_mask=None if now is None else ~now)
        return self.pool_people(spatial, now)

    def pool_people(self, spatial, now):
        """Mean over the people valid in the last frame (now None = everyone)."""
        if now is None:
            return spatial.mean(dim=1)
        return (spatial * now.unsqueeze(-1)).sum(dim=1) / now.sum(dim=1, keepdim=True)


class TimeFirstMaxEncoder(TimeFirstEncoder):
    """Arm tsmax: ts with the per-channel max over the people in place of the mean, exactly as the max arm pools
    (torch max when everyone is valid, masked_max otherwise). Masked people never enter the max; a last frame with
    nobody pools to 0, as in ts and max. Same modules and parameters as ts."""
    pooling = "max"

    def pool_people(self, spatial, now):
        return spatial.max(dim=1).values if now is None else masked_max(spatial, now)


class TimeFirstSignedMaxEncoder(TimeFirstEncoder):
    """Arm tssmax: ts with the smax arm's signed max over the people in place of the mean (the per-channel value of
    the person with the largest |value|, sign kept). Masked people never enter; a last frame with nobody pools to 0."""
    pooling = "smax"

    def pool_people(self, spatial, now):
        return signed_max(spatial, torch.ones(spatial.shape[:2], dtype=torch.bool, device=spatial.device)
                          if now is None else now)


class BearingEncoder(TimeFirstMaxEncoder):
    def __init__(self, observation_space, **kwargs):
        super().__init__(observation_space, **kwargs)
        self.bearing = nn.Parameter(torch.zeros(self.embedding.out_features, 3))

    def space_pool(self, last, now, current):
        spatial = self.spatial_encoder(last, key_padding_mask=None if now is None else ~now)
        _, theta, speed, heading, _ = current.unbind(-1)
        q = -speed * (heading - theta).cos()
        bias = F.linear(torch.stack((q, q * theta.cos(), q * theta.sin()), -1), self.bearing)
        return self.pool_people(spatial + bias, now)


class GapEncoder(TimeFirstMaxEncoder):
    def __init__(self, observation_space, **kwargs):
        super().__init__(observation_space, **kwargs)
        self.gap = nn.Parameter(torch.zeros(self.num_heads, 2))

    def gap_bias(self, current, now):
        # Each polar radius already includes the robot radius.
        r, theta, speed, heading, radius = current.unbind(-1)
        pos = torch.stack((r * theta.cos(), r * theta.sin()), -1)
        vel = torch.stack((speed * heading.cos(), speed * heading.sin()), -1)
        dp = pos.unsqueeze(2) - pos.unsqueeze(1)
        dv = vel.unsqueeze(2) - vel.unsqueeze(1)
        dist = dp.norm(dim=-1)
        width = dist - radius.unsqueeze(2) - radius.unsqueeze(1)
        rate = (dp * dv).sum(-1) / dist.masked_fill(dist == 0, 1.)
        bias = F.linear(torch.stack((width, rate), -1).tanh(), self.gap).permute(0, 3, 1, 2)
        bias = bias.masked_fill(torch.eye(r.size(1), device=r.device, dtype=torch.bool), 0.)
        if now is not None:
            bias = bias.masked_fill(~now[:, None, None, :], float("-inf"))
        return bias.flatten(0, 1)

    def space_pool(self, last, now, current):
        spatial = self.spatial_encoder(last, attn_mask=self.gap_bias(current, now))
        return self.pool_people(spatial, now)


class EgoEncoder(SpatialTemporalEncoder):
    """Representation ego: same modules, pooling and order as the mother; only the token re-expresses the frame
    in the robot's own frame. Human velocity becomes velocity relative to the robot, v_h - v (cos th, sin th), so
    token entries 2/3 are its speed and its direction relative to the heading; robot entry 4 (world heading
    wrap(th)) becomes the heading in the robot frame, i.e. 0. Distances, theta_g, theta_h, v, w and radii are
    already ego and unchanged. Every token is then invariant to rotating and translating the whole scene."""
    repr = "ego"

    @staticmethod
    def transform_to_polar(robot_state, human_state):
        th, v = robot_state[..., 2:3], robot_state[..., 3:4]
        own = torch.stack([v * torch.cos(th), v * torch.sin(th)], dim=-1)  # (..., 1, 2), broadcast over people
        relative = torch.cat([human_state[..., :2], human_state[..., 2:4] - own, human_state[..., 4:]], dim=-1)
        robot, humans = SpatialTemporalEncoder.transform_to_polar(robot_state, relative)
        return torch.cat([robot[..., :4], torch.zeros_like(robot[..., 4:])], dim=-1), humans

    def forward_varying_humans(self, obs):
        raise NotImplementedError("Use varying.encode_varying for masked observations")


class EncoderPolicy(KinematicRLPolicy):
    encoder_class = None

    def __init__(self, *args, **kwargs):
        configs = self.configure(kwargs.pop("policy_config"))
        ActorCriticPolicy.__init__(self, *args, **kwargs, features_extractor_class=self.encoder_class,
                                   features_extractor_kwargs=configs)


class SignedMaxPolicy(EncoderPolicy):
    encoder_class = SignedMaxEncoder


class LSEPolicy(EncoderPolicy):
    encoder_class = LSEEncoder


class RobotQueryPolicy(EncoderPolicy):
    encoder_class = RobotQueryEncoder


class SparseGatedMaxPolicy(EncoderPolicy):
    encoder_class = SparseGatedMaxEncoder


class GroupLocalPolicy(EncoderPolicy):
    encoder_class = GroupLocalEncoder


class TimeFirstPolicy(EncoderPolicy):
    encoder_class = TimeFirstEncoder


class TimeFirstMaxPolicy(EncoderPolicy):
    encoder_class = TimeFirstMaxEncoder


class TimeFirstSignedMaxPolicy(EncoderPolicy):
    encoder_class = TimeFirstSignedMaxEncoder


class BearingPolicy(EncoderPolicy):
    encoder_class = BearingEncoder


class GapPolicy(EncoderPolicy):
    encoder_class = GapEncoder


class EgoPolicy(EncoderPolicy):
    encoder_class = EgoEncoder


POLICIES = {"mean": KinematicRLPolicy, "max": MaxPoolPolicy, "smax": SignedMaxPolicy, "lse": LSEPolicy,
            "pma": RobotQueryPolicy, "sgmax": SparseGatedMaxPolicy, "group": GroupLocalPolicy}
ARMS = {**POLICIES, "ts": TimeFirstPolicy, "tsmax": TimeFirstMaxPolicy, "tssmax": TimeFirstSignedMaxPolicy, "ego": EgoPolicy}


TS_ARMS = {"mean": "ts", "max": "tsmax", "smax": "tssmax"}


def pooling_of(encoder):
    return getattr(encoder, "pooling", "mean")


def order_of(encoder):
    return getattr(encoder, "order", "st")


def repr_of(encoder):
    return getattr(encoder, "repr", "world")


def arm_of(encoder):
    if repr_of(encoder) == "ego":
        return "ego"
    if order_of(encoder) == "ts":
        return TS_ARMS[pooling_of(encoder)]
    return pooling_of(encoder)


def arm_name(pooling, order="st", repr="world"):
    if order == "ts" and pooling not in TS_ARMS:
        raise ValueError("--order ts takes mean (arm ts), max (arm tsmax) or smax (arm tssmax) pooling")
    if repr == "ego":
        if (pooling, order) != ("mean", "st"):
            raise ValueError("--repr ego keeps mean pooling and order st")
        return "ego"
    if order == "ts":
        return TS_ARMS[pooling]
    return pooling


def use_pooling(name, order="st", repr="world", future="none", architecture=None):
    """Make the native KinematicRL.setup_training build the policy class for this pooling/order/repr."""
    arm = arm_name(name, order, repr)
    if architecture:
        if arm != "tsmax" or future != "none":
            raise ValueError("H8 requires tsmax without future tokens")
        policy = {"bearing": BearingPolicy, "gap": GapPolicy}[architecture]
    elif future != "none":
        if arm != "tsmax" or future not in ("cv", "learn"):
            raise ValueError("Future tokens require tsmax and future=cv or learn")
        from .future import FutureCVPolicy, FutureLearnPolicy
        policy = {"cv": FutureCVPolicy, "learn": FutureLearnPolicy}[future]
    else:
        policy = ARMS[arm]
    importlib.import_module("crowd_nav.algorithms.kinematicrl.kinematicRL").KinematicRLPolicy = policy


# Competitors share the existing IL/PPO entry without changing existing policy branches.
from .opponents import SARLPolicy, DSRNNPolicy, PSSPolicy
POLICIES.update(sarl=SARLPolicy, dsrnn=DSRNNPolicy, pss=PSSPolicy)
ARMS.update(sarl=SARLPolicy, dsrnn=DSRNNPolicy, pss=PSSPolicy)
