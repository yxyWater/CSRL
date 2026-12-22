"""Dual-relation matching, auxiliary evidence, and selective correction for the main method."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ConstrainedBCAA(nn.Module):
    """Bias cosine-angle adjustment with the paper's response constraints.

    Each last-dimension dense-relation row is spherically rotated toward the deeper
    backbone relation.  The dense row norm is retained.  Optional projection then
    preserves both its sum and its original argmax position, so the global anchor
    cannot erase the strongest fine-grained evidence.
    """

    def __init__(self, lam: float = 0.01, preserve_sum: bool = True,
                 preserve_peak: bool = True, eps: float = 1e-7):
        super().__init__()
        if not 0.0 <= lam <= 1.0:
            raise ValueError("bcaa_lambda must be in [0, 1]")
        self.lam = float(lam)
        self.preserve_sum = bool(preserve_sum)
        self.preserve_peak = bool(preserve_peak)
        self.eps = float(eps)

    def forward(self, dense: torch.Tensor, anchor: torch.Tensor) -> torch.Tensor:
        if dense.shape != anchor.shape:
            raise ValueError("dense and anchor relation shapes must match")
        if dense.ndim < 2:
            raise ValueError("relation must have a support-token dimension")
        if self.lam == 0.0:
            return dense

        dense_norm = dense.norm(dim=-1, keepdim=True)
        anchor_norm = anchor.norm(dim=-1, keepdim=True)
        valid = (dense_norm > self.eps) & (anchor_norm > self.eps)
        v = dense / dense_norm.clamp_min(self.eps)
        u = anchor / anchor_norm.clamp_min(self.eps)
        dot = (v * u).sum(-1, keepdim=True).clamp(-1.0 + self.eps, 1.0 - self.eps)
        theta = torch.acos(dot)
        sin_theta = torch.sin(theta)
        spherical = (torch.sin((1.0 - self.lam) * theta) * v +
                     torch.sin(self.lam * theta) * u) / sin_theta.clamp_min(self.eps)
        # Parallel/antiparallel rows do not have a numerically unique shortest arc.
        direction = torch.where(sin_theta.abs() > 1e-5, spherical, v)
        corrected = direction * dense_norm

        if self.preserve_sum:
            corrected = corrected + (dense.sum(-1, keepdim=True) -
                                     corrected.sum(-1, keepdim=True)) / corrected.size(-1)

        if self.preserve_peak and corrected.size(-1) > 1:
            peak_index = dense.argmax(dim=-1, keepdim=True)
            one_hot = torch.zeros_like(corrected).scatter(-1, peak_index, 1.0)
            peak_value = corrected.gather(-1, peak_index)
            other_max = corrected.masked_fill(one_hot.bool(), -torch.inf).amax(-1, keepdim=True)
            required = (other_max - peak_value + self.eps).clamp_min(0.0)
            # Increase the original peak and remove the same mass uniformly elsewhere.
            corrected = (corrected + one_hot * required -
                         (1.0 - one_hot) * required / (corrected.size(-1) - 1))

        return torch.where(valid, corrected, dense)


class LocalRelationEnhancer(nn.Module):
    """Local 2-D relation enhancement, identity initialized by a residual scale."""

    def __init__(self, width: int = 8):
        super().__init__()
        if width < 1:
            raise ValueError("local_width must be positive")
        self.net = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1, bias=False),
            nn.GroupNorm(1, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.GELU(),
            nn.Conv2d(width, 1, 1, bias=False),
        )
        self.residual_scale = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, relation: torch.Tensor) -> torch.Tensor:
        if relation.ndim != 4:
            raise ValueError("relation must be [query, class, query_token, support_token]")
        q, n, lq, ls = relation.shape
        image = relation.reshape(q * n, 1, lq, ls)
        update = self.net(image)
        return (image + self.residual_scale * update).reshape(q, n, lq, ls)


class BidirectionalRelationRecalibration(nn.Module):
    """Query/support row-column attention with residual ``X * (1+Aq) * (1+As)``."""

    def __init__(self, hidden: int = 8, limit: float = 0.25):
        super().__init__()
        if hidden < 1 or not 0.0 <= limit <= 1.0:
            raise ValueError("invalid attention configuration")
        self.query_mlp = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.support_mlp = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.limit = float(limit)
        for mlp in (self.query_mlp, self.support_mlp):
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)

    def forward(self, relation: torch.Tensor, return_attention: bool = False):
        q_desc = torch.stack((relation.mean(-1), relation.amax(-1)), dim=-1)
        s_desc = torch.stack((relation.mean(-2), relation.amax(-2)), dim=-1)
        aq = self.limit * torch.tanh(self.query_mlp(q_desc))
        ass = self.limit * torch.tanh(self.support_mlp(s_desc)).squeeze(-1).unsqueeze(-2)
        refined = relation * (1.0 + aq) * (1.0 + ass)
        return (refined, aq, ass) if return_attention else refined


class AdaptiveRelationHead(nn.Module):
    """Adaptive metric head retaining the exact DN4 max-mean score at initialization."""

    def __init__(self, topk: int = 5, temperature: float = 0.1):
        super().__init__()
        if topk < 1 or temperature <= 0:
            raise ValueError("invalid aggregation configuration")
        self.topk = int(topk)
        self.temperature = float(temperature)
        self.mix_logits = nn.Parameter(torch.zeros(3))
        self.output_scale = nn.Parameter(torch.zeros(()))
        self.conv_head = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1, bias=False), nn.GroupNorm(1, 8), nn.GELU(),
            nn.Conv2d(8, 8, 3, stride=2, padding=1, bias=False), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 1),
        )
        nn.init.zeros_(self.conv_head[-1].weight)
        nn.init.zeros_(self.conv_head[-1].bias)

    @staticmethod
    def baseline(relation: torch.Tensor) -> torch.Tensor:
        return relation.max(-1).values.mean(-1)

    def forward(self, relation: torch.Tensor) -> torch.Tensor:
        baseline = self.baseline(relation)
        k = min(self.topk, relation.size(-1))
        topk_score = relation.topk(k, dim=-1).values.mean(dim=(-1, -2))
        mean_score = relation.mean(dim=(-1, -2))
        weights = F.softmax(relation / self.temperature, dim=-1)
        soft_score = (weights * relation).sum(-1).mean(-1)
        alternatives = torch.stack((topk_score, mean_score, soft_score), dim=-1)
        residual_stats = (torch.tanh(self.mix_logits) *
                          (alternatives - baseline.unsqueeze(-1))).mean(-1)
        q, n, lq, ls = relation.shape
        conv_score = self.conv_head(relation.reshape(q * n, 1, lq, ls)).reshape(q, n)
        return baseline + residual_stats + torch.tanh(self.output_scale) * conv_score


class SpatialSRM(nn.Module):
    """Paper-inspired spatial SRM: local enhancement, bidirectional recalibration, CNN head."""

    def __init__(self, local_width: int = 8, attention_hidden: int = 8,
                 attention_limit: float = 0.25, topk: int = 5,
                 temperature: float = 0.1):
        super().__init__()
        self.local = LocalRelationEnhancer(local_width)
        self.recalibration = BidirectionalRelationRecalibration(
            attention_hidden, attention_limit)
        self.head = AdaptiveRelationHead(topk, temperature)

    def forward(self, relation: torch.Tensor) -> torch.Tensor:
        return self.head(self.recalibration(self.local(relation)))


class DualRelationClassifier(nn.Module):
    """Global prototype baseline and dual-relation classifier."""

    def __init__(self, arch: str = "resnet18", pretrained: bool = True,
                 method: str = "relation", grid_sizes: Iterable[int] = (1, 2, 3),
                 dense_weight: float = 0.9, bcaa_lambda: float = 0.01,
                 local_width: int = 8, attention_hidden: int = 8,
                 attention_limit: float = 0.25, agg_topk: int = 5,
                 agg_temperature: float = 0.1):
        super().__init__()
        if method not in {"baseline", "relation"}:
            raise ValueError("method must be baseline or relation")
        if not 0.0 <= dense_weight <= 1.0:
            raise ValueError("dense_weight must be in [0,1]")
        if arch == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet18(weights=weights)
        elif arch == "resnet34":
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            net = models.resnet34(weights=weights)
        else:
            raise ValueError(f"unsupported arch: {arch}")
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                  net.layer1, net.layer2)
        self.layer3, self.layer4 = net.layer3, net.layer4
        self.method = method
        self.grid_sizes = tuple(int(g) for g in grid_sizes)
        self.dense_weight = float(dense_weight)
        self.bcaa = ConstrainedBCAA(bcaa_lambda)
        self.srm = SpatialSRM(local_width, attention_hidden, attention_limit,
                              agg_topk, agg_temperature)
        self.scale = nn.Parameter(torch.tensor(10.0))
        self.last_components: Dict[str, torch.Tensor] = {}
        self.episode_batch_norm = False

    def encode_maps(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dense = self.layer3(self.stem(x))
        return dense, self.layer4(dense)

    def enable_episode_batch_norm(self) -> "DualRelationClassifier":
        """Use support+query episode statistics instead of source-domain BN buffers.

        This is a transductive, label-free domain adaptation switch.  It must be enabled
        after loading a checkpoint because running-stat buffers are intentionally removed.
        """
        self.episode_batch_norm = True
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.track_running_stats = False
                module.running_mean = None
                module.running_var = None
                module.num_batches_tracked = None
        return self

    def pyramid_tokens(self, fmap: torch.Tensor) -> torch.Tensor:
        return torch.cat([F.adaptive_avg_pool2d(fmap, (g, g)).flatten(2).transpose(1, 2)
                          for g in self.grid_sizes], dim=1)

    @staticmethod
    def spatial_relation(query_tokens: torch.Tensor, support_tokens: torch.Tensor,
                         n_way: int, k_shot: int) -> torch.Tensor:
        q = F.normalize(query_tokens, dim=-1)
        s = F.normalize(support_tokens, dim=-1)
        local_count, channels = s.shape[1:]
        class_tokens = s.reshape(n_way, k_shot * local_count, channels)
        return torch.einsum("qlc,nmc->qnlm", q, class_tokens)

    def component_scores(self, support: torch.Tensor, query: torch.Tensor,
                         n_way: int, k_shot: int) -> Dict[str, torch.Tensor]:
        if support.size(0) != n_way * k_shot:
            raise ValueError("support count must equal n_way * k_shot")
        if getattr(self, "episode_batch_norm", False):
            all_dense, all_global = self.encode_maps(torch.cat((support, query), dim=0))
            split = support.size(0)
            fs_dense, fq_dense = all_dense[:split], all_dense[split:]
            fs_global, fq_global = all_global[:split], all_global[split:]
        else:
            fs_dense, fs_global = self.encode_maps(support)
            fq_dense, fq_global = self.encode_maps(query)
        return self.components_from_maps((fs_dense, fs_global), (fq_dense, fq_global), n_way, k_shot)

    def components_from_maps(self, support_maps, query_maps, n_way, k_shot):
        fs_dense, fs_global = support_maps
        fq_dense, fq_global = query_maps
        fs = F.adaptive_avg_pool2d(fs_global, 1).flatten(1)
        fq = F.adaptive_avg_pool2d(fq_global, 1).flatten(1)
        proto = fs.reshape(n_way, k_shot, fs.size(1)).mean(1)
        global_score = F.normalize(fq, dim=1) @ F.normalize(proto, dim=1).t()
        dense_support = self.pyramid_tokens(fs_dense)
        dense_query = self.pyramid_tokens(fq_dense)
        dense_relation = self.spatial_relation(dense_query, dense_support, n_way, k_shot)
        raw_dense_score = AdaptiveRelationHead.baseline(dense_relation)
        anchor_relation = self.spatial_relation(
            self.pyramid_tokens(fq_global), self.pyramid_tokens(fs_global), n_way, k_shot)
        return {
            "global": global_score,
            "raw_dense": raw_dense_score,
            "dense_relation": dense_relation,
            "anchor_relation": anchor_relation,
            "dense_support_tokens": dense_support,
            "dense_query_tokens": dense_query,
        }

    def forward(self, support: torch.Tensor, query: torch.Tensor,
                n_way: int, k_shot: int) -> torch.Tensor:
        parts = self.component_scores(support, query, n_way, k_shot)
        return self.score_components(parts)

    def score_maps(self, support_maps, query_maps, n_way, k_shot):
        return self.score_components(self.components_from_maps(support_maps, query_maps, n_way, k_shot))

    def score_components(self, parts):
        if self.method == "baseline":
            score = parts["global"]
        else:
            relation = self.bcaa(parts["dense_relation"], parts["anchor_relation"])
            refined_dense = self.srm(relation)
            parts["refined_dense"] = refined_dense
            score = self.dense_weight * refined_dense + (1.0 - self.dense_weight) * parts["global"]
        self.last_components = parts
        return score * self.scale


@dataclass(frozen=True)
class ImageFeatures:
    pooled: torch.Tensor
    local: torch.Tensor
    anchor: torch.Tensor | None = None

    def take(self, index):
        anchor = None if self.anchor is None else self.anchor[index]
        return ImageFeatures(self.pooled[index], self.local[index], anchor)


@torch.no_grad()
def encode_images(branch, images, include_anchor=False):
    dense, global_map = branch.encode_maps(images)
    return ImageFeatures(
        F.adaptive_avg_pool2d(global_map, 1).flatten(1),
        branch.pyramid_tokens(dense),
        branch.pyramid_tokens(global_map) if include_anchor else None,
    )


def prototype_scores(support, query, ways, shot):
    proto = support.reshape(ways, shot, -1).mean(dim=1)
    return F.normalize(query, dim=1) @ F.normalize(proto, dim=1).T


def dense_scores(relation):
    return relation.max(dim=-1).values.mean(dim=-1)


def ridge_reconstruction(query, support, ways, shot, ridge=1.0):
    """Compute negative reconstruction MSE with a ridge fit per support class."""
    q = F.normalize(query, dim=-1)
    s = F.normalize(support, dim=-1).reshape(ways, shot * support.shape[-2], q.shape[-1])
    gram = s @ s.transpose(-1, -2)
    identity = torch.eye(gram.shape[-1], device=gram.device, dtype=gram.dtype)
    rhs = s @ q.reshape(-1, q.shape[-1]).T
    weights = torch.linalg.solve_ex(gram + ridge * identity, rhs).result
    distance = q.square().sum(-1).reshape(1, -1)
    distance = distance - (rhs * weights).sum(dim=1) - ridge * weights.square().sum(dim=1)
    return -distance.reshape(ways, q.shape[0], q.shape[1]).mean(dim=-1).T


def support_ridge_classifier(dense_support, proto_support, dense_query, proto_query,
                             ways, shot, ridge=0.5):
    """Fit a class-discriminative head on two frozen encoders using Support alone."""
    def combine(dense, proto):
        return torch.cat((F.normalize(dense, dim=-1), F.normalize(proto, dim=-1)), dim=-1)

    s, q = combine(dense_support, proto_support), combine(dense_query, proto_query)
    center = s.mean(dim=0)
    s, q = s - center, q - center
    gram = s @ s.T
    identity = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    labels = torch.arange(ways, device=gram.device).repeat_interleave(shot)
    targets = F.one_hot(labels, ways).to(gram.dtype)
    targets = targets - targets.mean(dim=0)
    weights = torch.linalg.solve_ex(gram + ridge * identity, targets).result
    return (q @ s.T) @ weights


@dataclass(frozen=True)
class MainMethod:
    """The primary classifier and two encoders used to generate auxiliary evidence."""

    primary: DualRelationClassifier
    dn4_aux: DualRelationClassifier
    proto_aux: DualRelationClassifier

    @torch.no_grad()
    def encode(self, images, batch_size=48):
        encoded = []
        for branch, include_anchor in ((self.primary, True),
                                       (self.dn4_aux, False),
                                       (self.proto_aux, False)):
            blocks = [encode_images(branch, part, include_anchor) for part in images.split(batch_size)]
            encoded.append(ImageFeatures(
                torch.cat([b.pooled for b in blocks]),
                torch.cat([b.local for b in blocks]),
                torch.cat([b.anchor for b in blocks]) if include_anchor else None,
            ))
        return EpisodeScorer(self, *encoded)


class EpisodeScorer:
    """Reuse the three encoders' cached features across episodes."""

    def __init__(self, model, main, dense, proto):
        self.model, self.main, self.dense, self.proto = model, main, dense, proto

    def primary_scores(self, support, query, ways, shot):
        s, q = self.main.take(support), self.main.take(query)
        branch = self.model.primary
        relation = branch.spatial_relation(q.local, s.local, ways, shot)
        anchor = branch.spatial_relation(q.anchor, s.anchor, ways, shot)
        refined = branch.srm(branch.bcaa(relation, anchor))
        global_scores = prototype_scores(s.pooled, q.pooled, ways, shot)
        return (branch.dense_weight * refined + (1 - branch.dense_weight) * global_scores) * branch.scale

    @torch.no_grad()
    def orientation_invariant_pools(self, images, batch_size=48):
        pooled = []
        for branch, original in ((self.model.dn4_aux, self.dense), (self.model.proto_aux, self.proto)):
            flipped = []
            for batch in images.split(batch_size):
                _, global_map = branch.encode_maps(batch.flip(-1))
                flipped.append(F.adaptive_avg_pool2d(global_map, 1).flatten(1))
            pooled.append(F.normalize(original.pooled, dim=-1) + F.normalize(torch.cat(flipped), dim=-1))
        return tuple(pooled)

    def auxiliary_scores(self, support, query, ways, shot, invariant_pools):
        d_s, d_q = self.dense.take(support), self.dense.take(query)
        p_s, p_q = self.proto.take(support), self.proto.take(query)
        dense = self.model.dn4_aux
        relation = dense.spatial_relation(d_q.local, d_s.local, ways, shot)
        dn4 = dense_scores(relation) * dense.scale
        ridge = ridge_reconstruction(p_q.local, p_s.local, ways, shot)
        fitted = support_ridge_classifier(d_s.pooled, p_s.pooled, d_q.pooled, p_q.pooled, ways, shot)

        # Require matching evidence from two support images and favor query patches that separate classes.
        per_image = relation.unflatten(-1, (shot, -1)).amax(-1)
        per_class = per_image.topk(2, dim=-1).values.mean(-1)
        best = per_class.topk(2, dim=1).values
        importance = ((best[:, 0] - best[:, 1]) / .12).softmax(-1)
        patch = (per_class * importance[:, None]).sum(-1)

        dense_pool, proto_pool = invariant_pools
        invariant = support_ridge_classifier(dense_pool[support], proto_pool[support],
                                             dense_pool[query], proto_pool[query], ways, shot)
        return torch.stack((dn4, ridge, fitted, patch, invariant), dim=-2)


def calibrate(logits, labels):
    centered = logits - logits.mean(-1, keepdim=True)
    scale = centered.square().mean(dim=(0, 1, 3)).sqrt().clamp_min(1e-5)
    grid = torch.logspace(-1, 1, 29)
    temperatures = []
    for view, base_temp in enumerate(scale):
        view_logits = logits[:, :, view].flatten(0, 1)
        nll = torch.stack([F.cross_entropy(view_logits / (base_temp * g), labels.flatten()) for g in grid])
        temperatures.append(base_temp * grid[nll.argmin()])
    return torch.stack(temperatures)


def fit_priors(probabilities, labels):
    n_views = probabilities.shape[-2]
    target = labels[..., None, None].expand(*labels.shape, n_views, 1)
    true_probs = probabilities.gather(-1, target).squeeze(-1)
    log_weights = torch.zeros(n_views, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_weights], max_iter=30, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        likelihood = (true_probs * log_weights.softmax(dim=0)).sum(-1)
        loss = -likelihood.clamp_min(1e-8).log().mean() + .01 * log_weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    return log_weights.detach().softmax(dim=0)


def fuse_auxiliary(auxiliary_probs, priors):
    weights = priors.log()[:, None].softmax(dim=-2)
    scores = (auxiliary_probs * weights).sum(dim=-2)
    return scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def selective_correction(main_probs, auxiliary_probs, weight, margin_limit):
    """Mix auxiliary probabilities only when the main prediction has a small margin."""
    values = main_probs.topk(2, dim=-1).values
    gate = (values[..., 0] - values[..., 1]) < margin_limit
    return main_probs + gate.unsqueeze(-1) * weight * (auxiliary_probs - main_probs)


def fit_correction(logits, labels):
    temperatures = calibrate(logits, labels)
    probabilities = (logits / temperatures[:, None]).softmax(-1)
    priors = fit_priors(probabilities[..., 1:, :], labels)
    main = probabilities[..., 0, :]
    auxiliary = fuse_auxiliary(probabilities[..., 1:, :], priors)
    original = logits[..., 0, :].argmax(-1)

    def score(settings):
        prediction = selective_correction(main, auxiliary, *settings).argmax(-1)
        return int(prediction.eq(labels).sum()), -int(prediction.ne(original).sum())

    grid = product((0., .05, .10, .20, .30, .45, .60), (.10, .25, .50, 1.))
    weight, limit = max(grid, key=score)
    return {"temperatures": temperatures.tolist(), "auxiliary_priors": priors.tolist(),
            "mix_weight": weight, "margin_limit": limit}


def predict(logits, recipe):
    temperatures = logits.new_tensor(recipe["temperatures"])
    probabilities = (logits / temperatures[:, None]).softmax(-1)
    auxiliary = fuse_auxiliary(probabilities[..., 1:, :], logits.new_tensor(recipe["auxiliary_priors"]))
    return selective_correction(probabilities[..., 0, :], auxiliary,
                                recipe["mix_weight"], recipe["margin_limit"]).argmax(-1)


def paired_metrics(base_pred, prediction, labels):
    before = base_pred.eq(labels)
    after = prediction.eq(labels)
    return {
        "n": labels.numel(), "correct": int(after.sum()), "changed": int(prediction.ne(base_pred).sum()),
        "rescued": int((~before & after).sum()), "harmed": int((before & ~after).sum()),
    }
