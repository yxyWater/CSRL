import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "code"))
from main_method import (
    AdaptiveRelationHead,
    DualRelationClassifier,
    MainMethod,
    ConstrainedBCAA,
    SpatialSRM,
    selective_correction,
)


def test_constrained_bcaa_identity_and_constraints():
    torch.manual_seed(4)
    dense = torch.randn(2, 3, 4, 7)
    anchor = torch.randn_like(dense)
    assert torch.equal(ConstrainedBCAA(0.0)(dense, anchor), dense)
    got = ConstrainedBCAA(0.15)(dense, anchor)
    torch.testing.assert_close(got.sum(-1), dense.sum(-1), atol=2e-5, rtol=2e-5)
    assert torch.equal(got.argmax(-1), dense.argmax(-1))
    assert torch.isfinite(got).all()


def test_spatial_srm_is_exact_identity_at_initialization_and_has_gradients():
    relation = torch.randn(2, 3, 5, 14, requires_grad=True)
    model = SpatialSRM(local_width=4, attention_hidden=4, topk=3)
    got = model(relation)
    expected = AdaptiveRelationHead.baseline(relation)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    got.sum().backward()
    assert relation.grad is not None and torch.isfinite(relation.grad).all()
    assert any(p.grad is not None for p in model.parameters())


class IdentityRelationClassifier(DualRelationClassifier):
    def __init__(self, method="relation", bcaa_lambda=0.0):
        torch.nn.Module.__init__(self)
        self.stem = torch.nn.Identity()
        self.layer3 = torch.nn.Identity()
        self.layer4 = torch.nn.Identity()
        self.method = method
        self.grid_sizes = (1, 2)
        self.dense_weight = 0.9
        self.bcaa = ConstrainedBCAA(bcaa_lambda)
        self.srm = SpatialSRM(local_width=4, attention_hidden=4, topk=3)
        self.scale = torch.nn.Parameter(torch.tensor(10.0))
        self.last_components = {}


def test_baseline_is_exact_global_prototype_cosine():
    torch.manual_seed(5)
    model = IdentityRelationClassifier(method="baseline")
    support = torch.randn(6, 3, 7, 7)
    query = torch.randn(4, 3, 7, 7)
    got = model(support, query, 3, 2)
    fs = F.adaptive_avg_pool2d(support, 1).flatten(1)
    fq = F.adaptive_avg_pool2d(query, 1).flatten(1)
    proto = fs.view(3, 2, 3).mean(1)
    expected = F.normalize(fq, dim=1) @ F.normalize(proto, dim=1).t() * model.scale
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_primary_zero_bcaa_and_identity_srm_matches_fixed_dual_formula():
    torch.manual_seed(6)
    model = IdentityRelationClassifier(method="relation", bcaa_lambda=0.0)
    support = torch.randn(6, 3, 7, 7)
    query = torch.randn(5, 3, 7, 7)
    got = model(support, query, 3, 2)
    parts = model.last_components
    expected = (0.9 * parts["raw_dense"] + 0.1 * parts["global"]) * model.scale
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_correction_only_changes_low_margin_predictions():
    main = torch.tensor([[.49, .46, .05], [.90, .06, .04]])
    auxiliary = torch.tensor([[.17, .78, .05], [.17, .78, .05]])
    corrected = selective_correction(main, auxiliary, .60, .50)
    assert corrected.argmax(-1).tolist() == [1, 0]
    torch.testing.assert_close(corrected[1], main[1], rtol=0, atol=0)


def test_unified_trainer_cli_exposes_chapter_ablation_and_test_guard():
    import subprocess
    script = ROOT / "code" / "train_primary_ddp.py"
    result = subprocess.run([sys.executable, str(script), "--help"],
                            text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    for flag in ("--variant", "--bcaa_lambda", "--dense_weight", "--run_test", "--fixed_episodes"):
        assert flag in result.stdout
    text = script.read_text(encoding="utf-8")
    compact = "".join(text.split())
    assert 'backend="hccl"' in compact
    assert "dist.all_reduce" in text and "test_bank =" in text


@pytest.mark.parametrize("shot", (3, 5))
def test_scores_five_views_and_preserves_primary_scores(shot):
    torch.manual_seed(8)
    model = MainMethod(
        primary=IdentityRelationClassifier(),
        dn4_aux=IdentityRelationClassifier(),
        proto_aux=IdentityRelationClassifier(method="baseline"),
    )
    support_images = torch.randn(3 * shot, 3, 7, 7)
    query_images = torch.randn(5, 3, 7, 7)
    images = torch.cat((support_images, query_images))
    support = torch.arange(len(support_images))
    query = torch.arange(len(support_images), len(images))
    features = model.encode(images)
    invariant_pools = features.orientation_invariant_pools(images)
    logits = features.auxiliary_scores(support, query, 3, shot, invariant_pools)
    assert logits.shape == (len(query), 5, 3)
    assert torch.isfinite(logits).all()
    direct = model.primary(support_images, query_images, 3, shot)
    torch.testing.assert_close(features.primary_scores(support, query, 3, shot), direct)


def test_episode_batch_norm_is_opt_in_and_removes_running_buffers():
    model = DualRelationClassifier(pretrained=False, method="relation")
    assert model.episode_batch_norm is False
    returned = model.enable_episode_batch_norm()
    assert returned is model and model.episode_batch_norm is True
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert bns
    assert all(not m.track_running_stats for m in bns)
    assert all(m.running_mean is None and m.running_var is None for m in bns)
