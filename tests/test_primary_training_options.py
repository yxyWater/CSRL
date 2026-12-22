from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "code" / "train_primary_ddp.py").read_text()


def test_augmented_training_options_are_exposed_and_eval_is_untouched():
    ast.parse(SOURCE)
    compact = "".join(SOURCE.split())
    assert 'p.add_argument("--augment",action="store_true")' in compact
    assert 'p.add_argument("--aux_loss_weight",type=float,default=0.0)' in compact
    assert "ifargs.augment:" in compact
    assert 'ifargs.aux_loss_weight>0andargs.variant=="relation":' in compact
    evaluate_body = SOURCE[SOURCE.index("def evaluate("):SOURCE.index("def build_parser()")]
    assert "episodic_augment" not in evaluate_body
