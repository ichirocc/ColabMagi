"""採点モデル（runner/jax_metricx.py）が PyTorch 版と同じ点になるか・自分の訳から対を作る決まり（runner/tpu_train.py の best_pair）。

本物の重みでの照合は 2026-12-22 に手元で実施: 日・ネ・越の 10 組で、点の差は最大 0.000005（32 ビット）・0.06（16 ビット）。"""
import os
import sys

import pytest

np = pytest.importorskip('numpy')
jax = pytest.importorskip('jax')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, 'runner'), os.path.join(ROOT, 'pipeline')]
import jax.numpy as jnp  # noqa: E402
import jax_metricx as X  # noqa: E402
import tpu_train as T  # noqa: E402


def test_same_score_as_pytorch(tmp_path):
    torch = pytest.importorskip('torch')
    tf = pytest.importorskip('transformers')
    cfg = tf.MT5Config(vocab_size=250112, d_model=32, d_kv=2, d_ff=48, num_layers=3, num_decoder_layers=3, num_heads=16, dropout_rate=0.0,
                       feed_forward_proj='gated-gelu', dense_act_fn='gelu_new', tie_word_embeddings=False, decoder_start_token_id=0)
    torch.manual_seed(3)
    m = tf.MT5ForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight[X.SCORE_ID] = torch.randn(32) * 9
    torch.save(m.state_dict(), tmp_path / 'm.bin')
    p = jax.tree.map(jnp.asarray, X.load(str(tmp_path / 'm.bin'), jnp.float32))
    r = np.random.default_rng(0)
    rows = [[int(x) for x in r.integers(3, 250000, n)] for n in (5, 60, 64, 70, 200, 9)]
    want = [float(m(input_ids=torch.tensor([x]), decoder_input_ids=torch.zeros(1, 1, dtype=torch.long)).logits[0, 0, X.SCORE_ID].clamp(0, 25)) for x in rows]
    got = [None] * len(rows)
    for ix, ids, n in X.batches(rows, 8):
        for j, i in enumerate(ix):
            got[i] = float(X.score(p, ids, n)[j])
    assert np.allclose(got, want, atol=2e-3) and max(want) > 0.5 and len(set(np.round(want, 3))) > 2


def test_pair_from_own_translations():
    good, now, far, broken = ('良い', 80.0, 1.0, False), ('いま', 60.0, 3.0, False), ('遠い', 20.0, 9.0, False), ('反転', 90.0, 0.5, True)
    assert T.best_pair([now, good, far], 'both', 0.1)[:3] == ('良い', 'いま', 'いまの訳')
    assert T.best_pair([good, now, far], 'both', 0.1)[:3] == ('良い', '遠い', '遠い訳')      # いまの訳がいちばん良い
    assert T.best_pair([now, broken, far], 'both', 0.1)[:3] == ('いま', '遠い', '遠い訳')    # 決まりに反する訳は正にしない
    assert T.best_pair([broken, now], 'both', 5) is None and T.best_pair([now], 'both', 0) is None
