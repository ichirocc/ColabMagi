import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('nemo')


SHAPES = {'ja': dict(d_model=1024, subsampling='dw_striding', subsampling_factor=8, subsampling_conv_channels=256, conv_kernel_size=9),
          'ne': dict(d_model=512, subsampling='striding', subsampling_factor=4, subsampling_conv_channels=512, conv_kernel_size=31)}


@pytest.fixture(scope='module', params=sorted(SHAPES))
def parts(request):
    from nemo.collections.asr.modules import ConformerEncoder
    torch.manual_seed(1)
    enc = ConformerEncoder(feat_in=80, n_layers=2, **SHAPES[request.param], self_attention_model='rel_pos', n_heads=8, pos_emb_max_len=100).eval()
    clips = []
    for n in (37, 100, 160):      # 短い声、半端な長さ、いっぱいの長さ
        x, m = torch.zeros(1, 160, 80), torch.zeros(1, 160)
        x[0, :n], m[0, :n] = torch.randn(n, 80), 1
        clips.append((x, m, n))
    return enc, clips


@torch.no_grad()
def test_same_as_nemo_with_and_without_scaling(parts):
    from asr import litert_encoder as le
    enc, clips = parts
    down = le.scan(le.Encoder(enc, 160).eval(), [c[:2] for c in clips])
    for d in (None, down, [[16.0] * 5] * 2):
        new = le.Encoder(enc, 160, d).eval()
        for x, m, n in clips:
            y, k = enc(audio_signal=x[:, :n].transpose(1, 2), length=torch.tensor([n]))
            f = enc.subsampling_factor
            assert int(k) == (n + f - 1) // f
            assert torch.allclose(new(x, m)[:, :int(k)], y.transpose(1, 2), atol=2e-4)


@torch.no_grad()
def test_16bit_norm_does_not_overflow():
    from asr import litert_encoder as le
    ln, x = torch.nn.LayerNorm(1024), 600 * torch.randn(1, 4, 1024)
    want = ln(x)
    assert torch.allclose(le.Norm(ln, 64.0).half()(x.half()).float(), want, atol=2e-2)
    ln.float()
    assert not torch.allclose(le.Norm(ln, 1.0).half()(x.half()).float(), want, atol=.5)
