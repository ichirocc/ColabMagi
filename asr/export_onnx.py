"""学習した parakeet_ne を、MagiTranslator アプリの Parakeet と同じ形式で書き出す（アプリ側の ParakeetJa.java /
rtranslator-native src/parakeet.rs がそのまま読める形）。

手順は MagiTranslator の tools/parakeet_ja/export_parakeet.py（Parakeet_ja_v3）と同じ:
  encoder.int8.onnx   audio_signal f32[1,80,T] + length i64[1] -> outputs f32[1,1024,T'] + encoded_lengths（NeMo の export）
  decoder.int8.onnx   targets i32[1,1], h_in / c_in f32[L,1,H] -> pred f32[1,1,H], h_out, c_out（LSTM は float のまま）
  joint.int8.onnx     encoder_frame f32[1,1,D], pred f32[1,1,H] -> logits f32[1,1,1,V+1+durations]
  vocab.txt           SentencePiece の piece を 1 行に 1 つ（id = 行番号）。blank = len(vocab)
  mel_fb.bin / window.bin / config.json   アプリが自前で前処理（プリエンファシス・STFT・mel・log・正規化）をするための表
  ctc_w.bin [V+1][D] f32 / ctc_b.bin      CTC ヘッド（Parakeet_ja_v4 と同じ。名前の CTC スポッティング・CTC チェック用）
量子化: encoder は全体、decoder / joint は MatMul だけ（アプリの ONNX インタプリタに DynamicQuantizeLSTM が無いため）。
IndicConformer の encoder だけは、始めの 2 つの畳み込みと、層ごとの短い畳み込みを元の精度のまま残し、行列は行ごとに目盛りを取る。
全部を 8 ビットにすると文字の誤りが 8.1% から 10.1% に増え、この形なら 8.3%（FLEURS 40 本、12-23）。大きさは 9MB 増えるだけ。
opset 17、外部データなし（1 ファイル）。日本語モデル（Parakeet_ja）のファイルには一切触れない。

確認（--verify-*）: アプリと同じ処理を numpy + onnxruntime で再現（MagiTranslator tools/parakeet_ja/reference_decode.py の
Features と split_decode と同じ）し、NeMo の前処理との差と、NeMo の認識結果との一致を測る。

使い方:
  python asr/export_onnx.py --base parakeet_ja.nemo --tok DATA/tokenizer --ckpt store/adopted/model.ckpt --out Parakeet_ne
  python asr/export_onnx.py --base parakeet_ja.nemo --out out_ja --verify-wavs a.wav    # 元の ja をそのまま（手順の確認用）
  python asr/export_onnx.py --base indic_ne.nemo --out out_ic   # 公開のネパール語モデル（asr/indic.py。TDT ではなく RNNT だが、アプリの実行部はそのまま動く）
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

APP_FILES = ['encoder.int8.onnx', 'decoder.int8.onnx', 'joint.int8.onnx', 'vocab.txt', 'mel_fb.bin', 'window.bin',
             'config.json', 'ctc_w.bin', 'ctc_b.bin']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load_model(base: str, tok: str | None, ckpt: str | None, n_train_layers: int, keep_vocab: bool = False, share: float = 1.0):
    """share: 学習した重みの割合。残りは元のモデルの重み（ふだんの会話を守るための混ぜ方）。"""
    import asr_model as am
    if tok or ckpt:  # もとからネパール語のモデルは、トークナイザが要らない（渡された重みを読まずに、元のモデルのまま書き出さないこと）
        model = am.build_model(base, tok, spec_aug_strength=1.0, keep_vocab=keep_vocab)
        if ckpt:
            am.apply_freeze(model, n_train_layers)
            ck = torch.load(ckpt, map_location='cpu', weights_only=False)
            new = am.ckpt_weights(ck)
            if share != 1:
                old = model.state_dict()
                new = {k: old[k] + share * (v.to(old[k].dtype) - old[k]) if v.is_floating_point() else v for k, v in new.items()}
            am.load_trainable(model, new)
    else:
        import nemo.collections.asr as nemo_asr
        model = nemo_asr.models.ASRModel.restore_from(base, map_location='cpu')
    model.eval()
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        raise RuntimeError(f'重みに NaN/inf があるので書き出しません: {bad[:3]}')
    return model


class ConvAsMatMul(torch.nn.Module):
    """2 次元の畳み込み（group 1）を、「切り出して並べる → 行列の積」で書いたもの。出てくる値は同じ。
    アプリの実行部は、2 次元の畳み込みを 8 ビットの整数でしか動かせず、しかも行列の積より遅い。IndicConformer の始めの 2 つは
    8 ビットにすると精度が落ちるので（12-23 に測定）、この形にして元の精度のまま動かす。
    入力の種類が多いとき（2 つ目。512 種類）は、カーネルの 1 マスずつ積を取って足す。全部を並べてからの積では、10 秒の声で
    同じ大きさ（92MB）の写しが 2 つ要る。"""

    def __init__(self, c: torch.nn.Conv2d):
        super().__init__()
        assert c.groups == 1 and tuple(c.dilation) == (1, 1) and c.padding_mode == 'zeros'
        self.kernel_size, self.stride, self.padding = c.kernel_size, c.stride, c.padding  # NeMo がマスクの長さを数えるのに見る
        self.register_buffer('w', c.weight.detach().permute(2, 3, 1, 0).flatten(0, 1).clone())  # [マス, 入力の種類, 出力の種類]
        self.register_buffer('b', c.bias.detach().clone())

    def forward(self, x):
        (kh, kw), (sh, sw), (ph, pw) = self.kernel_size, self.stride, self.padding
        x = torch.nn.functional.pad(x, (pw, pw, ph, ph))
        cut = [x[:, :, i:(i + 1 - kh) or None:sh, j:(j + 1 - kw) or None:sw] for i in range(kh) for j in range(kw)]
        if self.w.shape[1] < 8:
            y = torch.cat(cut, 1).permute(0, 2, 3, 1) @ self.w.flatten(0, 1)
        else:
            y = sum(c.permute(0, 2, 3, 1) @ w for c, w in zip(cut, self.w))
        return (y + self.b).permute(0, 3, 1, 2)


@torch.no_grad()
def export(m, out: str, source: str, keep_fp32: bool = False) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, '_fp32')
    os.makedirs(tmp, exist_ok=True)
    if hasattr(m, 'change_decoding_strategy') and hasattr(m, 'ctc_decoder'):
        m.change_decoding_strategy(decoder_type='rnnt')  # hybrid TDT-CTC: TDT の枝
    try:
        m.set_export_config({'decoder_type': 'rnnt'})
    except Exception as e:
        log('set_export_config:', e)
    m.encoder.export_cache_support = False  # オフライン（ストリーミング用キャッシュの入力なし）

    f = m.preprocessor.featurizer
    cfg = m.cfg
    pre = cfg.preprocessor
    durations = list(cfg.get('model_defaults', {}).get('tdt_durations', [])) or list(cfg.decoding.get('durations', []))
    vocab = [m.tokenizer.ids_to_tokens([i])[0] for i in range(m.tokenizer.vocab_size)]
    with open(os.path.join(out, 'vocab.txt'), 'w', encoding='utf-8') as fo:
        fo.write('\n'.join(vocab) + '\n')
    fb = f.fb.squeeze(0).detach().cpu().numpy().astype(np.float32)  # [80, 257]
    fb.tofile(os.path.join(out, 'mel_fb.bin'))
    f.window.detach().cpu().numpy().astype(np.float32).tofile(os.path.join(out, 'window.bin'))
    conf = {
        'model': source, 'sample_rate': int(pre.sample_rate), 'n_fft': int(f.n_fft), 'hop': int(f.hop_length),
        'win_length': int(f.win_length), 'features': int(fb.shape[0]), 'preemph': float(f.preemph or 0.0),
        'log_zero_guard': float(f.log_zero_guard_value if not callable(f.log_zero_guard_value) else 2 ** -24),
        'normalize': str(pre.get('normalize', 'per_feature')), 'mag_power': float(f.mag_power),
        'center': True, 'pad_mode': str(getattr(f, 'stft_pad_mode', 'constant') or 'constant'),
        'exact_pad': bool(getattr(f, 'exact_pad', False)),
        'durations': durations, 'blank': len(vocab), 'vocab_size': len(vocab),
        'pred_hidden': int(cfg.decoder.prednet.pred_hidden), 'pred_layers': int(cfg.decoder.prednet.pred_rnn_layers),
        'subsampling': int(cfg.encoder.get('subsampling_factor', 8)), 'd_model': int(cfg.encoder.d_model),
    }
    json.dump(conf, open(os.path.join(out, 'config.json'), 'w'), indent=1)
    log('config', json.dumps(conf, ensure_ascii=False))

    # CTC ヘッド（ctc_decoder.decoder_layers.0 = 1x1 Conv1d）: [V+1][D] と [V+1]
    conv = m.ctc_decoder.decoder_layers[0]
    w = conv.weight.detach().cpu().float().numpy()
    w = w.reshape(w.shape[0], w.shape[1])
    assert w.shape == (len(vocab) + 1, conf['d_model']), w.shape
    np.ascontiguousarray(w, dtype=np.float32).tofile(os.path.join(out, 'ctc_w.bin'))
    conv.bias.detach().cpu().float().numpy().astype(np.float32).tofile(os.path.join(out, 'ctc_b.bin'))

    # 位置表を 120 秒ぶんの長さに作り直してから書き出す（アプリが渡すのは最大 30 秒）。表は圧縮されずに入るので、長いままだと
    # （12-22 までは 12000 コマ）Parakeet で 98MB・IndicConformer で 49MB と、配布の大きさにも使用メモリにも響く
    if hasattr(m.encoder.pos_enc, 'pe'):
        del m.encoder.pos_enc.pe  # 広げることしかできない作りなので、消してから作る
    m.encoder.set_max_audio_length(round(120 * int(pre.sample_rate) / f.hop_length / conf['subsampling']))
    log('書き出し: encoder')
    careful = str(cfg.encoder.get('subsampling', '')) == 'striding'  # IndicConformer（上の「量子化」）
    if careful:
        first = m.encoder.pre_encode.conv
        for i, c in enumerate(first):
            if isinstance(c, torch.nn.Conv2d):
                first[i] = ConvAsMatMul(c)
    m.export(os.path.join(tmp, 'model.onnx'), onnx_opset_version=17, check_trace=False)
    os.replace(os.path.join(tmp, 'encoder-model.onnx'), os.path.join(tmp, 'encoder.onnx'))

    class PredNet(torch.nn.Module):
        def __init__(self, dec):
            super().__init__()
            self.dec = dec

        def forward(self, targets, h, c):
            g, st = self.dec.predict(targets.long(), state=[h, c], add_sos=False, batch_size=None)
            return g, st[0], st[1]

    class Joint(torch.nn.Module):
        def __init__(self, joint):
            super().__init__()
            self.j = joint

        def forward(self, fr, g):
            return self.j.joint(fr, g)

    L, H, D = conf['pred_layers'], conf['pred_hidden'], conf['d_model']
    log('書き出し: decoder / joint')
    with torch.inference_mode():
        tg = torch.tensor([[conf['blank']]], dtype=torch.int32)
        hz = torch.zeros(L, 1, H)
        torch.onnx.export(PredNet(m.decoder).eval(), (tg, hz, hz), os.path.join(tmp, 'decoder.onnx'), opset_version=17,
                          input_names=['targets', 'h_in', 'c_in'], output_names=['pred', 'h_out', 'c_out'], dynamo=False)
        g0, _, _ = PredNet(m.decoder).eval()(tg, hz, hz)
        torch.onnx.export(Joint(m.joint).eval(), (torch.zeros(1, 1, D), g0), os.path.join(tmp, 'joint.onnx'), opset_version=17,
                          input_names=['encoder_frame', 'pred'], output_names=['logits'], dynamo=False)
    for name in ('encoder', 'decoder', 'joint'):
        log(f'int8 量子化: {name}')
        kw = {'op_types_to_quantize': ['MatMul']} if name in ('decoder', 'joint') else {}
        if name == 'encoder' and careful:
            import onnx
            nodes = onnx.load(os.path.join(tmp, name + '.onnx')).graph.node
            keep = [n.name for n in nodes if n.op_type == 'MatMul' and '/pre_encode/conv/' in n.name
                    or n.op_type == 'Conv' and any(a.name == 'group' and a.i > 1 for a in n.attribute)]
            assert len(keep) == 1 + 9 + len(m.encoder.layers), keep
            kw = {'per_channel': True, 'nodes_to_exclude': keep}
        quantize_dynamic(os.path.join(tmp, name + '.onnx'), os.path.join(out, name + '.int8.onnx'),
                         weight_type=QuantType.QInt8, use_external_data_format=False, **kw)
    if not keep_fp32:
        shutil.rmtree(tmp)
    return conf


# ---------------------------------------------------------------- アプリの処理（numpy + onnxruntime）

class AppFeatures:
    """ParakeetFeatures.java と同じ前処理（reference_decode.py の Features と同じ）"""

    def __init__(self, d):
        c = json.load(open(os.path.join(d, 'config.json')))
        self.c = c
        self.fb = np.fromfile(os.path.join(d, 'mel_fb.bin'), dtype=np.float32).reshape(c['features'], c['n_fft'] // 2 + 1)
        w = np.fromfile(os.path.join(d, 'window.bin'), dtype=np.float32)
        self.win = np.zeros(c['n_fft'], dtype=np.float32)
        off = (c['n_fft'] - len(w)) // 2
        self.win[off:off + len(w)] = w

    def __call__(self, x):
        c = self.c
        x = x.astype(np.float32)
        if c['preemph']:
            x = np.concatenate([x[:1], x[1:] - c['preemph'] * x[:-1]])
        pad = c['n_fft'] // 2
        xp = np.pad(x, (pad, pad), mode='reflect' if c['pad_mode'] == 'reflect' else 'constant')
        n = 1 + (len(xp) - c['n_fft']) // c['hop']
        idx = np.arange(c['n_fft'])[None, :] + c['hop'] * np.arange(n)[:, None]
        p = np.abs(np.fft.rfft(xp[idx] * self.win[None, :], axis=1)) ** c['mag_power']
        mel = np.log(self.fb @ p.T.astype(np.float32) + c['log_zero_guard'])
        t = len(x) // c['hop'] + 1
        mel = mel[:, :t]
        if c['normalize'] == 'per_feature':
            mean = mel.mean(axis=1, keepdims=True)
            std = np.sqrt(((mel - mean) ** 2).sum(axis=1, keepdims=True) / max(1, t - 1)) + 1e-5
            mel = (mel - mean) / std
        return mel.astype(np.float32)


class AppParakeet:
    """アプリの split 経路（ParakeetJa.java / parakeet.rs）: 予測網はトークンを出したときだけ、joint は 1 フレームずつ"""

    def __init__(self, d, int8=True):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC  # アプリと同じ BASIC
        sfx = '.int8.onnx' if int8 else '.onnx'
        base = d if int8 else os.path.join(d, '_fp32')
        p = ['CPUExecutionProvider']
        self.enc = ort.InferenceSession(os.path.join(base, 'encoder' + sfx), so, providers=p)
        self.dec = ort.InferenceSession(os.path.join(base, 'decoder' + sfx), so, providers=p)
        self.joint = ort.InferenceSession(os.path.join(base, 'joint' + sfx), so, providers=p)
        self.c = json.load(open(os.path.join(d, 'config.json')))
        self.vocab = [l.rstrip('\n') for l in open(os.path.join(d, 'vocab.txt'), encoding='utf-8')]
        self.ei = [i.name for i in self.enc.get_inputs()]
        self.feat = AppFeatures(d)

    def __call__(self, x):
        c = self.c
        feats = self.feat(x)
        enc, enc_len = self.enc.run(None, {self.ei[0]: feats[None], self.ei[1]: np.array([feats.shape[1]], dtype=np.int64)})
        T = int(enc_len[0])
        blank, V = c['blank'], c['vocab_size']
        durations = c['durations'] or [0, 1, 2, 3, 4]
        L, H = c['pred_layers'], c['pred_hidden']
        h = np.zeros((L, 1, H), dtype=np.float32)
        cc = np.zeros((L, 1, H), dtype=np.float32)
        g, h2, c2 = self.dec.run(None, {'targets': np.array([[blank]], dtype=np.int32), 'h_in': h, 'c_in': cc})
        toks, t, emitted = [], 0, 0
        while t < T:
            f = enc[:, :, t:t + 1].transpose(0, 2, 1)
            logits = self.joint.run(None, {'encoder_frame': f, 'pred': g})[0].reshape(-1)
            tok = int(np.argmax(logits[:V + 1]))
            step = durations[int(np.argmax(logits[V + 1:]))] if len(logits) > V + 1 else 0
            if tok != blank:
                toks.append(tok)
                h, cc = h2, c2
                g, h2, c2 = self.dec.run(None, {'targets': np.array([[tok]], dtype=np.int32), 'h_in': h, 'c_in': cc})
                emitted += 1
            if step > 0:
                t += step
                emitted = 0
            elif tok == blank or emitted >= 10:
                t += 1
                emitted = 0
        return ''.join(self.vocab[i] for i in toks if i < len(self.vocab)).replace('▁', ' ').strip()


def nemo_greedy(m, arrays):
    """NeMo の TDT greedy（dither なし・1 本ずつ）"""
    m.preprocessor.featurizer.dither = 0.0
    out = []
    with torch.inference_mode():
        for x in arrays:
            sig = torch.from_numpy(x.astype(np.float32))[None]
            enc, enc_len = m.forward(input_signal=sig, input_signal_length=torch.tensor([len(x)]))
            hyp = m.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=enc_len)
            hyp = hyp[0] if isinstance(hyp, tuple) else hyp
            out.append(hyp[0].text if hasattr(hyp[0], 'text') else str(hyp[0]))
    return out


def verify(m, out: str, arrays: list[np.ndarray], fp32: bool = False) -> dict:
    """アプリの処理（int8 / fp32）と NeMo の認識結果を突き合わせる。fp32 は一致するはず（書き出しの正しさ）、
    int8 は量子化の分だけずれ得る（学習が浅いモデルほど僅差が多くずれやすい）。前処理の差（最大絶対誤差）も測る"""
    from textnorm import cer_counts, normalize
    feat = AppFeatures(out)
    m.preprocessor.featurizer.dither = 0.0
    with torch.inference_mode():
        x = arrays[0]
        nf, nl = m.preprocessor(input_signal=torch.from_numpy(x.astype(np.float32))[None], length=torch.tensor([len(x)]))
    nf = nf[0, :, :int(nl[0])].numpy()
    mine = feat(x)
    k = min(nf.shape[1], mine.shape[1])
    feat_diff = float(np.abs(nf[:, :k] - mine[:, :k]).max())
    ref = nemo_greedy(m, arrays)
    app = AppParakeet(out, int8=not fp32)
    hyp = [app(x) for x in arrays]
    e = n = same = 0
    rows = []
    for r, h in zip(ref, hyp):
        a, b = normalize(r), normalize(h)
        ee, nn = cer_counts(a, b)
        e += ee
        n += max(nn, 1)
        same += int(a == b)
        rows.append({'nemo': r, 'app': h})
    rep = {'n': len(arrays), 'exact_match': same, 'cer_app_vs_nemo': round(e / max(n, 1), 4),
           'feature_max_abs_diff': round(feat_diff, 5), 'rows': rows}
    log(f'突き合わせ（アプリの処理・{"fp32" if fp32 else "int8"}）: {same}/{len(arrays)} 完全一致・NeMo との差 CER '
        f'{rep["cer_app_vs_nemo"]:.2%}・前処理の最大差 {feat_diff:.5f}')
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--tok', default=None, help='学習時のトークナイザ（ne）。無ければ元モデルのまま')
    ap.add_argument('--ckpt', default=None, help='学習済み（trainable のみ）の ckpt')
    ap.add_argument('--train-layers', type=int, default=int(os.environ.get('ASR_TRAIN_LAYERS', '6')))
    ap.add_argument('--keep-vocab', action='store_true', help='元のモデルの語彙のまま学んだもの（日本語の写し）')
    ap.add_argument('--share', type=float, default=1.0, help='学習した重みの割合（残りは元のモデル）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--source', default='nvidia/parakeet-tdt_ctc-0.6b-ja (CC BY 4.0) fine-tuned for Nepali (parakeet_ne)')
    ap.add_argument('--less', type=float, default=0.0, help='「何も書かない」（blank）の点数から引く数（asr/mix_eval.py で選んだもの）。書き出すファイルの中で下げるので、アプリの側は変えない')
    ap.add_argument('--keep-fp32', action='store_true')
    ap.add_argument('--verify-wavs', nargs='*', default=[])
    ap.add_argument('--verify-data', default='', help='prep_data の出力。--verify-set の先頭 --verify-n 件で突き合わせる')
    ap.add_argument('--verify-set', default='eval_confirm')
    ap.add_argument('--verify-n', type=int, default=30)
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model = load_model(a.base, a.tok, a.ckpt, a.train_layers, a.keep_vocab, a.share)
    if a.less:
        import asr_model as am
        am.lower_blank(model, a.less)
    conf = export(model, a.out, a.source, a.keep_fp32)
    rep = {'config': conf, 'less': a.less, 'sizes': {f: os.path.getsize(os.path.join(a.out, f)) for f in APP_FILES}}
    arrays = []
    if a.verify_data:
        import asr_model as am
        ents = am.read_manifest(f'{a.verify_data}/manifests/{a.verify_set}.jsonl')[:a.verify_n]
        ds = am.ShardAudio(ents, f'{a.verify_data}/shards', None, train=False)
        arrays = [ds.audio(i) for i in range(len(ents))]
    if a.verify_wavs:
        import soundfile as sf
        for w in a.verify_wavs:
            x, sr = sf.read(w, dtype='float32', always_2d=True)
            x = x.mean(1)
            if sr != 16000:
                from scipy.signal import resample_poly
                x = resample_poly(x, 16000, sr).astype(np.float32)
            arrays.append(x)
    if arrays:
        rep['verify'] = verify(model, a.out, arrays)
        if a.keep_fp32:
            rep['verify_fp32'] = verify(model, a.out, arrays, fp32=True)
    with open(os.path.join(a.out, 'export_report.json'), 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log('完了', a.out, rep['sizes'])


if __name__ == '__main__':
    main()
