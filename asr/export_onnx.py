"""学習した parakeet_ne を sherpa-onnx の nemo_transducer 形式（TDT の枝）で ONNX に書き出す。

出力（--out）: encoder.int8.onnx / decoder.int8.onnx / joiner.int8.onnx / tokens.txt（＋確認用の fp32 は --keep-fp32 のときだけ）
形式は sherpa-onnx 公式の scripts/nemo/parakeet-tdt-0.6b-v2/export_onnx.py と同じ（encoder=QUInt8・decoder/joiner=QInt8 の
動的量子化、メタデータは encoder に付ける）。公開されている parakeet-tdt_ctc-0.6b-ja の sherpa-onnx 版と同じ入出力。
CTC の枝は書き出さない（公開 ja 版と同じ）。日本語モデル（parakeet_ja）のファイルには一切触れない。

使い方:
  python asr/export_onnx.py --base parakeet_ja.nemo --tok DATA/tokenizer --ckpt store/adopted/model.ckpt --out onnx_ne
  python asr/export_onnx.py --base parakeet_ja.nemo --out onnx_ja_check          # 元の ja をそのまま（手順の確認用）
  python asr/export_onnx.py ... --verify-wavs a.wav b.wav                         # NeMo と sherpa-onnx の認識結果を突き合わせる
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


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def load_model(base: str, tok: str | None, ckpt: str | None, n_train_layers: int):
    import asr_model as am
    if tok:
        model = am.build_model(base, tok, spec_aug_strength=1.0)
        if ckpt:
            am.apply_freeze(model, n_train_layers)
            ck = torch.load(ckpt, map_location='cpu', weights_only=False)
            am.load_trainable(model, ck.get('state_dict', ck))
    else:
        import nemo.collections.asr as nemo_asr
        model = nemo_asr.models.ASRModel.restore_from(base, map_location='cpu')
    model.eval()
    return model


def add_meta(path: str, meta: dict):
    """メタデータを付け直す。外部データ（2GB 超の fp32 encoder）は読み込まず、参照のまま保存する"""
    import onnx
    m = onnx.load(path, load_external_data=False)
    while len(m.metadata_props):
        m.metadata_props.pop()
    for k, v in meta.items():
        p = m.metadata_props.add(); p.key = k; p.value = str(v)
    onnx.save(m, path)


@torch.no_grad()
def export(model, out: str, url: str, keep_fp32: bool = False) -> dict:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, '_fp32'); os.makedirs(tmp, exist_ok=True)
    vocab = list(model.joint.vocabulary)
    with open(os.path.join(out, 'tokens.txt'), 'w', encoding='utf-8') as f:
        for i, s in enumerate(vocab):
            f.write(f'{s} {i}\n')
        f.write(f'<blk> {len(vocab)}\n')
    for name, mod in (('encoder', model.encoder), ('decoder', model.decoder), ('joiner', model.joint)):
        log(f'書き出し: {name}')
        mod.export(os.path.join(tmp, f'{name}.onnx'))
    cfg = model.cfg
    norm = cfg.preprocessor.get('normalize', 'NA')
    meta = {
        'vocab_size': model.decoder.vocab_size,
        'normalize_type': '' if norm == 'NA' else norm,
        'pred_rnn_layers': model.decoder.pred_rnn_layers,
        'pred_hidden': model.decoder.pred_hidden,
        'subsampling_factor': int(cfg.encoder.get('subsampling_factor', 8)),
        'model_type': 'EncDecRNNTBPEModel',
        'version': '2',
        'model_author': 'NeMo',
        'url': url,
        'comment': 'Only the transducer branch is exported',
        'feat_dim': int(cfg.preprocessor.get('features', 80)),
    }
    for name in ('encoder', 'decoder', 'joiner'):
        log(f'int8 量子化: {name}')
        quantize_dynamic(model_input=os.path.join(tmp, f'{name}.onnx'),
                         model_output=os.path.join(out, f'{name}.int8.onnx'),
                         weight_type=QuantType.QUInt8 if name == 'encoder' else QuantType.QInt8)
    add_meta(os.path.join(out, 'encoder.int8.onnx'), meta)
    if keep_fp32:
        add_meta(os.path.join(tmp, 'encoder.onnx'), meta)
    else:
        shutil.rmtree(tmp)
    log('メタデータ', json.dumps(meta, ensure_ascii=False))
    return meta


def io_signature(out: str) -> dict:
    """各 ONNX の入出力（名前・形・型）。公開 ja 版との突き合わせ用"""
    import onnx
    sig = {}
    for name in ('encoder', 'decoder', 'joiner'):
        m = onnx.load(os.path.join(out, f'{name}.int8.onnx'), load_external_data=False)
        f = lambda xs: [(x.name, [d.dim_param or d.dim_value for d in x.type.tensor_type.shape.dim],
                         x.type.tensor_type.elem_type) for x in xs]
        sig[name] = {'in': f(m.graph.input), 'out': f(m.graph.output)}
    return sig


def sherpa_recognizer(out: str, threads: int = 4, fp32: bool = False):
    import sherpa_onnx
    d, sfx = (os.path.join(out, '_fp32'), '.onnx') if fp32 else (out, '.int8.onnx')
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(d, 'encoder' + sfx), decoder=os.path.join(d, 'decoder' + sfx),
        joiner=os.path.join(d, 'joiner' + sfx), tokens=os.path.join(out, 'tokens.txt'),
        model_type='nemo_transducer', num_threads=threads, decoding_method='greedy_search')


def sherpa_transcribe(rec, arrays: list[np.ndarray], sr: int = 16000) -> list[str]:
    res = []
    for x in arrays:
        s = rec.create_stream(); s.accept_waveform(sr, x.astype(np.float32)); rec.decode_stream(s)
        res.append(s.result.text)
    return res


def verify(model, out: str, arrays: list[np.ndarray], fp32: bool = False) -> dict:
    """NeMo（PyTorch）と sherpa-onnx の認識結果を突き合わせる。fp32 なら一致するはず（書き出しの正しさ）。
    int8 は量子化の分だけずれる（学習が浅いモデルほど僅差の候補が多く、ずれやすい）"""
    import asr_model as am
    from textnorm import cer_counts, normalize
    ref = am.transcribe(model, arrays, device='cpu')
    hyp = sherpa_transcribe(sherpa_recognizer(out, fp32=fp32), arrays)
    e = n = same = 0
    rows = []
    for r, h in zip(ref, hyp):
        a, b = normalize(r), normalize(h)
        ee, nn = cer_counts(a, b)
        e += ee; n += max(nn, 1); same += int(a == b)
        rows.append({'nemo': r, 'onnx': h})
    rep = {'n': len(arrays), 'exact_match': same, 'cer_onnx_vs_nemo': round(e / max(n, 1), 4), 'rows': rows}
    log(f'突き合わせ（{"fp32" if fp32 else "int8"}）: {same}/{len(arrays)} 完全一致・NeMo との差 CER {rep["cer_onnx_vs_nemo"]:.2%}')
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--tok', default=None, help='学習時のトークナイザ（ne）。無ければ元モデルのまま')
    ap.add_argument('--ckpt', default=None, help='学習済み（trainable のみ）の ckpt')
    ap.add_argument('--train-layers', type=int, default=int(os.environ.get('ASR_TRAIN_LAYERS', '6')))
    ap.add_argument('--out', required=True)
    ap.add_argument('--url', default='https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja (fine-tuned: parakeet_ne)')
    ap.add_argument('--keep-fp32', action='store_true')
    ap.add_argument('--verify-wavs', nargs='*', default=[])
    ap.add_argument('--verify-data', default='', help='prep_data の出力。--verify-set の先頭 --verify-n 件で突き合わせる')
    ap.add_argument('--verify-set', default='eval_confirm')
    ap.add_argument('--verify-n', type=int, default=30)
    a = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model = load_model(a.base, a.tok, a.ckpt, a.train_layers)
    meta = export(model, a.out, a.url, a.keep_fp32)
    rep = {'meta': meta, 'io': io_signature(a.out),
           'sizes': {f: os.path.getsize(os.path.join(a.out, f)) for f in sorted(os.listdir(a.out))
                     if os.path.isfile(os.path.join(a.out, f))}}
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
    log('完了', a.out)


if __name__ == '__main__':
    main()
