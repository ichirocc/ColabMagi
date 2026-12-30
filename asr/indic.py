"""公開のネパール語モデル IndicConformer（AI4Bharat、MIT、1.2 億）を、今の NeMo がそのまま読める 1 言語のモデルに直す。

  python asr/indic.py --out indic_ne.nemo [--src 配布ファイル] [--big]

配布ファイル（作者の GitHub の表にある 1 言語用の .nemo）は、作者が改造した NeMo 1.23 で作られていて、
  ・22 言語ぶんの出力（256 個ずつ）が 1 つの表に並んでいる（CTC ヘッド）か、言語ごとに分かれている（結合ネットワーク）
  ・予測ネットワークの文字の表だけは、どの言語でも始めの 256 行を使う（言語ごとの行を使うと文にならない。12-23 に確かめた）
今の NeMo はこの形を読めないので、ネパール語の分だけを取り出して、ふつうの RNNT＋CTC のモデルに組み立てる。重みは 1 つも変えない。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tarfile
import tempfile

URL = 'https://objectstore.e2enetworks.net/indicconformer/models/indicconformer_stt_ne_hybrid_rnnt_large.nemo'  # github.com/AI4Bharat/IndicConformerASR の表
SHA256 = '8c75fee5d82e61d31ddc4e891875617f730b4dfef0f4b226ff1e576bf4143039'  # 12-23 に中身を確かめて測った版（別物に替わっていたら使わない）
BIG_URL = 'https://objectstore.e2enetworks.net/indicconformer/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo'  # 同じ表の、6 億の多言語モデル（MIT）
BIG_SHA256 = '5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426'  # 12-24 に確かめて測った版
LANG = 'ne'


def convert(src: str, out: str):
    import torch
    from omegaconf import OmegaConf, open_dict
    import nemo.collections.asr as nemo_asr
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(src) as t:
            t.extractall(d, filter='data')
        cfg = OmegaConf.load(f'{d}/model_config.yaml')
        langs, files = list(cfg.joint.language_keys), cfg.tokenizer.langs[LANG]
        n = len(cfg.joint.vocabulary) // len(langs)
        first, blank = langs.index(LANG) * n, len(langs) * n
        tok = f'{d}/tok'
        os.makedirs(tok)
        for f, name in ((files.model_path, 'tokenizer.model'), (files.vocab_path, 'vocab.txt'), (files.spe_tokenizer_vocab, 'tokenizer.vocab')):
            shutil.copy(f"{d}/{f.split(':')[1]}", f'{tok}/{name}')
        voc = list(cfg.joint.vocabulary)[first:first + n]
        with open_dict(cfg):
            for k in ('train_ds', 'validation_ds', 'test_ds', 'target', 'nemo_version', 'labels', 'optim'):
                cfg.pop(k, None)
            cfg.tokenizer = {'dir': tok, 'type': 'bpe'}
            for part, keys in ((cfg.decoder, ('multisoftmax',)), (cfg.joint, ('multilingual', 'language_keys')), (cfg.aux_ctc.decoder, ('multisoftmax',))):
                for k in keys:
                    part.pop(k)
            cfg.decoder.vocab_size = cfg.joint.num_classes = cfg.aux_ctc.decoder.num_classes = n
            cfg.joint.vocabulary = cfg.aux_ctc.decoder.vocabulary = voc
            cfg.asr_keep_vocab = True  # 学習でも、この語彙のまま使う（asr_model.build_model）
        model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel(cfg=cfg, trainer=None)
        rows = {'ctc_decoder.decoder_layers.0.weight': range(first, first + n), 'ctc_decoder.decoder_layers.0.bias': range(first, first + n),
                'decoder.prediction.embed.weight': range(n)}
        sd = {}
        for k, v in torch.load(f'{d}/model_weights.ckpt', map_location='cpu', weights_only=True).items():
            if k.startswith('joint.joint_net.2.'):
                if f'.{LANG}.' not in k:
                    continue
                k = k.replace(f'.{LANG}.', '.')
            sd[k] = v[[*rows[k], blank]].clone() if k in rows else v
        model.load_state_dict(sd, strict=True)
        assert [model.tokenizer.ids_to_tokens([i])[0] for i in range(n)] == voc, '文字の表の並びが違います'
        model.eval().save_to(out)
    print('✅ ネパール語だけのモデルにしました', out, f'{os.path.getsize(out) / 1e6:.0f}MB', f'重み {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--src', default='', help='配布ファイル。無ければ作者の置き場所から取る（約 520MB）')
    ap.add_argument('--big', action='store_true', help='6 億の多言語モデル（約 2.5GB）から、ネパール語の分を取り出す。正解文の多数決に使う（asr/vote_data.py）')
    a = ap.parse_args()
    url, sha = (BIG_URL, BIG_SHA256) if a.big else (URL, SHA256)
    src = a.src or a.out + '.download'
    if not a.src:
        subprocess.check_call(['curl', '-sSL', '--fail', '--retry', '5', '--retry-all-errors', '-C', '-', '-o', src, url])
        with open(src, 'rb') as f:
            got = hashlib.file_digest(f, 'sha256').hexdigest()
        if got != sha:
            os.remove(src)
            raise SystemExit(f'配布ファイルが、確かめた版と違います: {got}')
    convert(src, a.out)
    if not a.src:
        os.remove(src)


if __name__ == '__main__':
    main()
