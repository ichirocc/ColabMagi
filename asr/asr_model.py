"""parakeet_ne のモデル組み立て・データ読み込み・推論の共通部品（学習・評価の両方で使う）。

  build_model(base_nemo, tokenizer_dir)  日本語 Parakeet を読み、語彙をネパール語 BPE に差し替える（IndicConformer は自分の語彙のまま）
  apply_freeze(model, n_train_layers)    エンコーダ下位を凍結（BatchNorm の統計も固定）し、学習対象を返す
  load_trainable(model, path)            学習済み部分（凍結していない層）だけを読み込む
  ShardAudio / DurationBatchSampler      shards/*.bin（FLAC の塊）からの読み込みと、長さ別バッチ
  transcribe(model, arrays)              TDT の貪欲デコードで文字起こし
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import augment, textnorm  # noqa: E402

SR = 16000


# ------------------------------------------------------------------ モデル

def build_model(base_nemo: str, tokenizer_dir: str, spec_aug_strength: float = 1.5, keep_vocab: bool = False):
    """keep_vocab: 元のモデルの語彙のまま学ぶ（日本語のモデルの写しに、日本語を足して学ばせるとき。asr/ja_data.py）。"""
    import nemo.collections.asr as nemo_asr
    from omegaconf import open_dict
    model = nemo_asr.models.ASRModel.restore_from(base_nemo, map_location='cpu')
    with open_dict(model.cfg):
        model.cfg.use_cer = True  # 指標は文字誤り率（CER）
        if keep_vocab:
            model.cfg.asr_keep_vocab = True
    if native(model):  # もとからその言語のモデル（asr/indic.py、日本語の写し）は、自分の語彙のまま使う
        model.joint.set_fused_batch_size(64)  # 元の設定は 4 件ずつ。損失の計算は時間の 1 コマごとに回るので、小分けにするほど遅い
        model.ctc_loss.config_reduction = 'mean_volume'  # 損失のまとめ方は Parakeet と同じ（1 文字あたり）にそろえる（学習率の意味が変わらないように）
    else:
        model.change_vocabulary(new_tokenizer_dir=tokenizer_dir, new_tokenizer_type='bpe')
    # change_vocabulary は WER の設定を古い値（use_cer=False）で作り直す → ここで文字誤り率に切り替える
    # （12-20 の実行は「CER」と表示しつつ実際は単語誤り率 WER を出していた）
    for name in ('wer', 'ctc_wer'):
        if getattr(model, name, None) is not None:
            getattr(model, name).use_cer = True
    fix_tdt_loss(model)
    # CTC 損失の mean_volume（合計 ÷ 正解トークン総数）は、無音チャンク（正解が空）だけのバッチで 0 除算 → inf になる。
    # 分母を 1 以上にする（それ以外は元のレシピのまま）
    ctc = model.ctc_loss
    if getattr(ctc, 'config_reduction', '') == 'mean_volume':
        def _reduce(losses, target_lengths):
            return losses.sum() / target_lengths.sum().clamp(min=1)
        ctc.reduce = _reduce
    # TDT 損失側も同じ（losses.sum() / target_lengths.sum()）。こちらも分母を 1 以上にする。
    # さらに、結合ネットワーク（fuse_loss_wer）は計算中だけ loss.reduction を None にして後で戻すが、途中で例外（OOM など）が
    # 出ると None のまま残り、以後の損失がスカラーにならない（12-20 の GPU 実行が VRAM 測定の OOM 後にこれで停止）。
    # reduce を reduction に依存しない形に固定して、この壊れ方を無くす
    tl = model.loss
    red = getattr(tl, 'reduction', None)
    if red in ('mean_batch', 'mean', 'sum', 'mean_volume'):
        def _reduce_t(losses, target_lengths):
            if isinstance(losses, (list, tuple)):
                losses = torch.cat(list(losses), 0)
                target_lengths = torch.cat(list(target_lengths), 0)
            if getattr(model, '_asr_per_sample', False):  # 報酬つきの学習（grpo.py）は 1 件ずつの値を使う
                return losses
            if red == 'mean_batch':
                return losses.mean()
            if red == 'mean':
                return torch.div(losses, target_lengths.clamp(min=1)).mean()
            if red == 'sum':
                return losses.sum()
            return losses.sum() / target_lengths.sum().clamp(min=1)
        tl.reduce = _reduce_t
    model._asr_loss_reduction = red
    # SpecAugment を強めに（§3.2-4: TTS への過学習防止）。マスクの数を増やす
    sa = getattr(model.spec_augmentation, 'spec_augment', None)
    if sa is not None and spec_aug_strength > 1:
        for attr in ('freq_masks', 'time_masks'):
            if hasattr(sa, attr) and getattr(sa, attr):
                setattr(sa, attr, int(math.ceil(getattr(sa, attr) * spec_aug_strength)))
    return model


def native(model) -> bool:
    """自分の語彙のまま学ぶモデル（ネパール語の IndicConformer と、日本語の写し）か。asr/indic.py か build_model が付けた印を見る。"""
    return bool(model.cfg.get('asr_keep_vocab', False))


def unknown_chars(tokenizer, text: str) -> set[str]:
    """トークナイザが書けない文字（IndicConformer の語彙には英字が無い）。"""
    if not hasattr(tokenizer, '_asr_chars'):
        tokenizer._asr_chars = set(''.join(tokenizer.ids_to_tokens([i])[0] for i in range(1, tokenizer.vocab_size))) | {' '}  # 0 番は「知らない文字」
    return set(text) - tokenizer._asr_chars


def fix_tdt_loss(model) -> bool:
    """損失を、設定どおりの式で、numba を使わない自前の計算（asr/tdt_loss.py）に差し替える。差し替えたら True。

    TDT（Parakeet）: NeMo の change_vocabulary は、損失を設定（cfg.loss = tdt）を見ずに普通の RNNT 損失で作り直す
    （`self.loss = RNNTLoss(num_classes=joint.num_classes_with_blank - 1)`）。その結果、
      学習: 出力 1030 個のうち最後（1029 番）を blank とする RNNT。1024〜1028 番は使わない
      推論: 1024 番が blank、1025〜1029 番が「何フレーム進むか」の TDT
    と食い違い、TDT 側の文字起こしが崩れる（12-20 の Stage 1 は CTC 側 CER 31% に対し TDT 側 62%、無音の幻覚 100%）。
    ここで設定どおりの TDT 損失に作り直す。
    ふつうの RNN-T（IndicConformer。進む長さの出力が無い）も同じ理由で差し替える。
    式は NeMo のものと同じ（PyTorch だけ。GPU でも CPU でも動く）。NeMo の GPU 用は numba に頼っていて、Colab の版の部品では動かない
    （12-23 に確認）。"""
    from nemo.collections.asr.losses.rnnt import RNNTLoss
    from asr.tdt_loss import RNNTLossTorch, TDTLossTorch
    loss_name, kw = model.extract_rnnt_loss_cfg(model.cfg.get('loss', None))
    extra = int(getattr(model.joint, 'num_extra_outputs', 0) or 0)
    if not extra and loss_name in ('default', 'warprnnt_numba'):
        n = model.joint.num_classes_with_blank - 1
        model.loss = RNNTLoss(num_classes=n, reduction='mean_volume', loss_name='pytorch')
        model.loss._loss = RNNTLossTorch(n)
        if model.joint.fuse_loss_wer:
            model.joint.set_loss(model.loss)
        return True
    if loss_name != 'tdt' or not extra:
        return False
    assert not float(kw.get('fastemit_lambda') or 0) and float(kw.get('clamp', -1)) <= 0, f'未対応の設定: {dict(kw)}'
    n, durs, sigma = model.joint.num_classes_with_blank - 1 - extra, list(kw['durations']), float(kw.get('sigma', 0.0))
    # まとめ方も元のモデルの設定どおりに。書かないと 1 文の合計（mean_batch）になり、CTC の損失（1 文字あたり）の約 10 倍の重みで効いてしまう
    # （12-25、日本語の写しを GPU で短く試して見つけた。loss 6〜31）
    model.loss = RNNTLoss(num_classes=n, reduction=model.cfg.get('rnnt_reduction', 'mean_batch'), loss_name='tdt_pytorch',
                          loss_kwargs={'durations': durs, 'sigma': sigma})
    model.loss._loss = TDTLossTorch(n, durs, sigma, float(kw.get('omega', 0.0)))
    if model.joint.fuse_loss_wer:
        model.joint.set_loss(model.loss)
    assert len(durs) == extra and type(model.loss._loss) is TDTLossTorch, 'TDT 損失になっていません'
    return True


def migrate_rnnt_rows(state: dict, vocab: int, extra: int = 5) -> dict:
    """12-20 の Stage 1（RNNT 損失で学習してしまった保存）を TDT 用に並べ替える。結合ネットワークの最後の層で
      旧 最後の行（blank として学習）→ 新 vocab 番（TDT の blank）
      新 vocab+1 〜 vocab+extra 番（進むフレーム数）→ 重み 0・「1 フレーム進む」だけ少し有利な初期値から学び直す
    文字の行（0 〜 vocab−1）とエンコーダ・予測ネットワークはそのまま引き継ぐ。"""
    out = dict(state)
    for k, v in state.items():
        if k.startswith('joint.') and v.shape[:1] == (vocab + 1 + extra,):
            v = v.clone()
            v[vocab] = state[k][vocab + extra]
            v[vocab + 1:] = 0
            if v.dim() == 1:
                v[vocab + 2] = 1.0  # durations = [0,1,2,3,4] の「1」
            out[k] = v
    return out


def apply_freeze(model, n_train_layers: int = 6):
    """エンコーダ全層のうち上位 n_train_layers 層＋decoder＋joint＋ctc_decoder だけを学習する。
    凍結部分は eval のまま（BatchNorm の統計・Dropout を固定）。model.train() されても凍結部分は eval に戻す。
    もとからネパール語のモデルは、学習する層でも BatchNorm の統計だけは固定する（自然な声に合っている統計を、短い読み上げと
    無音の多い学習データのものに置き換えない）。
    戻り値: (上位エンコーダ層のパラメータ, 出力側のパラメータ, 学習するモジュール名の接頭辞)"""
    layers = model.encoder.layers
    n = len(layers)
    k = n - n_train_layers
    for p in model.parameters():
        p.requires_grad_(False)
    enc_top, head, prefixes = [], [], []
    for i in range(k, n):
        for p in layers[i].parameters():
            p.requires_grad_(True)
            enc_top.append(p)
        prefixes.append(f'encoder.layers.{i}.')
    for name in ('decoder', 'joint', 'ctc_decoder'):
        mod = getattr(model, name)
        for p in mod.parameters():
            p.requires_grad_(True)
            head.append(p)
        prefixes.append(name + '.')
    frozen = [model.preprocessor, model.encoder.pre_encode] + [layers[i] for i in range(k)]
    if hasattr(model.encoder, 'pos_enc'):
        frozen.append(model.encoder.pos_enc)
    if native(model):
        frozen += [m for m in model.encoder.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    cls_train = type(model).train

    def train(mode: bool = True):
        cls_train(model, mode)
        if mode:
            for m in frozen:
                m.eval()
        return model

    model.train = train
    model._asr_trainable_prefixes = tuple(prefixes)
    return enc_top, head, tuple(prefixes)


def trainable_state(model) -> dict:
    pre = model._asr_trainable_prefixes
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.startswith(pre)}


def load_trainable(model, state: dict, widened: bool = False) -> None:
    """widened=True: 学習する層を増やした後の出発点。保存に無い（今回から学習する）エンコーダ層は元のモデルの重みのまま使う。"""
    missing, unexpected = model.load_state_dict(state, strict=False)
    pre = getattr(model, '_asr_trainable_prefixes', None)
    if unexpected:
        raise RuntimeError(f'余計なキー: {unexpected[:5]}')
    if pre:
        bad = [k for k in missing if k.startswith(pre) and not (widened and k.startswith('encoder.layers.'))]
        if bad:
            raise RuntimeError(f'学習済みの重みが足りません: {bad[:5]}')


def ckpt_weights(ck: dict) -> dict:
    """保存（*.ckpt）から使う重みを取り出す。平均した重み（EMA）が入っていればそちらを優先する（検証・判定と同じ重み）。
    平均が入るのは再開用の last.ckpt だけ。best.ckpt は初めから平均した重みそのもの。"""
    sd = dict(ck.get('state_dict', ck))
    avg = (ck.get('ema') or {}).get('avg') if isinstance(ck, dict) else None
    for k, v in (avg or {}).items():
        if k in sd:
            sd[k] = v.to(sd[k].dtype)
    return sd


class Ema:
    """学習中の重みの移動平均（EMA）。1 回ごとの更新のゆれをならした重みを、検証・最良の保存・判定に使う。
    学習そのものは元の重みで続ける（平均は学習に影響しない）。

      step()   更新 1 回ごとに呼ぶ。every 回に 1 度だけ平均を進める（平均の速さは every によらず同じ）。
               始めのうちは平均の幅を短くする（(1+n)/(10+n)）ので、古い重みを引きずらない
      swap()   モデルの重みと平均を入れ替える（検証の前後で 1 回ずつ。値はその場で入れ替えるので、オプティマイザの参照は変わらない）
      state() / load()   再開用（容量を抑えるため重みは半精度。BatchNorm の統計は桁が大きくなり得るので元の精度）"""

    def __init__(self, model, prefixes, decay: float = 0.999, every: int = 10, device=None):
        pnames = {id(p): 1 for p in model.parameters()}
        sd = model.state_dict(keep_vars=True)
        self.keys, self.live, self.is_param, ptrs = [], [], [], set()
        for k, v in sd.items():
            if not k.startswith(tuple(prefixes)) or not v.is_floating_point():
                continue
            if v.data_ptr() in ptrs and v.numel():  # 同じ実体を 2 度入れ替えると元に戻ってしまう
                continue
            ptrs.add(v.data_ptr())
            self.keys.append(k)
            self.live.append(v.detach())  # 実体は共有（学習で変わる値がそのまま見える）
            self.is_param.append(id(v) in pnames)
        if not self.keys:
            raise ValueError('平均する重みがありません')
        self.dev = torch.device(device) if device is not None else self.live[0].device
        self.avg = [v.to(self.dev, dtype=torch.float32, copy=True) for v in self.live]
        self.decay, self.every, self.n, self.swapped = float(decay), max(1, int(every)), 0, False

    @torch.no_grad()
    def step(self) -> None:
        assert not self.swapped, '検証中（重みを入れ替えた状態）に平均を進めようとしました'
        self.n += 1
        if self.n % self.every:
            return
        w = 1.0 - min(self.decay, (1 + self.n) / (10 + self.n)) ** self.every
        if self.dev == self.live[0].device:
            torch._foreach_lerp_(self.avg, [v.float() for v in self.live], w)
        else:
            for a, v in zip(self.avg, self.live):
                a.lerp_(v.to(self.dev, dtype=torch.float32), w)

    @torch.no_grad()
    def swap(self) -> None:
        for a, v in zip(self.avg, self.live):
            t = v.clone()
            v.copy_(a)
            a.copy_(t)
        self.swapped = not self.swapped

    def state(self) -> dict:
        assert not self.swapped, '重みを入れ替えた状態では保存しません'
        return {'n': self.n, 'decay': self.decay,
                'avg': {k: (a.half() if p else a.clone()).cpu() for k, a, p in zip(self.keys, self.avg, self.is_param)}}

    @torch.no_grad()
    def load(self, s: dict | None) -> bool:
        avg = (s or {}).get('avg') or {}
        if any(k not in avg or avg[k].shape != a.shape for k, a in zip(self.keys, self.avg)):
            return False
        for k, a in zip(self.keys, self.avg):
            a.copy_(avg[k])
        self.n = int(s.get('n', 0))
        return True


def loss_fn(model, batch):
    """NeMo の training_step と同じ損失（TDT ＋ ctc_loss_weight × CTC）を、Trainer なしで計算する（VRAM 測定・試験用）。"""
    signal, signal_len, transcript, transcript_len = batch
    encoded, encoded_len = model.forward(input_signal=signal, input_signal_length=signal_len)
    decoder, target_length, _ = model.decoder(targets=transcript, target_length=transcript_len)
    if not model.joint.fuse_loss_wer:
        joint = model.joint(encoder_outputs=encoded, decoder_outputs=decoder)
        loss = model.loss(log_probs=joint, targets=transcript, input_lengths=encoded_len, target_lengths=target_length)
    else:
        loss, *_ = model.joint(encoder_outputs=encoded, decoder_outputs=decoder, encoder_lengths=encoded_len,
                               transcripts=transcript, transcript_lengths=transcript_len, compute_wer=False)
    if model.ctc_loss_weight > 0:
        lp = model.ctc_decoder(encoder_output=encoded)
        ctc = model.ctc_loss(log_probs=lp, targets=transcript, input_lengths=encoded_len, target_lengths=transcript_len)
        loss = (1 - model.ctc_loss_weight) * loss + model.ctc_loss_weight * ctc
    return loss


# ------------------------------------------------------------------ データ

def read_manifest(path: str, root: str | None = None) -> list[dict]:
    """manifests/*.jsonl を読む。正解ラベルは今の正規化に直す（textnorm.repair。古い正規化で保存した分の語の割れを戻す）。
    root: 音声の塊（shards/）の場所。2 つ目以降のデータ（Stage 3 の強化学習用など）は、エントリごとに場所を持たせる。"""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding='utf-8') as f:
        for x in f:
            if not x.strip():
                continue
            e = json.loads(x)
            if e.get('text') and e.get('lang') != 'ja':      # ネパール語の書き方にそろえる直しは、日本語の数字と句読点を変えてしまう
                t = textnorm.repair(e['text'])
                if t != e['text']:  # 元の形も残す（探索 / 確認の振り分けは保存時の文で決めているので、直しても側が変わらないように）
                    e['text0'], e['text'] = e['text'], t
            if root:
                e['root'] = root
            out.append(e)
    return out


class ShardAudio(torch.utils.data.Dataset):
    """エントリ: {shard, off, len, dur, text, trim} または {silence: seed, dur}（その場で環境音を作る・正解は空）。"""

    def __init__(self, entries: list[dict], shard_root: str, tokenizer, train: bool, aug_cfg=None,
                 p_aug_real: float = 0.5, p_aug_tts: float = 0.9, seed: int = 0, p_behind: float = 0.0,
                 behind_db: tuple = augment.BEHIND_DB, hard: tuple = (), p_hard: float = 0.0):
        """p_behind: 学習のとき、文のある声に、うしろの声と音（behind）を重ねる割合。behind_db: 話している人の声が、それより何 dB 大きいか（幅）。
        p_hard: 学習のとき、文のある声を、hard（augment.HARD の名前）のどれか 1 つの、聞き取りにくい声にする割合。"""
        self.e, self.root, self.tok, self.train = entries, shard_root, tokenizer, train
        self.cfg = aug_cfg or augment.AugConfig()
        self.p_real, self.p_tts, self.p_behind, self.behind_db, self.seed = p_aug_real, p_aug_tts, p_behind, behind_db, seed
        self.hard, self.p_hard = hard, p_hard if hard else 0.0
        self.said = [i for i, e in enumerate(entries) if e.get('text')]
        self.other = [i for i, e in enumerate(entries) if not e.get('text') and 'silence' not in e]      # 何も書かない側（日本語の声、本物の環境音）
        self.epoch = 0
        self._fh = {}

    def __len__(self):
        return len(self.e)

    def _bytes(self, e):
        key = (e.get('root') or self.root, e['shard'])
        f = self._fh.get(key)
        if f is None:
            f = self._fh[key] = open(os.path.join(*key), 'rb')
        f.seek(e['off'])
        return f.read(e['len'])

    def audio(self, i: int) -> np.ndarray:
        e = self.e[i]
        if 'silence' in e:
            rng = np.random.default_rng([int(e['silence']), self.epoch])
            return augment.silence_chunk(rng, e['dur'])
        x, sr = sf.read(io.BytesIO(self._bytes(e)), dtype='float32')
        if x.ndim > 1:
            x = x.mean(axis=1)
        if e.get('trim'):
            x = augment.trim_silence(x)
        return x

    def behind(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """うしろの声と音 n 点。ほかの学習データから 1〜4 本を、同じ大きさで重ねる。半分は、何も書かない側から選ぶ。"""
        y = np.zeros(n, np.float32)
        for _ in range(rng.integers(1, 5)):
            pool = self.other if self.other and rng.random() < 0.5 else self.said
            z = self.audio(pool[rng.integers(len(pool))])
            y += np.resize(np.roll(z, rng.integers(len(z))), n) / (np.sqrt(np.mean(z ** 2)) + 1e-6)
        return y

    def __getitem__(self, k: int):
        # サンプラーは「epoch × 件数 + 番号」を渡してくる（DataLoader のワーカーは epoch の変化を知らないため、
        # 番号に epoch を埋め込んで、epoch ごとに違う現場音・環境音にする。再開しても同じ乱数になる）
        ep, i = divmod(int(k), len(self.e))
        self.epoch = ep
        e = self.e[i]
        x = self.audio(i)
        if self.train and 'silence' not in e:
            rng = np.random.default_rng([self.seed, ep, i])
            p = self.p_tts if e.get('src', '').startswith('tts') else self.p_real
            if rng.random() < p:
                x = augment.simulate(x, rng, self.cfg)
            if self.p_behind and e.get('text') and rng.random() < self.p_behind:
                x = augment.mix_at_snr(x, self.behind(len(x), rng), float(rng.uniform(*self.behind_db)))
                x *= min(1, 0.99 / (float(np.max(np.abs(x))) + 1e-9))
            if self.p_hard and e.get('text') and rng.random() < self.p_hard:
                x = augment.HARD[self.hard[rng.integers(len(self.hard))]](x, rng)
                x *= min(1, 0.99 / (float(np.max(np.abs(x))) + 1e-9))
            if rng.random() < 0.5:      # 学習のときだけ（評価用の音声は simulate で作るので、そちらは変えない）
                x = augment.change_volume(x, rng)
        if self.train:  # 学習は上限 12 秒（§2）。評価・検証は切らない（切ると後半が脱落して誤り率が水増しされる）
            x = x[: int(augment.AugConfig().max_seconds * SR)]
        ids = self.tok.text_to_ids(e['text']) if e.get('text') else []
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.tensor(ids, dtype=torch.long)


def collate(batch):
    xs, ys = zip(*batch)
    xl = torch.tensor([len(x) for x in xs], dtype=torch.long)
    yl = torch.tensor([len(y) for y in ys], dtype=torch.long)
    X = torch.zeros(len(xs), int(xl.max()))
    Y = torch.zeros(len(ys), int(yl.max()), dtype=torch.long)  # 全部が無音（正解が空）なら幅 0（NeMo と同じ）
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, :len(x)] = x
        Y[i, :len(y)] = y
    return X, xl, Y, yl


class DurationBatchSampler(torch.utils.data.Sampler):
    """長さの近い発話をまとめ（パディングの無駄を減らす）、バッチの順番はばらばらにする（短い語句と長文を混ぜる）。
    1 バッチ = (最長の長さ × 件数) が max_sec 以下。DDP では各 rank に同じ数のバッチを配る。
    skip: 再開時、この epoch で済んだバッチ数を飛ばす（同じデータを二度見ない）。"""

    def __init__(self, durations: list[float], max_sec: float, max_items: int = 256, seed: int = 0,
                 rank: int = 0, world: int = 1, pad_factor: float = 1.14, pad_add: float = 0.9,
                 cap: float | None = 12.0):
        self.d = durations
        self.cap = cap  # 1 件の長さの上限（学習は 12 秒で切るので 12。評価は切らないので None）
        self.max_sec, self.max_items, self.seed = max_sec, max_items, seed
        self.rank, self.world = rank, world
        self.pf, self.pa = pad_factor, pad_add  # 話速変化（最大 1/0.88 倍）と前後の余白のぶんの見込み
        self.epoch, self.skip = 0, 0
        self.epoch_fn = None  # 学習側が trainer.current_epoch を返す関数を入れる（epoch ごとに並びを変える）

    def batches(self, epoch: int) -> list[list[int]]:
        rng = random.Random(self.seed * 100003 + epoch)
        idx = list(range(len(self.d)))
        rng.shuffle(idx)
        pool = 4096
        out = []
        for s in range(0, len(idx), pool):
            chunk = sorted(idx[s:s + pool], key=lambda i: self.d[i])
            cur, mx = [], 0.0
            for i in chunk:
                L = self.d[i] * self.pf + self.pa
                if self.cap:
                    L = min(self.cap, L)
                if cur and (max(mx, L) * (len(cur) + 1) > self.max_sec or len(cur) >= self.max_items):
                    out.append(cur)
                    cur, mx = [], 0.0
                cur.append(i)
                mx = max(mx, L)
            if cur:
                out.append(cur)
        rng.shuffle(out)
        n = len(out) - len(out) % self.world
        return out[:n][self.rank::self.world]

    def __iter__(self):
        if self.epoch_fn is not None:
            self.epoch = int(self.epoch_fn())
        b = self.batches(self.epoch)
        skip, self.skip = self.skip, 0
        off = self.epoch * len(self.d)  # データセット側で epoch を復元できるように番号に埋め込む
        return iter([[off + i for i in bb] for bb in b[skip:]])

    def __len__(self):
        return len(self.batches(self.epoch))


# ------------------------------------------------------------------ 推論

def lower_blank(model, less: float) -> None:
    """何も書かない（blank）の点数を less だけ下げる。最後の層の定数を変えるだけなので、書き出したファイルにもそのまま残り、アプリの変更は要らない。
    durations の無い RNN-T だけ（TDT は最後の出力が blank ではない）。"""
    if getattr(model.joint, 'num_extra_outputs', 0):
        raise ValueError('TDT のモデルには使えません')
    with torch.no_grad():
        model.joint.joint_net[-1].bias[-1] -= less


@torch.no_grad()
def transcribe(model, arrays: list[np.ndarray], batch_sec: float = 240.0, device: str | None = None,
               with_ctc: bool = False, less: list[float] | None = None, times: bool = False):
    """TDT（RNNT 側）の貪欲デコード。長さ順に並べて batch_sec 分ずつ流す。
    with_ctc=True なら (TDT の結果, CTC 側の結果) を返す（アプリは CTC 側も照合に使う。誤り分析用）。
    times=True なら (TDT の結果, CTC 側の結果, CTC 側の [(音節片, 秒)])。声を文の途中で切るときに使う（long_clips.words_of）。
    less=[0, 1, 2] なら、blank の点数をそれだけ下げて読んだ結果を、その数ごとに返す（重い encoder は 1 回だけ）。"""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()
    order = sorted(range(len(arrays)), key=lambda i: len(arrays[i]))
    out = [''] * len(arrays)
    out_ctc = [''] * len(arrays)
    out_times = [[] for _ in arrays]
    outs = [[''] * len(arrays) for _ in less or ()]

    def texts(hyps):
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        return [h.text if hasattr(h, 'text') else str(h) for h in hyps]

    i = 0
    while i < len(order):
        L = len(arrays[order[min(len(order) - 1, i)]])
        j = i
        while j < len(order) and (j - i + 1) * max(L, len(arrays[order[j]])) <= batch_sec * SR:
            j += 1
        j = max(j, i + 1)
        ids = order[i:j]
        xs = [torch.from_numpy(np.asarray(arrays[k], dtype=np.float32)) for k in ids]
        xl = torch.tensor([max(1, len(x)) for x in xs], dtype=torch.long)
        X = torch.zeros(len(xs), int(xl.max()))
        for n, x in enumerate(xs):
            X[n, :len(x)] = x
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device == 'cuda')):
            enc, enc_len = model.forward(input_signal=X.to(device), input_signal_length=xl.to(device))
        def decode():
            return texts(model.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc.float(), encoded_lengths=enc_len, return_hypotheses=False))
        for z, o in zip(less or (), outs):
            lower_blank(model, z)
            try:
                for n, h in zip(ids, decode()):
                    o[n] = h
            finally:
                lower_blank(model, -z)
        if less:
            i = j
            continue
        for n, h in zip(ids, decode()):
            out[n] = h
        if with_ctc or times:
            lp = model.ctc_decoder(encoder_output=enc.float())
            ch = model.ctc_decoding.ctc_decoder_predictions_tensor(lp, decoder_lengths=enc_len, return_hypotheses=False)
            for n, h in zip(ids, texts(ch)):
                out_ctc[n] = h
            if times:
                for n, best, length in zip(ids, lp.argmax(-1).cpu().numpy(), enc_len.tolist()):
                    at = [t for t in range(length) if best[t] != lp.shape[-1] - 1 and (t == 0 or best[t] != best[t - 1])]
                    frame = len(arrays[n]) / SR / max(1, length)
                    out_times[n] = [(model.tokenizer.ids_to_tokens([int(best[t])])[0], t * frame) for t in at]
        i = j
    return outs if less else (out, out_ctc, out_times) if times else (out, out_ctc) if with_ctc else out
