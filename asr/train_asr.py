"""parakeet_ne の学習（Stage 1: 実音声＋介護 TTS＋無音チャンクの土台学習）。Kaggle T4 で動かす。

止まる前提の作り:
  - 学習するのは上位層と出力側だけなので、チェックポイントもその部分＋オプティマイザだけ（約1GB）。
    --ckpt-dir に「last.ckpt（再開用）」「best.ckpt（探索セットで一番良い）」を、N ステップごと・検証ごとに書く
  - 締切（--deadline の UNIX 時刻）を過ぎたら、その場で保存して終了コード 0・PAUSED 印を残す（次回は last.ckpt から続き）
  - 再開時は、その epoch で済んだバッチを飛ばす（同じデータを二度見ない・学習率の予定もそのまま）
  - 学習前に「一番長い発話で埋めたバッチ」で実際に1ステップ回して VRAM の上限を測り、バッチの大きさを決める
    （VRAM はユーザー選択で T4 の約15GBまで使う。上限 --vram-frac）。OOM したら終了コード 76（親が半分で再開）
  - heartbeat ファイルを毎ステップ更新（番犬が「固まった」と誤判定しないため）
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import asr_model as am, stop_rule  # noqa: E402

EXIT_OOM = 76
EXIT_NAN = 77  # 学習が NaN/inf で壊れた（最後の正常な保存から続ける）
METRIC = 'cer_full'  # 学習中の検証の物差し: 探索セットを切らずに聞かせた文字誤り率


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def real_entries(data: str, extra: str = '', fleurs_rep: int = 1) -> list[dict]:
    """人の声の学習データ。
    extra: long_clips.py の出力（12 秒を超えて使っていなかった FLEURS の録音を、間で切り分けたもの）。無ければ空。
    fleurs_rep: FLEURS（自然な声の文）を 1 周に何回聞かせるか。短い読み上げ（OpenSLR54）151 時間に埋もれないように増やす
    （同じ録音でも、話速・残響・雑音・音量は毎回変わる）。"""
    real = am.read_manifest(f'{data}/manifests/train_real.jsonl')
    if extra:
        size = {f: os.path.getsize(f'{extra}/shards/{f}') for f in os.listdir(f'{extra}/shards')}
        more = am.read_manifest(f'{extra}/manifests/train_extra.jsonl', root=f'{extra}/shards')
        real += [e for e in more if e['off'] + e['len'] <= size.get(e['shard'], 0)]  # 届いていない音は使わない（学習を止めない）
    return real + [e for e in real if e.get('src') == 'fleurs_train'] * (fleurs_rep - 1)


def build_entries(data: str, silence_frac: float, tts_frac: float, seed: int, limit: int | None,
                  drop_voices: set | None = None, extra: str = '', fleurs_rep: int = 1):
    real = real_entries(data, extra, fleurs_rep)
    tts = am.read_manifest(f'{data}/manifests/train_tts.jsonl')
    n_tts0 = len(tts)
    if drop_voices:  # 発音が欠ける合成の声を外す（google-x_low は息を伴う音と鼻母音が出ない → 音と文字の対応を崩す）
        tts = [e for e in tts if e.get('voice') not in drop_voices]
    rng = np.random.default_rng(seed)
    if limit:
        real = [real[i] for i in rng.permutation(len(real))[:limit]]
        tts = [tts[i] for i in rng.permutation(len(tts))[:max(1, limit // 4)]] if tts else []
    # TTS が多すぎると機械音に寄るので、全体の tts_frac までに抑える（足りなければそのまま）
    max_tts = int(len(real) * tts_frac / max(1e-6, 1 - tts_frac))
    if len(tts) > max_tts:
        tts = [tts[i] for i in rng.permutation(len(tts))[:max_tts]]
    n_sil = int((len(real) + len(tts)) * silence_frac / max(1e-6, 1 - silence_frac))
    sil = [{'silence': int(s), 'dur': float(d), 'text': '', 'src': 'silence'}
           for s, d in zip(rng.integers(0, 2**31 - 1, n_sil), rng.uniform(0.6, 8.0, n_sil))]
    return real + tts + sil, {'real': len(real), 'fleurs': sum(e.get('src') == 'fleurs_train' for e in real), 'tts': len(tts),
                              'silence': n_sil, 'tts_dropped_voice': n_tts0 - len(tts) if drop_voices else 0}


def build_entries_rl(data: str, rl_data: str, seed: int, replay_frac: float = 0.5, neg_frac: float = 0.15,
                     silence_frac: float = 0.05, limit: int | None = None, extra: str = '', fleurs_rep: int = 1, count: str = '',
                     talk: str = '', count_max: int = 0, care_max: int = 0):
    """Stage 3（仕上げ）の混ぜ方。新しい文（rl_pos: 介護の文と用語の合成音声）だけで学習すると、実音声の精度が落ちる
    （分野への寄りすぎ）。そこで Stage 1 の実音声を replay_frac ぶん混ぜ続ける（合成は実音声の 1 倍以下 ＝ 上限 4 倍の内側）。
      rl_pos  全部
      rl_neg  「何も書かないのが正しい」音（日本語・雑音）。全体の neg_frac まで
      real    Stage 1 の実音声（全体の replay_frac）。自然な声の文（FLEURS）は全部を fleurs_rep 回、残りの枠を短い読み上げから無作為に
      silence その場で作る環境音（全体の silence_frac）
    count: 数を言う声（num_data.py の出力）。あれば、その全部と同じ本数の介護の声を rl_pos の代わりにし、短い読み上げからは数字のある録音を先に全部入れる
    count_max: 数を言う声の本数の上限。あれば、介護の声は、1 語だけの声を全部と、文をその本数にする（数・1 語・文が 3 等分に近い形）。
           数ばかりを増やすと、1 語だけの声が書けなくなる（12-23 の小さな試し学習で、正答が 59% → 54〜55%）
    care_max: count_max と一緒に使う、介護の文の本数（0 = 数を言う声と同じ本数）
    talk: 本物のふだんの話し声（talk_data.py の出力）。あれば、その全部を real の枠に入れる（短い読み上げがその分減る）。
          台本の声（script_data.py の train_script.jsonl）が添えてあれば、その全部を介護の文の枠に入れる（ほかの介護の文がその分減る）。測る文と同じ文は入れない"""
    rng = np.random.default_rng(seed)
    root = f'{rl_data}/shards'
    pos = am.read_manifest(f'{rl_data}/manifests/rl_pos.jsonl', root=root)
    neg = am.read_manifest(f'{rl_data}/manifests/rl_neg.jsonl', root=root)
    real = real_entries(data, extra)
    natural = [e for e in real if e.get('src') == 'fleurs_train'] * fleurs_rep
    script = []
    if talk:
        skip = set(filter(None, os.environ.get('ASR_TALK_SKIP_SETS', '').split(',')))  # 例 voices = IndicVoices を学ばない（会話の本は重なりの検証用、持ち主 12-30）
        natural += [e for e in am.read_manifest(f'{talk}/manifests/train_talk.jsonl', root=f'{talk}/shards') if e.get('set') not in skip]
        asked = {e['text'] for k in ('eval_care2', 'eval_short') for e in am.read_manifest(f'{rl_data}/manifests/{k}.jsonl')}
        script = [e for e in am.read_manifest(f'{talk}/manifests/train_script.jsonl', root=f'{talk}/shards') if e['text'] not in asked]
    short = [e for e in real if e.get('src') != 'fleurs_train']
    if not pos:
        raise SystemExit(f'Stage 3 のデータがありません: {rl_data}/manifests/rl_pos.jsonl')
    num = []
    if count:
        said = am.read_manifest(f'{count}/manifests/train_count.jsonl', root=f'{count}/shards')
        words = []
        if count_max:
            said = [said[i] for i in rng.permutation(len(said))[:count_max]]
            words, pos = [e for e in pos if e.get('short')], [e for e in pos if not e.get('short')]
        pos = said + words + script + [pos[i] for i in rng.permutation(len(pos))[:max(0, (care_max or len(said)) - len(script))]]
        num = [e for e in short if re.search('[०-९]', e['text'])]
        short = [e for e in short if not re.search('[०-९]', e['text'])]
    else:
        pos = pos + script
    if limit and limit < len(pos):  # 試し用: 自然な声の文も同じ割合で減らす（混ざり方を変えない）
        natural = [natural[i] for i in rng.permutation(len(natural))[:len(natural) * limit // len(pos)]]
        num = num[:len(num) * limit // len(pos)]
        pos = [pos[i] for i in rng.permutation(len(pos))[:limit]]
    rest = max(1e-6, 1 - replay_frac - neg_frac - silence_frac)
    total = len(pos) / rest
    n_neg, n_real, n_sil = int(total * neg_frac), int(total * replay_frac), int(total * silence_frac)
    if len(neg) > n_neg:
        neg = [neg[i] for i in rng.permutation(len(neg))[:n_neg]]
    num = num[:n_real]  # 話し声が多くて枠からあふれるときも、本物の声の数は残す
    natural = [natural[i] for i in rng.permutation(len(natural))[:n_real - len(num)]]
    real = natural + num
    real += [short[i] for i in rng.permutation(len(short))[:n_real - len(real)]]
    sil = [{'silence': int(s), 'dur': float(d), 'text': '', 'src': 'silence'}
           for s, d in zip(rng.integers(0, 2**31 - 1, n_sil), rng.uniform(0.6, 8.0, n_sil))]
    return pos + neg + real + sil, {'rl_pos': len(pos), 'rl_neg': len(neg), 'real_replay': len(real), 'fleurs': sum(e['src'] == 'fleurs_train' for e in natural),
                                    'silence': n_sil, **({'talk': sum(e['src'] == 'talk' for e in natural)} if talk else {}),
                                    **({'script': sum(e.get('src') == 'tts_script' for e in pos)} if script else {}),
                                    **({'count_voice': sum(e.get('src') == 'tts_count' for e in pos), 'count_real': len(num),
                                        'single_words': sum(bool(e.get('short')) for e in pos)} if count else {})}


def probe_batch_sec(model, enc_top, head, tok_vocab: int, candidates, vram_frac: float, reserve: int = 0) -> float:
    """一番長い発話（12秒）で埋めたバッチで 1 ステップ（順伝播・逆伝播・8bit AdamW）を回し、ピーク VRAM が
    vram_frac × 全容量 に収まる最大の「バッチ秒数」を返す。reserve = 学習中に GPU に置く重みの平均（EMA）のバイト数（測定にも含める）。
    測るだけで、モデルは変えない: 学習率 0・勾配 0 で更新し、BatchNorm の統計も止める。12-23 までは雑音とでたらめな正解での更新が
    重みに残り、学習の出発点が悪くなっていた（GPU の試しでは、仕上げの学習が文字の誤り 22% ではなく 56% から始まった）。"""
    dev = torch.device('cuda')
    total = torch.cuda.get_device_properties(0).total_memory
    model.to(dev)
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
    opt = make_optimizer(enc_top, head, 0.0, 0.0)
    held = torch.empty(reserve, dtype=torch.uint8, device=dev) if reserve else None  # noqa: F841  測定の間だけ場所を取る
    for sec in candidates:
        n = max(1, int(sec // 12))
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            X = torch.randn(n, 12 * am.SR, device=dev) * 0.05
            xl = torch.full((n,), 12 * am.SR, device=dev, dtype=torch.long)
            Y = torch.randint(1, tok_vocab, (n, 120), device=dev)
            yl = torch.full((n,), 120, device=dev, dtype=torch.long)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = am.loss_fn(model, (X, xl, Y, yl))
            loss.backward()
            for p in (*enc_top, *head):
                if p.grad is not None:
                    p.grad.zero_()  # 桁あふれした勾配（inf）は、学習率 0 でも重みを NaN にする
            opt.step()
            opt.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated()
            log(f'VRAM 測定: {sec:.0f} 秒/バッチ（{n} 件×12秒）→ ピーク {peak / 2**30:.2f} GiB / {total / 2**30:.1f} GiB')
            if peak <= vram_frac * total:
                del X, Y, loss
                torch.cuda.empty_cache()
                return float(sec)
        except torch.cuda.OutOfMemoryError:
            log(f'VRAM 測定: {sec:.0f} 秒/バッチ → OOM')
        finally:  # OOM が結合ネットワークの途中で出ると loss.reduction が None のまま残る → 必ず戻す
            for obj in (model.loss, getattr(model.joint, 'loss', None)):
                if obj is not None and getattr(model, '_asr_loss_reduction', None) is not None:
                    obj.reduction = model._asr_loss_reduction
        loss = X = Y = None
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return float(candidates[-1])


def make_optimizer(enc_top, head, lr_enc, lr_head, wd=1e-3, enc_layers=None, llrd: float = 1.0, keep_top: int = 6):
    """llrd < 1（全層を学ぶとき）: 上から keep_top 層は lr_enc のまま、それより下は 1 層ごとに llrd 倍ずつ小さくする
    （下の層ほど元の日本語モデルで学んだ音の特徴を壊しにくい。層ごとの学習率の減衰）。enc_layers は上の層から順のパラメータ一覧。"""
    groups = [{'params': head, 'lr': lr_head, 'name': 'head'}]
    if enc_layers and llrd < 1.0:
        for d, ps in enumerate(enc_layers):
            groups.append({'params': ps, 'lr': lr_enc * llrd ** max(0, d - keep_top + 1), 'name': f'enc_{d}'})
    else:
        groups.append({'params': enc_top, 'lr': lr_enc, 'name': 'enc_top'})
    if torch.cuda.is_available():
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(groups, betas=(0.9, 0.98), weight_decay=wd)
        except Exception as e:  # noqa: BLE001
            log('⚠️ bitsandbytes が使えないので通常の AdamW:', repr(e)[:200])
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), weight_decay=wd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='prep_data.py の出力（shards/ manifests/ tokenizer/）')
    ap.add_argument('--base', required=True, help='parakeet-tdt_ctc-0.6b-ja.nemo')
    ap.add_argument('--keep-vocab', action='store_true', help='元のモデルの語彙のまま学ぶ（日本語のモデルの写し。--data は asr/ja_data.py の出力）')
    ap.add_argument('--ckpt-dir', required=True)
    ap.add_argument('--deadline', type=float, default=0, help='この UNIX 時刻を過ぎたら保存して止める')
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--train-layers', type=int, default=6)
    ap.add_argument('--lr-head', type=float, default=3e-4)
    ap.add_argument('--lr-enc', type=float, default=3e-5)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--llrd', type=float, default=1.0, help='層ごとの学習率の減衰（全層を学ぶとき 0.9 など。1 = しない）')
    ap.add_argument('--ema-decay', type=float, default=0.999, help='重みの移動平均（検証・最良の保存・判定に使う）。0 = 使わない')
    ap.add_argument('--ema-every', type=int, default=10, help='平均を進める間隔（更新の回数）')
    ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--batch-sec', type=float, default=0, help='0 なら VRAM を測って決める')
    ap.add_argument('--max-batch-sec', type=float, default=0, help='測って決めるときの上限。GPU 全部を合わせた秒数（大きすぎると、1 周の更新の回数が減って学びが浅くなる）。0 = なし')
    ap.add_argument('--vram-frac', type=float, default=0.80, help='測定ピークの上限（実学習は音声長のばらつきで少し増える）')
    ap.add_argument('--devices', type=int, default=1)
    ap.add_argument('--silence-frac', type=float, default=0.10)
    ap.add_argument('--tts-frac', type=float, default=0.20)
    ap.add_argument('--drop-voice', default='', help='学習から外す合成の声（カンマ区切り。例 google-x_low）')
    ap.add_argument('--extra-data', default='', help='long_clips.py の出力（長い録音を切り分けた学習データ）。無ければ空')
    ap.add_argument('--fleurs-rep', type=int, default=1, help='FLEURS（自然な声の文）を 1 周に何回聞かせるか')
    ap.add_argument('--rl-data', default='', help='Stage 3: rl_data.py の出力。指定すると混ぜ方が Stage 3 用になる')
    ap.add_argument('--count-data', default='', help='数を言う声（num_data.py の出力）。--rl-data と一緒に使う')
    ap.add_argument('--count-max', type=int, default=0, help='数を言う声の本数の上限（0 = 全部）。指定すると、介護の声は、1 語だけの声を全部と、文を同じ本数にする')
    ap.add_argument('--care-max', type=int, default=0, help='--count-max と一緒に使う、介護の文の本数（0 = 数を言う声と同じ本数）')
    ap.add_argument('--talk-data', default='', help='本物のふだんの話し声（talk_data.py の出力）。--rl-data と一緒に使う')
    ap.add_argument('--rl-replay-frac', type=float, default=0.5, help='Stage 3: 実音声（Stage 1 のデータ）を混ぜ続ける割合')
    ap.add_argument('--rl-neg-frac', type=float, default=0.15, help='Stage 3: 何も書かないのが正しい音の割合')
    ap.add_argument('--p-behind', type=float, default=0.0, help='文のある声に、うしろで話している人の声や本物の環境音を重ねる割合（asr_model.ShardAudio.behind）')
    ap.add_argument('--hard', default='', help='聞き取りにくい声の種類（augment.HARD。soft = 小さな声、far = 離れた声。例 soft,far）')
    ap.add_argument('--p-hard', type=float, default=0.4, help='文のある声を --hard のどれかにする割合')
    ap.add_argument('--behind-db', default='', help='うしろの声や音より、話す人の声が何 dB 大きいか（例 0,15）。空 = augment.BEHIND_DB')
    ap.add_argument('--grpo', action='store_true', help='Stage 3b: 報酬つきの学習（仕様書 §4.3。asr/grpo.py）。--rl-data と一緒に使う')
    ap.add_argument('--grpo-anchor', type=float, default=1.0, help='正解の手本（SFT アンカー）の重み')
    ap.add_argument('--init-from', default='', help='学習の出発点にする保存（Stage 3 は Stage 1 の採用モデル）。続きがあれば使わない')
    ap.add_argument('--val-every', type=int, default=500)
    ap.add_argument('--save-every', type=int, default=250)
    ap.add_argument('--val-limit', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='試験用: 実音声の件数を絞る')
    ap.add_argument('--max-steps', type=int, default=0, help='試験用')
    ap.add_argument('--workers', type=int, default=-1, help='-1 = CPU 数 ÷ GPU 数（Kaggle T4×2 は 4 CPU → 1 GPU あたり 2）')
    ap.add_argument('--seed', type=int, default=20261220)
    ap.add_argument('--heartbeat', default=os.environ.get('MAGI_HEARTBEAT', ''))
    a = ap.parse_args()

    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback
    from lightning.pytorch.plugins.io import TorchCheckpointIO
    from lightning.pytorch.strategies import DDPStrategy
    from datetime import timedelta

    os.makedirs(a.ckpt_dir, exist_ok=True)
    if int(os.environ.get('LOCAL_RANK', '0')) == 0:
        for f in glob.glob(os.path.join(a.ckpt_dir, '*.tmp')):  # 前回、書いている途中で落ちた残り
            os.remove(f)
    cuda = torch.cuda.is_available()
    pl.seed_everything(a.seed, workers=True)
    model = am.build_model(a.base, f'{a.data}/tokenizer', keep_vocab=a.keep_vocab)
    enc_top, head, prefixes = am.apply_freeze(model, a.train_layers)
    # 学習する層の数を変えた（12-21 ユーザー選択: 上 6 層 -> 上 12 層）: 最適化器の状態は層の数が合わず引き継げないので、
    # 重みだけを出発点にして新しい区切りとして学び直す（学習率の予定は最初から。最良の記録は引き継ぎ、それを超えたときだけ更新）
    lc = os.path.join(a.ckpt_dir, 'last.ckpt')
    st_lc = json.load(open(os.path.join(a.ckpt_dir, 'train_state.json'))).get('layers_changed') if os.path.exists(os.path.join(a.ckpt_dir, 'train_state.json')) else None
    if os.path.exists(lc) and int(os.environ.get('LOCAL_RANK', '0')) == 0:
        ck_l = torch.load(lc, map_location='cpu', weights_only=False, mmap=True)  # 使う所だけ読む（全 24 層の保存は約 5GB）
        old_l = ck_l.get('asr_meta', {}).get('train_layers', a.train_layers)
        if int(old_l) != a.train_layers:
            keep = os.path.join(a.ckpt_dir, f'layers{old_l}_last.ckpt')
            # 出発点には重みだけを残す（オプティマイザの状態は使えない。保管場所とドライブの容量を抑える）。平均した重みがあればそれを使う
            torch.save({'state_dict': am.ckpt_weights(ck_l), 'asr_meta': ck_l.get('asr_meta', {}),
                        'global_step': ck_l.get('global_step', 0)}, keep + '.tmp')
            os.replace(keep + '.tmp', keep)
            for f in glob.glob(os.path.join(a.ckpt_dir, 'layers*_last.ckpt')):  # さらに前の出発点は不要
                if f != keep:
                    os.remove(f)
            sp = os.path.join(a.ckpt_dir, 'train_state.json')
            if os.path.exists(sp):
                st0 = json.load(open(sp))
                for k in ('spe', 'legacy_batch_sec', 'batch_sec', 'batch_gpu_gib', 'phase_vals', 'sched'):
                    st0.pop(k, None)
                st0['layers_changed'] = {'from': int(old_l), 'to': a.train_layers}
                json.dump(st0, open(sp + '.tmp', 'w')); os.replace(sp + '.tmp', sp)
            os.remove(lc)  # 出発点と記録を書き終えてから消す（途中で切れても、次の起動で同じ切り替えをやり直せる）
            a.init_from = a.init_from or keep
            st_lc = st0.get('layers_changed') if os.path.exists(sp) else {'from': int(old_l)}
            log(f'🔧 学習する層を {old_l} -> {a.train_layers} に変更: {os.path.basename(keep)} の重みから新しい区切りで学び直します')
        del ck_l
    if st_lc and os.path.exists(lc) and int(os.environ.get('LOCAL_RANK', '0')) == 0:  # 新しい区切りの保存ができた → 古い出発点は不要（保管場所を軽く）
        for f in glob.glob(os.path.join(a.ckpt_dir, 'layers*_last.ckpt')):
            os.remove(f)
    if not a.init_from and not os.path.exists(lc):  # 続きの保存が無い: 層を増やした直後に切れた → 同じ出発点から。崩れてやり直す（親が消した）→ 最良から
        for f in ([f"layers{st_lc['from']}_last.ckpt"] if st_lc else []) + ['best.ckpt']:
            if os.path.exists(os.path.join(a.ckpt_dir, f)):
                a.init_from = os.path.join(a.ckpt_dir, f)
                break
    # 出発点・続きの保存に入っている重みは、今回は学習しない層のぶんも保存し続ける。全 24 層を学習したモデルから
    # 上 12 層だけの追加学習（Stage 3）をすると、下 12 層が保存から抜け、読み直したときに元の日本語モデルの層に戻ってしまうため
    carry: set[str] = set()
    if a.init_from and not os.path.exists(lc):
        ck_i = torch.load(a.init_from, map_location='cpu', weights_only=False, mmap=True)
        w_i = am.ckpt_weights(ck_i)
        # 保存に無いエンコーダ層（今回から学習する層）は元のモデルの重みから始める
        am.load_trainable(model, w_i, widened=True)
        carry = set(w_i)
        log(f'出発点: {a.init_from}（global_step {ck_i.get("global_step", "?")}・上 {(ck_i.get("asr_meta") or {}).get("train_layers", "?")} 層ぶんの重み）')
        del ck_i, w_i
    L = model.encoder.layers  # 上の層から順に、学習する層のパラメータ（層ごとの学習率の減衰用）
    enc_layers = [list(L[i].parameters()) for i in range(len(L) - 1, len(L) - 1 - a.train_layers, -1)]
    if a.llrd < 1.0:
        log(f'層ごとの学習率: 上 6 層 {a.lr_enc:g} → 最下層 {a.lr_enc * a.llrd ** max(0, a.train_layers - 6):.2g}（{a.llrd} 倍ずつ）')
    n_train = sum(p.numel() for p in enc_top + head)
    log(f'学習するパラメータ {n_train / 1e6:.1f}M / 全体 {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M'
        f'（エンコーダ上位 {a.train_layers} 層＋decoder＋joint＋ctc）')

    state_path = os.path.join(a.ckpt_dir, 'train_state.json')
    st = json.load(open(state_path)) if os.path.exists(state_path) else {}
    # 12-20 の Stage 1 は NeMo の不具合で TDT ではなく RNNT の損失で学習していた（asr_model.fix_tdt_loss の説明）。
    # その保存から続ける場合は、結合ネットワークの出力の並びを TDT 用に直してから再開する（文字の行・エンコーダ・
    # 予測ネットワークは引き継ぐ）。物差しが変わるので最良の記録は取り直し、バッチの大きさも TDT 損失で測り直す
    ckpt_m = os.path.join(a.ckpt_dir, 'last.ckpt')
    loss_kind = 'tdt' if int(getattr(model.joint, 'num_extra_outputs', 0) or 0) else 'rnnt'  # IndicConformer はもとからふつうの RNNT
    if loss_kind == 'tdt' and os.path.exists(ckpt_m) and int(os.environ.get('LOCAL_RANK', '0')) == 0:
        ck_m = torch.load(ckpt_m, map_location='cpu', weights_only=False, mmap=True)
        if ck_m.get('asr_meta', {}).get('loss') != 'tdt':
            ck_m['state_dict'] = am.migrate_rnnt_rows(ck_m['state_dict'], model.tokenizer.vocab_size,
                                                      int(model.joint.num_extra_outputs))
            ck_m.setdefault('asr_meta', {})['loss'] = 'tdt'
            ck_m['asr_meta']['migrated_from_rnnt_at'] = int(ck_m.get('global_step', 0))
            if not st.get('spe'):  # 1 周のステップ数の記録が無い古い保存: 測り直す前の値を残す（再開位置の換算に使う）
                st['legacy_batch_sec'] = ck_m['asr_meta'].get('batch_sec') or st.get('batch_sec')
            torch.save(ck_m, ckpt_m + '.tmp'); os.replace(ckpt_m + '.tmp', ckpt_m)
            bst = os.path.join(a.ckpt_dir, 'best.ckpt')  # 古い最良は RNNT のまま（TDT として読むと崩れる）→ 使わせない
            if os.path.exists(bst):
                os.remove(bst)
            for k in ('best_val', 'best_step', 'metric', 'batch_sec'):
                st.pop(k, None)
            log(f'🔧 RNNT の損失で学習していた保存を TDT 用に並べ替えました（global_step {ck_m.get("global_step")}）。'
                '最良の記録とバッチの大きさは取り直します')
        del ck_m
    if cuda and st.get('batch_sec') and not a.batch_sec:
        # 測った GPU と容量が違えば測り直す（Kaggle T4 15GB で測った値を Colab の L4 24GB / A100 40GB でそのまま使うと
        # 半分ほどしか使えず遅い。逆に大きい GPU の値を T4 で使うと OOM）。再開位置は旧バッチの並びから換算されるので安全
        now_gib = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        was_gib = st.get('batch_gpu_gib') or 14.6  # 記録の無い値は Kaggle T4（14.6GiB）で測ったもの
        if abs(now_gib - was_gib) > 0.1 * was_gib:
            log(f'GPU の容量が違う（測ったとき {was_gib}GiB → 今 {now_gib}GiB）のでバッチの大きさを測り直します')
            st.setdefault('legacy_batch_sec', st['batch_sec'])
            st.pop('batch_sec', None)
    batch_sec = a.batch_sec or st.get('batch_sec') or 0
    # 重みの平均（EMA）の置き場所: 大きい GPU（L4・A100）は GPU、T4 は RAM（10 回に 1 度だけ写すので遅くならない）
    ema_gpu = bool(cuda and a.ema_decay > 0 and torch.cuda.get_device_properties(0).total_memory >= 20 * 2**30)
    ema_bytes = sum(p.numel() for p in enc_top + head) * 4
    if not batch_sec:
        if cuda:
            # 試す大きさは GPU の容量から絞る（T4 15GB / Colab Pro の L4 23GB・A100 40GB）。実測では 12 秒 × 20 件（240 秒）で
            # 約 9.5GiB ＝ 1 秒あたり約 0.04GiB。明らかに入らない大きさから試して OOM を踏む回数を減らす
            # （損失の計算中の OOM は、まれに CUDA ごと落ちて捕まえられないことがある）
            tot_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
            cands = [c for c in [1920, 1440, 1200, 960, 720, 600, 480, 360, 240, 180, 120, 60]
                     if c <= min(tot_gib * a.vram_frac / 0.035, (a.max_batch_sec or 1e9) / a.devices)]
            batch_sec = probe_batch_sec(model, enc_top, head, model.tokenizer.vocab_size,
                                        cands or [60], a.vram_frac, reserve=ema_bytes if ema_gpu else 0)
            model.cpu()
            torch.cuda.empty_cache()
            st['batch_gpu_gib'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        else:
            batch_sec = 60
    if os.environ.get('ASR_BATCH_SEC_SCALE'):  # OOM からの再開: 親が半分を指示
        batch_sec = max(24.0, batch_sec * float(os.environ['ASR_BATCH_SEC_SCALE']))
    st['batch_sec'] = batch_sec
    if a.grpo:  # 1 発話につき候補 3 つぶんの結合ネットワークを計算する → 1 バッチの音声を 3 分の 1 に（記録は元の値のまま）
        batch_sec = max(24.0, batch_sec / 3)
    rank0 = int(os.environ.get('LOCAL_RANK', '0')) == 0  # DDP の 2 枚目（同じスクリプトをもう一度走らせる）は状態ファイルを書かない

    def save_state():
        if rank0:
            tmp = state_path + '.tmp'
            json.dump(st, open(tmp, 'w'))
            os.replace(tmp, state_path)  # 書きかけを読まれないように入れ替えで保存

    save_state()
    log(f'バッチ: 1 枚あたり最大 {batch_sec:.0f} 秒ぶんの音声 × GPU {a.devices} 枚 × 累積 {a.accum}')

    if a.rl_data:
        entries, mix = build_entries_rl(a.data, a.rl_data, a.seed, a.rl_replay_frac, a.rl_neg_frac, limit=a.limit or None,
                                        extra=a.extra_data, fleurs_rep=a.fleurs_rep, count=a.count_data, talk=a.talk_data, count_max=a.count_max, care_max=a.care_max)
    else:
        entries, mix = build_entries(a.data, a.silence_frac, a.tts_frac, a.seed, a.limit or None,
                                     drop_voices=set(a.drop_voice.split(',')) - {''}, extra=a.extra_data, fleurs_rep=a.fleurs_rep)
    tok = model.tokenizer
    if am.native(model):  # 書けない文字（英字）のある文は外す。「知らない文字」の印を書くことを覚えさせない
        n0 = len(entries)
        entries = [e for e in entries if not am.unknown_chars(tok, e.get('text') or '')]
        mix['unknown_chars_dropped'] = n0 - len(entries)
    log('学習データ:', mix, f'合計 {sum(e["dur"] for e in entries) / 3600:.1f} 時間')
    val = am.read_manifest(f'{a.data}/manifests/eval_explore.jsonl')[:a.val_limit or None]
    if a.count_data:  # 数の学習では、数の文（探索側）も一緒に測って、いちばん良い所を選ぶ
        val += [e for e in am.read_manifest(f'{a.count_data}/manifests/eval_count.jsonl', root=f'{a.count_data}/shards')
                if e['side'] == 'explore'][:a.val_limit or None]
    if a.talk_data:  # 話し声を忘れていないかも測る（正解の代わりは、学習する前のモデルが書いた文）
        val += am.read_manifest(f'{a.talk_data}/manifests/eval_talk.jsonl', root=f'{a.talk_data}/shards')[:a.val_limit or None]
    shard_root = f'{a.data}/shards'

    world = a.devices if cuda else 1
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 2)
    workers = a.workers if a.workers >= 0 else max(1, ncpu // world)
    log(f'CPU {ncpu} コア → 1 GPU あたり読み込み・音響加工の並列プロセス {workers}（各 1 スレッド。取り合いを防ぐ）')

    def worker_init(_):
        # 音響シミュレーター（numpy/scipy）は 1 プロセス 1 スレッドで並列にする（スレッドを重ねると逆に遅くなる）
        os.environ['OMP_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
        torch.set_num_threads(1)
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(1)
        except Exception:  # noqa: BLE001
            pass

    class DM(pl.LightningDataModule):
        def train_dataloader(self):
            rank = self.trainer.global_rank if self.trainer else 0
            ds = am.ShardAudio(entries, shard_root, tok, train=True, seed=a.seed, p_behind=a.p_behind,
                                 hard=tuple(filter(None, a.hard.split(','))), p_hard=a.p_hard, **({'behind_db': tuple(map(float, a.behind_db.split(',')))} if a.behind_db else {}))
            self.sampler = am.DurationBatchSampler([e['dur'] for e in entries], batch_sec, seed=a.seed, rank=rank, world=world)
            self.sampler.epoch_fn = lambda: self.trainer.current_epoch if self.trainer else 0
            self.ds = ds
            return torch.utils.data.DataLoader(ds, batch_sampler=self.sampler, collate_fn=am.collate,
                                               num_workers=workers, persistent_workers=False, pin_memory=cuda,
                                               worker_init_fn=worker_init, prefetch_factor=6 if workers else None)

        def val_dataloader(self):
            rank = self.trainer.global_rank if self.trainer else 0
            ds = am.ShardAudio(val, shard_root, tok, train=False)
            # 検証は音声を切らずに全部聞かせる（12-20 までは 12 秒で切っていたので、長い文の後半が必ず脱落し、
            # 誤り率が実力より悪く出ていた）。バッチも実際の長さで組む
            smp = am.DurationBatchSampler([e['dur'] for e in val], 240, seed=1, rank=rank, world=world,
                                          pad_factor=1.0, pad_add=0.0, cap=None)
            return torch.utils.data.DataLoader(ds, batch_sampler=smp, collate_fn=am.collate, num_workers=1)

    dm = DM()
    steps_per_epoch = None

    def total_steps():
        nonlocal steps_per_epoch
        if steps_per_epoch is None:
            s = am.DurationBatchSampler([e['dur'] for e in entries], batch_sec, seed=a.seed, rank=0, world=world)
            steps_per_epoch = max(1, len(s) // a.accum)
        return a.max_steps or steps_per_epoch * a.epochs

    def configure_optimizers():
        opt = make_optimizer(enc_top, head, a.lr_enc, a.lr_head, enc_layers=enc_layers, llrd=a.llrd)
        T = total_steps()
        W = min(a.warmup, max(1, T // 10))

        g0, p0 = st.get('sched', [0, 0.0])

        def f(step):  # ウォームアップ → コサインで 5% まで（decoder/joint は作り直したばかりなので最初は小さく）
            # 進み具合は「全体のうちどこまで来たか」で数える。途中で 1 周のステップ数が変わっても（GPU の枚数・
            # バッチの大きさが変わった再開）、学習率の位置がずれない
            step = (p0 + (step - g0) / T) * T
            if step < W:
                return (step + 1) / W
            p = min(1.0, (step - W) / max(1, T - W))
            return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p))

        sch = torch.optim.lr_scheduler.LambdaLR(opt, f)
        model._optimizer, model._scheduler = opt, sch  # NeMo の training_step が学習率のログに参照する
        return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'interval': 'step'}}

    # 再開時に 1 周のステップ数が前回と違う場合（GPU 1 枚 → 2 枚、OOM でバッチ半分）: 途中まで進んだ epoch の位置と
    # 学習率の位置を新しい数え方に換算する（換算しないと、epoch の残りを飛ばしたり学習率が一気に下がったりする）
    total_steps()
    spe = steps_per_epoch
    ckpt0 = os.path.join(a.ckpt_dir, 'last.ckpt')
    if os.path.exists(ckpt0) and int(os.environ.get('LOCAL_RANK', '0')) == 0:
        old_spe = st.get('spe')
        if not old_spe:  # 記録が無い保存（12-20 の最初の実行）は GPU 1 枚・その時のバッチ秒数・その時のデータ（声を外す前）
            ck_meta = torch.load(ckpt0, map_location='cpu', weights_only=False, mmap=True).get('asr_meta', {})
            ent0 = entries if a.rl_data else build_entries(a.data, a.silence_frac, a.tts_frac, a.seed, a.limit or None)[0]
            s0 = am.DurationBatchSampler([e['dur'] for e in ent0], st.get('legacy_batch_sec') or ck_meta.get('batch_sec', batch_sec), seed=a.seed)
            old_spe = max(1, len(s0) // a.accum)
        if old_spe != spe:
            ck = torch.load(ckpt0, map_location='cpu', weights_only=False, mmap=True)
            gs = int(ck.get('global_step', 0))
            g0, p0 = st.get('sched', [0, 0.0])
            p_now = p0 + (gs - g0) / (old_spe * a.epochs)
            st['sched'] = [gs, p_now]
            try:
                cur = ck['loops']['fit_loop']['epoch_loop.batch_progress']['current']
                for k in list(cur):
                    cur[k] = int(cur[k] * spe / old_spe)
            except (KeyError, TypeError) as e:
                log('⚠️ 再開位置の換算ができませんでした（epoch の頭からやり直します）:', repr(e))
            torch.save(ck, ckpt0 + '.tmp'); os.replace(ckpt0 + '.tmp', ckpt0)
            del ck  # 学習のあいだ持ち続けない
            log(f'🔁 1 周のステップ数が {old_spe} → {spe} に変わったので、再開位置と学習率の位置を換算しました'
                f'（全体の {p_now * 100:.1f}% 地点, global_step {gs}）')
    st['spe'] = spe
    save_state()
    if a.val_every and not a.max_steps:  # 大きい GPU ほど 1 周の歩数が少ない（A100 で約 700）。どの GPU でも 1 周に 3 回は測る
        a.val_every = min(a.val_every, max(100, spe // 3))

    model.configure_optimizers = configure_optimizers
    if a.grpo:
        from asr import grpo
        terms = None
        tp = os.path.join(a.rl_data, 'rl_terms.json') if a.rl_data else ''
        if tp and os.path.exists(tp):
            terms = json.load(open(tp, encoding='utf-8')).get('terms') or None
        model.training_step = grpo.make_training_step(model, tok, terms, anchor=a.grpo_anchor, log_fn=log)
        log(f'🎯 報酬つきの学習（§4.3）: 候補 3 つ（そのまま／加工あり／正解）・重要語 {len(terms) if terms else "既定"} 語・手本の重み {a.grpo_anchor}')
    model.strict_loading = False

    if os.path.exists(lc):
        carry |= set(torch.load(lc, map_location='cpu', weights_only=False, mmap=True).get('state_dict', {}))
    ema_box = {'ema': None, 'load': None}  # 重みの平均（学習が始まってモデルが GPU に載ってから作る）

    def on_save_checkpoint(checkpoint):  # 凍結部分（元のモデルから変わらない重み）は保存しない
        checkpoint['state_dict'] = {k: v for k, v in checkpoint['state_dict'].items() if k.startswith(prefixes) or k in carry}
        checkpoint['asr_meta'] = {'tokenizer_vocab': tok.vocab_size, 'train_layers': a.train_layers, 'batch_sec': batch_sec, 'loss': loss_kind}
        ema = ema_box['ema']
        if ema is not None and ema.swapped:  # 平均した重みでの保存（best.ckpt）: 重みだけ。再開には使わない
            checkpoint['asr_meta']['ema'] = True
            for k in ('optimizer_states', 'lr_schedulers', 'loops', 'callbacks'):
                checkpoint.pop(k, None)
        elif ema is not None:
            checkpoint['ema'] = ema.state()

    model.on_save_checkpoint = on_save_checkpoint
    model.on_load_checkpoint = lambda checkpoint: ema_box.update(load=checkpoint.get('ema'))

    def weights_finite() -> bool:
        ps = [p for p in model.parameters() if p.requires_grad]
        return bool(torch.stack([torch.isfinite(p).all() for p in ps]).all()) if ps else True

    kept = {}      # この実行で保存した歩（どの GPU でも同じ値を持つ。片方だけ保存しようとすると、互いに待って固まる）

    def safe_save(trainer, name: str) -> bool:
        """学習中の重みが有限のときだけ保存する（壊れた重みで正常な last/best を上書きしない）"""
        if not weights_finite():
            log(f'🛑 重みに NaN/inf → {name} は保存しません（前回の正常な保存を残す）。学習を止めます')
            if trainer.is_global_zero:
                open(os.path.join(a.ckpt_dir, 'NAN'), 'w').write(str(trainer.global_step))
            trainer.should_stop = True
            return False
        # 別名で書いてから入れ替える（書いている途中で落ちたり、ドライブへの写しと重なったりしても、読める保存が必ず残る）
        dst = os.path.join(a.ckpt_dir, name)
        trainer.save_checkpoint(dst + '.tmp')
        kept[name] = trainer.global_step
        if trainer.is_global_zero:
            os.replace(dst + '.tmp', dst)
        if name == 'last.ckpt' and trainer.is_global_zero:
            st['gs'] = int(trainer.global_step)
            save_state()
        return True

    class Guard(Callback):
        """締切・heartbeat・定期保存・再開時のバッチ飛ばし・速度と VRAM のログ。"""

        def __init__(self):
            self.t0 = time.time()
            self.last_log = 0
            # 以前の記録は別の物差し（12-20: WER、その後: 12 秒で切った CER）→ 比べない
            self.best = st.get('best_val') if st.get('metric') == METRIC else None

        def on_train_epoch_start(self, trainer, pl_module):
            self.t_end = None

        def on_before_optimizer_step(self, trainer, pl_module, optimizer):
            # NaN/inf 対策: 勾配に非有限値があればこの更新を丸ごと飛ばす（grad=None の重みはオプティマイザが触らない）。
            # 1 回の inf 損失（例: 正解が空だけのバッチ）で学習中の全重みが NaN になり、そのまま保存・再開される事故を防ぐ。
            # DDP では勾配は全 rank で平均済み＝同じなので、判断も全 rank で一致する。16-mixed の GradScaler の
            # 桁あふれ（最初の数回は正常）もここで数えるが、続けて 50 回なら本物の異常として止める
            ps = [p for g in optimizer.param_groups for p in g['params'] if p.grad is not None]
            ok = bool(torch.stack([torch.isfinite(p.grad).all() for p in ps]).all()) if ps else True  # 同期は 1 回
            if ok:
                self.bad_run = 0
                return
            self.skipped = getattr(self, 'skipped', 0) + 1
            self.bad_run = getattr(self, 'bad_run', 0) + 1
            for p in ps:
                p.grad = None
            if trainer.is_global_zero and (self.skipped <= 5 or self.skipped % 100 == 0):
                log(f'⚠️ 勾配が NaN/inf → この更新を飛ばしました（累計 {self.skipped} 回・連続 {self.bad_run} 回, step {trainer.global_step}）')
            if self.bad_run >= 50:
                log('🛑 50 回続けて NaN/inf → 学習を止めます（最後の正常な last.ckpt から再開）')
                if trainer.is_global_zero:
                    open(os.path.join(a.ckpt_dir, 'NAN'), 'w').write(str(trainer.global_step))
                self.broken = True
                trainer.should_stop = True

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            now = time.time()
            if getattr(self, 't_end', None) is not None:
                self.wait = getattr(self, 'wait', 0.0) + (now - self.t_end)  # GPU がデータを待っていた時間（検証と保存は side に分ける）
            self.t_start = now

        def on_train_start(self, trainer, pl_module):
            if a.ema_decay > 0:
                ema = am.Ema(pl_module, prefixes, a.ema_decay, a.ema_every, None if (ema_gpu or not cuda) else 'cpu')
                back = ema.load(ema_box['load'])
                ema_box['ema'], ema_box['load'] = ema, None
                self.ema_gs = trainer.global_step
                log(f'📐 重みの平均を使います（{"続きから" if back else "今の重みから"}・{ema_bytes / 1e9:.1f}GB・{"RAM" if cuda and not ema_gpu else ema.dev.type}・'
                    f'更新 {a.ema_every} 回ごと）。検証・最良・判定は平均した重みです')
            bp = trainer.fit_loop.epoch_loop.batch_progress.current
            done = int(getattr(bp, 'completed', 0) or 0)
            if done:
                dm.sampler.skip = done
                log(f'⏯️ 再開: epoch {trainer.current_epoch} のバッチ {done} 個目から（global_step {trainer.global_step}）')

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            now = time.time()
            self.busy = getattr(self, 'busy', 0.0) + (now - getattr(self, 't_start', now))
            self.t_end = now
            self.side = getattr(self, 'side', 0.0)
            if a.heartbeat:
                try:
                    with open(a.heartbeat, 'w') as f:
                        f.write(str(time.time()))
                except OSError:
                    pass
            gs = trainer.global_step
            if ema_box['ema'] is not None and gs != self.ema_gs:
                self.ema_gs = gs
                ema_box['ema'].step()
            if trainer.is_global_zero and time.time() - self.last_log > 120:
                self.last_log = time.time()
                mem = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0
                loss = outputs['loss'].item() if isinstance(outputs, dict) and 'loss' in outputs else float('nan')
                sp = steps_per_epoch or 1
                el = (time.time() - self.t0) / 3600
                w, b = getattr(self, 'wait', 0.0), getattr(self, 'busy', 0.0)
                side = getattr(self, 'side', 0.0)
                wait_pct, side_pct = (100 * t / max(1e-6, w + b + side) for t in (w, side))
                g0_, p0_ = st.get('sched', [0, 0.0])
                pct = 100 * min(1.0, p0_ + (gs - g0_) / max(1, total_steps()))
                log(f'📈 epoch {trainer.current_epoch} step {gs}（全体の {pct:.1f}%・1周 {sp}）loss {loss:.3f} '
                    f'VRAMピーク {mem:.1f}GiB データ待ち {wait_pct:.0f}% 検証と保存 {side_pct:.0f}% 経過 {el:.2f}h'
                    + ('  ← CPU（音声の読み込み・加工）が追いついていない' if wait_pct > 30 else ''))
                self.wait = self.busy = self.side = 0.0
            if a.save_every and gs and gs % a.save_every == 0 and batch_idx % a.accum == a.accum - 1:
                t = time.time()
                safe_save(trainer, 'last.ckpt')
                self.t_end = time.time()
                self.side += self.t_end - t
            # 締切の判定は rank 0 の時計で決めて全 rank に配る（rank ごとにずれると片方だけ止まって相互待ちで固まる）
            late = bool(a.deadline) and batch_idx % 20 == 0 and trainer.strategy.broadcast(time.time() > a.deadline, src=0)
            if late:
                log('⏸️ 締切が来たので保存して止めます（次回はここから続き）')
                if safe_save(trainer, 'last.ckpt') and trainer.is_global_zero:
                    open(os.path.join(a.ckpt_dir, 'PAUSED'), 'w').write(str(gs))
                trainer.should_stop = True
            # 最後のバッチ: 検証の間隔の端数で、最後の（ふつう一番よい）重みが測られないまま終わるのを防ぐ
            if (trainer.fit_loop.epoch_loop.batch_progress.is_last_batch and trainer.current_epoch >= a.epochs - 1) or (a.max_steps and gs >= a.max_steps):
                trainer.should_stop = True  # 止める合図を出すと、Lightning が終わる前に検証を 1 回行う

        def on_validation_start(self, trainer, pl_module):
            self.t_val = time.time()
            if ema_box['ema'] is not None and not trainer.sanity_checking:
                ema_box['ema'].swap()

        def on_validation_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            try:
                self.after_validation(trainer)
            finally:
                self.t_end = time.time()
                self.side = getattr(self, 'side', 0.0) + self.t_end - self.t_val

        def after_validation(self, trainer):
            ema = ema_box['ema']
            if ema is not None and ema.swapped:
                ema.swap()  # 学習中の重みに戻す（last.ckpt はこちらで保存する）
            m = trainer.callback_metrics
            v = m.get('val_wer')
            if v is None:
                return
            v = float(trainer.strategy.broadcast(float(v), src=0))  # 最良かどうかを全 rank で同じに判断する
            if trainer.state.fn != 'fit':  # 学習前の実力（崩れたかどうかの物差し。採用するかは、最後の合否判定が決める）
                log(f'🔎 学習前: 探索セット（FLEURS dev）CER {v * 100:.2f}%')
                st['start_val'] = v
                save_state()
                return
            log(f'🔎 探索セット（FLEURS dev）CER {v * 100:.2f}%  step {trainer.global_step}')
            # 再開用の保存は大きいモデルで 1 回 30 秒近い → 直前（save-every 歩以内）に保存していれば、途中の検証では省く。終わりの検証では必ず保存する
            fresh = not trainer.should_stop and trainer.global_step - kept.get('last.ckpt', -10**9) < a.save_every and weights_finite()
            if not math.isfinite(v) or not (fresh or safe_save(trainer, 'last.ckpt')):
                return
            # 頭打ち・悪化の見張り（この区切り＝今の層の数での学習の中だけで数える）
            # 全 rank で同じ値を数える（v は配布済み）。rank 0 だけで数えると、2 枚のとき 2 枚目の一覧が空で落ち、止める判断もずれる
            hist = st.setdefault('phase_vals', [])
            hist.append(round(v, 5))
            save_state()  # 書くのは rank 0 だけ
            g0_, p0_ = st.get('sched', [0, 0.0])
            ref = min((x for x in (self.best, st.get('start_val')) if x is not None), default=None)
            why = stop_rule.verdict(hist, min(1.0, p0_ + (trainer.global_step - g0_) / max(1, total_steps())), ref, finishing=bool(a.rl_data))
            if why:
                log({'DIVERGED': '🛑 検証の誤り率が 3 回続けて、最良より大きく悪い → 止めます',
                     'PLATEAU': '⏹️ 頭打ち: 3 回続けて最良より悪く、最良の重みはもう入れ替わらない見込み' if a.rl_data else
                                '⏹️ 頭打ち: 直近 6 回の検証で、はっきりした改善なし'}[why] + f'（この区切りの最良 {min(hist) * 100:.2f}%）')
                if trainer.is_global_zero:
                    open(os.path.join(a.ckpt_dir, why), 'w').write(f'{a.train_layers} {v}')
                trainer.should_stop = True
            # 仕上げの段は、介護の言葉や「書かない」音も学ぶ。この検証（自然な声の文だけ）で差が誤差の内なら、長く学んだ重みを取る
            if self.best is None or v < self.best * (stop_rule.NEAR if a.rl_data else 1):
                near = self.best is not None and v >= self.best
                self.best = self.best if near else v
                if ema is not None:
                    ema.swap()  # 測ったのは平均した重み → 最良もそれを保存する
                saved = safe_save(trainer, 'best.ckpt')
                if ema is not None:
                    ema.swap()
                if saved and trainer.is_global_zero:
                    st['best_val'], st['best_step'] = self.best, trainer.global_step
                    st['metric'] = METRIC
                    save_state()
                    log(f'⭐ 最良を更新 CER {v * 100:.2f}%' + ('（差は誤差の内なので、長く学んだほうに入れ替え）' if near else ''))

    class DirectSave(TorchCheckpointIO):
        """保存を直接ファイルへ書き、読むときも使う所だけ読む。Lightning の標準は、保存の全体（全 24 層で約 5GB）を RAM の上に作るので、
        RAM が約 13GB の Colab（T4）では保存のたびに落ちるおそれがある。書きかけを読まれない工夫は safe_save がしている。"""

        def save_checkpoint(self, checkpoint, path, storage_options=None):
            torch.save(checkpoint, path)

        def load_checkpoint(self, path, *args, **kwargs):
            return torch.load(path, map_location='cpu', weights_only=False, mmap=True)

    trainer = pl.Trainer(
        accelerator='gpu' if cuda else 'cpu', devices=world if cuda else 1,
        strategy=DDPStrategy(timeout=timedelta(minutes=15)) if (cuda and world > 1) else 'auto',  # 相手が落ちたら15分で諦める
        precision='16-mixed' if cuda else '32-true',
        max_epochs=a.epochs, max_steps=a.max_steps or -1,
        accumulate_grad_batches=a.accum, gradient_clip_val=1.0,
        val_check_interval=a.val_every * a.accum if a.val_every else 1.0, check_val_every_n_epoch=None if a.val_every else 1,
        num_sanity_val_steps=0, logger=False, enable_checkpointing=False, enable_progress_bar=False,
        use_distributed_sampler=False, callbacks=[Guard()], plugins=[DirectSave()], log_every_n_steps=50,
    )
    for mark in ('PAUSED', 'OOM', 'NAN', 'PLATEAU', 'DIVERGED'):
        if os.path.exists(os.path.join(a.ckpt_dir, mark)) and int(os.environ.get('LOCAL_RANK', '0')) == 0:
            os.remove(os.path.join(a.ckpt_dir, mark))
    ckpt = os.path.join(a.ckpt_dir, 'last.ckpt')
    def oom_exit(msg):
        # どの rank で起きても印を残す（DDP では片方の rank だけが落ち、もう片方は終了コードを返さないことがあるため、
        # 親は終了コードではなくこの印で OOM を判断する）
        try:
            open(os.path.join(a.ckpt_dir, 'OOM'), 'w').write(msg)
        except OSError:
            pass
        log('💥 OOM: バッチを半分にして続きから再開してもらいます', msg)
        os._exit(EXIT_OOM)  # DDP の相手を待たずに即終了（相手は NCCL のタイムアウトで終わる）

    model.train()  # 凍結した層は評価の形に（apply_freeze）。Lightning は始めに呼ばないので、続きからの学習では凍結した層の統計が動いていた
    try:
        if am.native(model) and not os.path.exists(ckpt) and st.get('start_val') is None:
            trainer.validate(model, datamodule=dm, verbose=False)
            model.train()
        trainer.fit(model, datamodule=dm, ckpt_path=ckpt if os.path.exists(ckpt) else None)
    except torch.cuda.OutOfMemoryError as e:
        oom_exit(repr(e)[:200])
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            oom_exit(repr(e)[:200])
        raise
    if trainer.is_global_zero:
        paused = os.path.exists(os.path.join(a.ckpt_dir, 'PAUSED'))
        if os.path.exists(os.path.join(a.ckpt_dir, 'NAN')):
            log('🛑 NaN/inf で止めました（DONE にしない）', f'global_step {trainer.global_step}')
            sys.exit(EXIT_NAN)
        if not paused:
            open(os.path.join(a.ckpt_dir, 'DONE'), 'w').write(str(trainer.global_step))
        log('✅ 学習終了' if not paused else '⏸️ 一時停止', f'global_step {trainer.global_step}')


if __name__ == '__main__':
    main()
