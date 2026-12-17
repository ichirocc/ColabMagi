"""Kaggle の無料 GPU（T4・1回12時間）向けの補助。パイプライン本体（pipeline/）は書き換えず、実行時に差し込む。

環境変数で有効化（Kaggle の起動スクリプトだけが設定する。Colab やローカルでは何も変わらない）:
  MAGI_DEADLINE    : この UNIX 時刻を過ぎたら、学習を安全に止める（チェックポイントを保存してから止める）
  MAGI_RESUME_DIR  : 止めたときのチェックポイントの置き場所。次回はここから続きを学習する
  MAGI_FLAG_DIR    : fp16 が不安定だったときに NO_FP16 の印を書く場所（次回の起動スクリプトが読んで fp32 にする）
  MAGI_FP16        : '1' なら、bf16 が使えない GPU（T4）で fp16 混合精度を使う（学習・評価・生成）
                     重みは fp32 のまま、計算だけ fp16（AMP）。bf16 が使える GPU では何もしない

止めたときは TimeBudgetExceeded を送出する。run_stage.py がそれを受けて「一時停止」として結果を残す。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import time


class TimeBudgetExceeded(Exception):
    """Kaggle の時間上限の手前で学習を止めた（RuntimeError ではないので、パイプラインの OOM 再試行には捕まらない）。"""


class Fp16Unstable(TimeBudgetExceeded):
    """fp16 で loss が inf/NaN になった。印（NO_FP16）を残して一時停止し、次回は fp32 で続きから再開する。"""


def _finite(v) -> bool:
    try:
        return float(v) == float(v) and abs(float(v)) != float('inf')
    except (TypeError, ValueError):
        return True


def _latest_ckpt(d: str):
    cks = [c for c in glob.glob(os.path.join(d, 'checkpoint-*')) if os.path.isfile(os.path.join(c, 'trainer_state.json'))]
    return max(cks, key=lambda c: int(c.rsplit('-', 1)[1])) if cks else None


def _sync_ckpts(src: str, dst: str) -> None:
    """src の checkpoint-* を dst に写す（新しいものだけ・一時名から rename で原子的に）。src に無いものは dst から消す。
    途中で強制終了されても dst に壊れた checkpoint が残らない。"""
    if not os.path.isdir(src):
        return
    os.makedirs(dst, exist_ok=True)
    want = {os.path.basename(c) for c in glob.glob(os.path.join(src, 'checkpoint-*'))
            if os.path.isfile(os.path.join(c, 'trainer_state.json'))}
    for name in sorted(want):
        if not os.path.isdir(os.path.join(dst, name)):
            tmp = os.path.join(dst, f'.tmp-{name}')
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(os.path.join(src, name), tmp)
            os.rename(tmp, os.path.join(dst, name))
    for c in glob.glob(os.path.join(dst, 'checkpoint-*')) + glob.glob(os.path.join(dst, '.tmp-*')):
        if os.path.basename(c) not in want:
            shutil.rmtree(c, ignore_errors=True)


def _beat() -> None:
    hb = os.environ.get('MAGI_HEARTBEAT')
    if hb:
        try:
            with open(hb, 'a'):
                os.utime(hb, None)
        except OSError:
            pass


def apply(pipeline_module=None) -> dict:
    deadline = float(os.environ.get('MAGI_DEADLINE') or 0)
    resume_dir = os.environ.get('MAGI_RESUME_DIR') or ''
    want_fp16 = os.environ.get('MAGI_FP16') == '1'
    model_rev = os.environ.get('MAGI_MODEL_REVISION') or ''  # 'モデルID@コミット'
    info = {'deadline': deadline, 'resume_dir': resume_dir, 'fp16': False, 'model_revision': model_rev}
    if not (deadline or resume_dir or want_fp16 or model_rev):
        return info

    import torch
    import transformers
    from transformers import TrainerCallback

    # --- ベースモデルの版を固定: from_pretrained(モデルID) に revision を足す（remote code も同じ版になる） ---
    if '@' in model_rev:
        mid, rev = model_rev.split('@', 1)
        for cls_name in ('AutoTokenizer', 'AutoConfig', 'AutoModelForCausalLM', 'AutoModel'):
            cls = getattr(transformers, cls_name, None)
            if cls is None or getattr(cls.from_pretrained, '_magi_patched', False):
                continue
            orig = cls.from_pretrained.__func__

            def _fp(klass, name, *a, _orig=orig, **kw):
                if name == mid and not kw.get('revision'):
                    kw['revision'] = rev
                return _orig(klass, name, *a, **kw)
            _fp._magi_patched = True
            cls.from_pretrained = classmethod(_fp)

    has_cuda = torch.cuda.is_available()
    bf16_ok = has_cuda and torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    use_fp16 = want_fp16 and has_cuda and not bf16_ok
    info['fp16'] = use_fp16

    # --- fp16 混合精度（T4）: TrainingArguments(fp16=False, bf16=False) を fp16=True に差し替える ---
    if use_fp16 and not getattr(transformers.TrainingArguments, '_magi_patched', False):
        _TA = transformers.TrainingArguments

        class _TAfp16(_TA):
            _magi_patched = True

            def __init__(self, *a, **kw):
                if not kw.get('bf16') and not kw.get('fp16'):
                    kw['fp16'] = True
                super().__init__(*a, **kw)
        _TAfp16.__name__ = 'TrainingArguments'
        transformers.TrainingArguments = _TAfp16

    # --- 時間上限ガード＋途中再開: Trainer を差し替える ---
    if (deadline or resume_dir) and not getattr(transformers.Trainer, '_magi_patched', False):
        _Tr = transformers.Trainer

        class _Guard(TrainerCallback):
            def __init__(self):
                self.hit = False
                self.bad = 0

            def on_log(self, args, state, control, logs=None, **kw):
                # fp16 で桁あふれ: 学習 loss が3回続けて、または評価 loss が1回でも inf/NaN → fp32 に切り替えるため止める
                if not use_fp16 or not logs:
                    return control
                if not _finite(logs.get('eval_loss', 0.0)):
                    self.bad = 99
                elif 'loss' in logs:
                    self.bad = 0 if _finite(logs['loss']) else self.bad + 1
                if self.bad >= 3:
                    flag_dir = os.environ.get('MAGI_FLAG_DIR') or resume_dir
                    if flag_dir:
                        os.makedirs(flag_dir, exist_ok=True)
                        open(os.path.join(flag_dir, 'NO_FP16'), 'w').write(json.dumps(logs, default=str))
                    print(f'⚠️ [MAGI] fp16 で loss が inf/NaN（{logs}）→ 止めて、次回は fp32 で続きから再開します', flush=True)
                    raise Fp16Unstable(f'fp16 unstable at step {state.global_step}')
                return control

            def on_save(self, args, state, control, **kw):
                # 保存のたびに再開用の置き場へ写す → 固まって打ち切られても、最後に保存した所から再開できる
                if resume_dir:
                    _sync_ckpts(args.output_dir, os.path.join(resume_dir, os.path.basename(os.path.normpath(args.output_dir))))
                return control

            def on_prediction_step(self, args, state, control, **kw):
                _beat()  # 評価中も「動いている」と番犬に知らせる
                return control

            def on_step_end(self, args, state, control, **kw):
                _beat()
                if deadline and time.time() >= deadline:
                    self.hit = True
                    control.should_save = True           # このステップで必ずチェックポイントを保存
                    control.should_training_stop = True  # その後に止める
                return control

        class _MagiTrainer(_Tr):
            _magi_patched = True

            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self._magi_guard = _Guard()
                self.add_callback(self._magi_guard)

            def _magi_saved(self):
                name = os.path.basename(os.path.normpath(self.args.output_dir))
                return os.path.join(resume_dir, name) if resume_dir else ''

            def train(self, *a, **kw):
                saved = self._magi_saved()
                if saved and os.path.isfile(os.path.join(saved, 'COMPLETED')):
                    # 前回この学習は最後まで終わっている → 学習せずに結果（ベストの重みと履歴）だけ戻す
                    return self._magi_restore_completed(saved)
                if saved and 'resume_from_checkpoint' not in kw and _latest_ckpt(saved):
                    if os.path.isdir(self.args.output_dir):
                        shutil.rmtree(self.args.output_dir)
                    _sync_ckpts(saved, self.args.output_dir)
                    kw['resume_from_checkpoint'] = _latest_ckpt(self.args.output_dir)
                    print(f"⏯️ [MAGI] 前回の続きから学習を再開: {kw['resume_from_checkpoint']}", flush=True)
                try:
                    out = super().train(*a, **kw)
                except Fp16Unstable:
                    self._magi_keep(saved, completed=False)  # それまでの（inf/NaN より前の）チェックポイントを残す
                    raise
                self._magi_keep(saved, completed=not self._magi_guard.hit)
                if self._magi_guard.hit:
                    print(f'⏸️ [MAGI] 時間上限の手前で停止（step {self.state.global_step}）。次回はここから再開します', flush=True)
                    raise TimeBudgetExceeded(f'{self.args.output_dir} step {self.state.global_step}')
                return out

            def _magi_keep(self, saved, completed):
                if saved and _latest_ckpt(self.args.output_dir):
                    _sync_ckpts(self.args.output_dir, saved)
                    if completed:
                        with open(os.path.join(saved, 'COMPLETED'), 'w') as f:
                            json.dump({'best': self.state.best_model_checkpoint, 'step': self.state.global_step}, f)

            def _magi_restore_completed(self, saved):
                from transformers.trainer_callback import TrainerState
                from transformers.trainer_utils import TrainOutput
                if os.path.isdir(self.args.output_dir):
                    shutil.rmtree(self.args.output_dir)
                shutil.copytree(saved, self.args.output_dir)
                last = _latest_ckpt(self.args.output_dir)
                self.state = TrainerState.load_from_json(os.path.join(last, 'trainer_state.json'))
                best = self.state.best_model_checkpoint or last
                if best and not os.path.isdir(best):
                    best = os.path.join(self.args.output_dir, os.path.basename(best))
                self._load_from_checkpoint(best)  # LoRA アダプター（ベスト）の重みを戻す
                print(f'⏭️ [MAGI] この学習は前回完了済み → 学習を省略し、ベスト {os.path.basename(best)} を復元', flush=True)
                return TrainOutput(self.state.global_step, 0.0, {})

        _MagiTrainer.__name__ = 'Trainer'
        transformers.Trainer = _MagiTrainer

    # --- 生成（loop/gate の翻訳）を fp16 autocast で ---
    if use_fp16 and pipeline_module is not None and not getattr(pipeline_module._translate_batched_safe, '_magi_patched', False):
        _orig = pipeline_module._translate_batched_safe

        def _translate_fp16(*a, **kw):
            with torch.autocast('cuda', dtype=torch.float16):
                return _orig(*a, **kw)
        _translate_fp16._magi_patched = True
        pipeline_module._translate_batched_safe = _translate_fp16

    print(f"🔧 [MAGI] Kaggle 補助: fp16={use_fp16} / モデル版={model_rev.split('@')[-1][:7] or '最新'} / 時間上限={'あり' if deadline else 'なし'}"
          f"（残り {max(0, deadline - time.time()) / 3600:.1f} 時間） / 再開={'あり' if resume_dir else 'なし'}", flush=True)
    return info
