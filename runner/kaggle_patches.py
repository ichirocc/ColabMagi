"""Kaggle の無料 GPU（T4・1回12時間）向けの補助。パイプライン本体（pipeline/）は書き換えず、実行時に差し込む。

環境変数で有効化（Kaggle の起動スクリプトだけが設定する。Colab やローカルでは何も変わらない）:
  MAGI_DEADLINE    : この UNIX 時刻を過ぎたら、学習を安全に止める（チェックポイントを保存してから止める）
  MAGI_RESUME_DIR  : 止めたときのチェックポイントの置き場所。次回はここから続きを学習する
  MAGI_FLAG_DIR    : fp16 が不安定だったときに NO_FP16 の印を書く場所（次回の起動スクリプトが読んで fp32 にする）
  MAGI_DDP_DEVICES : '0,1' のように 2 つ以上なら、大きな学習（Trainer.train）だけを子プロセス（runner/ddp_train.py）で
                     その GPU 全部を使って DDP で行う。失敗したら印（NO_DDP）を残し、その場で 1 枚の学習に戻す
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


_PIPE = {'mod': None}
DDP_MIN_ROWS = 3000  # これより小さい学習（ループの補習など）は子プロセスの起動・モデル読込の手間の方が大きいので 1 枚で


def _rank0() -> bool:
    try:
        import torch.distributed as dist
        return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
    except Exception:  # noqa: BLE001
        return True


def _barrier() -> None:
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    except Exception:  # noqa: BLE001
        pass


def _any_rank(flag: bool) -> bool:
    """DDP の全プロセスで同じ判断にする（時間上限の判定が 1 ステップずれると、片方だけ止まって固まるため）。"""
    try:
        import torch
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            dev = torch.device('cuda', torch.cuda.current_device()) if (torch.cuda.is_available() and dist.get_backend() == 'nccl') else 'cpu'
            t = torch.tensor([1 if flag else 0], device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            return bool(t.item())
    except Exception:  # noqa: BLE001
        pass
    return flag


def _res_usage() -> str:
    """いまの資源の使い方（GPU メモリの最大使用率・RAM・CPU 負荷）を 1 行で。取れない値は省く。"""
    out = []
    try:
        import torch
        if torch.cuda.is_available():
            d = torch.cuda.current_device()
            tot = torch.cuda.get_device_properties(d).total_memory
            out.append(f'GPU メモリ最大 {torch.cuda.max_memory_reserved(d) / tot:.0%}')
    except Exception:  # noqa: BLE001
        pass
    try:
        mi = dict(ln.split(':', 1) for ln in open('/proc/meminfo') if ':' in ln)
        tot, avail = int(mi['MemTotal'].split()[0]), int(mi['MemAvailable'].split()[0])
        out.append(f'RAM {(tot - avail) / tot:.0%}')
        out.append(f'CPU 負荷 {os.getloadavg()[0] / (os.cpu_count() or 1):.0%}')
    except Exception:  # noqa: BLE001
        pass
    return '・'.join(out)


def _ddp_devices() -> list:
    devs = [d for d in (os.environ.get('MAGI_DDP_DEVICES') or '').split(',') if d.strip()]
    return devs if len(devs) >= 2 and os.environ.get('MAGI_DDP_CHILD') != '1' else []


_TL_STATE = {'off': os.environ.get('MAGI_TARGET_LOGITS') == '0', 'said': False}


def target_only_loss(trainer, model, inputs, num_items_in_batch=None):
    """訳文（labels != -100）の位置だけ語彙の出力（lm_head）を計算して損失を出す。
    PLaMo は語彙が大きく、プロンプト側まで全位置の logits（バッチ×長さ×語彙, fp32）を作るのが GPU メモリと計算の大半を占める。
    数式は同じ（次トークン予測の交差エントロピーを訳文の位置で平均 / Trainer が件数で割る場合はその和）。
    使えない形のときは None を返す（呼び出し元が元の計算を使う）。"""
    import torch
    import torch.nn.functional as F
    labels = inputs.get('labels')
    if _TL_STATE['off'] or labels is None or getattr(trainer, 'label_smoother', None) is not None \
            or getattr(trainer, 'compute_loss_func', None) is not None:
        return None
    unwrapped = trainer.accelerator.unwrap_model(model) if hasattr(trainer, 'accelerator') else model
    head = unwrapped.get_output_embeddings() if hasattr(unwrapped, 'get_output_embeddings') else None
    if head is None:
        return None
    nxt = labels[:, 1:]
    sel = torch.zeros_like(labels, dtype=torch.bool)
    sel[:, :-1] = nxt != -100
    tgt = torch.zeros_like(labels)
    tgt[:, :-1] = nxt
    tgt = tgt[sel]
    fired = []

    def _pre(_m, args, kwargs):
        h = args[0] if args else kwargs.get('input')
        if h is None or h.dim() != 3 or h.shape[:2] != sel.shape:
            return None
        fired.append(1)
        h = h[sel].unsqueeze(0)
        return ((h,) + tuple(args[1:]), kwargs) if args else ((), {**kwargs, 'input': h})

    hd = head.register_forward_pre_hook(_pre, with_kwargs=True)
    try:
        out = model(**{k: v for k, v in inputs.items() if k != 'labels'})
    finally:
        hd.remove()
    logits = out['logits'] if isinstance(out, dict) else out[0]
    if not fired or logits.shape[1] != tgt.numel():
        if not _TL_STATE['said']:
            print('ℹ️ [MAGI] 訳文位置だけの損失計算はこのモデルでは使えません → 通常の計算', flush=True)
            _TL_STATE['said'] = True
        _TL_STATE['off'] = True
        return None
    if not _TL_STATE['said']:
        print(f'⚡ [MAGI] 損失は訳文の位置だけで計算（全 {sel.numel()} 位置のうち {int(sel.sum())}）→ GPU メモリと計算を節約', flush=True)
        _TL_STATE['said'] = True
    lg = logits[0].float()
    if getattr(trainer, 'model_accepts_loss_kwargs', False) and num_items_in_batch is not None:
        loss = F.cross_entropy(lg, tgt, reduction='sum') / num_items_in_batch
        args = trainer.args
        if getattr(args, 'average_tokens_across_devices', False):
            tp = trainer.get_tp_size() if hasattr(trainer, 'get_tp_size') else 1
            sc = trainer.accelerator.num_processes // tp
            loss = loss * (sc if args.n_gpu <= 1 else args.n_gpu)
    else:
        loss = F.cross_entropy(lg, tgt) if tgt.numel() else lg.sum() * 0.0
    return loss


def _ddp_train(trainer, saved: str):
    """親プロセス側: いまの LoRA・データ・設定を書き出し、torchrun で runner/ddp_train.py を起動して 2 枚で学習する。
    戻り値: TrainOutput（成功）/ None（使えない・失敗 → 呼び出し元が 1 枚で学習する）。時間上限なら TimeBudgetExceeded。"""
    import dataclasses, pickle, socket, subprocess, sys, tempfile
    import torch
    devs = _ddp_devices()
    model = trainer.model
    why = ('GPU が 2 枚ない' if not devs else 'パイプライン未登録' if _PIPE['mod'] is None
           else 'LoRA でない' if not hasattr(model, 'peft_config') else '学習データなし' if trainer.train_dataset is None
           else f'行数が少ない({len(trainer.train_dataset)}<{DDP_MIN_ROWS})' if len(trainer.train_dataset) < DDP_MIN_ROWS
           else f'データ形式 {type(trainer.train_dataset).__name__}' if not hasattr(trainer.train_dataset, 'save_to_disk') else '')
    if why:
        if devs:
            print(f'ℹ️ [MAGI] この学習は 1 枚で行います（{why}）', flush=True)
        return None
    from transformers.trainer_callback import TrainerState
    from transformers.trainer_utils import TrainOutput
    from peft import set_peft_model_state_dict
    tmp = tempfile.mkdtemp(prefix='magi_ddp_', dir=os.path.dirname(os.path.normpath(trainer.args.output_dir)) or None)
    try:
        adp = os.path.join(tmp, 'adapter')
        model.save_pretrained(adp)
        trainer.train_dataset.save_to_disk(os.path.join(tmp, 'train'))
        ev = None
        if trainer.eval_dataset is not None and hasattr(trainer.eval_dataset, 'save_to_disk'):
            ev = os.path.join(tmp, 'eval')
            trainer.eval_dataset.save_to_disk(ev)
        args_kw = {f.name: getattr(trainer.args, f.name) for f in dataclasses.fields(trainer.args) if f.init}
        drop = next((m.p for n, m in model.named_modules() if isinstance(m, torch.nn.Dropout) and 'lora_dropout' in n), None)
        es = [(cb.early_stopping_patience, cb.early_stopping_threshold) for cb in trainer.callback_handler.callbacks
              if type(cb).__name__ == 'EarlyStoppingCallback']
        pc = model.peft_config[getattr(model, 'active_adapter', 'default')]
        mod = _PIPE['mod']
        spec = {'pipe_dir': os.path.dirname(os.path.abspath(mod.__file__)), 'pipe_mod': mod.__name__,
                'base': pc.base_model_name_or_path, 'dtype': str(next(model.parameters()).dtype).replace('torch.', ''),
                'adapter': adp, 'train': os.path.join(tmp, 'train'), 'eval': ev, 'args': args_kw, 'dropout': drop,
                'grad_ckpt': bool(getattr(model, 'is_gradient_checkpointing', False)), 'early_stop': es,
                'lr_ratio': float(getattr(type(trainer), '_magi_lr_ratio', 1.0)), 'result': os.path.join(tmp, 'result'),
                'cpu': devs[0] == 'cpu'}
        spec_p = os.path.join(tmp, 'spec.pkl')
        with open(spec_p, 'wb') as f:
            pickle.dump(spec, f)
        with socket.socket() as so:
            so.bind(('127.0.0.1', 0))
            port = so.getsockname()[1]
        env = dict(os.environ, MAGI_DDP_CHILD='1')
        if not spec['cpu']:
            env['CUDA_VISIBLE_DEVICES'] = ','.join(devs)
        dev = next(model.parameters()).device
        model.to('cpu')  # 親の重みを GPU から退かして、子の 1 枚目に場所を空ける
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f'🧮 [MAGI] {len(devs)} 枚の GPU で学習します（子プロセス・DDP）: {os.path.basename(os.path.normpath(trainer.args.output_dir))}', flush=True)
        for _try in range(3):
            cmd = [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node', str(len(devs)), '--master_addr', '127.0.0.1',
                   '--master_port', str(port), os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ddp_train.py'), spec_p]
            rc = subprocess.call(cmd, env=env)
            a = spec['args']
            if rc == 0 or not os.path.isfile(spec['result'] + '.oom') or int(a.get('per_device_train_batch_size') or 1) <= 2:
                break
            # GPU メモリ不足: 1 枚あたりのバッチを半分・勾配累積を倍にして（実効バッチは同じ）2 枚のままやり直す
            os.remove(spec['result'] + '.oom')
            a['per_device_train_batch_size'] = max(1, int(a['per_device_train_batch_size']) // 2)
            a['gradient_accumulation_steps'] = int(a.get('gradient_accumulation_steps') or 1) * 2
            a['per_device_eval_batch_size'] = max(1, int(a.get('per_device_eval_batch_size') or 8) // 2)
            with open(spec_p, 'wb') as f:
                pickle.dump(spec, f)
            with socket.socket() as so:
                so.bind(('127.0.0.1', 0))
                port = so.getsockname()[1]
            print(f"⚠️ [MAGI] 2 枚の学習で GPU メモリ不足 → 1 枚あたりのバッチ {a['per_device_train_batch_size']}・勾配累積 "
                  f"{a['gradient_accumulation_steps']} で 2 枚のままやり直します", flush=True)
        model.to(dev)
        if rc == 75 or os.path.isfile(spec['result'] + '.paused'):
            print('⏸️ [MAGI] 時間上限の手前で停止（2 枚の学習）。次回はここから再開します', flush=True)
            raise TimeBudgetExceeded(f'{trainer.args.output_dir} (ddp)')
        res = spec['result']
        if rc != 0 or not os.path.isfile(os.path.join(res, 'trainer_state.json')):
            flag_dir = os.environ.get('MAGI_FLAG_DIR')
            if flag_dir:
                os.makedirs(flag_dir, exist_ok=True)
                open(os.path.join(flag_dir, 'NO_DDP'), 'w').write(f'rc={rc}')
            os.environ['MAGI_DDP_DEVICES'] = ''
            print(f'⚠️ [MAGI] 2 枚の学習に失敗（終了コード {rc}）→ この場で 1 枚の学習に切り替えます（次回以降も 1 枚）', flush=True)
            return None
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(os.path.join(res, 'adapter_model.safetensors')))
        trainer.state = TrainerState.load_from_json(os.path.join(res, 'trainer_state.json'))
        info = json.load(open(os.path.join(res, 'result.json')))
        print(f"✅ [MAGI] 2 枚の学習が完了（step {info['global_step']}）→ ベストの重みを読み込みました", flush=True)
        return TrainOutput(info['global_step'], info['training_loss'], info.get('metrics') or {})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


GEN2_MIN_PROMPTS = 300  # これより少ない翻訳は、2 枚目でモデルを読み込む手間の方が大きいので 1 枚で


def _make_translate_2gpu(orig):
    """翻訳（生成）を 2 枚の GPU で分担する。前半は親（1 枚目）、後半は子プロセス（2 枚目, runner/gen_child.py）で同時に訳す。
    子が失敗したら後半も親が訳す（結果は同じ）。以降の翻訳も 1 枚に戻す。"""
    def _translate(cur_model, tokenizer, prompts, stop_ids, init_bs, max_new_toks=192, pad_cache=None, label='', log_every=0):
        import pickle, subprocess, sys, tempfile
        devs = _ddp_devices()
        prompts = list(prompts)
        if len(devs) < 2 or len(prompts) < GEN2_MIN_PROMPTS or _PIPE['mod'] is None or os.environ.get('MAGI_GEN2_OFF') == '1':
            return orig(cur_model, tokenizer, prompts, stop_ids, init_bs, max_new_toks=max_new_toks, pad_cache=pad_cache,
                        label=label, log_every=log_every)
        k = len(prompts) // 2
        tmp = tempfile.mkdtemp(prefix='magi_gen2_')
        proc = None
        try:
            adp = None
            if hasattr(cur_model, 'peft_config'):
                adp = os.path.join(tmp, 'adapter')
                cur_model.save_pretrained(adp)
                pc = cur_model.peft_config[getattr(cur_model, 'active_adapter', 'default')]
                base_name = pc.base_model_name_or_path
            else:
                base_name = getattr(cur_model.config, '_name_or_path', '')
            mod = _PIPE['mod']
            spec = {'pipe_dir': os.path.dirname(os.path.abspath(mod.__file__)), 'pipe_mod': mod.__name__, 'base': base_name,
                    'dtype': str(next(cur_model.parameters()).dtype).replace('torch.', ''), 'adapter': adp,
                    'prompts': prompts[k:], 'stop_ids': list(stop_ids), 'init_bs': init_bs, 'max_new_toks': max_new_toks,
                    'label': f'{label}:2枚目' if label else '2枚目', 'out': os.path.join(tmp, 'preds.json'), 'cpu': devs[0] == 'cpu'}
            spec_p = os.path.join(tmp, 'spec.pkl')
            with open(spec_p, 'wb') as f:
                pickle.dump(spec, f)
            env = dict(os.environ, MAGI_DDP_CHILD='1')
            if not spec['cpu']:
                env['CUDA_VISIBLE_DEVICES'] = devs[1]
            print(f'🧮 [MAGI] 翻訳を 2 枚の GPU で分担: {label or ""} {len(prompts)} 問（1枚目 {k} / 2枚目 {len(prompts) - k}）', flush=True)
            proc = subprocess.Popen([sys.executable, '-u', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gen_child.py'), spec_p], env=env)
            first = list(orig(cur_model, tokenizer, prompts[:k], stop_ids, init_bs, max_new_toks=max_new_toks, pad_cache=pad_cache,
                              label=label, log_every=log_every))
            while proc.poll() is None:
                _beat()
                time.sleep(5)
            rc = proc.returncode
            second = json.load(open(spec['out'], encoding='utf-8')) if rc == 0 and os.path.isfile(spec['out']) else None
            if second is None or len(second) != len(prompts) - k:
                os.environ['MAGI_GEN2_OFF'] = '1'
                print(f'⚠️ [MAGI] 2 枚目の翻訳に失敗（終了コード {rc}）→ 後半も 1 枚目で訳します（以降の翻訳も 1 枚）', flush=True)
                second = list(orig(cur_model, tokenizer, prompts[k:], stop_ids, init_bs, max_new_toks=max_new_toks,
                                   pad_cache=pad_cache, label=label, log_every=log_every))
            return first + list(second)
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
            shutil.rmtree(tmp, ignore_errors=True)
    _translate._magi_gen2 = True
    return _translate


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
    if pipeline_module is not None:
        _PIPE['mod'] = pipeline_module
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
        import transformers.training_args as _tamod
        _tamod.TrainingArguments = _TAfp16

    # --- 時間上限ガード＋途中再開: Trainer を差し替える ---
    if (deadline or resume_dir) and not getattr(transformers.Trainer, '_magi_patched', False):
        _Tr = transformers.Trainer

        class _Guard(TrainerCallback):
            def __init__(self):
                self.hit = False
                self.bad = 0

            def on_train_begin(self, args, state, control, **kw):
                self.t0 = time.time()
                return control

            def on_log(self, args, state, control, logs=None, **kw):
                # 速度の記録: 学習 loss の 4 回に 1 回、経過時間と 1 周あたりの見込みを出す（2 枚か 1 枚かも）
                if logs and 'loss' in logs and state.is_world_process_zero and getattr(self, 't0', 0):
                    self.nlog = getattr(self, 'nlog', 0) + 1
                    if self.nlog % 4 == 1 and state.epoch:
                        mins = (time.time() - self.t0) / 60
                        ws = int(os.environ.get('WORLD_SIZE') or 1)
                        print(f'⏱️ [MAGI] 学習 {state.global_step}/{state.max_steps} 歩（{state.epoch:.2f} 周）: '
                              f'経過 {mins:.1f} 分・1 周あたり約 {mins / state.epoch:.0f} 分・GPU {ws} 枚・{_res_usage()}', flush=True)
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
                if resume_dir and state.is_world_process_zero:
                    _sync_ckpts(args.output_dir, os.path.join(resume_dir, os.path.basename(os.path.normpath(args.output_dir))))
                return control

            def on_prediction_step(self, args, state, control, **kw):
                _beat()  # 評価中も「動いている」と番犬に知らせる
                return control

            def on_step_end(self, args, state, control, **kw):
                _beat()
                if deadline and _any_rank(time.time() >= deadline):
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

            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                if not return_outputs or self.args.prediction_loss_only:
                    loss = target_only_loss(self, model, inputs, num_items_in_batch)
                    if loss is not None:
                        return (loss, {'loss': loss}) if return_outputs else loss
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)

            def _magi_saved(self):
                name = os.path.basename(os.path.normpath(self.args.output_dir))
                return os.path.join(resume_dir, name) if resume_dir else ''

            def train(self, *a, **kw):
                saved = self._magi_saved()
                if saved and os.path.isfile(os.path.join(saved, 'COMPLETED')):
                    # 前回この学習は最後まで終わっている → 学習せずに結果（ベストの重みと履歴）だけ戻す
                    return self._magi_restore_completed(saved)
                if 'resume_from_checkpoint' not in kw and _ddp_devices():
                    out = _ddp_train(self, saved)  # T4x2: 2 枚で学習（使えない・失敗なら None → 下の 1 枚の学習へ）
                    if out is not None:
                        return out
                if saved and 'resume_from_checkpoint' not in kw and _latest_ckpt(saved):
                    if _rank0():
                        if os.path.isdir(self.args.output_dir):
                            shutil.rmtree(self.args.output_dir)
                        _sync_ckpts(saved, self.args.output_dir)
                    _barrier()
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
                if saved and _rank0() and _latest_ckpt(self.args.output_dir):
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
        # transformers 5 の遅延読み込みでは `from transformers import Trainer` が transformers.trainer.Trainer を
        # 直接返すため、そちらも差し替える（以前はここが漏れていて、パイプラインの学習に時間上限ガード・再開・2 枚の学習が効いていなかった）
        import transformers.trainer as _tmod
        _tmod.Trainer = _MagiTrainer

    # --- 生成（loop/gate の翻訳）を fp16 autocast で ---
    if use_fp16 and pipeline_module is not None and not getattr(pipeline_module._translate_batched_safe, '_magi_patched', False):
        _orig = pipeline_module._translate_batched_safe

        def _translate_fp16(*a, **kw):
            with torch.autocast('cuda', dtype=torch.float16):
                return _orig(*a, **kw)
        _translate_fp16._magi_patched = True
        pipeline_module._translate_batched_safe = _translate_fp16

    # --- 翻訳（loop/gate）を 2 枚の GPU で分担（T4x2・MAGI_DDP_DEVICES があるときだけ） ---
    if pipeline_module is not None and _ddp_devices() and hasattr(pipeline_module, '_translate_batched_safe') \
            and not getattr(pipeline_module._translate_batched_safe, '_magi_gen2', False):
        pipeline_module._translate_batched_safe = _make_translate_2gpu(pipeline_module._translate_batched_safe)

    print(f"🔧 [MAGI] Kaggle 補助: fp16={use_fp16} / モデル版={model_rev.split('@')[-1][:7] or '最新'} / 時間上限={'あり' if deadline else 'なし'}"
          f"（残り {max(0, deadline - time.time()) / 3600:.1f} 時間） / 再開={'あり' if resume_dir else 'なし'}", flush=True)
    return info
