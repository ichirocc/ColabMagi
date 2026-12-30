# v2: 別名 magi-tpu-test2 で再登録（2026-12-20）
"""Kaggle の TPU（TpuV5E8・週 20 時間の別枠）で PLaMo-3 0.8B の LoRA 学習と翻訳が動くか・どれくらい速いかを測る小さなテスト。
ユーザー 2026-12-20「TPU を活用する」。GPU の週枠（ASR と共有）を使わずに翻訳の学習を進められるかを決めるための材料。
結果は /kaggle/working/tpu_probe.json（Actions の kaggle-tpu-probe.yml が回収して表示する）。本番・magi-store には一切触れない。"""
import json
import os
import subprocess
import sys
import time
import traceback

OUT = '/kaggle/working/tpu_probe.json' if os.path.isdir('/kaggle/working') else '/tmp/tpu_probe.json'
MODEL = 'pfnet/plamo-3-translate-0.8b'
REV = '81cf269eda669a128657aae7337fe6518eda772a'
T0 = time.time()
R = {'steps': [], 'errors': []}


def save():
    R['elapsed_s'] = round(time.time() - T0, 1)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(R, f, ensure_ascii=False, indent=1)


def step(name):
    def deco(fn):
        def run(*a, **k):
            t = time.time()
            print(f'=== {name}', flush=True)
            try:
                v = fn(*a, **k)
                R['steps'].append({'name': name, 'ok': True, 'sec': round(time.time() - t, 1)})
                return v
            except Exception as e:  # noqa: BLE001
                R['steps'].append({'name': name, 'ok': False, 'sec': round(time.time() - t, 1), 'error': f'{type(e).__name__}: {str(e)[:400]}'})
                R['errors'].append(traceback.format_exc()[-2000:])
                traceback.print_exc()
                return None
            finally:
                save()
        return run
    return deco


def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (p.stdout + p.stderr)[-3000:]


@step('環境')
def env():
    R['python'] = sys.version.split()[0]
    R['pip'] = sh("pip list 2>/dev/null | grep -iE '^(torch|torch-xla|torch_xla|jax|jaxlib|libtpu|transformers|peft|accelerate) '")
    R['tpu_env'] = {k: v for k, v in os.environ.items() if 'TPU' in k or 'XLA' in k}
    print(R['pip'])


@step('torch_xla')
def xla():
    try:
        import torch_xla  # noqa: F401
    except ImportError:
        import torch
        v = torch.__version__.split('+')[0]
        R['xla_install'] = sh(f"pip install -q 'torch_xla[tpu]=={v}' -f https://storage.googleapis.com/libtpu-releases/index.html")
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    R['torch_xla'] = torch_xla.__version__
    R['devices'] = [str(d) for d in xm.get_xla_supported_devices()]
    try:
        R['world'] = xr.global_runtime_device_count()
    except Exception:  # noqa: BLE001
        pass
    print('XLA devices', R['devices'])


@step('transformers 更新')
def deps():
    R['pip_install'] = sh(f"{sys.executable} -m pip install -q -U 'transformers>=4.56' peft accelerate sentencepiece safetensors huggingface-hub")
    import transformers, peft
    R['versions'] = {'transformers': transformers.__version__, 'peft': peft.__version__}


@step('モデル読込（bf16・TPU 1 チップ）')
def load():
    import torch
    import torch_xla.core.xla_model as xm
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = xm.xla_device()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, trust_remote_code=True, dtype=torch.bfloat16)
    # transformers の「kernels」連携は xla を知らず、train()/eval() で ValueError になる（12-20 のお試しはここで止まった）。使わない設定にする
    for _mod in m.modules():
        if getattr(_mod, '_use_kernels', False) or hasattr(type(_mod), 'use_kernels'):
            try:
                object.__setattr__(_mod, '_use_kernels', False)
            except Exception:
                pass
    R['use_kernels_off'] = True
    m.config.use_cache = False
    R['n_params_m'] = round(sum(p.numel() for p in m.parameters()) / 1e6, 1)
    return tok, m.to(dev), dev


@step('LoRA 学習（bs 8 × 256 トークン・固定形）')
def train(tok, m, dev, n_steps=30, bs=8, L=256):
    import torch
    import torch_xla.core.xla_model as xm
    from peft import LoraConfig, get_peft_model
    pm = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules='all-linear', task_type='CAUSAL_LM'))
    opt = torch.optim.AdamW([p for p in pm.parameters() if p.requires_grad], lr=1e-4)
    text = '介護の現場では、利用者さんの体調を毎朝確認します。熱は三十七度二分でした。 ' * 40
    ids = tok(text, return_tensors='pt').input_ids[:, :L]
    x = ids.repeat(bs, 1).to(dev)
    times = []
    pm.train()
    for s in range(n_steps):
        t = time.time()
        loss = pm(input_ids=x, labels=x).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        xm.mark_step()
        lv = float(loss.detach().cpu())  # 同期（時間を正しく測る）
        times.append(time.time() - t)
        if s in (0, 1, 2, 5, 10, n_steps - 1):
            print(f'step {s} loss {lv:.4f} {times[-1]:.2f}s', flush=True)
    steady = times[5:]
    R['train'] = {'bs': bs, 'seq': L, 'first_step_s': round(times[0], 1), 'steady_step_s': round(sum(steady) / len(steady), 3),
                  'tokens_per_s_1chip': round(bs * L / (sum(steady) / len(steady)), 1), 'last_loss': lv}
    return pm


@step('翻訳（貪欲・8 文・最大 48 トークン）')
def gen(tok, pm, dev):
    import torch
    import torch_xla.core.xla_model as xm
    pm.eval()
    srcs = ['薬を飲んでから、少し横になってください。', '急いで一人で移乗してはいけません。', '今朝は熱が38度ありました。',
            'お尻のところが赤くなっています。', 'आज बिहान ज्वरो अठतीस डिग्री थियो।', 'Hôm nay bà ăn được 70% bữa trưa.',
            '車椅子のブレーキをかけてください。', 'ご飯は半分くらい食べました。']
    tls = ['ne', 'ne', 'vi', 'ne', 'ja', 'ja', 'vi', 'ne']
    prompts = [f"<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:msg|>{s}<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{t}<|plamo:msg|>"
               for s, t in zip(srcs, tls)]
    tok.padding_side = 'left'
    b = tok(prompts, return_tensors='pt', padding='max_length', max_length=64, truncation=True).to(dev)
    out = {}
    for name, kw in (('cache', {'use_cache': True}), ('no_cache', {'use_cache': False})):
        try:
            t = time.time()
            with torch.no_grad():
                g = pm.generate(**b, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id, **kw)
            xm.mark_step()
            g = g.cpu()
            t1 = time.time() - t
            t = time.time()
            with torch.no_grad():
                g = pm.generate(**b, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id, **kw)
            xm.mark_step()
            g = g.cpu()
            out[name] = {'first_s': round(t1, 1), 'second_s': round(time.time() - t, 1),
                         'samples': [tok.decode(x[b['input_ids'].shape[1]:], skip_special_tokens=True)[:120] for x in g[:3]]}
        except Exception as e:  # noqa: BLE001
            out[name] = {'error': f'{type(e).__name__}: {str(e)[:300]}'}
        print(name, out[name], flush=True)
        save()
    R['generate'] = out


def main():
    env()
    if xla() is None and not R.get('torch_xla'):
        R['verdict'] = 'torch_xla が使えない'
        save()
        return
    deps()
    got = load()
    if not got:
        save()
        return
    tok, m, dev = got
    pm = train(tok, m, dev)
    if pm is not None:
        gen(tok, pm, dev)
    save()
    print('TPU_PROBE', json.dumps({k: R.get(k) for k in ('torch_xla', 'devices', 'train', 'elapsed_s')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
