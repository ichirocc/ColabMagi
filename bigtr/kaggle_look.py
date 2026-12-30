"""しまったモデルを、GPU を使わずにエンジンの側から確かめる（Kaggle の CPU の下見用。エンジンの python で動かす）。
  <エンジンの python> bigtr/kaggle_look.py <モデルの置き場> <モデルの id> <結果.json>
見る物（訳はしない。GPU の時間を使う前に、机上では分からない所を本物の部品で確かめる）:
  parts  … エンジンの部品が読み込めるか、版
  tok    … 言葉の区切り（トークナイザ）が読めるか、頼み方のひな形が作れるか（考える段を切れるか）、作り物の例文の長さ
  args   … まとめ訳が渡す設定（engine_offline.make_llm と同じ物）を、エンジンが受け付けるか
  config … エンジンが、しまったモデルの形（種類、精度、文の長さ）を読めるか
  llm    … そのまま立ち上げてみる。GPU が無いので必ず止まる。どこで止まったか（設定の誤りか、機械が無いからか）を見る
段ごとに結果を書き足す（途中で時間切れになっても、済んだ段は残る）。結果は数と、失敗の種類の名前と、部品が出した短い文だけ。"""
import json, os, signal, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = [('ja', 'ne', '明日の朝は九時に来てください。'), ('ja', 'vi', '昼ごはんは食べましたか。'),
           ('ne', 'ja', 'म भोलि बिहान आउँछु।'), ('vi', 'ja', 'Tôi hơi mệt một chút.')]      # 作り物の例文（kaggle_job.sample_lines と同じ）


def fail(e, t0):
    return {'ok': False, 'kind': type(e).__name__, 'msg': str(e)[:300], 's': round(time.time() - t0, 1)}


def main(d, model, out, gpus=2, llm_s=150):
    fake = os.environ.get('MAGI_FAKE_MODS')            # 机上の試験のときだけ: 偽の部品の置き場
    sys.path[:0] = [p for p in (fake, HERE) if p]
    R = {'model': model}

    def save():
        json.dump(R, open(out, 'w'))
    t0 = time.time()
    try:
        import torch, transformers, vllm
        R['parts'] = {'ok': True, 'vllm': vllm.__version__, 'torch': torch.__version__, 'transformers': transformers.__version__,
                      'cuda': bool(torch.cuda.is_available()), 's': round(time.time() - t0, 1)}
    except Exception as e:
        R['parts'] = fail(e, t0)
        save()
        return R
    save()

    import engine_offline, engine_vllm
    t0 = time.time()
    try:
        tok = transformers.AutoTokenizer.from_pretrained(d)
        lens, closed, how = [], [], None
        for src, tgt, text in SAMPLES:
            msg = [{'role': 'user', 'content': engine_vllm.chat_prompt(src, tgt, text)}]
            try:
                p, how = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False), 'think_off'
            except TypeError:
                p, how = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True), 'plain'
            off = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            lens.append(len(tok.encode(p)))
            closed.append([p != off, p.rstrip().endswith('</think>')])     # 考える段を切る指定が効いたか（ひな形が変わるか、閉じた形で終わるか）
        R['tok'] = {'ok': True, 'how': how, 'lens': lens, 'think': closed, 'room': [engine_offline.LADDER[0]['max_model_len'] - n - 8 for n in lens],
                    's': round(time.time() - t0, 1)}
    except Exception as e:
        R['tok'] = fail(e, t0)
    save()

    t0 = time.time()
    kw = {}
    try:
        spec = {m['id']: m for m in json.load(open(os.path.join(HERE, 'models.json'), encoding='utf-8'))['models']}.get(model) or {}
        real, vllm.LLM = vllm.LLM, lambda **k: kw.update(k)             # まとめ訳が渡す設定を、そのまま受け取る（立ち上げない）
        try:
            engine_offline.make_llm(d, spec, gpus, engine_offline.LADDER[0], 'prefetch')
        finally:
            vllm.LLM = real
        from vllm.engine.arg_utils import EngineArgs
        import dataclasses, inspect
        named = set(inspect.signature(real.__init__).parameters)
        fields = {f.name for f in dataclasses.fields(EngineArgs)}
        R['args'] = {'ok': not (set(kw) - named - fields), 'n': len(kw), 'unknown': sorted(set(kw) - named - fields), 'keys': sorted(kw)}
    except Exception as e:
        R['args'] = fail(e, t0)
    save()

    t0 = time.time()
    try:
        from vllm.engine.arg_utils import EngineArgs
        ea = EngineArgs(**kw)
        R['config'] = {'ok': True, 'steps': {}}
        for name in ('create_load_config', 'create_model_config'):
            t1 = time.time()
            try:
                c = getattr(ea, name)()
                got = {k: str(getattr(c, k, None))[:40] for k in ('safetensors_load_strategy', 'load_format', 'dtype', 'max_model_len', 'architecture',
                                                                   'quantization', 'model_type') if getattr(c, k, None) is not None}
                R['config']['steps'][name] = dict(ok=True, s=round(time.time() - t1, 1), **got)
            except Exception as e:
                R['config']['steps'][name] = fail(e, t1)
                R['config']['ok'] = False
    except Exception as e:
        R['config'] = fail(e, t0)
    save()

    t0 = time.time()
    try:                                                 # GPU が無いので、ここは必ず止まる。止まり方が「設定の誤り」でないことを見る
        def late(*a):
            raise TimeoutError('no answer in %d s' % llm_s)
        signal.signal(signal.SIGALRM, late)
        signal.alarm(llm_s)
        try:
            real(**kw)
            R['llm'] = {'ok': True, 'kind': 'started', 's': round(time.time() - t0, 1)}
        finally:
            signal.alarm(0)
    except BaseException as e:
        R['llm'] = fail(e, t0)
        R['llm']['bad_args'] = isinstance(e, TypeError) or 'unexpected keyword' in str(e) or 'extra_forbidden' in str(e)
    save()
    return R


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
    os._exit(0)                                          # 立ち上げかけた部品の後片付けで止まらないように、書いたらすぐ終わる
