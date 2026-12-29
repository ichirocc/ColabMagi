"""llama.cpp（llama-server）でモデルを動かす係。vLLM が入らない機械（Kaggle の T4 など）の替え。python3 bigtr/test_llama.py
受け口は vLLM と同じ形（OpenAI の /v1）なので、訳す側は VllmEngine をそのまま使う。変わるのは起動とモデルのファイル（GGUF）だけ。
先行の例から: GPU 2 枚は既定の「層ごと」（layer）で分ける。「テンソルごと」（tensor）は llama.cpp が試験中としている分け方で、
flash attention と量子化しない KV が要る。MAGI_SPLIT=tensor で切り替えて試せる（既定は layer）。
/health は読み込みの間も 200 を返すので、中身の status が ok になるまで待つ。"""
import glob, json, os, subprocess, urllib.request
import engine_vllm

SPLITS = ('layer', 'tensor', 'none')


class LlamaEngine(engine_vllm.VllmEngine):
    def __init__(self, specs, work='/content/bigtr', bin_dir=None, split=None, **kw):
        super().__init__(specs, work=work, **kw)
        self.bin_dir = bin_dir or os.environ.get('MAGI_LLAMA_BIN', '')
        self.split = split or os.environ.get('MAGI_SPLIT', 'layer')
        if self.split not in SPLITS:
            self.split = 'layer'
        if 'start' not in kw:
            self._start = self._spawn

    def gguf(self, model, path):
        want = (self.specs[model].get('gguf') or {}).get('file')
        if want and os.path.exists(os.path.join(path, want)):
            return os.path.join(path, want)
        found = sorted(glob.glob(os.path.join(path, '*.gguf')))
        if not found:
            raise RuntimeError('no gguf')
        return found[0]

    def command(self, model, path):
        cmd = [os.path.join(self.bin_dir, 'llama-server'), '-m', self.gguf(model, path), '--alias', model,
               '--host', '127.0.0.1', '--port', str(self.port),
               '-ngl', '99', '-c', '8192', '-np', '8',      # 8 口 x 1024 = 仲立ちが 1 度に送る数と 1 文の上限
               '--seed', '0', '--split-mode', self.split]
        if self.split == 'tensor':                           # 試験中の分け方に要る設定（llama.cpp の docs/multi-gpu.md）
            cmd += ['-fa', 'on', '-ctk', 'f16', '-ctv', 'f16']
        return cmd

    def _spawn(self, model, path):
        env = dict(os.environ, LD_LIBRARY_PATH=self.bin_dir + ':' + os.environ.get('LD_LIBRARY_PATH', ''))   # 一緒に置いた .so を見つけさせる
        log = open(f'{self.work}/vllm.log', 'ab')            # 記録の名前は vLLM と同じ（diag が読む）
        return subprocess.Popen(self.command(model, path), stdout=log, stderr=subprocess.STDOUT, env=env)

    def _alive(self):
        try:
            with urllib.request.urlopen(self.base + '/health', timeout=2) as r:
                return r.status == 200 and json.loads(r.read().decode('utf-8')).get('status') == 'ok'
        except Exception:
            return False
