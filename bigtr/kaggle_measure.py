"""エンジンのしまい方と、つなぐ時間の測定（Kaggle の CPU で動かす。GPU もモデルも使わない）。結果は $OUT/check.txt（数字と設定だけ）。
  cd bigtr && python kaggle_measure.py
測る物: 入れる時間 → tar にまとめる時間と大きさ（8 本、1 本、圧縮あり）→ 並べて展開する時間 → 展開した物の読み込み。合計の時間をつかむための実測。"""
import json, os, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kaggle_env

OUT = os.environ.get('OUT', '/tmp')
W = os.environ.get('MAGI_MEASURE_DIR', '/tmp/magi_measure')
R = {}


def save():
    open(OUT + '/check.txt', 'w').write(json.dumps(R, ensure_ascii=False))


def sh(cmd, t=900):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=t)
        return [p.returncode, round(time.time() - t0, 1), ((p.stdout or '') + (p.stderr or ''))[-400:]]
    except Exception as e:
        return [-1, round(time.time() - t0, 1), type(e).__name__]


def drop():
    return sh('sync; echo 3 > /proc/sys/vm/drop_caches')[0]


def main(fake_run=None):
    shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
    R['tools'] = {x: bool(shutil.which(x)) for x in ('zstd', 'pigz', 'lz4', 'unsquashfs', 'squashfuse', 'aria2c')}
    R['cpu'] = os.cpu_count()
    R['mem_gb'] = round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1)
    R['py'] = sys.version.split()[0]
    R['mounts'] = sh('df -hT /kaggle/input /kaggle/working /tmp 2>&1 | tail -4; mount | grep -i -E "kaggle|fuse" | cut -c1-160 | head -8')[2]
    R['input'] = sorted(os.listdir('/kaggle/input'))[:10] if os.path.isdir('/kaggle/input') else None
    save()
    # 1) しまう（入れる + 8 本の tar）と、つなぐ（空の置き場 + 並べて展開）= 本番と同じ道
    R['store'] = kaggle_env.store(W + '/s8', run=fake_run, build=W + '/build')
    save()
    if not R['store'].get('ok'):
        return
    R['drop_caches'] = drop()
    R['install'] = kaggle_env.install(W + '/env', W + '/s8', run=fake_run)
    R['install'].pop('py', None)
    py, site = W + '/env/bin/python', W + '/env/lib/python' + kaggle_env.PYV + '/site-packages'
    R['import'] = sh(py + ' -c "import time; t=time.time(); import vllm, torch, runai_model_streamer; print(vllm.__version__, torch.__version__, round(time.time()-t,1))"')
    R['import2'] = sh(py + ' -c "import time; t=time.time(); import vllm, torch; print(round(time.time()-t,1))"')
    save()
    # 2) 比べる: 1 本の tar、圧縮した 8 本
    for name, kw in [('s1', dict(shards=1)), ('z8', dict(shards=8, zst=True))]:
        if kw.get('zst') and not R['tools']['zstd']:
            continue
        p = kaggle_env.pack(site, W + '/' + name, **kw)
        d = drop()
        u = kaggle_env.unpack(W + '/' + name, W + '/x_' + name)
        R[name] = {'pack': p, 'unpack': u, 'drop': d}
        shutil.rmtree(W + '/x_' + name, ignore_errors=True)
        save()
    # 3) この機械の円盤の速さ（比べるための物差し）
    R['disk_write'] = sh('dd if=/dev/zero of=%s/z.bin bs=16M count=128 conv=fdatasync 2>&1 | tail -1' % W)
    drop()
    R['disk_read'] = sh('dd if=%s/z.bin of=/dev/null bs=16M 2>&1 | tail -1' % W)
    R['read_tar'] = sh('cat %s/s8/engine*.tar | wc -c' % W)
    save()
    shutil.rmtree(W, ignore_errors=True)


if __name__ == '__main__':
    main()
