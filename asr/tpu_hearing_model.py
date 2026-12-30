"""tpu-hearing-model.yml: one model of the public list tpu-g5-hearing-N replaced by one with real weights.
The new files go up first, the list after them, the replaced file is deleted last: a phone never reads a list whose files are missing."""
import glob, gzip, hashlib, json, os, shutil, subprocess, tarfile
import numpy as np

J = json.load(open('tools/tpu_hearing_model.json'))
REPO, TAG, NAME = os.environ['GITHUB_REPOSITORY'], J['tag'], J['name']
W, R = '/tmp/w', '/tmp/r'

def sh(*a): return subprocess.run(a, check=True, stdout=subprocess.PIPE, text=True).stdout

def meta(p):
    b = open(p, 'rb').read()
    return {'name': os.path.basename(p), 'size': len(b), 'sha256': hashlib.sha256(b).hexdigest()}

def compiled():
    slug, want = f"{os.environ['KAGGLE_USERNAME']}/{J['slug']}", f'{NAME}_Google_Tensor_G5.tflite'
    names = [l.split(',')[0] for l in sh('kaggle', 'datasets', 'files', slug, '--page-size', '200', '--csv').splitlines()[1:]]
    f = [n for n in names if n.endswith('/' + want)] or [n for n in names if n == 'url.zip']
    print('taken', f, flush=True)
    sh('kaggle', 'datasets', 'download', slug, '-f', f[0], '-p', W + '/c', '-o', '-q')
    for z in glob.glob(W + '/c/*.zip'): shutil.unpack_archive(z, W + '/c')
    return [p for p in glob.glob(W + '/c/**/' + want, recursive=True) if os.path.isfile(p)][0]

def main():
    from ai_edge_litert.interpreter import Interpreter
    for d in (W + '/c', W + '/src', W + '/k', R): os.makedirs(d, exist_ok=True)
    sh('gh', 'release', 'download', J['source'], '-R', REPO, '-D', W + '/src')
    sh('gh', 'release', 'download', TAG, '-R', REPO, '-D', W, '-p', 'manifest.json')
    orig = f'{W}/src/{NAME}.tflite'
    assert meta(orig)['sha256'] == J['sha256'], 'not the file its owner named'
    tpu = shutil.copy(compiled(), R)
    it = Interpreter(model_path=orig, num_threads=4)
    (sig, io), = it.get_signature_list().items()
    r = it.get_signature_runner(sig)
    ins = r.get_input_details()
    out = io['outputs'][0]
    width = int(r.get_output_details()[out]['shape'][-1])
    tarfile.open(W + '/src/check.tar.gz').extractall(W + '/k', filter='data')
    expect = []
    for c in json.load(open(W + '/k/clips.json')):
        n = c['name']
        x = {k: np.frombuffer(gzip.open(f'{W}/k/{n}_{k}.f32.gz').read(), '<f4') for k in ins}
        y = np.frombuffer(gzip.open(f'{W}/k/{n}_output.f32.gz').read(), '<f4')
        out_n = c['out_n'] * width   # frames there, values in the list
        z = r(**{k: v.reshape(ins[k]['shape']) for k, v in x.items()})[out].ravel()[:out_n]
        cos = float(y[:out_n] @ z / np.linalg.norm(y[:out_n]) / np.linalg.norm(z))
        print(n, c['out_n'], 'cos', round(cos, 6), flush=True)
        assert len(y) >= out_n and cos > .995, n
        up = {k: shutil.copy(f'{W}/k/{n}_{k}.f32.gz', R) for k in [*ins, 'output']}
        expect.append({'name': n, 'out_n': out_n, 'inputs': {k: meta(up[k]) for k in ins}, 'output': meta(up['output'])})
    m = json.load(open(W + '/manifest.json'))
    i = [x['name'] for x in m['models']].index(J['replaces'])
    old = m['models'][i]
    m['models'][i] = {'name': NAME, 'tpu': meta(tpu), 'expect': expect, 'signatures': [{'sig': sig, 'outputs': [out], 'inputs': [
        {'name': k, 'n': int(np.prod(d['shape'])), 'shape': [int(s) for s in d['shape']], 'dtype': np.dtype(d['dtype']).name} for k, d in ins.items()]}]}
    print(json.dumps({k: v for k, v in m['models'][i].items() if k != 'expect'}), [x['name'] for x in m['models']], flush=True)
    shutil.copy(W + '/src/LICENSE.txt', f'{R}/LICENSE_{NAME}.txt')
    have = {a['name'] for a in json.loads(sh('gh', 'release', 'view', TAG, '-R', REPO, '--json', 'assets'))['assets']}
    files = sorted(glob.glob(R + '/*'))
    assert not have & {os.path.basename(f) for f in files}, 'names already taken'
    json.dump(m, open(W + '/manifest.json', 'w'), indent=1)
    if J.get('dry'): return print('dry run:', len(files), 'files')
    sh('gh', 'release', 'upload', TAG, '-R', REPO, *files)
    sh('gh', 'release', 'upload', TAG, '-R', REPO, '--clobber', W + '/manifest.json')
    notes = json.loads(sh('gh', 'release', 'view', TAG, '-R', REPO, '--json', 'body'))['body']
    open(W + '/notes.md', 'w').write(notes + '\n\n' + J['note'] + '\n')
    sh('gh', 'release', 'edit', TAG, '-R', REPO, '-F', W + '/notes.md')
    sh('gh', 'release', 'delete-asset', TAG, old['tpu']['name'], '-R', REPO, '-y')

if __name__ == '__main__': main()
