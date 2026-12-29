"""アプリ → Kaggle の形（kaggle_job.py）の机上検証。作った本文を、偽の git の代わりに手元の写しで実際に走らせる。python3 bigtr/test_kaggle_job.py"""
import json, os, subprocess, sys, tempfile
TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOP + '/bigtr')
import kaggle_job
b = kaggle_job.push_body('someone', kaggle_job.sample_lines(), echo=True)
assert b['isPrivate'] is True and b['kernelType'] == 'script' and 'machineShape' not in b and 'kernelDataSources' not in b   # 試しは GPU なし
g = kaggle_job.push_body('someone', kaggle_job.sample_lines('qwen32'), stores=['someone/a', 'someone/b'])
assert g['machineShape'] == 'NvidiaTeslaT4' and g['kernelDataSources'] == ['someone/a', 'someone/b'] and g['isPrivate'] is True
compile(g['text'], 'job', 'exec')
tricky = ["'''\\\n\"\"\" %s %d", 'नेपाली 🙂']                                     # 引用符や絵文字が入っても本文がこわれない
ns = {}; exec(kaggle_job.script(tricky, True).split('ECHO')[0], ns); assert ns['REQ'] == tricky
d = tempfile.mkdtemp()
t = b['text'].replace('"/tmp/magi_src"', repr(TOP)).replace('subprocess.run("git init', 'dict(a="git init').replace('/kaggle/working', d).replace('/tmp/requests.jsonl', d + '/req.jsonl')
r = subprocess.run([sys.executable, '-c', t], capture_output=True, text=True)
st = json.loads(r.stdout.strip().split('\n')[-1]); assert st['bad'] == 0 and st['left'] == 0, (r.stdout, r.stderr)
got = {x['id']: x for x in map(json.loads, open(d + '/replies.jsonl', encoding='utf-8')) if x.get('id', '').startswith('s')}
assert len(got) == 4 and got['s0']['text'].startswith('試し（ja→ne）: 明日'), got
assert 'key' not in b['text'].lower() and 'token' not in b['text'].lower()
print('kaggle_job: 9 件 OK')
