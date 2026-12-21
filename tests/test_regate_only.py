import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'runner'))
import colab_run


def _mk(tmp, fails, sem_newer=True):
    os.makedirs(tmp / 'adapter_reboot_v2')
    a = tmp / 'adapter_reboot_v2' / 'adapter_model.safetensors'
    a.write_bytes(b'x')
    s = tmp / 'stat_eval_semantic_adapter_reboot_v2.json'
    s.write_text(json.dumps({'guard': {'ok': False, 'fails': fails}}), encoding='utf-8')
    now = time.time()
    os.utime(a, (now - 100, now - 100))
    os.utime(s, (now, now) if sem_newer else (now - 200, now - 200))
    return str(tmp)


def test_regate_when_only_unmeasured(tmp_path):
    assert colab_run.regate_only(_mk(tmp_path, ['未測定の条件あり（判定役 LLM 未測定）→ この環境では合格にしない']))


def test_no_regate_when_really_lost(tmp_path):
    assert colab_run.regate_only(_mk(tmp_path, ['判定役 LLM で本番が有意に優勢'])) == ''


def test_no_regate_when_candidate_changed(tmp_path):
    assert colab_run.regate_only(_mk(tmp_path, ['未測定の条件あり'], sem_newer=False)) == ''


def test_no_regate_without_files(tmp_path):
    assert colab_run.regate_only(str(tmp_path)) == ''
