"""アプリと同じ道筋で訳す道具（tools/app_form.py、tools/appform/）の、モデルも Java も要らない所を確かめる。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'tools'), os.path.join(HERE, '..', 'tools', 'appform')]
import app_form as A  # noqa: E402
import check_app as C  # noqa: E402

with open(os.path.join(HERE, '..', 'tools', 'appform', 'AppForm.java'), encoding='utf-8') as f:
    OURS = f.read()


def _flag(name, value):
    return ('System.setProperty("jane.%s", String.valueOf(androidx.preference.PreferenceManager.getDefaultSharedPreferences(global)\n'
            '        .getBoolean("%s", %s)));\n' % (name, name, value))


def _app(extra='', **flags):
    on = {**{k: 'true' for k in ('jaPhrases', 'userGlossary', 'fixedTerms', 'neRequests', 'viWords', 'jaTone')}, 'safetyCheck': 'false', **flags}
    return ''.join(_flag(k, v) for k, v in on.items()) + '\n'.join(a + extra + b for a, b in C.PARTS)


def test_part_ids_do_not_overlap():
    d = os.path.join(HERE, '..', 'tools')
    choose, final = (A.read_ids(os.path.join(d, A.PARTS[p])) for p in ('choose', 'final'))
    assert (len(choose), len(final), len(choose & final)) == (2456, 4992, 0)


def test_esc_round_trip():
    for s in ('a\tb\nc\\n\r', '\\', '37.5度\\t'):
        assert A.unesc(A.esc(s)) == s and '\t' not in A.esc(s) and '\n' not in A.esc(s)


def test_same_way_as_the_app():
    assert C.check(_app(), OURS) == []


def test_other_default_or_new_rule_is_found():
    assert any('safetyCheck' in x for x in C.check(_app(safetyCheck='true'), OURS))
    assert any('newFlag' in x for x in C.check(_app(newFlag='true'), OURS))
    assert any('ViNew.fix' in x for x in C.check(_app(extra=' nie.translator.rtranslator.jane.ViNew.fix(x) '), OURS))


def test_app_with_its_own_vietnamese_class():
    app = ''.join(_flag(k, 'false' if k == 'safetyCheck' else 'true') for k in C.our_flags(OURS)) + '.jane.JaViTranslator.read(' + '\n'.join(a + b for a, b in C.NEW_PARTS)
    vi = '\n'.join(a + ' ViNormalizer.forViJa(t); ' + b for a, b in C.NEW_VI_PARTS)
    assert C.check(app, OURS, vi) == []
    assert any('ViNew.fix' in x for x in C.check(app, OURS, vi.replace('ViNormalizer.forViJa', 'ViNew.fix')))
