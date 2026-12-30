"""本物の声での比べ方（asr/ne_real.py）の、正解の文の作り方と、比べる形。"""
import os
import sys

import pytest

pytest.importorskip('numpy')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asr import ne_real as nr  # noqa: E402


def test_marks_are_removed_and_endings_stay_on_the_word():
    assert nr.clean('हरू चाहिँ अर्थ(Earth)-मा आयो <laughter>') == 'हरू चाहिँ अर्थमा आयो'
    assert nr.clean('एलियन्स(Aliens)-हरू एउटा मुभी(movie) देखाए') == 'एलियन्सहरू एउटा मुभी देखाए'
    assert nr.clean('मेरा-नाम-जोकर (Mera Naam Joker) देखाइदिन्छु') == 'मेरा-नाम-जोकर देखाइदिन्छु'


def test_endings_written_twice_count_once():
    assert nr.clean('पार्टीहरू (parties)-हरू मोबाइलमा(mobile) - मा') == 'पार्टीहरू मोबाइलमा'
    assert nr.clean('एकजना (1)-जना राजेश (Rajesh) राजेश') == 'एकजना राजेश राजेश'


def test_turns_without_unclear_or_overlapping_speech():
    def turn(a, b, text):
        return {'start_time': a, 'end_time': b, 'transcript': text}
    rec = [turn(0, 4, 'अफिस(office)-मा छु'), turn(3.9, 8, 'राम्रो छ'), turn(20, 24, 'हो <unintelligible>'), turn(30, 34, 'एक'), turn(31, 34, 'दुई'), turn(40, 40.5, 'हो')]
    assert [x[2:] for x in nr.turns(rec)] == [('अफिसमा छु', ['अफिस']), ('राम्रो छ', [])]


def test_same_meaning_counts_as_right():
    assert nr.form('सन् १९९०, दुई पटक।') == nr.form('सन् १९ सय ९० २ पटक')
    assert nr.said('एक सय') == nr.said('सय') == nr.said('१००') and nr.said('सुन्ने') == nr.said('शून्य') != nr.said('एक')
    assert nr.distance('क ख ग'.split(), 'क ग'.split()) == 1
