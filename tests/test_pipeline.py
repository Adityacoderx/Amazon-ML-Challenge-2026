"""Unit tests for the normaliser, the metric, the decoding helpers and the output validator.

    python3 -m pytest tests -q          (or: python3 tests/test_pipeline.py)
No data files or GPU are needed.
"""
import contextlib
import io
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import er_boost as E  # noqa: E402
import normalize as N  # noqa: E402
import validate_outputs as V  # noqa: E402
from evaluate import f05  # noqa: E402


# ------------------------------------------------------------------ names
def test_ocr_repair_and_legal_suffix():
    assert N.norm_name('5hivam Traders Pvt. Ltd.') == ('shivam traders private limited', 'shivam traders')


def test_legal_suffix_swap_gives_same_core():
    a = N.norm_name('>> Metropo1itan Dental P.C.')
    b = N.norm_name('Metropolitan Dental LLC')
    assert a[1] == b[1] == 'metropolitan dental'
    assert a[0] != b[0]  # the full name keeps the legal form


def test_domain_style_and_phone_number():
    assert N.norm_name('DREAMIMPEXPRIVATE.COM')[1] == 'dreamimpexprivate'
    assert N.norm_name('Sunrise Foods Inc - 2619418299') == ('sunrise foods inc', 'sunrise foods')


def test_french_legal_form():
    assert N.norm_name('Boulangerie Dupont SARL')[1] == 'boulangerie dupont'


def test_native_script_with_learned_table():
    raw = 'शिवम ट्रेडर्स'  # Devanagari "shivam traders"
    try:
        N.set_translit({})
        assert N.norm_name(raw)[1] == 'sivm tredrs'            # anyascii alone
        N.set_translit({'sivm': 'shivam', 'tredrs': 'traders'})  # entries learned from training pairs
        assert N.norm_name(raw)[1] == 'shivam traders'
    finally:
        N.set_translit({})


# ------------------------------------------------------------------ addresses
def test_address_ordinals_states_and_order():
    a = N.norm_address('414 SIXTH Avenue, Austin, Texas 78701', 'US')
    b = N.norm_address('6th Ave 414 austin TX 0078701', 'US')
    assert a[1] == b[1] == ('414', '6', '78701')       # same number set despite re-ordering / leading zeros
    assert sorted(a[0].split()) == sorted(b[0].split())


def test_address_null_and_leading_zeros():
    assert N.norm_address('null', 'IN') == ('', ())
    assert N.norm_address('Plot No. 0021347, MG Road, Pune', 'IN') == ('21347 mg rd pune', ('21347',))


# ------------------------------------------------------------------ metric
def test_f05_rules():
    assert f05(set(), set()) == 1.0              # singleton predicted as singleton
    assert f05({'a'}, set()) == 0.0              # singleton with a false merge
    assert f05(set(), {'a'}) == 0.0
    assert f05({'a', 'b'}, {'a', 'b'}) == 1.0
    p, r = 1 / 2, 1 / 1                          # one TP + one FP
    assert abs(f05({'a', 'x'}, {'a'}) - 1.25 * p * r / (0.25 * p + r)) < 1e-12


# ------------------------------------------------------------------ decoding helpers
def test_within_group_and_argmax():
    q = np.array([0, 0, 0, 1, 1])
    p = np.array([0.2, 0.9, 0.5, 0.3, 0.4], np.float32)
    rank, margin, size, _ = E.within_group(q, p)
    assert rank.tolist() == [2, 0, 1, 1, 0]
    assert np.allclose(margin, [0.2 - 0.9, 0.9 - 0.5, 0.5 - 0.9, 0.3 - 0.4, 0.4 - 0.3])
    assert size.tolist() == [3, 3, 3, 2, 2]
    assert sorted(E.argmax_pairs(q, p).tolist()) == [1, 4]


def test_write_lists_roundtrip():
    s1_ids = np.array(['S1-1', 'S1-2', 'S1-3'])
    q_ids = np.array(['S2-7', 'S3-8', 'S2-9'])
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'm.tsv')
        E.write_lists(path, V.HEAD_M, s1_ids, np.array([0, 0, 2]), q_ids, np.array([0, 1, 2]))
        lines = open(path).read().splitlines()
    assert lines == [V.HEAD_M, 'S1-1\tS2-7,S3-8', 'S1-2\t', 'S1-3\tS2-9']


# ------------------------------------------------------------------ validator
def _write(d, name, text):
    path = os.path.join(d, name)
    with open(path, 'w') as f:
        f.write(text)
    return path


def test_validator_accepts_good_and_rejects_bad_files():
    with tempfile.TemporaryDirectory() as d:
        c = _write(d, 'c.tsv', V.HEAD_C + '\nS1-1\tS2-7,S3-8,S2-9\nS1-2\tS2-9,S3-8\n')
        good = _write(d, 'good.tsv', V.HEAD_M + '\nS1-1\tS2-7,S3-8\nS1-2\tS2-9\n')
        twice = _write(d, 'twice.tsv', V.HEAD_M + '\nS1-1\tS2-7,S3-8\nS1-2\tS3-8\n')
        not_cand = _write(d, 'nc.tsv', V.HEAD_M + '\nS1-1\tS2-7\nS1-2\tS2-7000\n')
        run = lambda m: V.main(['--matching', m, '--candidate', c])  # noqa: E731
        with contextlib.redirect_stdout(io.StringIO()):            # the report itself is not needed here
            assert run(good) == 0
            assert run(twice) == 1                                   # record matched to two entities
            assert run(not_cand) == 1                                # match outside the candidate set


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
    print(f'{len(tests)} tests passed')
