from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from flow_imb_optimized._plan_cache import load_plan, plan_key, save_plan


def example(**overrides):
    request = dict(n=49, device_ids=['GPU-a', 'GPU-b', 'GPU-c', 'GPU-d'],
                   settings=dict(ckpt_step=40, solver={'rtol': 1e-6, 'tf32': False}),
                   runtime=dict(torch='2.5.1', links=[[0, 1], [1, 2]]),
                   source={'pipeline.py': 'abc', 'kernel.cu': 'def'})
    request.update(overrides)
    return plan_key(**request)


class PlanKeyTests(unittest.TestCase):
    def test_all_fields_and_array_order_matter_but_dict_order_does_not(self):
        key = example()
        self.assertEqual(key, example(settings={'solver': {'tf32': False, 'rtol': 1e-6},
                                                'ckpt_step': 40}))
        self.assertEqual(key, example(device_ids=('GPU-a', 'GPU-b', 'GPU-c', 'GPU-d')))
        for change in [dict(n=50), dict(device_ids=['GPU-b', 'GPU-a', 'GPU-c', 'GPU-d']),
                       dict(device_ids=['GPU-a', 'GPU-b', 'GPU-c', 'GPU-e']),
                       dict(settings=dict(ckpt_step=40, solver={'rtol': 1e-6, 'tf32': True})),
                       dict(runtime=dict(torch='2.5.1', links=[[1, 2], [0, 1]])),
                       dict(runtime=dict(torch='2.5.1', links=[[0, 1], [1, 2]], driver='550')),
                       dict(source={'pipeline.py': 'abc', 'kernel.cu': 'xyz'}),
                       dict(source='abc')]:
            with self.subTest(change=change):
                self.assertNotEqual(key, example(**change))

    def test_requires_valid_shape_and_unique_ids_in_rank_order(self):
        for n in (0, -1, False, 49.0, 3):
            with self.subTest(n=n), self.assertRaises(ValueError):
                example(n=n)
        for ids in (None, [], 'ab', {'a', 'b'}, ['a', 'a'], ['a', ''], [' a'], [None], [0]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                example(device_ids=ids)

    def test_requires_nonempty_finite_json_contexts(self):
        for field in ('settings', 'runtime', 'source'):
            for value in (None, {}, [], '', ' ', {'a': [{1: 'x'}]}, {'a': object()},
                          {'a': [float('nan')]}, {'a': float('inf')}, {'a': -float('inf')}):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    example(**{field: value})
        for field in ('settings', 'runtime'):
            with self.assertRaises(ValueError):
                example(**{field: 'text'})


class PlanCacheTests(unittest.TestCase):
    counts = (10, 13, 13, 13)
    peaks = (200, 180, 220, 190)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'plans' / 'plan.json'
        self.key = example()

    def test_round_trip_checks_each_rank_and_only_keeps_latest_record(self):
        self.assertIsNone(load_plan(self.path, self.key, self.peaks))
        save_plan(str(self.path), self.key, list(self.counts), self.peaks)
        self.assertEqual(load_plan(self.path, self.key, list(self.peaks)), self.counts)
        self.assertEqual(load_plan(self.path, self.key, [300] * 4), self.counts)
        self.assertIsNone(load_plan(self.path, self.key, [300, 300, 219, 300]))
        other = example(n=64, device_ids=['GPU-b', 'GPU-c'], source='hash')
        self.assertIsNone(load_plan(self.path, other, [300, 300]))
        save_plan(self.path, other, [30, 34], [250, 250])
        self.assertEqual(load_plan(self.path, other, [300, 300]), (30, 34))
        self.assertIsNone(load_plan(self.path, self.key, self.peaks))

    def test_corruption_including_plausible_numbers_is_a_miss(self):
        save_plan(self.path, self.key, self.counts, self.peaks)
        record = json.loads(self.path.read_text())
        for data in (b'', b'\xff', b'{', b'null', b'[]', b'{}',
                     b'{"counts":[],' + self.path.read_bytes()[1:],
                     json.dumps(dict(record, counts=[11, 12, 13, 13])).encode(),
                     json.dumps(dict(record, peaks=[200, 180, 210, 190])).encode(),
                     json.dumps(dict(record, peaks=[200, 180, float('nan'), 190])).encode(),
                     json.dumps(dict(record, sha256='wrong')).encode()):
            with self.subTest(data=data):
                self.path.write_bytes(data)
                self.assertIsNone(load_plan(self.path, self.key, self.peaks))

    def test_checks_partition_even_if_checksum_matches(self):
        self.path.parent.mkdir()
        for counts, peaks in (([12] * 4, self.peaks), ([True, 16, 16, 16], self.peaks),
                              (self.counts, [1] * 3), (self.counts, [1, 2, 3, 0])):
            record = dict(key=self.key, counts=counts, peaks=peaks)
            raw = json.dumps(record, sort_keys=True, separators=(',', ':')).encode()
            record['sha256'] = sha256(raw).hexdigest()
            self.path.write_text(json.dumps(record))
            with self.subTest(counts=counts, peaks=peaks):
                self.assertIsNone(load_plan(self.path, self.key, self.peaks))

    def test_bad_arguments_raise_even_on_missing_file(self):
        for invalid in (None, [], '1234', [10, 13], [0, 13, 13, 23], [10, 13, -1, 27],
                        [True, 16, 16, 16], [10.0, 13, 13, 13], [10, '13', 13, 13]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    save_plan(self.path, self.key, invalid, self.peaks)
                with self.assertRaises(ValueError):
                    save_plan(self.path, self.key, self.counts, invalid)
                with self.assertRaises(ValueError):
                    load_plan(self.path, self.key, invalid)
        with self.assertRaises(ValueError):
            save_plan(self.path, self.key, [12] * 4, self.peaks)
        for path, key in ((None, self.key), ('', self.key), (self.path, None),
                          (self.path, ''), (self.path, 'bad')):
            with self.assertRaises(ValueError):
                save_plan(path, key, self.counts, self.peaks)
            with self.assertRaises(ValueError):
                load_plan(path, key, self.peaks)
        self.assertFalse(self.path.exists())

    def test_failed_replace_leaves_previous_record_and_no_temporary_file(self):
        save_plan(self.path, self.key, self.counts, self.peaks)
        with patch('flow_imb_optimized._plan_cache.os.replace', side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                save_plan(self.path, self.key, (11, 12, 13, 13), self.peaks)
        self.assertEqual(load_plan(self.path, self.key, self.peaks), self.counts)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        with self.assertRaises(IsADirectoryError):
            load_plan(self.path.parent, self.key, self.peaks)
