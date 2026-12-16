"""Profiler progress/peak contracts; imports no scientific runtime or CUDA."""
import csv
import importlib.util
import io
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location(
    'reverse_batch_profiler', Path(__file__).with_name('profile_converged_run.py'))
profiler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profiler)


class ReverseBatchProfilerTests(unittest.TestCase):
    def test_reverse_work_is_labeled_before_first_segment_completes(self):
        state = {'phase': 'physical_time'}
        profiler.update_progress_state(state, dict(
            phase='reverse_segment_start', segment_index=0))
        self.assertEqual(state['phase'], 'reverse')
        self.assertEqual(state['reverse_segment_index'], 0)
        self.assertIsNone(state['reverse_batch_index'])
        for index, sites in enumerate((list(range(17)), list(range(17, 34)), list(range(34, 49)))):
            record = dict(segment_index=0, reverse_batch_index=index,
                          reverse_batch_size=len(sites), reverse_batch_site_ids=sites)
            profiler.update_progress_state(state, dict(record, phase='reverse_batch_start'))
            self.assertEqual(state['reverse_batch_status'], 'started')
            self.assertEqual(state['reverse_batch_site_ids'], sites)
            profiler.update_progress_state(state, dict(record, phase='reverse_batch_complete'))
            self.assertEqual(state['reverse_batch_status'], 'complete')
        profiler.update_progress_state(state, dict(phase='reverse', completed_segments=1))
        self.assertEqual(state['reverse_segment_index'], 0)
        self.assertIsNone(state['reverse_batch_index'])
        profiler.update_progress_state(state, dict(phase='reverse_segment_start', segment_index=1))
        self.assertEqual(state['reverse_segment_index'], 1)
        self.assertIsNone(state['reverse_batch_site_ids'])

    def test_csv_and_failure_context_preserve_site_identity(self):
        state = {'phase': 'reverse'}
        profiler.update_progress_state(state, dict(phase='reverse_batch_start', segment_index=3,
            reverse_batch_index=2, reverse_batch_size=3, reverse_batch_site_ids=[34, 35, 48]))
        context = profiler.reverse_context(state, csv_values=True)
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=profiler.REVERSE_CONTEXT_FIELDS)
        writer.writeheader()
        writer.writerow(context)
        output.seek(0)
        self.assertEqual(next(csv.DictReader(output))['reverse_batch_site_ids'], '[34, 35, 48]')
        failure = profiler.failure_context(RuntimeError('allocation failed'), state)
        self.assertEqual(failure['reverse_segment_index'], 3)
        self.assertEqual(failure['reverse_batch_index'], 2)
        self.assertEqual(failure['reverse_batch_site_ids'], [34, 35, 48])
        self.assertIsInstance(state['reverse_batch_site_ids'], list)

    def test_new_complete_pipeline_batch_clears_reverse_identity(self):
        state = dict(phase='reverse', **dict.fromkeys(profiler.REVERSE_CONTEXT_FIELDS, 7))
        profiler.update_progress_state(state, dict(phase='operator_batch_start', batch_index=1))
        self.assertEqual(state['phase'], 'forward')
        self.assertEqual(state['batch_index'], 1)
        self.assertTrue(all(state[key] is None for key in profiler.REVERSE_CONTEXT_FIELDS))

    def test_native_peak_remains_run_wide_for_reverse_microbatches(self):
        memory = {'0': dict(allocated_bytes=8, reserved_bytes=12,
                           peak_allocated_bytes=50, peak_reserved_bytes=70)}
        scope = profiler.combine_gpu_peaks(memory, [])
        self.assertEqual(memory['0']['peak_allocated_bytes'], 50)
        self.assertEqual(memory['0']['peak_reserved_bytes'], 70)
        self.assertIn('do not reset', scope)
        self.assertNotIn('per-sample native peaks reset', scope)

    def test_legacy_whole_run_batch_peaks_include_completed_and_failing_batches(self):
        memory = {'0': dict(allocated_bytes=8, reserved_bytes=12,
                           peak_allocated_bytes=50, peak_reserved_bytes=70)}
        completed = [{'gpu_memory': {'0': dict(peak_allocated_bytes=60, peak_reserved_bytes=65)}}]
        scope = profiler.combine_gpu_peaks(memory, completed, whole_pipeline_batches=True)
        self.assertEqual(memory['0']['peak_allocated_bytes'], 60)
        self.assertEqual(memory['0']['peak_reserved_bytes'], 70)
        self.assertEqual(memory['0']['allocated_bytes'], 8)
        self.assertIn('current/failing', scope)


if __name__ == '__main__':
    unittest.main()
