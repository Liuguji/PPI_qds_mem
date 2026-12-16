"""Run the frozen resident benchmark with the two previously tested Graph-gate edits."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


GIB = 2**30
DIRECTIONS = ('forward_joint', 'backward_joint')
BASELINE_RESIDENT_SHA = '0662876d376abb6ddc5ba7642ec813b8ba9eec6e14b9fdf49c8358370c541a1c'
BASELINE_PIPELINE_SHA = '5bbdb23f7e9ed8af92ac4e981baffdf777ed0938abd53e5fd0ad88ae10f1f21e'
BASELINE_GRAPH_SHA = '57964d5754ccfe9db04b1242c423e0ddf4c8f838ae2b8c5683f23174b5abc7ef'
# The resident snapshot additionally records peak-ready CPU prefetch slots.
# Its Graph gate is identical to the earlier patched snapshot after this edit.
PATCHED_PIPELINE_SHA = '27dd572c71f312dbb28ad0a646e67247d83150625b8075d3e090c3cc7f763b4f'
PATCHED_GRAPH_SHA = '25ebaffc9d5758cbe9d588640b41e79443704451450e108450f85ae9c95e4f15'


def digest(content):
    return hashlib.sha256(content).hexdigest()


def verified_edit(path, before, after, old, new):
    raw = path.read_bytes()
    assert digest(raw) == before and raw.count(old) == 1, str(path)
    updated = raw.replace(old, new)
    assert digest(updated) == after, str(path)
    return updated


def load_resident(path):
    assert digest(path.read_bytes()) == BASELINE_RESIDENT_SHA
    spec = importlib.util.spec_from_file_location('baseline_resident', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    # The baseline launcher passes its worker arguments through unchanged.
    baseline_path = Path(sys.argv[sys.argv.index('--host-driver')+1])
    out = Path(sys.argv[sys.argv.index('--out')+1])
    resident = load_resident(baseline_path)
    original_install = resident.install_resident
    resident.CAP = 16 * GIB
    audit = {}

    def install(pipeline):
        import torch
        from flow_imb_optimized import trial_graph

        free, total = torch.cuda.mem_get_info()
        assert free >= resident.CAP + 2 * GIB, (free, resident.CAP)
        audit.update(free_bytes_at_entry=free, total_device_bytes=total)
        frozen = Path(pipeline.__file__)
        patched = verified_edit(frozen, BASELINE_PIPELINE_SHA, PATCHED_PIPELINE_SHA,
            b'multigpu_trial_graph and len(forward_devices) > 1 and len(grid) >= 65',
            b'multigpu_trial_graph and len(grid) >= 65')
        # The reference archive installer reads this private copy to apply its own edits.
        with tempfile.TemporaryDirectory(prefix='ppi-resident-graph-code-') as tmp:
            shadow = Path(tmp)/'pipeline.py'
            shadow.write_bytes(patched)
            pipeline.__file__ = str(shadow)
            resident.SOURCE_HASH = PATCHED_PIPELINE_SHA
            try:
                original_install(pipeline)
            finally:
                pipeline.__file__ = str(frozen)

        trial_file = Path(trial_graph.__file__)
        patched = verified_edit(trial_file, BASELINE_GRAPH_SHA, PATCHED_GRAPH_SHA,
            b'if state_bytes > 8 * 1024**2:', b'if state_bytes > 80 * 1024**2:')
        exec(compile(patched, str(trial_file), 'exec'), trial_graph.__dict__)
        original_capture = trial_graph.capture_joint_trial
        original_replay = trial_graph.JointTrialGraph.replay
        count = dict.fromkeys(DIRECTIONS, 0)

        def capture(kernel, masks, n, batch, reverse, options):
            graph = original_capture(kernel, masks, n, batch, reverse, options)
            if graph is not None:
                graph.audit_direction = 'backward_joint' if reverse else 'forward_joint'
            return graph

        def replay(graph, *args):
            outcome = original_replay(graph, *args)
            count[graph.audit_direction] += 1
            return outcome

        trial_graph.capture_joint_trial = capture
        trial_graph.JointTrialGraph.replay = replay
        original_flow = pipeline.flow_imb_memory_pipeline

        def flow(*args, **kwargs):
            result = original_flow(*args, **dict(kwargs, multigpu_trial_graph=True))
            if kwargs.get('qmax') is not None:
                ranks = result['joint_trial_graph_ranks']
                assert all(ranks[k] == [0] and count[k] > 0 for k in DIRECTIONS), (ranks, count)
                audit.update(joint_trial_graph_ranks=ranks, completed_trial_replays=dict(count),
                             joint_trial_graph_setup_s=result['joint_trial_graph_setup_s'])
            else:
                assert not any(count.values())
            return result

        pipeline.flow_imb_memory_pipeline = flow

    resident.install_resident = install
    resident.main()
    raw = json.loads((out/'result.json').read_text())
    raw.update(audit, mode='resident_graph', graph_state_cap_bytes=80*2**20,
               graph_pipeline_sha256=PATCHED_PIPELINE_SHA, trial_graph_sha256=PATCHED_GRAPH_SHA)
    (out/'result.json').write_text(json.dumps(raw, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
