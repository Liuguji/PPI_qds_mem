"""Obtain original replay counts in a 40-interval, n=49, k=2 fine-grid run."""
import json
from pathlib import Path
import sys

import torch

repo, config_file, out = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo / 'diagnostics/ppt_checkpoint_schedule_20261203'))
from benchmark import run_case, baseline_kwargs

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
config = json.loads(config_file.read_text())
run_case(config, 40, dict(baseline_kwargs(2), checkpoint_compression='dense'), out)
