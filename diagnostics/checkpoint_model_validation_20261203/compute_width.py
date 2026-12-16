"""Keep a transfer group of eight anchors while executing two independent trials of four."""
import sys
from pathlib import Path

import torch


def main():
    # The remaining arguments are parsed by the existing grouped experiment.
    driver = Path(sys.argv.pop(1)).resolve()
    sys.path[:0] = [str(driver.parent), str(driver.parent / 'batched')]
    import batched_h
    import grouped
    original_trial = batched_h.trial

    def trial4(h2, h4, dt, ex, no, rtol, atol):
        chunks = []
        for i in range(0, len(dt), 4):
            chunks.append(original_trial(h2[i:i+4], h4[i:i+4], dt[i:i+4], ex, no,
                                         rtol=rtol, atol=atol))
        return tuple(torch.cat(parts, dim=0) for parts in zip(*chunks))

    batched_h.trial = trial4
    grouped.main()


if __name__ == '__main__':
    main()
