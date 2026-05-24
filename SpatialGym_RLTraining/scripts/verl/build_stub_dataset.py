"""Generate K-row stub parquet for verl's RayPPOTrainer.

verl's RayPPOTrainer always reads ``data.train_files`` to drive its outer
training loop — even when the env generates the real prompts at reset() (as
in SpatialGym). This script writes a minimal valid parquet that satisfies
``verl/utils/dataset/rl_dataset.py:RLHFDataset.__getitem__`` while carrying
no real content; the actual prompt for each rollout comes from
``BaseVLMEnv.reset()`` inside ``SpatialGymAgentLoopManager.generate_sequences``.

Schema (one row per GRPO variation, K rows total):

* ``data_source``  — required by rl_dataset.py:365 (any non-empty string).
* ``prompt``       — list of HF chat messages (rl_dataset.py:_build_messages
                     expects this shape, NOT a bare string).
* ``extra_info``   — verl reads ``extra_info.index`` per row; we also stash
                     ``variation_id`` for debug.
* ``images``       — empty list per row (image_key in cfg; env injects real
                     images per turn).
"""

import argparse
from pathlib import Path

import pandas as pd

_PLACEHOLDER_PROMPT = [{"role": "user", "content": "<env-generated>"}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--K", type=int, required=True, help="Number of variations (rows).")
    parser.add_argument("--out", type=Path, required=True, help="Output parquet path.")
    args = parser.parse_args()

    rows = [
        {
            "data_source": "spatial_gym_stub",
            "prompt": _PLACEHOLDER_PROMPT,
            "extra_info": {"index": k, "variation_id": k},
            "images": [],
        }
        for k in range(args.K)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(args.out, index=False)
    print(f"wrote K={args.K} rows to {args.out}")


if __name__ == "__main__":
    main()
