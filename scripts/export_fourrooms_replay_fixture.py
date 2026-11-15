"""Export a compact replay fixture from the logged FourRooms dataset.

Writes, for every episode in dataset order: its length, the concatenated
actions, and a digest of its observation/direction/reward streams. The
fixture is enough to replay the logged actions in the simulator from the same
reset seed and compare the result exactly, without shipping the 147 MB of
observations.

Run with the `minari` extra; see `scripts/validate_fourrooms_simulator.py`
for the simulator half of the check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from woulda_coulda.minari_ope import DATASET_ID, DATASET_SHA256

ROOT = Path(__file__).resolve().parent.parent
GENERATION_SEED = 42


def digest(*arrays: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def main() -> None:
    import minari

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports" / "fourrooms-replay-fixture.npz"))
    ap.add_argument("--episodes", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    ds = minari.load_dataset(DATASET_ID)
    lens: list[int] = []
    actions: list[np.ndarray] = []
    obs_sha: list[str] = []
    dir_sha: list[str] = []
    rew_sha: list[str] = []
    for i, ep in enumerate(ds.iterate_episodes()):
        if args.episodes and i >= args.episodes:
            break
        img = np.asarray(ep.observations["image"], dtype=np.uint8)
        direction = np.asarray(ep.observations["direction"], dtype=np.int64)
        act = np.asarray(ep.actions, dtype=np.int64)
        rew = np.asarray(ep.rewards, dtype=np.float64)
        assert len(act) == len(rew) and len(img) == len(act) + 1
        lens.append(len(act))
        actions.append(act.astype(np.int8))
        obs_sha.append(digest(img))
        dir_sha.append(digest(direction))
        rew_sha.append(digest(rew))

    # The generation script draws reset seeds from a legacy RandomState(42)
    # stream, one per episode. Store them so the oracle can prove its rollout
    # seeds are disjoint from the logged ones.
    seeds = np.random.RandomState(GENERATION_SEED).randint(
        2**31 - 1, size=len(lens)).astype(np.int64)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        lens=np.asarray(lens, dtype=np.int32),
        actions=np.concatenate(actions),
        obs_sha=np.asarray(obs_sha),
        dir_sha=np.asarray(dir_sha),
        rew_sha=np.asarray(rew_sha),
        seeds=seeds,
    )
    meta = {
        "dataset_id": DATASET_ID,
        "dataset_sha256": DATASET_SHA256,
        "episodes": len(lens),
        "steps": int(sum(lens)),
        "generation_seed": GENERATION_SEED,
        "fixture": str(Path(args.out)),
    }
    Path(str(args.out) + ".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
