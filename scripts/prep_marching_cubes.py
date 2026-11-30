"""Prepare the marching-cube events for training: one folder, conditioned on the geometry configuration.

The input is the directory pyg4lego/examples/simulate_midpoint_marching_cubes.py writes: one
marching_cube_<i>.npz per configuration i (0-255, the corner bitmask of lego-vocab's
generate_midpoint_marching_cubes.py), each with its events' "per_particle.*", "per_event.*" arrays and run
settings. The output is the folder LEGODataset and scripts/train.py read: data_packed.pt (or data_prepped.pt with
--padded) and meta.json, with one conditioning scalar, "Config" = i. meta.json's "cat_cond" ({"Config": 256})
makes the flow and the multiplicity model embed it with an nn.Embedding instead of reading it as a number.

The material scalars Density, Z and A are NaN for a GDML geometry and Size is the same cube for every
configuration, so none of them is kept.

    python scripts/prep_marching_cubes.py IN_DIR OUT_DIR                      # chunks, then merge
    python scripts/prep_marching_cubes.py IN_DIR OUT_DIR --configs 0-3        # a subset (a smoke test)
    python scripts/prep_marching_cubes.py IN_DIR OUT_DIR --max-out stats      # multiplicity, what each cap drops
    python scripts/prep_marching_cubes.py IN_DIR OUT_DIR --max-out 64         # drop events with > 64 outgoing

Each configuration is first cut (particles below --cutoff-mev, default the simulation's emin) and compacted into
OUT_DIR/chunks/chunk_<i>.pt, one file in memory at a time; existing chunks are kept (--overwrite redoes them),
so an interrupted run can be started again. The merge then preps them one at a time into the output.
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

from legofmt.data.dataloaders import GetLEGOData
from legofmt.data.merge import chunk_n_out, merge_chunks, print_stats

N_CONFIGS = 256
NPZ_PATTERN = re.compile(r"^marching_cube_(\d+)\.npz$")
COND_NAME = "Config"
MANIFOLD = [{"name": "euclidean", "dim": 1}, {"name": "sphere", "dim": 3}, {"name": "sphere", "dim": 3}]


def find_npz(in_dir: Path) -> dict[int, Path]:
    """Configuration i -> marching_cube_<i>.npz in in_dir."""
    files = {}
    for path in in_dir.iterdir():
        m = NPZ_PATTERN.match(path.name)
        if m:
            files[int(m.group(1))] = path
    return dict(sorted(files.items()))


def parse_configs(specs: list[str]) -> list[int]:
    """["0-63", "200", "255"] -> [0, 1, ..., 63, 200, 255]."""
    out = set()
    for spec in specs:
        for part in spec.split(","):
            if "-" in part:
                lo, hi = map(int, part.split("-"))
                out.update(range(lo, hi + 1))
            elif part:
                out.add(int(part))
    return sorted(out)


def run_settings(path: Path) -> dict:
    """The settings every file of one dataset must share."""
    with np.load(path) as z:
        return {"emin": float(z["emin"]), "emax": float(z["emax"]), "alpha": float(z["alpha"]),
                "particles": sorted(int(p) for p in z["particles"])}


def raw_events(path: Path, i: int) -> dict:
    """One configuration's npz -> the raw event dict GetLEGOData reads, with Config = i per event."""
    with np.load(path) as z:
        config = z["per_event.Config"]
        if not (config == i).all():
            raise ValueError(f"{path}: per_event.Config is not {i} everywhere")
        return {
            "per_particle": {"Incoming": torch.from_numpy(z["per_particle.Incoming"]),
                             "Outgoing": torch.from_numpy(z["per_particle.Outgoing"])},
            "per_event": {"E_dep": torch.from_numpy(z["per_event.E_dep"]),
                          COND_NAME: torch.from_numpy(config.astype(np.float32))},
        }


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("in_dir", type=Path, help="directory holding marching_cube_<i>.npz")
    ap.add_argument("out_dir", type=Path, help="output folder (data_packed.pt / data_prepped.pt, meta.json)")
    ap.add_argument("--configs", nargs="+", default=None, metavar="I",
                    help="only these configurations, e.g. 0-63 or 3 5 7 (default: every file in in_dir)")
    ap.add_argument("--cutoff-mev", type=float, default=None,
                    help="drop particles below this kinetic energy (default: the simulation's emin)")
    ap.add_argument("--max-out", default="none",
                    help="drop events with more outgoing particles than this; 'none' keeps all; "
                         "'stats' prints the multiplicity and stops")
    ap.add_argument("--padded", action="store_true", help="write the padded data_prepped.pt instead of data_packed.pt")
    ap.add_argument("--overwrite", action="store_true", help="redo chunks that exist")
    return ap.parse_args()


def main():
    args = parse_args()
    files = find_npz(args.in_dir)
    if not files:
        raise SystemExit(f"no marching_cube_<i>.npz files in {args.in_dir}")
    if args.configs is not None:
        wanted = parse_configs(args.configs)
        missing = [i for i in wanted if i not in files]
        if missing:
            raise SystemExit(f"no npz for configuration(s) {missing} in {args.in_dir}")
        files = {i: files[i] for i in wanted}
    elif len(files) != N_CONFIGS:
        print(f"warning: found {len(files)} of {N_CONFIGS} configurations in {args.in_dir}")
    if any(not 0 <= i < N_CONFIGS for i in files):
        raise SystemExit(f"configuration indices must be in [0, {N_CONFIGS - 1}]")

    # one dataset: every file simulated with the same energy range, spectrum and particles
    settings = {i: run_settings(p) for i, p in files.items()}
    first = next(iter(settings.values()))
    odd = {i: s for i, s in settings.items() if s != first}
    if odd:
        raise SystemExit(f"run settings differ between files: {first} vs e.g. {next(iter(odd.items()))}")
    cutoff = first["emin"] if args.cutoff_mev is None else args.cutoff_mev

    torch.set_num_threads(8)   # torch defaults to every core; on a busy box the extra threads only spin-wait
    chunk_dir = args.out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    cut = GetLEGOData(cutoff_mev=cutoff, min_particles=0)
    paths = []
    for done, (i, path) in enumerate(files.items(), 1):
        out = chunk_dir / f"chunk_{i}.pt"
        paths.append(str(out))
        if out.exists() and not args.overwrite:
            continue
        chunk = cut(raw_events(path, i))
        tmp = out.with_name(out.stem + ".tmp.pt")   # never leave a half-written chunk the next run would keep
        torch.save(chunk, tmp)
        tmp.replace(out)
        print(f"[{done}/{len(files)}] config {i:3d}: {len(chunk[0])} events kept", flush=True)

    if args.max_out == "stats":
        print_stats(torch.cat(chunk_n_out(paths)))
        return
    prep_config = {"cutoff_mev": cutoff, "manifold": MANIFOLD, "proj_ray": True,
                   "cond_scalars": [COND_NAME], "cuboid_dim": None}
    meta = merge_chunks(
        paths, str(args.out_dir), prep_config,
        cap=None if args.max_out == "none" else int(args.max_out), padded=args.padded,
        meta_extra={
            "particles_in": first["particles"],
            "max_energy": first["emax"],
            "cat_cond": {COND_NAME: N_CONFIGS},
            "source": {"in_dir": str(args.in_dir.resolve()), "configs": list(files),
                       "emin": first["emin"], "emax": first["emax"], "alpha": first["alpha"]},
        },
    )
    print(f"wrote {args.out_dir}: {meta.get('n_events', 'padded')} events, ntokens {meta['ntokens']}, "
          f"outgoing pdgids {meta['particles']}")


if __name__ == "__main__":
    sys.exit(main())
