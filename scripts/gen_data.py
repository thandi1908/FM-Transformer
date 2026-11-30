"""Prepare raw shower data for training.

The events are simulated in chunks, each its own process (Geant4 is seeded from
std::random_device, so chunks are independent and may run in parallel), and merged once into
``data_packed.pt`` (the prepped tensors without their padding, see ``legofmt.data.packed``;
``--padded`` writes the padded ``data_prepped.pt`` instead) and ``meta.json`` (the metadata the
fresh-training config path reads). OUT is the first CLI argument, or ``$LEGO_DATA_DIR`` if none
is given:

    python gen_data.py [OUT] [--padded]          # all chunks, one after the other, then merge none
    python gen_data.py OUT chunk I               # I = 0 .. n_chunks-1 -> OUT/chunks/chunk_I.pt (cut and compacted)
    python gen_data.py OUT merge stats           # outgoing multiplicity, and what each cap would drop
    python gen_data.py OUT merge MAX_OUT [--padded]   # drop events with > MAX_OUT outgoing (none: keep all), prep, write
"""

import os
import subprocess
import sys

import numpy as np
import torch
import pyg4lego

from legofmt.data.dataloaders import GetLEGOData
from legofmt.data.merge import chunk_n_out, merge_chunks, print_stats

n_items = 500        # density points swept per material
n_events_per_item = 4000
n_chunks = 10

pos = np.array([-50.0, 0.0, 0.0])   # ignored with random_gun=True
mom = np.array([1.0, 0.0, 0.0])

energy_max = 300.0
energy_min = 10.0
energy = np.array([energy_max])   # ignored with random_energy=True
pdgids_in = np.array([-11, 11, 22], dtype=np.int32)

materials = [               # (Z, A, cube edge [mm])
    (18.0, 39.95, 100.0),   # argon
    (29.0, 63.546, 10.0),   # copper
]
density_space = np.linspace(0.5, 10.0, n_items)

density = np.tile(density_space, len(materials))
atomic_number, mass_number, size = np.repeat(np.array(materials).T, n_items, axis=1)

padded = "--padded" in sys.argv[1:]   # the padded data_prepped.pt, for legofmt versions without packed files
args = [a for a in sys.argv[1:] if a != "--padded"]
out_dir = args[0] if args else os.environ.get("LEGO_DATA_DIR", ".")
os.makedirs(out_dir, exist_ok=True)
mode, arg = (args[1:3] + [None, None])[:2]

if mode is None:
    # all chunks, one after the other, each in its own process (one Geant4 run manager per process)
    for i in range(n_chunks):
        print(f"chunk {i + 1}/{n_chunks}", flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), out_dir, "chunk", str(i)], check=True)
    print(f"all {n_chunks} chunks written to {out_dir}/chunks, merging", flush=True)
    arg = "none"   # then merge, keeping every event

if mode == "chunk":
    rows = np.array_split(np.arange(len(density)), n_chunks)[int(arg)]
    data = pyg4lego.run_simulation(
        n_events_per_item, pos, mom, energy,
        random_energy_emax=energy_max,
        random_energy_emin=energy_min,
        random_gun=True,
        density=density[rows],
        atomic_number=atomic_number[rows],
        mass_number=mass_number[rows],
        size=size[rows],
        random_energy=True,
        SourceParticles=pdgids_in,
    )
    data = {grp: {k: torch.as_tensor(v) for k, v in d.items()} for grp, d in data.items()}
    if "per_slab" in data:   # per-layer E_dep (slab geometry): stored as a 4th tensor next to (f, m, am)
        data["per_event"]["E_dep_layers"] = data["per_slab"]["E_dep"]
    os.makedirs(f"{out_dir}/chunks", exist_ok=True)
    torch.save(GetLEGOData(cutoff_mev=energy_min, min_particles=0)(data), f"{out_dir}/chunks/chunk_{arg}.pt")
    sys.exit()

# Everything from here on is the merge.
torch.set_num_threads(8)   # torch defaults to every core; on a busy box the extra threads only spin-wait
manifold = [{"name": "euclidean", "dim": 1 }, {"name": "sphere", "dim": 3 }, {"name": "sphere", "dim": 3 }]

# Per-event conditioning scalars, in slot order. Must match the per_event keys
# emitted by pyg4lego, and be identical in the training config; otherwise the
# extra scalars are silently dropped / the slot layout mismatches.
cond_scalars = ["Density", "Z", "A", "Size"]

# Edge lengths [Lx, Ly, Lz] of a cuboid target (only their ratios are used); None = cube.
# Positions are stored as the direction of x / cuboid_dim, so the model needs the same value.
cuboid_dim = None

# max_energy is not used by DataPrep.prep -- the stored file keeps the
# max_energy-dependent channels in MeV and DataPrep.norm_e converts them at
# load time. It goes into meta.json only as the default for a fresh model.
config = {
    "cutoff_mev": energy_min,
    "manifold": manifold,
    "proj_ray": True,
    "cond_scalars": cond_scalars,
    "cuboid_dim": cuboid_dim,
}
paths = [f"{out_dir}/chunks/chunk_{i}.pt" for i in range(n_chunks)]
if arg == "stats":
    print_stats(torch.cat(chunk_n_out(paths)))
    sys.exit()
merge_chunks(paths, out_dir, config, cap=None if arg == "none" else int(arg), padded=padded,
             meta_extra={"particles_in": pdgids_in.tolist(), "max_energy": energy_max})
