"""Merging raw chunks into one prepped training folder: ``data_packed.pt`` (or ``data_prepped.pt``) and ``meta.json``.

A chunk is what ``GetLEGOData`` returns for part of the events, saved with ``torch.save``: the cut and compacted
``(features, mask, attn_mask, data_add)`` in MeV, before ``DataPrep``. ``merge_chunks`` drops events above an
outgoing-multiplicity cap, preps every chunk and writes the folder ``LEGODataset`` and the fresh-training config
path read. Used by ``scripts/gen_data.py`` and ``scripts/prep_marching_cubes.py``.
"""

import json
import os

import torch
import torch.nn.functional as F

from legofmt.data.packed import PackedData
from legofmt.data.prep import DataPrep


def chunk_n_out(paths: list[str]) -> list[torch.Tensor]:
    """Outgoing particles per event, one tensor per chunk (row 0 is the incoming). mmap: it reads only the
    attention masks."""
    return [torch.load(p, weights_only=False, mmap=True)[2].sum(1) - 1 for p in paths]


def print_stats(n_out: torch.Tensor, caps=(32, 64, 96, 128, 160, 192, 256)) -> None:
    """Outgoing multiplicity, and what each MAX_OUT cap would drop."""
    print(f"{len(n_out)} events, outgoing mean {n_out.float().mean():.2f}, max {int(n_out.max())}")
    for cap in caps:
        print(f"MAX_OUT {cap:4d} drops {int((n_out > cap).sum()):8d} events ({(n_out > cap).float().mean():.5f})")


def merge_chunks(paths: list[str], out_dir: str, prep_config: dict, cap: int | None = None, padded: bool = False,
                 meta_extra: dict | None = None) -> dict:
    """Prep the chunks in ``paths`` and write ``out_dir/{data_packed.pt | data_prepped.pt, meta.json}``.

    ``prep_config`` is the flat ``DataPrep`` config (``cutoff_mev``, ``manifold``, ``proj_ray``, ``cond_scalars``,
    ``cuboid_dim``). Events with more than ``cap`` outgoing particles are dropped (``None``: keep all). ``padded``
    writes the padded ``(f, m, am[, E_dep_layers])`` tuple instead of the packed file. ``meta_extra`` is merged into
    ``meta.json`` (it must hold at least ``particles_in`` and ``max_energy``). Returns the meta dict.
    """
    cond_scalars = list(prep_config["cond_scalars"])
    prep = DataPrep(prep_config)

    # One chunk in memory at a time (a 20M-event set went past 400 GB at once). DataPrep is per event, so prepping
    # chunk by chunk (packed, or into preallocated padded outputs) gives what one call over all events would.
    # mmap for the n_out pass only: it reads just the attention masks. The merge pass reads everything, and on
    # GPFS faulting a whole chunk in through mmap takes ~5x as long as a plain load.
    n_out = chunk_n_out(paths)
    sizes = [len(n) for n in n_out]
    n_out = torch.cat(n_out)
    cap = int(n_out.max()) if cap is None else int(cap)
    keep = n_out <= cap
    L = 1 + int(n_out[keep].max())
    out, i, chunks, excess, n_edep_layers = None, 0, [], {}, None
    for path, kp in zip(paths, keep.split(sizes)):
        pf, pm, pam, padd = torch.load(path, weights_only=False)
        w = L - min(L, pf.shape[1])
        parts = prep((F.pad(pf[kp, :L], (0, 0, 0, w), value=float("nan")),
                      F.pad(pm[kp, :L], (0, w)),
                      F.pad(pam[kp, :L], (0, w)),
                      {k: v[kp] for k, v in padd.items()}))
        del pf, pm, pam, padd
        for p, e in DataPrep.edep_excess_max(parts[0]).items():   # per incoming pdgid: the E_dep cap's margin
            excess[p] = max(excess.get(p, 0.0), e)
        n_edep_layers = parts[3].shape[1] if len(parts) > 3 else None
        if padded:   # (f, m, am[, E_dep_layers])
            if out is None:
                out = [t.new_empty((int(keep.sum()),) + t.shape[1:]) for t in parts]
            for o, t in zip(out, parts):
                o[i:i + len(t)] = t
            i += len(parts[0])
        else:
            chunks.append(PackedData.from_padded(*parts[:3], n_prefix=len(cond_scalars) + 1,
                                                 edep_layers=parts[3] if len(parts) > 3 else None))
        del parts

    os.makedirs(out_dir, exist_ok=True)
    if padded:
        torch.save(tuple(out), f"{out_dir}/data_prepped.pt")
        ntokens, pids = out[0].shape[1], out[0][..., -1]
    else:
        packed = PackedData.concat(chunks)
        del chunks
        torch.save(packed.to_dict(), f"{out_dir}/data_packed.pt")
        ntokens, pids = packed.L, packed.rows[:, -1]

    pdgids = pids.flatten().nan_to_num().unique()
    pdgids = pdgids[(0 < pdgids.abs()) & (pdgids.abs() < 100000000)].tolist()  # filter pdgids

    meta = {
        "ntokens": ntokens,
        "particles": pdgids,
        "particles_in": None,
        "max_energy": None,
        "cutoff_mev": prep_config["cutoff_mev"],
        "cond_scalars": cond_scalars,
        "energy_kin": True,
        "cuboid_dim": prep_config.get("cuboid_dim"),
        "n_edep_layers": n_edep_layers,
        "edep_excess_max_mev": dict(sorted(excess.items())),
    }
    meta.update(meta_extra or {})
    if meta["particles_in"] is None or meta["max_energy"] is None:
        raise ValueError("merge_chunks: meta_extra must give particles_in and max_energy")
    if not padded:
        meta.update(format="packed", n_events=len(packed))

    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump(meta, f, ensure_ascii=True, indent=4)
    return meta
