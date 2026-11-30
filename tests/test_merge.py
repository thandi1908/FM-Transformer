"""``merge_chunks`` (the merge of scripts/gen_data.py and scripts/prep_marching_cubes.py) gives what one prep over
all the events would: the chunks are prepped one at a time, padded to the longest kept event."""

from __future__ import annotations

import json
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from test_helpers import MANIFOLD
from legofmt.data.dataloaders import GetLEGOData, LEGODataset
from legofmt.data.merge import merge_chunks
from legofmt.data.prep import DataPrep

COND = ["Density", "Size"]
PREP = {"cutoff_mev": 10.0, "manifold": MANIFOLD, "proj_ray": True, "cond_scalars": COND, "cuboid_dim": None}


def _raw(n: int, k: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    def rows(e, shape):
        d = F.normalize(torch.randn(*shape, 3, generator=g), dim=-1)
        return torch.cat((e[..., None], e[..., None] * d, torch.rand(*shape, 3, generator=g) * 100 - 50), -1)
    e_in = torch.rand(n, 1, generator=g) * 200 + 20
    inc = torch.cat((rows(e_in, (n, 1)), torch.full((n, 1, 1), 11.0)), -1)
    e_out = torch.rand(n, k, generator=g) * 40           # about a quarter below the cutoff
    out = torch.cat((rows(e_out, (n, k)), torch.full((n, k, 1), 22.0)), -1)
    return {"per_particle": {"Incoming": inc, "Outgoing": out},
            "per_event": {"E_dep": torch.rand(n, generator=g) * 50, "Density": torch.rand(n, generator=g) + 1,
                          "Size": torch.full((n,), 50.0)}}


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("cap", [None, 2])
def test_merge_equals_one_prep(tmp_path, padded, cap) -> None:
    cut = GetLEGOData(cutoff_mev=10.0, min_particles=0)
    raws = [_raw(7, 5, 0), _raw(5, 3, 1)]                # chunks of different widths
    paths = []
    for j, raw in enumerate(raws):
        paths.append(str(tmp_path / f"chunk_{j}.pt"))
        torch.save(cut(raw), paths[-1])
    meta = merge_chunks(paths, str(tmp_path / "out"), PREP, cap=cap, padded=padded,
                        meta_extra={"particles_in": [11], "max_energy": 300.0, "extra": 1})

    # reference: every chunk, padded to one width, through one DataPrep call
    chunks = [torch.load(p, weights_only=False) for p in paths]
    n_out = torch.cat([c[2].sum(1) - 1 for c in chunks])
    keep = n_out <= (n_out.max() if cap is None else cap)
    L = 1 + int(n_out[keep].max())
    pad = lambda t, v: F.pad(t[:, :L], (0, 0, 0, L - min(L, t.shape[1])) if t.ndim == 3 else (0, L - min(L, t.shape[1])),
                             value=v)
    f = torch.cat([pad(c[0], float("nan")) for c in chunks])[keep]
    m = torch.cat([pad(c[1], 0) for c in chunks])[keep]
    am = torch.cat([pad(c[2], False) for c in chunks])[keep]
    add = {k: torch.cat([c[3][k] for c in chunks])[keep] for k in chunks[0][3]}
    ref = DataPrep(PREP)((f, m, am, add))

    with pytest.warns() if not padded else nullcontext():   # a packed file warns as it materialises
        got = LEGODataset(str(tmp_path / "out")).data          # no prep: the file as stored
    assert torch.equal(got.f.full, ref[0]) and torch.equal(got.m.full, ref[1]) and torch.equal(got.am.full, ref[2])
    on_disk = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert on_disk == json.loads(json.dumps(meta))   # JSON keys are strings (edep_excess_max_mev's pdgids)
    assert meta["ntokens"] == len(COND) + 2 + L - 1 and meta["cond_scalars"] == COND and meta["extra"] == 1
    assert meta["particles"] == [11.0, 22.0] and meta["particles_in"] == [11]   # every row's pdgid, incoming too
    assert ("format" in meta) == (not padded)


def test_merge_requires_particles_in_and_max_energy(tmp_path) -> None:
    path = str(tmp_path / "chunk_0.pt")
    torch.save(GetLEGOData(cutoff_mev=10.0)(_raw(3, 2, 0)), path)
    with pytest.raises(ValueError, match="particles_in and max_energy"):
        merge_chunks([path], str(tmp_path / "out"), PREP)
