"""A categorical conditioning scalar (``cat_cond``, e.g. the marching-cube configuration id) is embedded with an
``nn.Embedding`` in the flow and the multiplicity model, never read as a number; and the marching-cube prep
script writes a folder both models train on."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from test_helpers import MANIFOLD, _mult_config, _pt_mult_config
from legofmt.cfm.cfm_trafo_x import CFMTrafo_x
from legofmt.cfm.project_model import uncompiled
from legofmt.data.dataloaders import LEGODataset
from legofmt.data.prep import DataPrep
from legofmt.mod_comps.config import _cat_cond_spec

ROOT = Path(__file__).resolve().parent.parent
N_CAT = 8


# --- the flow's vector field ---------------------------------------------------

def _vf_out(vf: CFMTrafo_x, cat_id: float) -> torch.Tensor:
    """The field on a fixed batch whose row 0 (the categorical row) holds ``cat_id``."""
    B, L = 3, 6
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, L, 7, generator=g)
    x[:, 0, 0] = cat_id
    mask = torch.tensor([[0, 1, 0, 1, 1, 1]]).expand(B, -1)
    attn = torch.ones(B, L, dtype=torch.bool)
    types = torch.arange(L).clamp_max(3).view(1, -1)
    pdgids = torch.randint(0, 4, (B, L, 1), generator=g)
    return vf(x, mask, attn, types, pdgids, t=torch.full((B, 1), 0.3))


def _vf() -> CFMTrafo_x:
    torch.manual_seed(0)
    return CFMTrafo_x(h_dim=16, nhead=2, max_seq_l=6, ntypes=4, in_dim=7, nlayers=1, dropout=0.0, npdgids=4,
                      cat_cond={"slot": 0, "n": N_CAT}, use_adaptive_rmsnorm=True, use_adaptive_layerscale=True)


def test_flow_output_depends_on_the_id() -> None:
    vf = _vf().eval()
    assert not torch.allclose(_vf_out(vf, 3.0), _vf_out(vf, 5.0))


def test_flow_reads_the_id_only_through_its_embedding() -> None:
    vf = _vf().eval()
    with torch.no_grad():
        vf.cat_emb.weight.zero_()
    # with the embedding gone, nothing of the id is left: it does not enter the linear token embedding
    assert torch.equal(_vf_out(vf, 3.0), _vf_out(vf, 5.0))


def test_flow_embedding_gets_gradients_for_the_ids_seen() -> None:
    vf = _vf()
    _vf_out(vf, 3.0).square().sum().backward()
    grad = vf.cat_emb.weight.grad
    assert grad[3].abs().sum() > 0
    assert grad[torch.arange(N_CAT) != 3].abs().sum() == 0


# --- the multiplicity model ----------------------------------------------------

def _mult(**mm):
    from legofmt.multiplicity.model import MultModel
    torch.manual_seed(0)
    return MultModel({"state_dict": {}, "config": _pt_mult_config(cond_scalars=["Config"],
                                                                  cat_cond={"Config": N_CAT}, **mm)})


def _in_tok(cat_id: float) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.cat((torch.full((4, 1), cat_id), torch.rand(4, 1, generator=g),
                   torch.nn.functional.normalize(torch.randn(4, 6, generator=g).view(4, 2, 3), dim=-1).view(4, 6)), -1)
    return x


def test_mult_proj_in_embeds_the_id() -> None:
    m = _mult().eval()
    assert m.embd_cat_ is not None and m.rc.cat_cond == {"col": 0, "n": N_CAT}
    assert not torch.allclose(m.proj_in(_in_tok(3.0)), m.proj_in(_in_tok(5.0)))
    with torch.no_grad():
        m.embd_cat_.weight.zero_()
    assert torch.equal(m.proj_in(_in_tok(3.0)), m.proj_in(_in_tok(5.0)))


def test_mult_without_cat_cond_is_unchanged() -> None:
    from legofmt.multiplicity.model import MultModel
    m = MultModel({"state_dict": {}, "config": _pt_mult_config()})
    assert m.embd_cat_ is None and m.rc.cat_cond is None


def test_mult_refuses_the_inverse_model() -> None:
    from legofmt.multiplicity.model import MultModel
    cfg = _mult_config()   # train_inverse: True
    cfg["mm_conf"].update(cond_scalars=["Config"], cat_cond={"Config": N_CAT})
    with pytest.raises(NotImplementedError, match="train_inverse"):
        MultModel({"state_dict": {}, "config": cfg})


# --- config checks -------------------------------------------------------------

def test_spec_checks() -> None:
    assert _cat_cond_spec(None, ("Config",), False, False, "model_conf") is None
    assert _cat_cond_spec({"Config": 256}, ("Config",), False, False, "model_conf") == ("Config", 256)
    with pytest.raises(ValueError, match="not in cond_scalars"):
        _cat_cond_spec({"Geometry": 256}, ("Config",), False, False, "model_conf")
    with pytest.raises(ValueError, match="canon_sym"):
        _cat_cond_spec({"Config": 256}, ("Config",), True, False, "model_conf")
    with pytest.raises(ValueError, match="canon_sym"):
        _cat_cond_spec({"Config": 256}, ("Config",), False, True, "mm_conf")
    with pytest.raises(ValueError, match="one categorical"):
        _cat_cond_spec({"Config": 256, "Other": 3}, ("Config", "Other"), False, False, "model_conf")


# --- end to end: npz -> prep script -> both models -----------------------------

CONFIGS = (0, 5, 255)
N_EV = 12


def _write_npz(path: Path, i: int, seed: int) -> None:
    """One configuration's events, laid out as simulate_midpoint_marching_cubes.py writes them."""
    rng = np.random.default_rng(seed)
    pdg = rng.choice([22, 11, -11], N_EV).astype(np.float32)
    e_in = rng.uniform(20.0, 900.0, N_EV).astype(np.float32)
    inc = np.zeros((N_EV, 1, 8), np.float32)
    inc[:, 0, 0] = e_in
    inc[:, 0, 1] = e_in                                    # along +x ...
    inc[:, 0, 4] = -25.0                                   # ... from the -x face
    inc[:, 0, 5:7] = rng.uniform(-20, 20, (N_EV, 2))
    inc[:, 0, 7] = pdg
    out = np.zeros((N_EV, 3, 8), np.float32)               # zero rows are padding, as pyg4lego pads
    n_out = rng.integers(0, 4, N_EV)
    for k in range(N_EV):
        for j in range(n_out[k]):
            e = rng.uniform(1.0, 0.5 * e_in[k])            # some below the 10 MeV cutoff
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            out[k, j] = [e, *(e * d), 25.0, *rng.uniform(-20, 20, 2), rng.choice([22.0, 11.0, -11.0])]
    np.savez(path, **{
        "per_event.E_dep": rng.uniform(0, 1, N_EV).astype(np.float32) * e_in,
        "per_event.Density": np.full(N_EV, np.nan, np.float32),
        "per_event.Z": np.full(N_EV, np.nan, np.float32),
        "per_event.A": np.full(N_EV, np.nan, np.float32),
        "per_event.Size": np.full((N_EV, 3), 50.0, np.float32),
        "per_particle.Incoming": inc, "per_particle.Outgoing": out,
        "per_voxel.E_dep": np.zeros((N_EV, 1, 4), np.float32), "per_voxel.Volume": np.zeros((N_EV, 1), np.int32),
        "per_event.Config": np.full(N_EV, i, np.int32), "pdg": pdg.astype(np.int32), "config": i, "gdml": "x.gdml",
        "seed": seed, "emin": 10.0, "emax": 1000.0, "alpha": -0.1, "particles": np.array([22, 11, -11], np.int32),
    })


@pytest.fixture(scope="module")
def mc_dir(tmp_path_factory) -> tuple[Path, Path]:
    src, dst = tmp_path_factory.mktemp("npz"), tmp_path_factory.mktemp("prepped") / "mc"
    for s, i in enumerate(CONFIGS):
        _write_npz(src / f"marching_cube_{i}.npz", i, s)
    subprocess.run([sys.executable, str(ROOT / "scripts/prep_marching_cubes.py"), str(src), str(dst)],
                   check=True, capture_output=True)
    return src, dst


def test_prep_writes_a_config_conditioned_folder(mc_dir) -> None:
    src, dst = mc_dir
    meta = json.loads((dst / "meta.json").read_text())
    assert meta["cond_scalars"] == ["Config"] and meta["cat_cond"] == {"Config": 256}
    assert meta["max_energy"] == 1000.0 and meta["cutoff_mev"] == 10.0
    assert meta["particles_in"] == [-11, 11, 22] and meta["format"] == "packed"
    assert meta["n_events"] == len(CONFIGS) * N_EV          # every event has its incoming particle

    stored = LEGODataset(str(dst))                         # no prep: the MeV channels as stored
    ids = stored.cond("Config")
    assert ids.unique().tolist() == list(CONFIGS)
    for i in CONFIGS:
        with np.load(src / f"marching_cube_{i}.npz") as z:
            assert torch.allclose(stored.edep()[ids == i], torch.from_numpy(z["per_event.E_dep"]))
    # the outgoing rows that survive are the ones at or above the cutoff
    with np.load(src / f"marching_cube_{CONFIGS[0]}.npz") as z:
        n_above = (z["per_particle.Outgoing"][..., 0] >= 10.0).sum(1)
    assert torch.equal(stored.n_out()[ids == CONFIGS[0]], torch.from_numpy(n_above))


def test_flow_trains_on_the_folder(mc_dir) -> None:
    from legofmt.main.modules import LEGOLtng
    cfg = {"dl_conf": {"lds_args": {"data": str(mc_dir[1])}, "bs": 8, "num_workers": 0},
           "val_conf": {"val_frac": 0.2, "seed": 0},
           "base_conf": {"kappa": 8.0, "base_dist": "poles", "scale_dist": "uniform"},
           "model_conf": {"manifold": MANIFOLD,
                          "model_args": {"h_dim": 16, "nlayers": 1, "nhead": 2, "in_dim": 7, "ff_mult": 1,
                                         "dropout": 0.0, "use_adaptive_rmsnorm": True}},
           "opt_conf": {"opt": "schedulefree", "lr": 1e-3}}
    torch.manual_seed(0)
    model = LEGOLtng(cfg)
    assert model.rc.max_energy == 1000.0 and model.rc.cond_scalars == ("Config",)
    vf = uncompiled(model.model).vf
    assert vf.cat_slot == 0 and vf.cat_emb.num_embeddings == 256   # from meta.json alone
    model.setup()
    batch = model.on_before_batch_transfer(next(iter(model.train_dataloader())), 0)
    model.on_fit_start()
    model.train()
    loss = model._step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()
    seen = batch.f.cond("Config").long().unique()
    assert vf.cat_emb.weight.grad[seen].abs().sum() > 0


def test_flow_refuses_canon_sym(mc_dir) -> None:
    from legofmt.main.modules import LEGOLtng
    cfg = {"dl_conf": {"lds_args": {"data": str(mc_dir[1])}, "bs": 8, "num_workers": 0},
           "base_conf": {"kappa": 8.0, "base_dist": "poles", "scale_dist": "uniform"},
           "model_conf": {"manifold": MANIFOLD, "canon_sym": True,
                          "model_args": {"h_dim": 16, "nlayers": 1, "nhead": 2, "in_dim": 7}},
           "opt_conf": {"opt": "schedulefree", "lr": 1e-3}}
    with pytest.raises(ValueError, match="canon_sym"):
        LEGOLtng(cfg)


def test_mult_trains_on_the_folder(mc_dir) -> None:
    from legofmt.multiplicity.model import MultModel
    cfg = {"dl_conf": {"lds_args": {"data": str(mc_dir[1])}, "bs": 8, "num_workers": 0},
           "val_conf": {"val_frac": 0.2, "seed": 0},
           "mm_conf": {"h_dim": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0, "use_abs_pos_emb": False,
                       "post_emb_norm": False, "bs": 8, "model_args": {"use_adaptive_rmsnorm": True}},
           "opt_conf": {"opt": "schedulefree", "lr": 1e-3}}
    torch.manual_seed(0)
    model = MultModel(cfg)
    assert model.rc.cat_cond == {"col": 0, "n": 256}
    model.setup()
    in_tok, counts, pdgid_in_idx = next(iter(model.train_dataloader()))[:3]
    logits, _, _ = model._teacher_logits(in_tok, counts, pdgid_in_idx)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), counts.reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.embd_cat_.weight.grad[in_tok[:, 0].long().unique()].abs().sum() > 0


def test_dataprep_layout_matches_meta(mc_dir) -> None:
    """The flow's normalisation of the stored file: the Config row is left as the id."""
    meta = json.loads((mc_dir[1] / "meta.json").read_text())
    prep = DataPrep({"cutoff_mev": meta["cutoff_mev"], "manifold": MANIFOLD, "proj_ray": True,
                     "cond_scalars": meta["cond_scalars"], "max_energy": meta["max_energy"]})
    ds = LEGODataset(str(mc_dir[1]), prep=prep)
    assert ds.cond("Config").unique().tolist() == list(CONFIGS)
    assert (ds.edep() <= 1.0).all()


# --- generation: GenerateOut with the Config keyword ---------------------------

@pytest.fixture(scope="module")
def mc_ckpts(mc_dir, tmp_path_factory) -> tuple[Path, Path]:
    """Untrained flow and multiplicity checkpoints of the marching-cube folder, saved as scripts/train.py saves."""
    from legofmt.main.modules import LEGOLtng
    from legofmt.multiplicity.model import MultModel
    d = tmp_path_factory.mktemp("ckpt")
    torch.manual_seed(0)
    flow = LEGOLtng({"dl_conf": {"lds_args": {"data": str(mc_dir[1])}, "bs": 8, "num_workers": 0},
                     "base_conf": {"kappa": 8.0, "base_dist": "poles", "scale_dist": "uniform"},
                     "model_conf": {"manifold": MANIFOLD,
                                    "model_args": {"h_dim": 16, "nlayers": 1, "nhead": 2, "in_dim": 7, "ff_mult": 1,
                                                   "dropout": 0.0, "use_adaptive_rmsnorm": True}},
                     "odeint_conf": {"method": "euler", "step_size": 0.5},
                     "opt_conf": {"opt": "schedulefree", "lr": 1e-3}})
    torch.save({"state_dict": uncompiled(flow.model).vf.state_dict(), "config": flow.rc.config}, d / "flow.pt")
    mult = MultModel({"dl_conf": {"lds_args": {"data": str(mc_dir[1])}, "bs": 8, "num_workers": 0},
                      "mm_conf": {"h_dim": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0, "use_abs_pos_emb": False,
                                  "post_emb_norm": False, "bs": 8, "model_args": {"use_adaptive_rmsnorm": True}},
                      "opt_conf": {"opt": "schedulefree", "lr": 1e-3}})
    torch.save({"state_dict": mult.state_dict(), "config": mult.rc.config}, d / "mult.pt")
    return d / "flow.pt", d / "mult.pt"


@torch.no_grad()
def test_generate_with_a_config_id(mc_ckpts) -> None:
    from legofmt.main.generate import GenerateOut
    gen = GenerateOut(str(mc_ckpts[0]), str(mc_ckpts[1]))
    assert gen.cond_names == ("Config",)
    assert uncompiled(gen.model.model).vf.cat_emb is not None and gen.gen_mult.embd_cat_ is not None
    pos, mom = torch.tensor([[-25.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0]])
    energy, pdg = torch.tensor([100.0, 300.0]), torch.tensor([11])
    out = gen.gen_model_w_g4_args(3, pos, mom, energy, None, None, pdg, Config=torch.tensor([5, 255]))
    assert out["per_event"]["Config"].tolist() == [5.0] * 3 + [255.0] * 3   # gun-major, n = 3 per gun
    assert out["per_particle"]["Incoming"].shape[0] == 6
    with pytest.raises(ValueError, match="Config"):
        gen.gen_model_w_g4_args(3, pos, mom, energy, None, None, pdg)


# --- learned marching-cube tokens (mc_tokens) in place of the nn.Embedding -----

def _mc_spec(n: int = N_CAT, T: int = 5, d: int = 12) -> dict:
    """A random token table: id i has 1 + i % T tokens, the rest padding."""
    g = torch.Generator().manual_seed(1)
    return {"tokens": torch.randn(n, T, d, generator=g),
            "padding": torch.arange(T) >= (1 + torch.arange(n) % T).unsqueeze(1)}


MC_MODES = ("rows", "pool", "xattn", "pool+xattn")


def _mc_vf(spec: dict, mode: str = "rows") -> CFMTrafo_x:
    torch.manual_seed(0)
    return CFMTrafo_x(h_dim=16, nhead=2, max_seq_l=6, ntypes=4, in_dim=7, nlayers=1, dropout=0.0, npdgids=4,
                      cat_cond={"slot": 0, "n": N_CAT, "mc_tokens": spec, "mc_heads": 2, "mc_mode": mode},
                      use_adaptive_rmsnorm=True, use_adaptive_layerscale=True)


def _mc_projs(vf: CFMTrafo_x) -> list[torch.nn.Linear]:
    """The token projections the id goes through in this mode."""
    return [m.proj[1] for m in (vf.mc, vf.cat_emb) if m is not None]


@pytest.mark.parametrize("mode", MC_MODES)
def test_mc_flow_reads_the_id_only_through_its_tokens(mode) -> None:
    spec = _mc_spec()
    vf = _mc_vf(spec, mode).eval()
    assert (vf.cat_emb is not None) == ("pool" in mode) and (vf.mc is not None) == (mode != "pool")
    assert vf.mc is None or vf.mc.T == 5
    assert not any(".tokens" in k or ".padding" in k for k in vf.state_dict())
    assert not torch.allclose(_vf_out(vf, 3.0), _vf_out(vf, 5.0))
    same = {"tokens": spec["tokens"].clone(), "padding": spec["padding"].clone()}
    same["tokens"][5], same["padding"][5] = same["tokens"][3], same["padding"][3]
    vf = _mc_vf(same, mode).eval()
    assert torch.equal(_vf_out(vf, 3.0), _vf_out(vf, 5.0))   # nothing else of the id is left


@pytest.mark.parametrize("mode", MC_MODES)
def test_mc_flow_ignores_padding_and_trains_the_projection(mode) -> None:
    spec = _mc_spec()
    vf = _mc_vf(spec, mode)
    out = _vf_out(vf, 2.0)                           # id 2: 3 tokens, 2 padded
    assert out.shape == (3, 6, 7)
    assert out[:, [0, 2]].abs().max() == 0           # conditioning rows (mask 0) get no velocity
    other = {"tokens": spec["tokens"].clone(), "padding": spec["padding"]}
    other["tokens"][2, 3:] = 1e3
    assert torch.allclose(out, _vf_out(_mc_vf(other, mode), 2.0))
    out.square().sum().backward()
    assert all(p.weight.grad.abs().sum() > 0 for p in _mc_projs(vf))


@pytest.mark.parametrize("mode", MC_MODES)
def test_mc_flow_packed_and_per_token_conditions_agree(mode) -> None:
    """Per-event t uses the packed (B, 3, D) adaptive-norm condition, whose generated-token selector must skip the T
    prefix tokens; the equal per-token t (conditioning rows at t = 1) takes the unpacked path."""
    vf = _mc_vf(_mc_spec(), mode).eval()
    assert vf._packed_cond
    B, L = 3, 6
    g = torch.Generator().manual_seed(0)
    x = torch.randn(B, L, 7, generator=g)
    x[:, 0, 0] = torch.tensor([1.0, 2.0, 4.0])
    mask = torch.tensor([[0, 1, 0, 1, 1, 1]]).expand(B, -1)
    ex = dict(mask=mask, attn_mask=torch.ones(B, L, dtype=torch.bool), types=torch.arange(L).clamp_max(3).view(1, -1),
              pdgids=torch.randint(0, 4, (B, L, 1), generator=g))
    torch.testing.assert_close(vf(x, t=torch.full((B, 1), 0.3), **ex), vf(x, t=torch.where(mask == 1, 0.3, 1.0), **ex),
                               rtol=1e-5, atol=1e-6)


def test_mc_flow_xattn_cross_attends_without_prefix_rows() -> None:
    vf = _mc_vf(_mc_spec(), "xattn")
    assert vf.mc_xattn and not vf.mc_rows and vf.vf.attn_layers.layer_types == ("a", "c", "f")
    assert _mc_vf(_mc_spec(), "rows").vf.attn_layers.layer_types == ("a", "f")
    deep = CFMTrafo_x(h_dim=16, nhead=2, max_seq_l=6, ntypes=4, in_dim=7, nlayers=6, dropout=0.0, npdgids=4,
                      cat_cond={"slot": 0, "n": N_CAT, "mc_tokens": _mc_spec(), "mc_mode": "xattn"},
                      use_adaptive_rmsnorm=True, use_adaptive_layerscale=True)
    assert deep.mc_xattn_at == [0, 2, 4]   # the default 3 cross-attention layers of 6, evenly spaced
    assert deep.vf.attn_layers.layer_types == ("a", "c", "f", "a", "f") * 3
    assert _vf_out(deep, 2.0).shape == (3, 6, 7)
    seen = []
    vf.vf.attn_layers.register_forward_pre_hook(lambda m, a, kw: seen.append((a[0].shape, kw["context"].shape)),
                                                with_kwargs=True)
    assert _vf_out(vf, 2.0).shape == (3, 6, 7)
    assert seen == [(torch.Size([3, 6, 16]), torch.Size([3, 5, 16]))]   # the sequence as is, the T tokens aside


def test_mc_flow_pool_is_the_id_rows_embedding() -> None:
    vf = _mc_vf(_mc_spec(), "pool").eval()
    keys = vf.state_dict().keys()
    assert vf.mc is None and any(k.startswith("cat_emb.query") for k in keys)   # V2's names
    assert any(k.startswith("cat_emb.attn") for k in keys) and not any(k.startswith("mc.") for k in keys)
    with torch.no_grad():
        vf.cat_emb.attn.out_proj.weight.zero_()
        vf.cat_emb.attn.out_proj.bias.zero_()
    assert torch.equal(_vf_out(vf, 3.0), _vf_out(vf, 5.0))


def test_mc_mode_checks() -> None:
    from legofmt.mod_comps.config import _cat_cond_args
    with pytest.raises(ValueError, match="mc_mode"):
        _mc_vf(_mc_spec(), "concat")
    spec = _mc_spec()
    with pytest.raises(ValueError, match="model_conf.mc_mode"):
        _cat_cond_args({"mc_tokens": spec, "mc_mode": "concat"}, ("Config", N_CAT), "model_conf", slot=0, n=N_CAT)
    args = _cat_cond_args({"mc_tokens": spec}, ("Config", N_CAT), "model_conf", slot=0, n=N_CAT)
    assert args["mc_mode"] == "rows" and args["mc_xattn_layers"] == 3


def test_mc_mult_proj_in() -> None:
    m = _mult(mc_tokens=_mc_spec(), mc_heads=2).eval()   # the multiplicity model pools the tokens
    assert m.rc.cat_cond["col"] == 0 and m.rc.cat_cond["mc_heads"] == 2
    assert not torch.allclose(m.proj_in(_in_tok(3.0)), m.proj_in(_in_tok(5.0)))
    with torch.no_grad():
        m.embd_cat_.attn.out_proj.weight.zero_()
        m.embd_cat_.attn.out_proj.bias.zero_()
    assert torch.equal(m.proj_in(_in_tok(3.0)), m.proj_in(_in_tok(5.0)))


def test_mc_spec_checks(tmp_path) -> None:
    from legofmt.mod_comps.config import _mc_tokens_spec
    path = tmp_path / "mc.pt"
    torch.save({**_mc_spec(), "source": "x", "token_kinds": ["cell"]}, path)
    conf = {"mc_tokens": {"path": str(path)}}
    spec = _mc_tokens_spec(conf, ("Config", N_CAT), "model_conf")
    assert conf["mc_tokens"] is spec and spec["path"] == str(path) and spec["tokens"].shape == (N_CAT, 5, 12)
    assert _mc_tokens_spec({}, None, "model_conf") is None
    with pytest.raises(ValueError, match="has 8 ids"):
        _mc_tokens_spec({"mc_tokens": {"path": str(path)}}, ("Config", 256), "model_conf")
    with pytest.raises(ValueError, match="no model_conf.cat_cond"):
        _mc_tokens_spec({"mc_tokens": {"path": str(path)}}, None, "model_conf")


def _mc_flow_cfg(data: Path, mc_path: Path, mode: str | None = None) -> dict:
    cfg = {"dl_conf": {"lds_args": {"data": str(data)}, "bs": 8, "num_workers": 0},
            "val_conf": {"val_frac": 0.2, "seed": 0},
            "base_conf": {"kappa": 8.0, "base_dist": "poles", "scale_dist": "uniform"},
            "model_conf": {"manifold": MANIFOLD, "mc_tokens": {"path": str(mc_path)},
                           "model_args": {"h_dim": 16, "nlayers": 1, "nhead": 2, "in_dim": 7, "ff_mult": 1,
                                          "dropout": 0.0, "use_adaptive_rmsnorm": True}},
            "opt_conf": {"opt": "schedulefree", "lr": 1e-3}}
    if mode is not None:
        cfg["model_conf"]["mc_mode"] = mode
    return cfg


@pytest.mark.parametrize("mode", [None, "xattn", "pool+xattn"])
def test_mc_flow_trains_and_reloads_without_the_file(mc_dir, tmp_path, mode) -> None:
    from legofmt.main.modules import LEGOLtng
    mc_path = tmp_path / "mc_tokens.pt"
    torch.save(_mc_spec(256), mc_path)
    torch.manual_seed(0)
    model = LEGOLtng(_mc_flow_cfg(mc_dir[1], mc_path, mode))
    vf = uncompiled(model.model).vf
    assert (vf.cat_emb is None) == (mode != "pool+xattn") and vf.mc.num_embeddings == 256
    assert vf.mc_xattn == (mode is not None)
    model.setup()
    batch = model.on_before_batch_transfer(next(iter(model.train_dataloader())), 0)
    model.on_fit_start()
    model.train()
    loss = model._step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.weight.grad.abs().sum() > 0 for p in _mc_projs(vf))

    ckpt = tmp_path / "flow.pt"   # as scripts/train.py saves it
    torch.save({"state_dict": vf.state_dict(), "config": model.rc.config}, ckpt)
    mc_path.unlink()              # the checkpoint's config carries the table
    full = torch.load(ckpt, weights_only=False)
    vf2 = uncompiled(LEGOLtng(full).model).vf
    assert torch.equal(vf2.mc.tokens, vf.mc.tokens) and vf2.mc_xattn == vf.mc_xattn
    vf.eval(), vf2.eval()
    with torch.no_grad():
        for a, b in zip(vf2.mc(torch.tensor([0, 5, 255])), vf.mc(torch.tensor([0, 5, 255]))):
            assert torch.equal(a, b)


def test_mc_mult_trains_and_reloads_without_the_file(mc_dir, tmp_path) -> None:
    from legofmt.multiplicity.model import MultModel
    mc_path = tmp_path / "mc_tokens.pt"
    torch.save(_mc_spec(256), mc_path)
    cfg = {"dl_conf": {"lds_args": {"data": str(mc_dir[1])}, "bs": 8, "num_workers": 0},
           "val_conf": {"val_frac": 0.2, "seed": 0},
           "mm_conf": {"h_dim": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0, "use_abs_pos_emb": False,
                       "post_emb_norm": False, "bs": 8, "model_args": {"use_adaptive_rmsnorm": True},
                       "mc_tokens": {"path": str(mc_path)}, "mc_heads": 2},
           "opt_conf": {"opt": "schedulefree", "lr": 1e-3}}
    torch.manual_seed(0)
    model = MultModel(cfg)
    model.setup()
    in_tok, counts, pdgid_in_idx = next(iter(model.train_dataloader()))[:3]
    logits, _, _ = model._teacher_logits(in_tok, counts, pdgid_in_idx)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), counts.reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()
    assert model.embd_cat_.query.grad.abs().sum() > 0

    ckpt = tmp_path / "mult.pt"
    torch.save({"state_dict": model.state_dict(), "config": model.rc.config}, ckpt)
    mc_path.unlink()
    model2 = MultModel(torch.load(ckpt, weights_only=False))
    model.eval(), model2.eval()
    with torch.no_grad():
        assert torch.equal(model2.embd_cat_(torch.tensor([0, 5, 255])), model.embd_cat_(torch.tensor([0, 5, 255])))
