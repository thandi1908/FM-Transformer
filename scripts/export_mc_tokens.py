"""Export lego-vocab's learned marching-cube tokens as a table the flow and multiplicity models embed the "Config" id
with (model_conf.mc_tokens / mm_conf.mc_tokens: {path: OUT}), instead of an nn.Embedding(256).

MODEL is a model.pt of lego-vocab's scripts/train_marching_cube_field.py (a MarchingCubeFieldAE state dict; its
token kinds, d_model and number of blocks are read from the keys). Every configuration i (0-255, the corner bitmask
prep_marching_cubes.py's "Config" holds) is encoded at the midpoint slides (t = 0.5), as the events were simulated.
OUT holds {"tokens" [256, T, d_model], "padding" [256, T] (True: no token), "source", "token_kinds"}.

Needs lego_vocab (and torch_geometric), which legofmt itself does not: run it in lego-vocab's environment, e.g.

    cd ../lego-vocab && pixi run python ../FM-Transformer/scripts/export_mc_tokens.py results/cells/model.pt \\
        --out ../FM-Transformer/mc_tokens.pt
"""

import argparse
from pathlib import Path

import torch
from torch_geometric.data import Batch

from lego_vocab.data.graph.marching_cube import cube_graph
from lego_vocab.ml.models.marching_cube_field import TOKEN_KINDS, MarchingCubeFieldAE

N_CONFIGS = 256


def load_model(path: Path) -> tuple[MarchingCubeFieldAE, list[str]]:
    """Rebuild the model from the names and shapes in its state dict (as lego-vocab's marching_cube_field_gif.py)."""
    state = torch.load(path, map_location="cpu")
    tokens = [kind for kind in TOKEN_KINDS if f"embed_token.{kind}.weight" in state]
    n_blocks = len({key.split(".")[2] for key in state if key.startswith("encoder.blocks.")})
    d_model = state["encoder.embed.cell.0.weight"].size(0)
    model = MarchingCubeFieldAE(d_model, n_blocks, tokens)
    model.load_state_dict(state)
    return model.eval(), tokens


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path, help="model.pt of lego-vocab's train_marching_cube_field.py")
    p.add_argument("--out", type=Path, required=True, help="output file, or a directory for OUT/mc_tokens.pt")
    args = p.parse_args()
    if args.out.is_dir():
        args.out = args.out / "mc_tokens.pt"

    model, kinds = load_model(args.model)
    with torch.no_grad():
        z, padding = model.encode(Batch.from_data_list([cube_graph(m) for m in range(N_CONFIGS)]))
    assert not padding.all(1).any(), "a configuration without tokens"
    torch.save({"tokens": z.float().contiguous(), "padding": padding.contiguous(),
                "source": str(args.model.resolve()), "token_kinds": kinds}, args.out)
    n = (~padding).sum(1)
    print(f"{args.out}: tokens {tuple(z.shape)} ({'+'.join(kinds)}), {n.min().item()}-{n.max().item()} per "
          f"configuration")


if __name__ == "__main__":
    main()
