"""
A bigger ScotGen that begins exactly where a smaller one stopped.

More one-stream blocks are added to a trained model. Every block the model had keeps its weights and its
place in the order; the new ones sit just before the last block and start out adding nothing, so the grown
model draws the same picture as the one it came from, to the last decimal. Training then goes on from there
and the new blocks learn. Nothing the model learned is thrown away.

    python -m scotgen.grow --from step_0120000.pt --blocks 56 --to grown.pt
    python -m scotgen.grow --self-test

`--blocks` is the number of one-stream blocks the grown model has (ScotGen Pro has 24). The file written is
a checkpoint a run of the bigger size carries on from: weights and their average are grown, the step count
and the units the model works in are kept, and the optimizer starts fresh (its memory is per weight, and the
new weights have none).

A model can also be made wider, by a whole number of times (twice, three times):

    python -m scotgen.grow --from step_0120000.pt --wider 2 --to wide.pt

Every number the model carries is then carried that many times over, side by side, and every weight that reads
them shares its old value out between the copies. The sums come to what they were, so the wider model also gives
the answer of the one it came from (to rounding: the same sums are added up in a different order). The shares are
uneven and differ from weight to weight, so the copies are not twins: training moves them apart and the extra
width gets used. Twice as wide is about four times the weights.
"""

import argparse
import inspect
import sys
from pathlib import Path

import torch

from .model import ScotGen, architecture_fingerprint

SILENT = ("attn.to_out.weight", "attn.to_out.bias", "mlp.fc2.weight", "mlp.fc2.bias")    # what a block adds passes through these


def bigger_config(config, blocks):
    """The settings of the grown model: the same in everything but its number of one-stream blocks."""
    had = int(config["depth_single"])
    if blocks <= had:
        raise ValueError(f"The model already has {had} one-stream blocks. Ask for more than that.")
    accepted = set(inspect.signature(ScotGen.__init__).parameters) - {"self"}
    # The block the picture features are read from stays the one it was: it is in the part that does not move.
    return {**{key: value for key, value in config.items() if key in accepted}, "depth_single": int(blocks),
            "repa_block": int(config["repa_block"])}


def place(name, had, blocks):
    """Where a weight of the smaller model sits in the grown one: only the last one-stream block moves, to the end."""
    start = f"single_blocks.{had - 1}."
    return f"single_blocks.{blocks - 1}." + name[len(start):] if name.startswith(start) else name


def grown(weights, config, blocks, fresh=None):
    """
    (weights, settings) of the grown model. `weights` is the smaller model's, by name. `fresh` is a newly made
    model of the grown size (made here if not given); its new blocks are kept as made, but silenced.
    """
    settings = bigger_config(config, blocks)
    had = int(config["depth_single"])
    if fresh is None:
        fresh = {name: value.clone() for name, value in ScotGen(**settings).state_dict().items()}
    out = dict(fresh)                                   # nothing is copied here: a large model is held once, not twice
    for name, value in weights.items():
        target = place(name, had, blocks)
        if target not in out or out[target].shape != value.shape:
            raise ValueError(f"{name} has no place of its shape in the grown model.")
        out[target] = value.detach().to(out[target].dtype)
    new = [f"single_blocks.{index}." for index in range(had - 1, blocks - 1)]
    for name in out:
        if name.startswith(tuple(new)) and name.endswith(SILENT):
            out[name] = torch.zeros_like(out[name])
    return out, settings


# ---- wider ----

# Which side of each weight is as wide as the model. (rows, columns): how many model-widths that side holds
# (the MLP's inner layer is four, the shared modulation eighteen), or None where the side has nothing to do with
# the model's width (the codec's channels, the text model's width, a head's own size).
def sides(name):
    leaf = name.split(".")
    last, kind = leaf[-2] if len(leaf) > 1 else "", leaf[-1]
    if name == "reference_embed" or kind == "table":
        return 1, None
    if name.startswith(("text_norm.",)) or last in ("q_norm", "k_norm"):
        return None, None
    if name.startswith("patch_embed.") or name.startswith("text_projection.") or name.endswith("embedding.0." + kind):
        return 1, None
    if name.startswith("modulation."):
        return 18, 1
    if name.startswith("final_norm.modulation."):
        return 2, 1
    if name.startswith("output_projection.") or name.startswith("repa_projector.2."):
        return None, 1
    if last == "fc1":
        return 4, 1
    if last == "fc2":
        return 1, 4
    return 1, 1                                         # attention's four projections and the small two-layer nets


def side_by_side(value, axis, groups, times):
    """This side of a weight, with each model-width in it repeated `times` over."""
    shape = list(value.shape)
    width = shape[axis] // groups
    apart = value.reshape(shape[:axis] + [groups, width] + shape[axis + 1:])
    repeats = [1] * apart.dim()
    repeats[axis + 1] = times
    return apart.repeat(repeats).reshape(shape[:axis] + [groups * width * times] + shape[axis + 1:])


def wider_config(config, times):
    if int(times) != times or times < 2:
        raise ValueError("A model is made wider by a whole number of times: 2, 3, ...")
    accepted = set(inspect.signature(ScotGen.__init__).parameters) - {"self"}
    # More heads of the same size, so each head and its positions are exactly as they were.
    return {**{key: value for key, value in config.items() if key in accepted}, "hidden_size": int(config["hidden_size"]) * int(times),
            "num_heads": int(config["num_heads"]) * int(times), "repa_block": int(config["repa_block"])}


def widened_one_by_one(weights, config, times, seed=0):
    """Each weight of the wider model in turn, as (name, value), so a large model is never held twice over."""
    wider_config(config, times)
    times, width = int(times), int(config["hidden_size"])
    chance = torch.Generator().manual_seed(seed)
    for name, value in weights.items():
        rows, columns = sides(name)
        value = value.detach()
        if rows is not None:
            if name.endswith(".table"):
                value = side_by_side(value, 1, 1, times)
            else:
                if value.shape[0] != rows * width:
                    raise ValueError(f"{name} is not the shape this expects ({tuple(value.shape)}).")
                value = side_by_side(value, 0, rows, times)
        if columns is not None and value.dim() >= 2 and not name.endswith(".table"):
            if value.shape[1] != columns * width:
                raise ValueError(f"{name} is not the shape this expects ({tuple(value.shape)}).")
            # Each row shares its old weights out between the copies it now reads, unevenly, and no two rows alike.
            share = torch.rand(value.shape[0], times, generator=chance, dtype=torch.float64) * 0.5 + 0.75
            share = (share / share.sum(dim=1, keepdim=True)).to(value.dtype)
            wide = side_by_side(value, 1, columns, times)
            wide = wide.reshape(value.shape[0], columns, times, value.shape[1] // columns) * share[:, None, :, None]
            value = wide.reshape(value.shape[0], columns * times * (value.shape[1] // columns))
        yield name, value


def pulled_apart(model, width):
    """
    After a backward pass through a widened model: how differently the first two copies of what its last block
    writes are being pulled, as a share of the pull itself. Nothing: they are twins and would stay twins.
    """
    pull = model.single_blocks[-1].mlp.fc2.weight.grad
    return float((pull[:width] - pull[width:2 * width]).abs().max() / pull.abs().max().clamp_min(1e-30))


def widened(weights, config, times, seed=0):
    """(weights, settings) of the model made `times` as wide. `weights` is the narrower model's, by name."""
    return dict(widened_one_by_one(weights, config, times, seed)), wider_config(config, times)


def grow_checkpoint(data, blocks=None, wider=None):
    """A checkpoint of the smaller model, as a checkpoint of the grown one that a run carries on from."""
    config = data["model_config"]
    if wider:
        settings = wider_config(config, wider)
        model = ScotGen(**settings)
        weights, _ = widened(data["model"], config, wider)
        average, _ = widened(data["ema"]["shadow"], config, wider)
        weights, average = {**model.state_dict(), **weights}, {**model.state_dict(), **average}
    else:
        settings = bigger_config(config, blocks)
        model = ScotGen(**settings)
        fresh = model.state_dict()
        weights, _ = grown(data["model"], config, blocks, fresh)
        average, _ = grown(data["ema"]["shadow"], config, blocks, fresh)
    model.load_state_dict(weights)
    names = {name for name, _ in model.named_parameters()}
    out = {key: value for key, value in data.items() if key not in ("model", "ema", "optimizer", "fingerprint", "model_config")}
    out.update(model={name: value for name, value in weights.items() if name in names},
               ema={"shadow": {name: value for name, value in average.items() if name in names}, "updates": data["ema"]["updates"]},
               optimizer=None, fingerprint=architecture_fingerprint(model), model_config=model.config,
               grown_from={"fingerprint": data.get("fingerprint"), "depth_single": int(config["depth_single"]),
                           "hidden_size": int(config["hidden_size"]), "step": data.get("step")})
    return out


# ============================================================
# SELF-TEST
# ============================================================

def self_test():
    from .model import TINY

    torch.manual_seed(0)
    small = ScotGen(**TINY)
    with torch.no_grad():                               # a model that has learned something: nothing left at its starting zero
        for parameter in small.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    small.eval()
    channels, patch = small.latent_channels, small.patch_size
    noisy, text = torch.randn(2, channels, 8 * patch, 6 * patch), torch.randn(2, 12, small.text_embed_dim)
    references, times = torch.randn(2, 1, channels, 4 * patch, 4 * patch), torch.tensor([0.3, 0.8])

    def drawn(model, **more):
        with torch.no_grad():
            return model(noisy, text, times, **more)

    before, with_reference = drawn(small), drawn(small, references=references)
    assert before.abs().max() > 0.01, "the test model must draw something"

    weights, settings = grown(small.state_dict(), small.config, 7)
    big = ScotGen(**settings)
    big.load_state_dict(weights)
    big.eval()
    assert (len(big.single_blocks), big.repa_block) == (7, small.repa_block)
    assert sum(p.numel() for p in big.parameters()) > sum(p.numel() for p in small.parameters())
    same = (drawn(big) - before).abs().max().item()
    same_reference = (drawn(big, references=references) - with_reference).abs().max().item()
    assert same == 0.0 and same_reference == 0.0, (same, same_reference)
    print(f"[1] Grown from 3 to 7 one-stream blocks: the picture differs by {same:.1e} (exactly none).")

    # The new blocks are not dead: one step of training moves them, and then the picture changes.
    big.train()
    loss = big(noisy, text, times).square().mean()
    loss.backward()
    moved = big.single_blocks[3].attn.to_out.weight.grad.abs().max().item()
    assert moved > 0, "a new block must be able to learn"
    assert big.single_blocks[0].attn.to_q.weight.grad.abs().max().item() > 0
    print(f"[2] The new blocks learn: gradient {moved:.1e} reaches them.")

    # A whole checkpoint: weights and their average both grown, step and units kept, the optimizer fresh.
    average = {name: value + 0.01 for name, value in small.named_parameters()}
    kept = {"step": 4200, "wave": 2, "latent_transform": {"mean": [0.0], "std": [1.0]}, "rng": torch.get_rng_state(),
            "fingerprint": architecture_fingerprint(small), "model_config": small.config,
            "model": {name: value.detach() for name, value in small.named_parameters()},
            "optimizer": {"state": "old"}, "ema": {"shadow": average, "updates": 99}}
    made = grow_checkpoint(kept, 7)
    again = ScotGen(**{key: value for key, value in made["model_config"].items() if key in bigger_config(small.config, 7)})
    assert made["fingerprint"] == architecture_fingerprint(again) != kept["fingerprint"]
    assert (made["step"], made["wave"], made["optimizer"], made["ema"]["updates"]) == (4200, 2, None, 99)
    assert made["latent_transform"] == kept["latent_transform"] and made["grown_from"]["depth_single"] == 3
    again.load_state_dict(made["model"])
    again.eval()
    assert (drawn(again) - before).abs().max().item() == 0.0
    averaged = ScotGen(**TINY)
    averaged.load_state_dict(average, strict=False)
    averaged.eval()
    again.load_state_dict(made["ema"]["shadow"])
    assert (drawn(again) - drawn(averaged)).abs().max().item() == 0.0
    print("[3] A grown checkpoint carries the weights, their average, the step and the units; the optimizer starts fresh.")

    # Wider: the same answer to rounding, about four times the weights, and the copies are not twins.
    wide_weights, wide_settings = widened(small.state_dict(), small.config, 2)
    wide = ScotGen(**wide_settings)
    wide.load_state_dict(wide_weights)
    wide.eval()
    off = max((drawn(wide) - before).abs().max().item(), (drawn(wide, references=references) - with_reference).abs().max().item())
    size = float(before.abs().max())
    assert off < 1e-4 * size, (off, size)
    ratio = sum(p.numel() for p in wide.parameters()) / sum(p.numel() for p in small.parameters())
    assert 3.5 < ratio < 4.1 and (wide.hidden_size, len(wide.single_blocks)) == (2 * small.hidden_size, len(small.single_blocks))
    wide.train()
    wide(noisy, text, times).square().mean().backward()
    apart = pulled_apart(wide, small.hidden_size)
    assert apart > 0.01, "the two copies must be pulled differently, or the extra width could never be used"
    # In exact arithmetic it is the same model: with twice the digits the difference shrinks to nothing.
    print(f"[4] Twice as wide ({ratio:.1f} times the weights): the picture differs by {off / size:.1e} of its size (rounding); "
          f"the copies are pulled apart by {apart:.0%}.")
    again_wide = grow_checkpoint(kept, wider=2)
    check = ScotGen(**{key: value for key, value in again_wide["model_config"].items() if key in wide_settings})
    check.load_state_dict(again_wide["model"])
    check.eval()
    assert (drawn(check) - before).abs().max().item() < 1e-4 * size and again_wide["optimizer"] is None
    for wrong in (1, 1.5):
        try:
            widened(small.state_dict(), small.config, wrong)
            raise AssertionError("a model is made wider only by a whole number of times")
        except ValueError:
            pass
    for wrong in (3, 2):
        try:
            grown(small.state_dict(), small.config, wrong)
            raise AssertionError("a model cannot be grown to its own size or smaller")
        except ValueError:
            pass
    print("GROW SELF-TEST PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="source", help="the checkpoint to grow")
    parser.add_argument("--blocks", type=int, help="one-stream blocks in the grown model")
    parser.add_argument("--wider", type=int, help="make the model this many times as wide instead (2, 3, ...)")
    parser.add_argument("--to", dest="target", help="where to write the grown checkpoint")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not (args.source and args.target) or bool(args.blocks) == bool(args.wider):
        parser.error("give --from and --to, and either --blocks or --wider")
    data = torch.load(args.source, map_location="cpu", weights_only=True)
    made = grow_checkpoint(data, args.blocks, args.wider)
    Path(args.target).parent.mkdir(parents=True, exist_ok=True)
    torch.save(made, args.target)
    count = sum(value.numel() for value in made["model"].values())
    how = f"made {args.wider} times as wide" if args.wider else f"grown from {data['model_config']['depth_single']} to {args.blocks} one-stream blocks"
    print(f"{how[0].upper()}{how[1:]}: {count / 1e9:.2f}B weights, step {made.get('step')}. Written to {args.target}.")


if __name__ == "__main__":
    sys.exit(main())
