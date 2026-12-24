#!/usr/bin/env python3
# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
#
# WorldBolt - tools
# Role: the record of how the example of a published image encoder was computed (roadmap, W3):
#       the weights of DINOv2 small, fetched by worldbolt_weights.py, given an image whose every
#       number is a formula, by the code of their publisher; what comes out is kept, in part, as
#       the example the engine is compared with (models/published/).
#
# This is not part of the workshop: nothing of it is built or run by it, and no scenario needs it.
# It needs PyTorch, the `transformers` library and the `safetensors` library, which the workshop
# does not: it was run once, on the day and with the versions the example file states.
#
# The model is built from the sizes its publisher states and given the fetched safetensors file:
# nothing is downloaded, and no serialised object is loaded.

import argparse
import hashlib
import sys

import numpy
import torch
import transformers
from safetensors.torch import load_file, save_file

SIDE = 518
PATCH = 14
# The patches whose tokens are kept, as (column, row), both from 0.
KEPT = [(0, 0), (36, 0), (18, 18), (5, 30), (36, 36)]


def image() -> numpy.ndarray:
    """Three channels of 518 x 518 numbers between -2 and 2, each a formula of whole numbers."""
    c, y, x = numpy.meshgrid(numpy.arange(3, dtype=numpy.int64), numpy.arange(SIDE, dtype=numpy.int64), numpy.arange(SIDE, dtype=numpy.int64), indexing="ij")
    level = (7 * x + 13 * y + 101 * c + 3 * ((x * y) % 97)) % 256
    return (level.astype(numpy.float64) / 255.0 * 4.0 - 2.0).astype(numpy.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", help="the fetched model.safetensors of facebook/dinov2-small")
    parser.add_argument("output", help="the example file to write")
    parser.add_argument("--revision", required=True, help="the commit of the repository the weights are of")
    parser.add_argument("--day", required=True, help="the day, as YYYY-MM-DD")
    arguments = parser.parse_args()

    digest = hashlib.sha256(open(arguments.weights, "rb").read()).hexdigest()
    config = transformers.Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, mlp_ratio=4, patch_size=PATCH, image_size=SIDE,
                                       layer_norm_eps=1e-6, hidden_act="gelu", use_swiglu_ffn=False, layerscale_value=1.0)
    model = transformers.Dinov2Model(config)
    missing, unexpected = model.load_state_dict(load_file(arguments.weights), strict=False)
    if missing or unexpected:
        print(f"the weights do not fit the model: missing {missing}, unexpected {unexpected}", file=sys.stderr)
        return 1
    model.eval()
    pixels = image()
    with torch.no_grad():
        tokens = model(pixel_values=torch.from_numpy(pixels)[None]).last_hidden_state[0].to(torch.float32)
    across = SIDE // PATCH
    kept = torch.stack([tokens[1 + row * across + column] for column, row in KEPT])
    save_file(
        {"example.of_the_image": tokens[0].contiguous(), "example.of_patches": kept.contiguous(), "example.mean_of_patches": tokens[1:].mean(dim=0).contiguous()},
        arguments.output,
        metadata={
            "format": "worldbolt.published-example.v1",
            "model": "DINOv2 ViT-S/14, facebook/dinov2-small",
            "revision": arguments.revision,
            "weights_sha256": digest,
            "licence_stated_by_the_repository": "apache-2.0",
            "computed_with": f"transformers {transformers.__version__} (Dinov2Model), PyTorch {torch.__version__}, on the processor, 32-bit floats",
            "computed_on": arguments.day,
            "image": "3 x 518 x 518; the number of channel c, row y, column x is (((7x + 13y + 101c + 3((xy) mod 97)) mod 256) / 255) * 4 - 2",
            "image_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            "heads": "6",
            "epsilon": "1e-6",
            "patches": ";".join(f"{column},{row}" for column, row in KEPT),
            "tokens": "the last hidden state: after the last normalisation",
        },
    )
    print(f"weights {digest}\nimage   {hashlib.sha256(pixels.tobytes()).hexdigest()}\ntokens  {tuple(tokens.shape)}, of the image from {tokens[0].min():.4f} to {tokens[0].max():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
