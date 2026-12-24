#!/usr/bin/env python3
# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
"""Trains the patch predictor, WorldBolt's first learned world model, and writes its weights.

The model is a small latent predictor of the JEPA family, with a decoder so that its predictions
can be scored in image space like any other model of the workshop (ADR-005, ADR-006):

    encoder    a patch of 8 x 8 pixels                      -> a latent of 64 numbers
    predictor  the latents of a patch at t-1 and t, and the
               mean latents of the whole frame at t-1 and t -> the latent of that patch at t+1
    decoder    a latent                                     -> the change of that patch of 8 x 8
                                                               pixels from t to t+1

The predicted frame is the last frame plus the decoded change, clamped to [0, 1]. Predicting the
change and not the patch matters: a first version that decoded the whole patch had to carry its
texture through the latent and scored worse than repeating the last frame.

It is trained on recordings made by `worldbolt --record`, of any source of the workshop: what the
recordings say of their streams, their names and the origin of their data, is written with the
weights. A recording of real data is data about a person: weights trained on one are not to be
committed without what ADR-013 asks. It has two losses: the decoded prediction
against the next frame, and the predicted latent against the latent a slowly updated copy of the
encoder gives of the next frame.

The weights are written as a safetensors file, with tensors named as src/models/Learned.cppm reads
them, the provenance of the training in the file's metadata, and one golden example (two input
frames and the output computed here) that the C++ engine must reproduce within a tolerance.

Requires PyTorch and NumPy. It is a tool: nothing of it is part of the workshop's executable.
"""

import argparse
import hashlib
import json
import struct
import sys

import numpy as np
import torch
from torch import nn

PATCH = 8
LATENT = 64


def layout_of(path, data):
    """Where the name length is and how long the head of a frame is, by the version of the file (ADR-011)."""
    if data[:8] == b"WBREC001":
        return 28, 16
    if data[:8] == b"WBREC002":
        return 36, 24
    raise ValueError(f"{path} is not a WorldBolt recording")


def read_recording(path):
    """The frames of a .wbrec file as an array [frames, height, width] of float32 (ADR-011).

    The actions a recording of version 2 may carry are not read: this model is told none."""
    with open(path, "rb") as file:
        data = file.read()
    name_at, head = layout_of(path, data)
    width, height = struct.unpack_from("<II", data, 8)
    (name_length,) = struct.unpack_from("<I", data, name_at)
    offset = name_at + 4 + name_length
    frame_bytes = head + width * height * 4
    count = (len(data) - offset) // frame_bytes
    frames = np.empty((count, height, width), dtype=np.float32)
    for index in range(count):
        start = offset + index * frame_bytes + head
        frames[index] = np.frombuffer(data, dtype="<f4", count=width * height, offset=start).reshape(height, width)
    return frames


ORIGINS = {0: "synthetic", 1: "real", 2: "simulated", 3: "replayed"}


def describe_recording(path):
    """What a .wbrec file says of its stream: its name and the origin of its data (ADR-010, ADR-011)."""
    with open(path, "rb") as file:
        data = file.read(40 + 256)
    name_at, _ = layout_of(path, data)
    (name_length,) = struct.unpack_from("<I", data, name_at)
    name = data[name_at + 4:name_at + 4 + name_length].decode("utf-8", errors="replace")
    return f"{name} ({ORIGINS.get(data[17], 'unknown origin')})"


def patchify(frames):
    """[batch, height, width] -> [batch, patches, PATCH * PATCH], patches and pixels in row-major order."""
    batch, height, width = frames.shape
    grid = frames.reshape(batch, height // PATCH, PATCH, width // PATCH, PATCH)
    return grid.permute(0, 1, 3, 2, 4).reshape(batch, (height // PATCH) * (width // PATCH), PATCH * PATCH)


def unpatchify(patches, height, width):
    batch = patches.shape[0]
    grid = patches.reshape(batch, height // PATCH, width // PATCH, PATCH, PATCH)
    return grid.permute(0, 1, 3, 2, 4).reshape(batch, height, width)


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))


class PatchPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mlp(PATCH * PATCH, 128, LATENT)
        self.predictor = mlp(4 * LATENT, 192, LATENT)
        self.decoder = mlp(LATENT, 128, PATCH * PATCH)

    def predict_latent(self, previous, last):
        """previous, last: [batch, patches, pixels] -> predicted latents [batch, patches, LATENT]."""
        z_previous = self.encoder(previous)
        z_last = self.encoder(last)
        context_previous = z_previous.mean(dim=1, keepdim=True).expand_as(z_previous)
        context_last = z_last.mean(dim=1, keepdim=True).expand_as(z_last)
        return self.predictor(torch.cat([z_previous, z_last, context_previous, context_last], dim=-1))

    def forward(self, previous_frame, last_frame):
        """Two frames [batch, height, width] -> the predicted next frame, clamped to [0, 1]."""
        _, height, width = last_frame.shape
        latent = self.predict_latent(patchify(previous_frame), patchify(last_frame))
        return (last_frame + unpatchify(self.decoder(latent), height, width)).clamp(0.0, 1.0)


def write_safetensors(path, tensors, metadata):
    """Writes the safetensors layout by hand, so that the tool needs no library for it."""
    header = {"__metadata__": metadata}
    blobs = []
    offset = 0
    for name in sorted(tensors):
        array = np.ascontiguousarray(tensors[name], dtype="<f4")
        blob = array.tobytes()
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    with open(path, "wb") as file:
        file.write(struct.pack("<Q", len(encoded)))
        file.write(encoded)
        for blob in blobs:
            file.write(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="+", help="recordings to train on (.wbrec)")
    parser.add_argument("--validation", required=True, help="a recording kept out of training")
    parser.add_argument("--output", required=True, help="the safetensors file to write")
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()

    torch.manual_seed(arguments.seed)
    generator = np.random.default_rng(arguments.seed)
    streams = [torch.from_numpy(read_recording(path)) for path in arguments.recordings]
    validation = torch.from_numpy(read_recording(arguments.validation))
    device = torch.device(arguments.device)

    model = PatchPredictor().to(device)
    target_encoder = mlp(PATCH * PATCH, 128, LATENT).to(device)
    target_encoder.load_state_dict(model.encoder.state_dict())
    for parameter in target_encoder.parameters():
        parameter.requires_grad_(False)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, arguments.steps)

    def batch_of(count):
        previous, last, following = [], [], []
        for _ in range(count):
            stream = streams[generator.integers(len(streams))]
            index = generator.integers(1, stream.shape[0] - 1)
            previous.append(stream[index - 1])
            last.append(stream[index])
            following.append(stream[index + 1])
        return (torch.stack(previous).to(device), torch.stack(last).to(device), torch.stack(following).to(device))

    def validate():
        model.eval()
        with torch.no_grad():
            previous, last, following = validation[:-2].to(device), validation[1:-1].to(device), validation[2:].to(device)
            learned = ((model(previous, last) - following) ** 2).mean().item()
            persistence = ((last - following) ** 2).mean().item()
        model.train()
        return learned, persistence

    for step in range(1, arguments.steps + 1):
        previous, last, following = batch_of(arguments.batch)
        latent = model.predict_latent(patchify(previous), patchify(last))
        height, width = last.shape[1:]
        decoded = last + unpatchify(model.decoder(latent), height, width)
        with torch.no_grad():
            target = target_encoder(patchify(following))
        image_loss = ((decoded - following) ** 2).mean()
        latent_loss = ((latent - target) ** 2).mean()
        loss = image_loss + latent_loss
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        with torch.no_grad():
            for slow, fast in zip(target_encoder.parameters(), model.encoder.parameters()):
                slow.mul_(0.99).add_(fast, alpha=0.01)
        if step % 1000 == 0 or step == arguments.steps:
            learned, persistence = validate()
            print(f"step {step:6d}  image loss {image_loss.item():.6f}  latent loss {latent_loss.item():.6f}  "
                  f"validation MSE {learned:.6f}  (persistence {persistence:.6f})", flush=True)

    learned, persistence = validate()
    model = model.to("cpu").eval()
    tensors = {name: parameter.detach().numpy() for name, parameter in model.state_dict().items()}
    # One golden example, from the validation stream: the engine must reproduce `golden.output`.
    with torch.no_grad():
        golden_previous, golden_last = validation[10:11], validation[11:12]
        golden_output = model(golden_previous, golden_last)
    tensors["golden.previous"] = golden_previous[0].numpy()
    tensors["golden.last"] = golden_last[0].numpy()
    tensors["golden.output"] = golden_output[0].numpy()

    def digest(path):
        with open(path, "rb") as file:
            return hashlib.sha256(file.read()).hexdigest()

    metadata = {
        "format": "worldbolt.patch-predictor.v1",
        "patch": str(PATCH),
        "latent": str(LATENT),
        "trained_with": f"PyTorch {torch.__version__}",
        "steps": str(arguments.steps),
        "batch": str(arguments.batch),
        "seed": str(arguments.seed),
        "training_streams": "; ".join(sorted({describe_recording(path) for path in arguments.recordings})),
        "validation_stream": describe_recording(arguments.validation),
        "training_recordings_sha256": ",".join(digest(path) for path in arguments.recordings),
        "validation_recording_sha256": digest(arguments.validation),
        "validation_mse": f"{learned:.8f}",
        "validation_mse_persistence": f"{persistence:.8f}",
    }
    write_safetensors(arguments.output, tensors, metadata)
    print(f"wrote {arguments.output}: {sum(t.size for t in tensors.values())} numbers, sha256 {digest(arguments.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
