<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

<img src="https://github.com/beam-bots/bb/blob/main/logos/beam_bots_logo.png?raw=true" alt="Beam Bots Logo" width="250" />

# bb_estimator_semantic_segmentation

[![CI](https://github.com/beam-bots/bb_estimator_semantic_segmentation/actions/workflows/ci.yml/badge.svg)](https://github.com/beam-bots/bb_estimator_semantic_segmentation/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Hex version badge](https://img.shields.io/hexpm/v/bb_estimator_semantic_segmentation.svg)](https://hex.pm/packages/bb_estimator_semantic_segmentation)
[![Hexdocs badge](https://img.shields.io/badge/docs-hexdocs-purple)](https://hexdocs.pm/bb_estimator_semantic_segmentation)
[![REUSE status](https://api.reuse.software/badge/github.com/beam-bots/bb_estimator_semantic_segmentation)](https://api.reuse.software/info/github.com/beam-bots/bb_estimator_semantic_segmentation)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/beam-bots/bb_estimator_semantic_segmentation)

A [Beam Bots](https://github.com/beam-bots/bb) estimator that divides camera
frames into regions by class - ground, path, obstacle, sky; floor, shelf,
pallet; table, part, gripper - with any semantic segmentation model declared
through [`bb_inference`](https://github.com/beam-bots/bb_inference).

```elixir
inference do
  model :segmenter do
    runtime BB.Inference.OpenCV
    source "https://huggingface.co/anand-bala/goose-ppliteseg-class-512-onnx/resolve/b1123c0e71b1b466446d2648181598e79d1e2d1a/ppliteseg_class_512.onnx"
    sha256 "627e56912e6cf2518159b138db13b0de8f8f466ef28543d0d0eb110190a056dc"
    codec {BB.Estimator.SemanticSegmentation.PixelClasses,
           std: 255.0, remap: BB.Estimator.SemanticSegmentation.Goose.group_remap()}
    labels BB.Estimator.SemanticSegmentation.Goose.groups()
  end
end

topology do
  link :base do
    sensor :camera, {BB.Camera.V4L, device: "/dev/video0"} do
      estimator :terrain, {BB.Estimator.SemanticSegmentation, model: :segmenter}
    end
  end
end
```

The estimator names only the model. For each frame it examines, it
publishes a `BB.Message.Vision.Segmentation` at its own path: each class's
regions, as polygons with holes in frame pixels, labelled, with the frame's
capture time. [`bb_liveview`](https://github.com/beam-bots/bb_liveview)
fills them over the camera's preview, a colour per class.

## What's in it

- **`BB.Estimator.SemanticSegmentation`** - the estimator: runs the model's
  codec, traces the class map's regions, applies labels, publishes.
- **The `:semantic_segmentation` task**
  (`BB.Estimator.SemanticSegmentation.Codec`) - what a segmentation codec
  takes and gives.
- **`BB.Estimator.SemanticSegmentation.PixelClasses`** - a codec for any
  model with one image input and one output of per-class scores or class
  indices, which can fold classes together.
- **`BB.Message.Vision.Segmentation`** - the message, and its camera overlay.
- **`BB.Estimator.SemanticSegmentation.Goose`** - labels and groups for
  models trained on the GOOSE outdoor dataset.

## Installation

```bash
mix igniter.install bb_estimator_semantic_segmentation
```

The model also needs a runtime package, such as
[`bb_inference_opencv`](https://github.com/beam-bots/bb_inference_opencv)
for ONNX.

## Documentation

How-to guides:

- [Use a segmentation model](documentation/how-to/use-a-segmentation-model.md)
- [Write a segmentation codec](documentation/how-to/write-a-segmentation-codec.md)

Explanation:

- [Why regions are polygons](documentation/topics/why-regions-are-polygons.md)

Reference:

- [Error types](documentation/reference/error-types.md)
- [Telemetry events](documentation/reference/telemetry-events.md)
- [Hexdocs](https://hexdocs.pm/bb_estimator_semantic_segmentation)
