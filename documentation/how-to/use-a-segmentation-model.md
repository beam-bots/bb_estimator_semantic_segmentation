<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Use a segmentation model

This guide declares a semantic segmentation model, runs
`BB.Estimator.SemanticSegmentation` over a camera with it, and sets the
model's input conventions, labels and class folding. It assumes you have a
robot with a camera and the `BB.Inference` extension
(`mix igniter.install bb_estimator_semantic_segmentation` sets that up).

## Find out what the model takes and gives

`BB.Estimator.SemanticSegmentation.PixelClasses` reads any model with one
image input and one output that says the class of each pixel:

- per-class scores, logits or probabilities, as `{1, C, H, W}` or
  `{1, H, W, C}`, of `f32`, `u8` or `s8`, with at most 256 classes; or
- class indices, the argmax already taken, as `{1, H, W}`, `{1, 1, H, W}` or
  `{1, H, W, 1}`, of any integer type.

Declare the model with `PixelClasses` as its codec, build, and ask for its
description to see which you have:

```elixir
{:ok, loaded} = BB.Inference.loaded_model(MyRobot, :segmenter)
BB.Inference.Description.summary(loaded.description)
# => "inputs image {1, 3, 512, 512} f32; outputs logits {1, 64, 512, 512} f32"
```

A model `PixelClasses` can't read fails to load, with a line saying what it
expected and what it found.

## Set the input conventions

The image options default to RGB, stretched to fill the model's input, with
no normalisation. Set what the model was trained on in the codec options:

```elixir
# Pixels scaled to 0..1
codec {BB.Estimator.SemanticSegmentation.PixelClasses, std: 255.0}

# ImageNet normalisation, in RGB order
codec {BB.Estimator.SemanticSegmentation.PixelClasses,
       mean: {123.675, 116.28, 103.53}, std: {58.395, 57.12, 57.375}}

# BGR, letterboxed into a square input
codec {BB.Estimator.SemanticSegmentation.PixelClasses, colour: :bgr, resize: :letterbox}
```

The model's card or training configuration says which. Wrong conventions
give no error, only poor regions.

A letterboxed input works: the codec works out which part of the model's
output covers the frame, and regions are mapped through that part only.

## Name the classes

The model's `labels` name class indices, in order:

```elixir
model :segmenter do
  # runtime, source, sha256, codec ...
  labels ["floor", "shelf", "pallet", "person", "forklift"]
end
```

A region whose class has no label is published with `label: nil`, and
drawn with its class number.

## Fold classes together

A model's classes are often finer than a robot needs. `:remap` sends class
`i` to `Enum.at(remap, i)` after the argmax, and `labels` then name the
folded classes:

```elixir
# Five classes into two: free floor, and everything to steer round
codec {BB.Estimator.SemanticSegmentation.PixelClasses, remap: [0, 1, 1, 1, 1]}
labels ["free", "obstacle"]
```

Folding before tracing gives fewer, larger regions, and is cheaper than
merging regions afterwards.

For models trained on GOOSE, `BB.Estimator.SemanticSegmentation.Goose` has
the dataset's 64 labels and its 9 groups:

```elixir
model :segmenter do
  runtime BB.Inference.OpenCV
  source "https://huggingface.co/anand-bala/goose-ppliteseg-class-512-onnx/resolve/b1123c0e71b1b466446d2648181598e79d1e2d1a/ppliteseg_class_512.onnx"
  sha256 "627e56912e6cf2518159b138db13b0de8f8f466ef28543d0d0eb110190a056dc"
  codec {BB.Estimator.SemanticSegmentation.PixelClasses,
         std: 255.0, remap: BB.Estimator.SemanticSegmentation.Goose.group_remap()}
  labels BB.Estimator.SemanticSegmentation.Goose.groups()
end
```

## Run the estimator

Nest it inside the camera sensor, naming the model. The estimator needs a
name of its own - a model is a component too, and two components can't
share a name:

```elixir
sensor :camera, {BB.Camera.V4L, device: "/dev/video0"} do
  estimator :terrain, {BB.Estimator.SemanticSegmentation, model: :segmenter}
end
```

## Tune it for your board

Segmentation models are heavy. On a small board, cap the rate and keep the
overlay up between results:

```elixir
estimator :terrain,
          {BB.Estimator.SemanticSegmentation,
           model: :segmenter, max_rate: ~u(2 hertz), overlay_lifetime: ~u(1 second)}
```

`:simplify` and `:min_area` trade detail for size. Both are measured in
pixels of the model's output, so they mean the same whatever the camera's
resolution. Raise them if the messages carry more points than you need;
lower `:min_area` if small things that matter - a person far away - are
being dropped.
