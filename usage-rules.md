<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# BB.Estimator.SemanticSegmentation Usage Rules

`bb_estimator_semantic_segmentation` runs any `bb_inference` semantic
segmentation model over camera frames and publishes
`BB.Message.Vision.Segmentation`. See `bb_inference`'s rules for models and
`bb_camera`'s for cameras; this file covers only what is specific here.

## Core principles

1. **Nest it inside a camera sensor.** Frames reach it through the camera's
   estimator source, never PubSub.
2. **Name a model, and nothing about it.** Colour order, normalisation,
   letterboxing and class folding go in the model's `codec` options.
3. **The model and the estimator need different names.** A model runs as a
   controller, and shares one namespace with every other component:
   `model :segmenter` and `estimator :terrain`, never both `:terrain`.
4. **It publishes once per frame examined,** with the frame's `frame_id` and
   capture time. It skips frames when it can't keep up.
5. **Regions are polygons in frame pixels:** `rings: [outer | holes]`, each
   ring at least three `{x, y}` floats, clipped to the frame. There is no
   per-pixel class map in the message.
6. **A codec returns a class map, never polygons.** The estimator traces.

## Wiring it in

```elixir
sensor :camera, {BB.Camera.V4L, device: "/dev/video0"} do
  estimator :terrain, {BB.Estimator.SemanticSegmentation, model: :segmenter, max_rate: ~u(2 hertz)}
end
```

```elixir
BB.subscribe(MyRobot, [:sensor, :base, :camera, :terrain])

receive do
  {:bb, _path, %BB.Message{payload: %BB.Message.Vision.Segmentation{regions: regions}}} ->
    for %{label: label, rings: [outer | _holes]} <- regions, do: {label, length(outer)}
end
```

## Classes and labels

`labels` on the model name the classes the codec publishes - after
`:remap`, if it has one. For GOOSE-trained models:

```elixir
# All 64 classes
codec {BB.Estimator.SemanticSegmentation.PixelClasses, std: 255.0}
labels BB.Estimator.SemanticSegmentation.Goose.labels()

# Folded into the 9 groups
codec {BB.Estimator.SemanticSegmentation.PixelClasses,
       std: 255.0, remap: BB.Estimator.SemanticSegmentation.Goose.group_remap()}
labels BB.Estimator.SemanticSegmentation.Goose.groups()
```

Pairing `labels()` with `group_remap()`, or `groups()` without it, labels
every region plausibly and wrongly, with no error.

## Options

| Option | Default | |
|---|---|---|
| `model` | required | Must name a model whose codec's task is `:semantic_segmentation` - checked at compile time |
| `simplify` | `1.0` | Douglas-Peucker tolerance, in pixels of the model's output |
| `min_area` | `16.0` | Regions and holes smaller than this, in pixels of the model's output, are dropped |
| `overlay_lifetime` | 500 ms | Or `:infinity` |
| `max_rate` | unset | A `~u(_ hertz)` cap on frames examined |

## Writing a segmentation codec

Implement `BB.Inference.ModelCodec` with `task/0` returning
`:semantic_segmentation`. Merge `BB.Inference.Image.options_schema/1` into
your options; build an `Image.Spec` in `fit/2` with
`Image.spec(description, input, opts)`; call `Image.prepare/2` in
`encode/2` and keep the transform as context; return a
`BB.Estimator.SemanticSegmentation.Codec.ClassMap` from `decode/3`, with the
`region` of the map that covers the frame worked out from the transform.
Try `PixelClasses` first - most models need nothing more.

## Anti-patterns

- **Declaring it under a link.** It receives no frames.
- **Expecting the regions to tile the frame.** Areas under `:min_area` are
  dropped, and edges sit half a model pixel inside the class boundary.
- **Leaving `:max_rate` unset on a small board.** Segmentation models are
  heavy; uncapped, one camera can take every core.
- **Expecting it to run in simulation** without `simulation :start` on the
  model: the estimator can't start, and the robot latches in `:error`.

## Further reading

- [Hexdocs](https://hexdocs.pm/bb_estimator_semantic_segmentation)
- `BB.Estimator.SemanticSegmentation`,
  `BB.Estimator.SemanticSegmentation.PixelClasses`, `BB.Inference.Image`
