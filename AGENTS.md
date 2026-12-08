<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md

Guidance for coding agents working on `bb_estimator_semantic_segmentation`.

## What this package is

The `:semantic_segmentation` task for `bb_inference`: a generic estimator
for camera frames, the task's codec contract, a brandless codec for models
whose output is per-class scores or class indices, the segmentation message,
and GOOSE's labels. Image preparation lives in `bb_inference`
(`BB.Inference.Image`), carried out by each model's runtime.

It was built for a rover steering by terrain class, but nothing in the core
is outdoor- or GOOSE-specific: the same estimator serves pick and place or
warehouse navigation with another model and other labels. Keep it that way;
dataset knowledge goes in helper modules like `Goose`.

## Architecture

```
lib/bb/estimator/semantic_segmentation.ex     # The estimator
lib/bb/estimator/semantic_segmentation/
├── codec.ex                                  # The task contract: Input, ClassMap
├── pixel_classes.ex                          # Brandless codec: argmax, remap, region
├── regions.ex                                # Class map to polygons in frame pixels
└── goose.ex                                  # GOOSE labels, groups and group remap
lib/bb/message/vision/segmentation.ex         # The message, and its BB.Camera.Annotation
lib/bb/message/vision/segmentation/region.ex
lib/bb/error/invalid/vision/region_outside_frame.ex
```

User documentation is in `documentation/`, by Diátaxis. Keep the telemetry
reference in step with the span in `semantic_segmentation.ex`.

## Design decisions worth not re-litigating

- **The message carries polygons, not a class map.** Every consumer so far
  wants regions - to draw, to steer by, to pick from - and a polygon is a
  few hundred points where a 512x512 map is a quarter of a megabyte per
  frame over PubSub. A bitmap can be added if someone needs one; it was
  left out deliberately. `documentation/topics/why-regions-are-polygons.md`
  explains this for users.
- **The codec returns a class map; the estimator traces it.** Tracing is the
  same for every model, so it lives once, in `Regions`, rather than in each
  codec.
- **Argmax and remap run in OpenCV** (`Evision.reduceArgMax/2`,
  `Evision.lut/2`), on the output tensor's bytes, whichever runtime ran the
  model. On a `{1, 64, 512, 512}` output the spike measured
  `Nx.argmax` on the binary backend at 17.8 seconds, and `reduceArgMax`
  down the columns of a `{64, H*W}` Mat at 30 milliseconds.
- **A quantised per-class output is argmaxed raw.** One positive scale
  covers the tensor, so the order of raw values is the order of real ones.
- **Folding classes is a codec option** (`:remap`), not an estimator one: it
  belongs with the model's `labels`, which name the folded classes.
- **Class colours are fixed, with no option.** A 256-entry Glasbey palette
  hard-coded in the message's `BB.Camera.Annotation` implementation, indexed
  by class. Colour is a display concern of the overlay, and the same class
  keeps the same colour in every frame. It was generated here rather than
  copied from colorcet, whose Glasbey lists are CC-BY.
- **One label per class, at the top of its largest region.** A label per
  region buries a busy frame in text.
- **Points are pixel centres** (`x + 0.5`), mapped through the class map's
  `region`. A region's edge therefore sits half a model pixel inside the
  boundary; at model resolution that is inside the model's own accuracy.
- **The estimator stops with `{:shutdown, error}`** when it can't get its
  model or inference fails, after logging one line, as
  `bb_estimator_object_detection` does.

## Regenerating the palette

The palette is Glasbey et al.'s greedy method: from a 32-level RGB grid,
repeatedly take the candidate farthest, in CIELAB, from every colour taken
so far, starting from black and white so neither is chosen. Run with
`elixir glasbey.exs`; it takes a few seconds.

```elixir
defmodule Glasbey do
  def lab({r, g, b}) do
    [lr, lg, lb] = Enum.map([r, g, b], &linear(&1 / 255))
    x = (0.4124 * lr + 0.3576 * lg + 0.1805 * lb) / 0.95047
    y = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb
    z = (0.0193 * lr + 0.1192 * lg + 0.9505 * lb) / 1.08883
    [fx, fy, fz] = Enum.map([x, y, z], &f/1)
    {116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)}
  end

  defp linear(c) when c <= 0.04045, do: c / 12.92
  defp linear(c), do: :math.pow((c + 0.055) / 1.055, 2.4)
  defp f(t) when t > 216 / 24389, do: :math.pow(t, 1 / 3)
  defp f(t), do: (24389 / 27 * t + 16) / 116

  def dist2({a1, b1, c1}, {a2, b2, c2}), do: (a1 - a2) ** 2 + (b1 - b2) ** 2 + (c1 - c2) ** 2

  def run(count) do
    levels = Enum.map(0..31, &min(&1 * 8 + 4, 255))
    candidates = for r <- levels, g <- levels, b <- levels, do: {{r, g, b}, lab({r, g, b})}
    seeds = [lab({0, 0, 0}), lab({255, 255, 255})]

    pool =
      Enum.map(candidates, fn {rgb, l} -> {rgb, l, seeds |> Enum.map(&dist2(&1, l)) |> Enum.min()} end)

    {chosen, _pool} =
      Enum.reduce(1..count, {[], pool}, fn _, {chosen, pool} ->
        {rgb, l, _} = Enum.max_by(pool, &elem(&1, 2))
        pool = for {c, cl, d} <- pool, c != rgb, do: {c, cl, min(d, dist2(cl, l))}
        {[rgb | chosen], pool}
      end)

    Enum.reverse(chosen)
  end
end

Glasbey.run(256)
|> Enum.map(fn {r, g, b} -> "0x" <> Base.encode16(<<r, g, b>>) end)
|> Enum.chunk_every(8)
|> Enum.map_join(",\n", &Enum.join(&1, ", "))
|> IO.puts()
```

## Testing notes

- The test build runs the `:bb_inference` compiler, so test robots' (fake)
  artefacts are placed as an application's would be.
- `BB.Inference.Test.ScriptedRuntime`, from `bb_inference`, answers with
  fixed outputs built by `Test.Maps` from an 8x8 class map - a square with a
  square hole, filled by a third class - so the estimator tests run the
  whole path without a real model. The default `:simplify` reduces that
  inner square to a line, so the main test robot turns it off.
- `GooseModelTest` runs the real GOOSE PP-LiteSeg-B ONNX on
  `BB.Inference.OpenCV`, from the test-only `bb_inference_opencv`. The test
  build downloads the 49 MB model into the shared cache the first time;
  CI keeps that cache between runs (`enable-bb-inference-cache` in
  `ci.yml`). Offline, with an empty cache, the build warns that the
  download failed and the model test fails because the model can't load.
- The test image is GOOSE's validation frame
  `2023-05-17_neubiberg_sunny__0383_1684329748563080364`, committed under
  `test/fixtures/goose/`: the windshield image halved to 1024x500 and saved
  as a JPEG, and its label map as GOOSE ships it. GOOSE is CC BY-SA 4.0,
  hence the sidecars and `LICENSES/CC-BY-SA-4.0.txt`; nothing in
  `test/` is in the Hex package. GOOSE isn't hosted image by image, so the
  image can't be fetched at test time as `bb_estimator_yolo`'s is.
- The model agrees with that image's ground truth, folded into groups, on
  93% of its output pixels; the test asserts more than 90%.
- Frames come from `BB.Camera.Synthetic` with `clock: :external`; capture,
  then `assert_receive` the segmentation.

## Running things

```bash
BB_VERSION=local mix check --no-retry
```

## Licensing headers

Every source file carries an SPDX header. A new file credits the user you're
working for, from `git config user.name`, with the current year.
