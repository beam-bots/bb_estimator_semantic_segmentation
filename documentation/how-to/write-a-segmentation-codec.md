<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Write a segmentation codec

A codec is what lets `BB.Estimator.SemanticSegmentation` use a model it
doesn't know: it turns a camera frame into the model's input, and the
model's output into a class map. This guide writes one for the
`:semantic_segmentation` task. It assumes you know your model's input and
output layout, and have [declared a model](use-a-segmentation-model.md)
before.

Check first that you need one. `BB.Estimator.SemanticSegmentation.PixelClasses`
reads any model with one image input and one output of per-class scores or
class indices, which is most of them. You need your own codec for anything
else: several outputs, say, or an output at another layout.

The example is a fictional model whose output is `{1, H, W}` of `f32`, each
value a class index stored as a float. `PixelClasses` is the full worked
example of a real one; read it alongside this.

## Implement the behaviour

A segmentation codec is a `BB.Inference.ModelCodec` whose `task/0` is
`:semantic_segmentation`. The task adds no callbacks:

```elixir
defmodule MyRobot.FloatClasses do
  @behaviour BB.Inference.ModelCodec

  alias BB.Estimator.SemanticSegmentation.Codec.{ClassMap, Input}
  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Image

  @impl BB.Inference.ModelCodec
  def task, do: :semantic_segmentation
end
```

The task is checked when the robot compiles: an estimator naming a model
whose codec's task isn't `:semantic_segmentation` fails to compile.

## Take the input conventions as options

Merge `Image.options_schema/1` into your options, with your artefact's
conventions as the defaults, and never handle colour order, resizing or
normalisation yourself:

```elixir
@impl BB.Inference.ModelCodec
def options_schema, do: Spark.Options.new!(Image.options_schema())
```

## Fit against the description

`fit/2` receives the runtime's `BB.Inference.Description` and the validated
options. Check the model is one you can read, build an `Image.Spec` for the
image input, and keep what `decode/3` needs:

```elixir
@impl BB.Inference.ModelCodec
def fit(
      %Description{inputs: [input], outputs: [%Tensor{shape: {1, h, w}, type: {:f, 32}} = output]} =
        description,
      opts
    ) do
  with {:ok, spec} <- Image.spec(description, input, opts) do
    {:ok, %{spec: spec, output: output.name, width: w, height: h}}
  end
end

def fit(_description, _opts),
  do: {:error, "one image input, and one {1, H, W} f32 output of class indices"}
```

On a mismatch, return a sentence saying what you expected; it becomes the
error the user sees. Pass `Image.spec/3` the whole description, so it knows
which runtime will prepare the image.

## Prepare the frame with `Image`

`encode/2` receives a `BB.Estimator.SemanticSegmentation.Codec.Input`
holding the frame. Prepare it with `Image.prepare/2`, and keep the transform
as the context `decode/3` will be given:

```elixir
@impl BB.Inference.ModelCodec
def encode(%Input{frame: frame}, state) do
  with {:ok, tensor, transform} <- Image.prepare(frame, state.spec) do
    {:ok, %{state.spec.name => tensor}, transform}
  end
end
```

## Decode to a class map

`decode/3` returns a `BB.Estimator.SemanticSegmentation.Codec.ClassMap`:

- `classes` - one byte per pixel of the output, row-major;
- `width`, `height` - the output's size;
- `region` - `{x, y, width, height}`, in output pixels, of the part of the
  output that covers the frame.

The region is what lets the estimator map regions to the frame. The
transform maps model-input pixels to frame pixels; the output covers the
model's input at its own resolution, `step` input pixels to each output
pixel:

```elixir
@impl BB.Inference.ModelCodec
def decode(outputs, transform, state) do
  classes =
    outputs
    |> Map.fetch!(state.output)
    |> Nx.as_type({:u, 8})
    |> Nx.to_binary()

  step_x = state.spec.width / state.width
  step_y = state.spec.height / state.height

  region =
    {transform.offset_x / step_x, transform.offset_y / step_y,
     transform.width / (transform.scale_x * step_x),
     transform.height / (transform.scale_y * step_y)}

  {:ok, %ClassMap{classes: classes, width: state.width, height: state.height, region: region}}
end
```

A stretched input gives the whole output as the region; a letterboxed one
leaves out the padding.

Return the class map, not polygons. The estimator traces regions, applies
`:simplify` and `:min_area`, and labels them, the same way for every codec.

## Keep per-pixel work out of Nx

A segmentation output is large - `{1, 64, 512, 512}` is 16 million values -
and Nx's binary backend takes seconds over it. Do per-pixel work such as an
argmax in OpenCV, on the tensor's bytes: `PixelClasses` builds an
`Evision.Mat` with `Evision.Mat.from_binary/5` and calls
`Evision.reduceArgMax/2`, which takes milliseconds. Converting a tensor that
is already a class map, as above, is cheap.
