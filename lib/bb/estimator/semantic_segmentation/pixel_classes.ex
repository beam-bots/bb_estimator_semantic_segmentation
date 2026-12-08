# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.PixelClasses do
  @options_schema BB.Inference.Image.options_schema() ++
                    [
                      output_layout: [
                        type: {:in, [:auto, :nchw, :nhwc]},
                        default: :auto,
                        doc: """
                        The layout of a per-class output. `:auto` takes the
                        smaller of its second and last dimensions to be the
                        classes.
                        """
                      ],
                      remap: [
                        type: {:or, [nil, {:list, {:in, 0..255}}]},
                        default: nil,
                        doc: """
                        Class `i` becomes `Enum.at(remap, i)`; one entry for
                        each of the model's classes. See "Folding classes
                        together".
                        """
                      ]
                    ]

  @moduledoc """
  A codec for semantic segmentation models that take one image and give one
  output saying the class of each pixel, whatever brand they are.

  Two kinds of output are recognised:

  - **Per-class scores**, logits or probabilities, as `{1, C, H, W}` (NCHW)
    or `{1, H, W, C}` (NHWC), of type `f32`, `u8` or `s8`, with at most 256
    classes. The class of each pixel is the one scoring highest.
  - **Class indices**, the argmax already taken by the model, as
    `{1, H, W}`, `{1, 1, H, W}` or `{1, H, W, 1}`, of any integer type, each
    index below 256.

  A quantised per-class output needs no dequantising: one positive scale
  covers the whole tensor, so the largest raw value is the largest real one.

  The image conventions default to RGB, stretched to fill, with no
  normalisation. Many segmentation models were trained on pixels scaled to
  0..1, and take `std: 255.0`; others take ImageNet's mean and standard
  deviation.

  ## Folding classes together

  `:remap` sends class `i` to `Enum.at(remap, i)` after the argmax, so a
  model's fine classes can be published as coarser groups - GOOSE's 64
  classes as its 9 category groups, say, or a warehouse model's pallet,
  box and crate classes as one "load". The model's `labels` then name the
  remapped classes. `BB.Estimator.SemanticSegmentation.Goose` has GOOSE's.

  ## Options

  #{Spark.Options.docs(@options_schema)}
  """

  @behaviour BB.Inference.ModelCodec

  alias BB.Estimator.SemanticSegmentation.Codec.{ClassMap, Input}
  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Image

  @per_class_types [{:f, 32}, {:u, 8}, {:s, 8}]

  @impl BB.Inference.ModelCodec
  def task, do: :semantic_segmentation

  @impl BB.Inference.ModelCodec
  def options_schema, do: Spark.Options.new!(@options_schema)

  @impl BB.Inference.ModelCodec
  def fit(%Description{inputs: [input], outputs: [output]} = description, opts) do
    with {:ok, spec} <- Image.spec(description, input, opts),
         {:ok, layout, classes, width, height} <- output_layout(output, opts),
         {:ok, lut} <- lut(Keyword.fetch!(opts, :remap), classes) do
      {:ok,
       %{
         spec: spec,
         output: output.name,
         layout: layout,
         classes: classes,
         width: width,
         height: height,
         lut: lut
       }}
    end
  end

  def fit(_description, _opts), do: {:error, expected()}

  @impl BB.Inference.ModelCodec
  def encode(%Input{frame: frame}, state) do
    with {:ok, tensor, transform} <- Image.prepare(frame, state.spec) do
      {:ok, %{state.spec.name => tensor}, transform}
    end
  end

  @impl BB.Inference.ModelCodec
  def decode(outputs, transform, state) do
    classes =
      outputs
      |> Map.fetch!(state.output)
      |> argmax(state)
      |> remap(state.lut)
      |> Evision.Mat.to_binary()

    {:ok,
     %ClassMap{
       classes: classes,
       width: state.width,
       height: state.height,
       region: region(transform, state)
     }}
  end

  defp argmax(tensor, %{layout: :class_map} = state) do
    tensor
    |> Nx.as_type({:u, 8})
    |> Nx.to_binary()
    |> Evision.Mat.from_binary({:u, 8}, state.height, state.width, 1)
  end

  # Classes down the rows, pixels along the columns: the argmax down each
  # column is the class of each pixel.
  defp argmax(tensor, %{layout: :nchw} = state) do
    tensor
    |> Nx.to_binary()
    |> Evision.Mat.from_binary(Nx.type(tensor), state.classes, state.width * state.height, 1)
    |> Evision.reduceArgMax(0)
    |> Evision.Mat.as_type({:u, 8})
    |> Evision.Mat.reshape({state.height, state.width})
  end

  defp argmax(tensor, %{layout: :nhwc} = state) do
    tensor
    |> Nx.to_binary()
    |> Evision.Mat.from_binary(Nx.type(tensor), state.width * state.height, state.classes, 1)
    |> Evision.reduceArgMax(1)
    |> Evision.Mat.as_type({:u, 8})
    |> Evision.Mat.reshape({state.height, state.width})
  end

  defp remap(mat, nil), do: mat
  defp remap(mat, lut), do: Evision.lut(mat, lut)

  # The model's input covers the frame through `transform`; the map covers
  # the model's input at its own resolution, `step` input pixels to each map
  # pixel.
  defp region(transform, state) do
    step_x = state.spec.width / state.width
    step_y = state.spec.height / state.height

    {transform.offset_x / step_x, transform.offset_y / step_y,
     transform.width / (transform.scale_x * step_x),
     transform.height / (transform.scale_y * step_y)}
  end

  defp output_layout(%Tensor{shape: {1, h, w}, type: {kind, _}}, _opts)
       when is_integer(h) and is_integer(w) and kind in [:s, :u],
       do: {:ok, :class_map, nil, w, h}

  defp output_layout(%Tensor{shape: {1, 1, h, w}, type: {kind, _}}, _opts)
       when is_integer(h) and is_integer(w) and kind in [:s, :u],
       do: {:ok, :class_map, nil, w, h}

  defp output_layout(%Tensor{shape: {1, h, w, 1}, type: {kind, _}}, _opts)
       when is_integer(h) and is_integer(w) and kind in [:s, :u],
       do: {:ok, :class_map, nil, w, h}

  defp output_layout(%Tensor{shape: {1, a, b, c}, type: type}, opts)
       when is_integer(a) and is_integer(b) and is_integer(c) and type in @per_class_types do
    case per_class_layout(Keyword.fetch!(opts, :output_layout), a, c) do
      :nchw -> classes(:nchw, a, c, b)
      :nhwc -> classes(:nhwc, c, b, a)
    end
  end

  defp output_layout(%Tensor{shape: {1, _, _, _}, type: type}, _opts),
    do: {:error, "a per-class output of type f32, u8 or s8, not #{inspect(type)}"}

  defp output_layout(_output, _opts), do: {:error, expected()}

  defp per_class_layout(:auto, second, last) when second <= last, do: :nchw
  defp per_class_layout(:auto, _second, _last), do: :nhwc
  defp per_class_layout(layout, _second, _last), do: layout

  defp classes(layout, classes, width, height) when classes <= 256,
    do: {:ok, layout, classes, width, height}

  defp classes(_layout, classes, _width, _height),
    do: {:error, "a per-class output of at most 256 classes, not #{classes}"}

  defp lut(nil, _classes), do: {:ok, nil}

  defp lut(remap, classes) when is_integer(classes) and length(remap) < classes,
    do: {:error, "a remap entry for each of the model's #{classes} classes, not #{length(remap)}"}

  defp lut(remap, _classes) do
    table = remap |> Enum.take(256) |> pad_table()
    {:ok, table |> :binary.list_to_bin() |> Evision.Mat.from_binary({:u, 8}, 1, 256, 1)}
  end

  defp pad_table(entries), do: entries ++ List.duplicate(0, 256 - length(entries))

  defp expected do
    "one image input of {1, 3, H, W} or {1, H, W, 3}, and one output of per-class " <>
      "scores, {1, C, H, W} or {1, H, W, C}, or of class indices, {1, H, W}"
  end
end
