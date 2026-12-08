# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.Codec do
  @moduledoc """
  The `:semantic_segmentation` task: what a `BB.Inference.ModelCodec` for a
  semantic segmentation model takes and gives.

      @behaviour BB.Inference.ModelCodec

      @impl BB.Inference.ModelCodec
      def task, do: :semantic_segmentation

  There are no callbacks beyond the generic contract.

  ## Encode

  `c:BB.Inference.ModelCodec.encode/2` receives a
  `BB.Estimator.SemanticSegmentation.Codec.Input`, holding a `{:raw, :I420}`
  frame. It prepares the frame with `BB.Inference.Image.prepare/2`, which
  hands the work to the model's runtime, and carries the returned transform
  in its context.

  ## Decode

  `c:BB.Inference.ModelCodec.decode/3` returns a
  `BB.Estimator.SemanticSegmentation.Codec.ClassMap`: one class index per
  pixel of the model's output, and the part of that map which covers the
  frame. The estimator traces the map's regions and maps them to frame
  pixels; a codec never deals in polygons.

  Class indices are whatever the codec's model gives, after any folding the
  codec does, and the model's `labels` name them.
  """

  defmodule Input do
    @moduledoc "What a semantic segmentation codec encodes."

    defstruct [:frame]

    @type t :: %__MODULE__{frame: BB.Message.Camera.Frame.t()}
  end

  defmodule ClassMap do
    @moduledoc """
    One class index per pixel of a model's output.

    - `classes` - one byte per pixel, row-major, `width` by `height`
    - `width`, `height` - the map's size
    - `region` - `{x, y, width, height}` in map pixels: the part of the map
      that covers the frame. Scaling the region to the frame's size puts each
      class over the pixels it describes. A stretched input covers the whole
      map; a letterboxed one leaves its padding outside the region.
    """

    defstruct [:classes, :width, :height, :region]

    @type t :: %__MODULE__{
            classes: binary(),
            width: pos_integer(),
            height: pos_integer(),
            region: {number(), number(), number(), number()}
          }
  end
end
