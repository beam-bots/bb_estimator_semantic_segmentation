# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.Test.Maps do
  @moduledoc """
  Class maps for the test robots, and the model tensors that give them.

  `ring_with_hole/0` is an 8x8 map: a background of class 0, a 6x6 square of
  class 1 from (1, 1) to (6, 6), and a 2x2 square of class 2 from (3, 3) to
  (4, 4) cutting a hole in it.
  """

  alias BB.Inference.Description.Tensor

  def ring_with_hole do
    for y <- 0..7, x <- 0..7 do
      cond do
        x in 3..4 and y in 3..4 -> 2
        x in 1..6 and y in 1..6 -> 1
        true -> 0
      end
    end
  end

  def input, do: %Tensor{name: "image", shape: {1, 32, 32, 3}, type: {:u, 8}}

  @doc "Per-class scores, `{1, classes, 8, 8}`: 1.0 for each pixel's class, 0.0 otherwise."
  def nchw_scores(map, classes) do
    values = for class <- 0..(classes - 1), pixel <- map, do: score(pixel, class)
    {%Tensor{name: "scores", shape: {1, classes, 8, 8}, type: {:f, 32}}, values}
  end

  @doc "Per-class scores, `{1, 8, 8, classes}`."
  def nhwc_scores(map, classes) do
    values = for pixel <- map, class <- 0..(classes - 1), do: score(pixel, class)
    {%Tensor{name: "scores", shape: {1, 8, 8, classes}, type: {:f, 32}}, values}
  end

  @doc "Class indices, `{1, 8, 8}`, of type `type`."
  def indices(map, type) do
    {%Tensor{name: "classes", shape: {1, 8, 8}, type: type}, map}
  end

  defp score(class, class), do: 1.0
  defp score(_pixel, _class), do: 0.0
end

defmodule BB.Estimator.SemanticSegmentation.Test.Robot do
  @moduledoc """
  A 64x48 camera and a model whose 32x32 input is stretched over it, and
  whose 8x8 output therefore has a map pixel eight frame pixels across and
  six down.

  Nothing is dropped or simplified: the 2x2 square's traced boundary is a
  unit square, which the default `:simplify` would reduce to a line.
  """
  use BB, extensions: [BB.Inference]

  alias BB.Estimator.SemanticSegmentation.Test.{Frames, Maps}

  inference do
    model :segmenter do
      runtime {BB.Inference.Test.ScriptedRuntime,
               input: Maps.input(), outputs: [Maps.nchw_scores(Maps.ring_with_hole(), 3)]}

      source "test/fixtures/model.bin"
      codec BB.Estimator.SemanticSegmentation.PixelClasses
      labels ["background", "path"]
    end
  end

  topology do
    link :base do
      sensor :camera,
             {BB.Camera.Synthetic,
              clock: :external, width: 64, height: 48, frames: [Frames.solid(64, 48, {0, 0, 255})]} do
        estimator :segments,
                  {BB.Estimator.SemanticSegmentation, model: :segmenter, min_area: 0, simplify: 0}
      end
    end
  end
end

defmodule BB.Estimator.SemanticSegmentation.Test.QuietRobot do
  @moduledoc """
  The same model, with the default `:min_area` dropping the 2x2 square and
  the hole it cuts, overlaid until replaced.
  """
  use BB, extensions: [BB.Inference]

  alias BB.Estimator.SemanticSegmentation.Test.{Frames, Maps}

  inference do
    model :segmenter do
      runtime {BB.Inference.Test.ScriptedRuntime,
               input: Maps.input(), outputs: [Maps.nchw_scores(Maps.ring_with_hole(), 3)]}

      source "test/fixtures/model.bin"
      codec BB.Estimator.SemanticSegmentation.PixelClasses
    end
  end

  topology do
    link :base do
      sensor :camera,
             {BB.Camera.Synthetic,
              clock: :external, width: 64, height: 48, frames: [Frames.solid(64, 48, {0, 0, 0})]} do
        estimator :segments,
                  {BB.Estimator.SemanticSegmentation,
                   model: :segmenter, overlay_lifetime: :infinity}
      end
    end
  end
end

defmodule BB.Estimator.SemanticSegmentation.Test.SlowRobot do
  @moduledoc "A segmenter capped at one frame every thousand seconds."
  use BB, extensions: [BB.Inference]

  import BB.Unit

  alias BB.Estimator.SemanticSegmentation.Test.{Frames, Maps}

  inference do
    model :segmenter do
      runtime {BB.Inference.Test.ScriptedRuntime,
               input: Maps.input(), outputs: [Maps.nchw_scores(Maps.ring_with_hole(), 3)]}

      source "test/fixtures/model.bin"
      codec BB.Estimator.SemanticSegmentation.PixelClasses
    end
  end

  topology do
    link :base do
      sensor :camera,
             {BB.Camera.Synthetic,
              clock: :external, width: 64, height: 48, frames: [Frames.solid(64, 48, {0, 0, 0})]} do
        estimator :segments,
                  {BB.Estimator.SemanticSegmentation,
                   model: :segmenter, max_rate: ~u(0.001 hertz)}
      end
    end
  end
end
