# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.PixelClassesTest do
  use ExUnit.Case, async: true

  alias BB.Estimator.SemanticSegmentation.Codec.{ClassMap, Input}
  alias BB.Estimator.SemanticSegmentation.PixelClasses
  alias BB.Estimator.SemanticSegmentation.Test.{Frames, Maps}
  alias BB.Inference.Description
  alias BB.Inference.Description.Tensor
  alias BB.Inference.Quantisation
  alias BB.Inference.Test.ScriptedRuntime

  @frame %{
    format: {:raw, :I420},
    width: 64,
    height: 48,
    data: Frames.solid(64, 48, {0, 0, 0})
  }

  describe "fit/2" do
    test "is a semantic segmentation codec" do
      assert PixelClasses.task() == :semantic_segmentation
    end

    test "refuses more than 256 classes" do
      {output, _values} = Maps.nchw_scores(Maps.ring_with_hole(), 3)
      output = %{output | shape: {1, 300, 8, 8}}

      assert {:error, "a per-class output of at most 256 classes, not 300"} =
               fit(output, output_layout: :nchw)
    end

    test "refuses a per-class output of another type" do
      {output, _values} = Maps.nchw_scores(Maps.ring_with_hole(), 3)

      assert {:error, "a per-class output of type f32, u8 or s8, not {:f, 16}"} =
               fit(%{output | type: {:f, 16}})
    end

    test "refuses an output of another shape" do
      assert {:error, message} = fit(%Tensor{name: "boxes", shape: {1, 10, 6}, type: {:f, 32}})
      assert message =~ "one output of per-class scores"
    end

    test "refuses a remap without an entry for every class" do
      {output, _values} = Maps.nchw_scores(Maps.ring_with_hole(), 3)

      assert {:error, "a remap entry for each of the model's 3 classes, not 2"} =
               fit(output, remap: [0, 1])
    end

    test "refuses an input it can't prepare" do
      {output, _values} = Maps.nchw_scores(Maps.ring_with_hole(), 3)
      input = %Tensor{name: "image", shape: {1, 32, 32}, type: {:u, 8}}

      assert {:error, message} =
               PixelClasses.fit(
                 %Description{runtime: ScriptedRuntime, inputs: [input], outputs: [output]},
                 options([])
               )

      assert message =~ "an image input of {1, 3, height, width}"
    end
  end

  describe "decode/3" do
    test "takes the highest scoring class of an NCHW output" do
      assert %ClassMap{width: 8, height: 8, region: {+0.0, +0.0, 8.0, 8.0}} =
               map = run(Maps.nchw_scores(Maps.ring_with_hole(), 3))

      assert :binary.bin_to_list(map.classes) == Maps.ring_with_hole()
    end

    test "takes the highest scoring class of an NHWC output" do
      map = run(Maps.nhwc_scores(Maps.ring_with_hole(), 3))
      assert :binary.bin_to_list(map.classes) == Maps.ring_with_hole()
    end

    test "is told the layout when the dimensions can't say" do
      # Eight classes over an 8x8 map: `:auto` would take NCHW.
      map = Enum.map(Maps.ring_with_hole(), &(&1 * 3))

      assert :binary.bin_to_list(run(Maps.nhwc_scores(map, 8), output_layout: :nhwc).classes) ==
               map
    end

    test "takes the highest raw value of a quantised output" do
      {output, values} = Maps.nchw_scores(Maps.ring_with_hole(), 3)

      quantised = %{
        output
        | type: {:s, 8},
          quantisation: %Quantisation{scale: 0.1, zero_point: -5}
      }

      raw = Enum.map(values, &round(&1 * 10 - 5))

      assert :binary.bin_to_list(run({quantised, raw}).classes) == Maps.ring_with_hole()
    end

    test "reads class indices of any integer type" do
      for type <- [{:u, 8}, {:s, 32}, {:s, 64}] do
        map = run(Maps.indices(Maps.ring_with_hole(), type))
        assert :binary.bin_to_list(map.classes) == Maps.ring_with_hole()
      end
    end

    test "folds classes together through the remap" do
      map = run(Maps.nchw_scores(Maps.ring_with_hole(), 3), remap: [0, 1, 1])

      assert :binary.bin_to_list(map.classes) ==
               Enum.map(Maps.ring_with_hole(), &min(&1, 1))
    end

    test "gives the part of a letterboxed map that covers the frame" do
      # A 64x48 frame letterboxed into 32x32 fills 32x24 from the top, so the
      # 8x8 map covers it with 8x6.
      map = run(Maps.nchw_scores(Maps.ring_with_hole(), 3), resize: :letterbox)
      assert {+0.0, +0.0, 8.0, 6.0} = map.region
    end

    test "gives the region of a centred letterbox" do
      map =
        run(Maps.nchw_scores(Maps.ring_with_hole(), 3),
          resize: :letterbox,
          letterbox_align: :centre
        )

      assert {+0.0, 1.0, 8.0, 6.0} = map.region
    end
  end

  defp fit(output, opts \\ []) do
    PixelClasses.fit(
      %Description{runtime: ScriptedRuntime, inputs: [Maps.input()], outputs: [output]},
      options(opts)
    )
  end

  defp run({output, values}, opts \\ []) do
    {:ok, state} = fit(output, opts)
    {:ok, %{"image" => _}, transform} = PixelClasses.encode(%Input{frame: @frame}, state)
    tensor = values |> Nx.tensor(type: output.type) |> Nx.reshape(output.shape)
    {:ok, map} = PixelClasses.decode(%{output.name => tensor}, transform, state)
    map
  end

  defp options(opts), do: Spark.Options.validate!(opts, PixelClasses.options_schema())
end
