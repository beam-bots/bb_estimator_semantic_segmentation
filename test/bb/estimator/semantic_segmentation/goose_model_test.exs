# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.GooseModelTest do
  use ExUnit.Case, async: false

  alias BB.Camera.Synthetic
  alias BB.Estimator.SemanticSegmentation.Codec.{ClassMap, Input}
  alias BB.Estimator.SemanticSegmentation.Goose
  alias BB.Estimator.SemanticSegmentation.Test.GooseRobot
  alias BB.Message
  alias BB.Message.Camera.Frame
  alias BB.Message.Vision.Segmentation

  @labels Path.expand("../../../fixtures/goose/neubiberg_sunny_labelids.png", __DIR__)
  @output_path [:sensor, :base, :camera, :terrain]

  describe "GOOSE's PP-LiteSeg-B, on OpenCV" do
    test "agrees with the image's ground truth, folded into groups" do
      start_supervised!(GooseRobot)
      {:ok, loaded} = BB.Inference.loaded_model(GooseRobot, :segmenter)

      {:ok, %ClassMap{} = map} =
        BB.Inference.infer(GooseRobot, loaded, %Input{frame: frame(GooseRobot.image())})

      truth = ground_truth_groups(map.width, map.height)
      predicted = :binary.bin_to_list(map.classes)
      agreeing = Enum.zip(predicted, truth) |> Enum.count(fn {p, t} -> p == t end)

      # Measured at 0.93 when the test was written.
      assert agreeing / length(truth) > 0.9
    end

    test "publishes labelled regions inside the frame" do
      start_supervised!(GooseRobot)
      :sys.get_state(BB.Process.whereis(GooseRobot, :terrain))
      {:ok, _} = BB.subscribe(GooseRobot, @output_path)

      :ok = Synthetic.capture_frame(GooseRobot, :camera)

      assert_receive {:bb, @output_path, %Message{payload: %Segmentation{} = segmentation}},
                     30_000

      assert %Segmentation{width: 1024, height: 500} = segmentation
      labels = segmentation.regions |> Enum.map(& &1.label) |> MapSet.new()
      assert MapSet.subset?(MapSet.new(["sky", "vegetation", "artificial_ground"]), labels)
      assert Segmentation.validate(segmentation) == :ok
    end
  end

  defp frame(path) do
    image = Evision.imread(path)
    {height, width, 3} = image.shape

    data =
      image
      |> Evision.cvtColor(Evision.Constant.cv_COLOR_BGR2YUV_I420())
      |> Evision.Mat.to_binary()

    %Frame{format: {:raw, :I420}, width: width, height: height, data: data}
  end

  defp ground_truth_groups(width, height) do
    remap = List.to_tuple(Goose.group_remap())

    @labels
    |> Evision.imread(flags: Evision.Constant.cv_IMREAD_GRAYSCALE())
    |> Evision.resize({width, height}, interpolation: Evision.Constant.cv_INTER_NEAREST())
    |> Evision.Mat.to_binary()
    |> :binary.bin_to_list()
    |> Enum.map(&elem(remap, &1))
  end
end
