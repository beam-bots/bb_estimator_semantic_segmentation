# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentationTest do
  use ExUnit.Case, async: false

  import BB.Unit

  alias BB.Camera
  alias BB.Camera.Synthetic

  alias BB.Estimator.SemanticSegmentation.Test.{QuietRobot, Robot, SlowRobot}
  alias BB.Inference.Test.ScriptedRuntime

  alias BB.Message
  alias BB.Message.Camera.Frame
  alias BB.Message.Vision.Segmentation
  alias BB.Message.Vision.Segmentation.Region

  @output_path [:sensor, :base, :camera, :segments]

  setup do
    :persistent_term.put({ScriptedRuntime, :recipient}, self())
    on_exit(fn -> :persistent_term.erase({ScriptedRuntime, :recipient}) end)
  end

  describe "each frame" do
    test "is prepared as the model's input" do
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:scripted_runtime, :run, %{"image" => image}}
      assert Nx.shape(image) == {1, 32, 32, 3}
      assert Nx.type(image) == {:u, 8}

      # The frame is red, and the model takes RGB.
      [r, g, b] = image[[0, 0, 0]] |> Nx.to_flat_list()
      assert r > 200 and g < 50 and b < 50
    end

    test "publishes each class's regions, labelled, in frame pixels" do
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:bb, @output_path, %Message{payload: %Segmentation{} = segmentation}}
      assert %Segmentation{width: 64, height: 48} = segmentation

      assert [
               %Region{class: 0, label: "background", rings: [background, _]},
               %Region{class: 1, label: "path", rings: [path, _hole]},
               %Region{class: 2, label: nil, rings: [square]}
             ] = segmentation.regions

      # Map pixel centres: (x + 0.5) * 8 across and (y + 0.5) * 6 down.
      assert corners(background) == [{4.0, 3.0}, {4.0, 45.0}, {60.0, 3.0}, {60.0, 45.0}]
      assert corners(path) == [{12.0, 9.0}, {12.0, 39.0}, {52.0, 9.0}, {52.0, 39.0}]
      assert corners(square) == [{28.0, 21.0}, {28.0, 27.0}, {36.0, 21.0}, {36.0, 27.0}]
    end

    test "drops regions and holes below the minimum area" do
      start_robot(QuietRobot)
      :ok = Synthetic.capture_frame(QuietRobot, :camera)

      assert_receive {:bb, @output_path, %Message{payload: %Segmentation{regions: regions}}}

      assert [%Region{class: 0, label: nil, rings: [_, _]}, %Region{class: 1, rings: [_]}] =
               regions
    end

    test "carries the overlay lifetime, 500 milliseconds by default" do
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:bb, @output_path,
                      %Message{payload: %Segmentation{overlay_lifetime: lifetime}}}

      assert lifetime == ~u(500 millisecond)
    end

    test "carries an `:infinity` overlay lifetime" do
      start_robot(QuietRobot)
      :ok = Synthetic.capture_frame(QuietRobot, :camera)

      assert_receive {:bb, @output_path,
                      %Message{payload: %Segmentation{overlay_lifetime: :infinity}}}
    end

    test "carries the frame's capture time and frame_id" do
      start_robot(Robot)
      {:ok, subscription} = Camera.subscribe(Robot, :camera)
      ref = subscription.ref
      :ok = Camera.request(subscription)

      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:bb_camera, ^ref, %Message{payload: %Frame{}} = frame}
      assert_receive {:bb, @output_path, %Message{payload: %Segmentation{}} = output}
      assert output.frame_id == frame.frame_id
      assert output.monotonic_time == frame.monotonic_time
    end

    test "is answered every time, not only the first" do
      start_robot(Robot)

      for _ <- 1..3 do
        :ok = Synthetic.capture_frame(Robot, :camera)
        assert_receive {:bb, @output_path, %Message{payload: %Segmentation{regions: [_, _, _]}}}
      end
    end

    test "emits a telemetry span with the number of regions" do
      test = self()
      handler = "semantic-segmentation-test-#{inspect(self())}"

      :telemetry.attach(
        handler,
        [:bb, :estimator, :semantic_segmentation, :stop],
        fn _event, measurements, metadata, _ -> send(test, {:span, measurements, metadata}) end,
        nil
      )

      on_exit(fn -> :telemetry.detach(handler) end)

      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)

      assert_receive {:span, %{duration: _}, %{model: :segmenter, regions: 3, robot: Robot}}
    end
  end

  describe "with a max_rate" do
    test "holds back its request for the next frame until the next slot" do
      start_robot(SlowRobot)
      :ok = Synthetic.capture_frame(SlowRobot, :camera)
      assert_receive {:bb, @output_path, %Message{payload: %Segmentation{}}}

      assert %{deferred_request: {_, _, :parent}} =
               :sys.get_state(BB.Process.whereis(SlowRobot, :segments))
    end

    test "asks for the next frame at once without one" do
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)
      assert_receive {:bb, @output_path, %Message{payload: %Segmentation{}}}

      assert %{deferred_request: nil} = :sys.get_state(BB.Process.whereis(Robot, :segments))
    end
  end

  describe "stopping" do
    test "clears the overlay with an empty result" do
      # Subscribing links this process to the robot's PubSub registry, which
      # exits with `:shutdown` when the robot stops.
      Process.flag(:trap_exit, true)
      start_robot(Robot)
      :ok = Synthetic.capture_frame(Robot, :camera)
      assert_receive {:bb, @output_path, %Message{payload: %Segmentation{regions: [_, _, _]}}}

      stop_supervised!(Robot)

      assert_receive {:bb, @output_path,
                      %Message{payload: %Segmentation{regions: [], width: 64, height: 48}}}
    end
  end

  describe "in simulation" do
    test "the estimator can't start without its model, and says why" do
      log =
        ExUnit.CaptureLog.capture_log(fn ->
          start_supervised!({Robot, simulation: :kinematic})
          BB.subscribe(Robot, [:state_machine])
          assert_receive {:bb, [:state_machine], %Message{payload: %{to: :error}}}
        end)

      assert log =~ "semantic segmentation [:sensor, :base, :camera, :segments] can't start"
      assert log =~ "the robot is in :kinematic simulation, and models are omitted in simulation"
    end
  end

  defp corners(ring), do: Enum.sort(ring)

  defp start_robot(robot) do
    start_supervised!(robot)
    :sys.get_state(BB.Process.whereis(robot, :segments))
    {:ok, _} = BB.subscribe(robot, @output_path)
  end
end
