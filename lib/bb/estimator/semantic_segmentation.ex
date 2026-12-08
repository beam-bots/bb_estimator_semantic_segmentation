# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation do
  @moduledoc """
  Divides camera frames into regions by class with any semantic segmentation
  model declared in the robot's `inference` section.

      inference do
        model :segmenter do
          runtime BB.Inference.OpenCV
          source "https://huggingface.co/anand-bala/goose-ppliteseg-class-512-onnx/resolve/b1123c0e71b1b466446d2648181598e79d1e2d1a/ppliteseg_class_512.onnx"
          sha256 "627e56912e6cf2518159b138db13b0de8f8f466ef28543d0d0eb110190a056dc"
          codec {BB.Estimator.SemanticSegmentation.PixelClasses,
                 std: 255.0, remap: BB.Estimator.SemanticSegmentation.Goose.group_remap()}
          labels BB.Estimator.SemanticSegmentation.Goose.groups()
        end
      end

      topology do
        link :base do
          sensor :camera, {BB.Camera.V4L, device: "/dev/video0"} do
            estimator :terrain, {BB.Estimator.SemanticSegmentation, model: :segmenter}
          end
        end
      end

  It names only the model. Everything about the artefact - how to prepare a
  frame for it, how to read what it gives back, which classes to fold
  together - belongs to the model's codec, so swapping one artefact for
  another changes the `model` and nothing here. Compiling the robot fails if
  `:model` names no model, or one whose codec isn't a semantic segmentation
  codec.

  ## What it does with each frame

  1. The codec prepares the frame and decodes the model's output into a class
     map, one class per pixel of the output (`BB.Inference.infer/4`).
  2. It traces each class's regions in the map, as an outer boundary and any
     holes, simplifies them, and maps them to frame pixels
     (`BB.Estimator.SemanticSegmentation.Regions`).
  3. It labels each region from the model's `labels`, and publishes a
     `BB.Message.Vision.Segmentation` at its own path, with the frame's
     `frame_id` and capture time.

  It publishes for every frame it examines. Only `{:raw, :I420}` frames are
  read; anything else is ignored. Like every camera estimator, it is handed
  the newest frame each time it finishes the last, so a model slower than the
  camera skips frames rather than falling behind.

  ## Tracing

  A segmentation model's output is usually far coarser than the frame - a
  512 by 512 output for a 1920 by 1080 frame, say - and its boundaries are
  ragged at that scale. Two options keep the polygons small:

  - `:simplify` is how far, in pixels of the model's output, a simplified
    boundary may stray from the traced one. Larger gives fewer points and
    smoother edges.
  - `:min_area` drops regions, and holes, smaller than that many pixels of
    the model's output: the speckle every model leaves along its boundaries.

  ## Limiting the rate

  Left alone, it examines frames as fast as the model allows, which on a small
  board means as fast as the CPU allows. `:max_rate` caps it:

      estimator :terrain,
                {BB.Estimator.SemanticSegmentation, model: :segmenter, max_rate: ~u(2 hertz)}

  The cap is applied before a frame is asked for, not after it arrives, so
  each frame examined is still the newest the camera has. Like any option, it
  can be set from a parameter and changed while the robot runs. Set
  `:overlay_lifetime` longer than the interval, or the regions expire between
  results.

  ## Overlay lifetime

  Each `BB.Message.Vision.Segmentation` is drawn over the camera's video, and
  stays up for `:overlay_lifetime` after the frame was captured unless a
  newer result replaces it first. Segmentation models are slow on a CPU, so
  set the lifetime a little above the expected interval between results,
  remembering that the time spent waiting for and running the model counts
  against it.

  `:infinity` keeps the regions up until the next result replaces them. The
  cost is that an estimator that stalls leaves its last regions on screen.
  One that stops - shut down, crashed or giving up on its model - publishes
  an empty result as it goes, clearing them, though one killed outright
  (`:kill`, or the whole VM going down) can't.

  ## Start-up

  It fetches the loaded model in `handle_continue/2`, waiting for the model to
  finish loading. If the model isn't running - in simulation, models are
  omitted unless declared with `simulation :start` - it logs why and stops,
  and its supervisor restarts it like any component that can't start.

  ## Telemetry

  Each frame is a `[:bb, :estimator, :semantic_segmentation]` span, with
  `%{robot: robot, path: path, model: model}` metadata and the number of
  regions in the stop metadata. Inside it, `BB.Inference.infer/4` emits its
  own spans for encoding, running and decoding.
  """

  import BB.Unit
  import BB.Unit.Option

  use BB.Estimator,
    options_schema: [
      model: [
        type: BB.Inference.model_ref(:semantic_segmentation),
        required: true,
        doc: """
        The name of a semantic segmentation model declared in the robot's
        `inference` section.
        """
      ],
      simplify: [
        type: {:custom, __MODULE__, :validate_non_negative, [:simplify]},
        default: 1.0,
        doc: """
        How far a simplified boundary may stray from the traced one, in
        pixels of the model's output. See "Tracing".
        """
      ],
      min_area: [
        type: {:custom, __MODULE__, :validate_non_negative, [:min_area]},
        default: 16.0,
        doc: """
        The area, in pixels of the model's output, below which a region or
        hole is dropped. See "Tracing".
        """
      ],
      overlay_lifetime: [
        type: {:or, [unit_type(compatible: :second, min: ~u(0 second)), {:in, [:infinity]}]},
        default: ~u(500 millisecond),
        doc: """
        How long each result's regions stay over the camera's video without
        a newer result, counted from capture, or `:infinity` to keep them
        until replaced. See "Overlay lifetime".
        """
      ],
      max_rate: [
        type: unit_type(compatible: :hertz),
        doc: """
        The most frames a second to examine, or unset to examine one each time
        the last is done. See "Limiting the rate".
        """
      ]
    ]

  require Logger

  alias BB.Estimator.SemanticSegmentation.Codec.Input
  alias BB.Estimator.SemanticSegmentation.Regions
  alias BB.Message
  alias BB.Message.Camera.Frame
  alias BB.Message.Vision.Segmentation

  @impl BB.Estimator
  def init(opts) do
    %{robot: robot, path: path} = Keyword.fetch!(opts, :bb)

    # Trapping exits makes `terminate/2` run when the supervisor stops us, so
    # the last regions can be cleared rather than left over the video.
    Process.flag(:trap_exit, true)

    {:ok,
     %{
       robot: robot,
       path: path,
       model: Keyword.fetch!(opts, :model),
       simplify: Keyword.fetch!(opts, :simplify),
       min_area: Keyword.fetch!(opts, :min_area),
       overlay_lifetime: Keyword.fetch!(opts, :overlay_lifetime),
       loaded: nil,
       labels: {},
       last_frame: nil
     }, {:continue, :load}}
  end

  @impl BB.Estimator
  def handle_continue(:load, state) do
    case BB.Inference.loaded_model(state.robot, state.model) do
      {:ok, loaded} ->
        {:noreply, %{state | loaded: loaded, labels: List.to_tuple(loaded.labels)}}

      {:error, error} ->
        stop(state, "can't start", error)
    end
  end

  @impl BB.Estimator
  def handle_options(new_opts, state) do
    {:ok,
     %{
       state
       | simplify: Keyword.fetch!(new_opts, :simplify),
         min_area: Keyword.fetch!(new_opts, :min_area),
         overlay_lifetime: Keyword.fetch!(new_opts, :overlay_lifetime)
     }}
  end

  @impl BB.Estimator
  def handle_input(%Message{payload: %Frame{format: {:raw, :I420}} = frame} = message, state) do
    metadata = %{robot: state.robot, path: state.path, model: state.model}

    result =
      BB.Telemetry.span([:bb, :estimator, :semantic_segmentation], metadata, fn ->
        result = segment(frame, state)
        {result, Map.put(metadata, :regions, regions_count(result))}
      end)

    case result do
      {:ok, regions} ->
        {:reply, [out: publish(message, frame, regions, state)],
         %{state | last_frame: {message.frame_id, frame.width, frame.height}}}

      {:error, error} ->
        stop(state, "failed", error)
    end
  end

  def handle_input(_other, state), do: {:noreply, state}

  @impl BB.Estimator
  def max_rate(opts), do: opts[:max_rate]

  @impl BB.Estimator
  def terminate(_reason, %{last_frame: nil}), do: :ok

  def terminate(_reason, %{last_frame: {frame_id, width, height}} = state) do
    message =
      Message.new!(Segmentation, frame_id,
        regions: [],
        width: width,
        height: height,
        overlay_lifetime: state.overlay_lifetime
      )

    {:reply, [out: message]}
  end

  @doc false
  @spec validate_non_negative(term(), atom()) :: {:ok, float()} | {:error, String.t()}
  def validate_non_negative(value, _name) when is_number(value) and value >= 0,
    do: {:ok, value * 1.0}

  def validate_non_negative(value, name),
    do: {:error, "expected #{name} to be a non-negative number, got: #{inspect(value)}"}

  defp segment(frame, state) do
    with {:ok, map} <- BB.Inference.infer(state.robot, state.loaded, %Input{frame: frame}) do
      map
      |> Regions.trace(frame.width, frame.height,
        simplify: state.simplify,
        min_area: state.min_area
      )
      |> Enum.map(&label(&1, state.labels))
      |> then(&{:ok, &1})
    end
  end

  defp label(%{class: class} = region, labels) when class < tuple_size(labels),
    do: %{region | label: elem(labels, class)}

  defp label(region, _labels), do: region

  defp publish(message, frame, regions, state) do
    Message.new!(
      Segmentation,
      message.frame_id,
      [
        regions: regions,
        width: frame.width,
        height: frame.height,
        overlay_lifetime: state.overlay_lifetime
      ],
      monotonic_time: message.monotonic_time,
      wall_time: message.wall_time
    )
  end

  defp regions_count({:ok, regions}), do: length(regions)
  defp regions_count(_error), do: 0

  # Stops with a `{:shutdown, _}` reason, so the supervisor restarts it as it
  # would after a crash, without a crash report carrying the model's codec
  # state.
  defp stop(state, what, error) do
    Logger.error(
      "#{inspect(state.robot)} semantic segmentation #{inspect(state.path)} #{what}: " <>
        describe_error(error)
    )

    {:stop, {:shutdown, error}, %{state | loaded: nil}}
  end

  defp describe_error(error) when is_exception(error), do: Exception.message(error)
  defp describe_error(error), do: inspect(error)
end
