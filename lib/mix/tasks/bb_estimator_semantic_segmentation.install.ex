# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

if Code.ensure_loaded?(Igniter) do
  defmodule Mix.Tasks.BbEstimatorSemanticSegmentation.Install do
    @shortdoc "Installs BB.Estimator.SemanticSegmentation into a project"
    @moduledoc """
    #{@shortdoc}

    Installs `bb_inference`, which the estimator needs its model declared
    through. The estimator nests inside a camera sensor and names a model,
    and the installer can't tell which camera or which model you want, so it
    prints a snippet to paste rather than editing the robot.

    ## Example

    ```bash
    mix igniter.install bb_estimator_semantic_segmentation
    ```
    """

    use Igniter.Mix.Task

    @impl Igniter.Mix.Task
    def info(_argv, _parent) do
      %Igniter.Mix.Task.Info{
        composes: ["bb_inference.install"],
        schema: [robot: :string],
        aliases: [r: :robot]
      }
    end

    @impl Igniter.Mix.Task
    def igniter(igniter) do
      igniter
      |> Igniter.compose_task("bb_inference.install", igniter.args.argv)
      |> Igniter.add_notice(notice())
    end

    defp notice do
      """
      bb_estimator_semantic_segmentation: declare a model with a semantic
      segmentation codec, and nest the estimator inside a camera sensor:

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

          sensor :camera, {BB.Camera.V4L, device: "/dev/video0"} do
            estimator :terrain, {BB.Estimator.SemanticSegmentation, model: :segmenter}
          end

      The model also needs its runtime's package (bb_inference_opencv above).
      Subscribers to [:sensor, <link>, :camera, :terrain] receive a
      BB.Message.Vision.Segmentation for every frame the estimator examines.
      """
    end
  end
else
  defmodule Mix.Tasks.BbEstimatorSemanticSegmentation.Install do
    @shortdoc "Installs BB.Estimator.SemanticSegmentation into a project"
    @moduledoc false
    use Mix.Task

    def run(_argv) do
      Mix.shell().error("""
      The bb_estimator_semantic_segmentation.install task requires igniter.

          mix igniter.install bb_estimator_semantic_segmentation
      """)

      exit({:shutdown, 1})
    end
  end
end
