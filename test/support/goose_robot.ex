# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.Test.GooseRobot do
  @moduledoc """
  GOOSE's PP-LiteSeg-B, 64 classes folded into the 9 groups, on OpenCV, over
  a camera replaying a GOOSE validation image. The model is fetched by the
  test build.
  """
  use BB, extensions: [BB.Inference]

  alias BB.Estimator.SemanticSegmentation.Goose

  @image Path.expand("../fixtures/goose/neubiberg_sunny.jpg", __DIR__)

  def image, do: @image

  inference do
    model :segmenter do
      runtime BB.Inference.OpenCV

      source "https://huggingface.co/anand-bala/goose-ppliteseg-class-512-onnx/resolve/b1123c0e71b1b466446d2648181598e79d1e2d1a/ppliteseg_class_512.onnx"

      sha256 "627e56912e6cf2518159b138db13b0de8f8f466ef28543d0d0eb110190a056dc"

      codec {BB.Estimator.SemanticSegmentation.PixelClasses,
             std: 255.0, remap: Goose.group_remap()}

      labels Goose.groups()
    end
  end

  topology do
    link :base do
      sensor :camera, {BB.Camera.Synthetic, clock: :external, frames_from_files: [@image]} do
        estimator :terrain, {BB.Estimator.SemanticSegmentation, model: :segmenter}
      end
    end
  end
end
