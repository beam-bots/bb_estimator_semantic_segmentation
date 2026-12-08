# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Error.Invalid.Vision.RegionOutsideFrame do
  @moduledoc """
  A region's boundary reaches beyond the frame it was found in.

  Raised by `c:BB.Message.validate/1` on a `BB.Message.Vision.Segmentation`.
  The estimator clips every point to the frame, so this means a segmentation
  message built some other way.
  """
  use BB.Error,
    class: :invalid,
    fields: [:point, :width, :height]

  @type t :: %__MODULE__{
          point: {float(), float()},
          width: pos_integer(),
          height: pos_integer()
        }

  defimpl BB.Error.Severity do
    def severity(_), do: :error
  end

  def message(error) do
    "Point #{inspect(error.point)} lies beyond a #{error.width}x#{error.height} frame."
  end
end
