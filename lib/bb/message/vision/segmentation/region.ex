# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Message.Vision.Segmentation.Region do
  @moduledoc """
  One connected area of a frame given a single class.

  - `class` - the model's class index
  - `label` - the model's label for that class, or `nil` if the model
    declares no label for it
  - `rings` - the outer boundary, then any holes in it, each a closed list
    of at least three `{x, y}` points in frame pixels, the first not
    repeated at the end. The origin is the top-left corner of the top-left
    pixel. The area is the outer ring less its holes; a hole may be another
    region, of another class, or one too small to keep.
  """

  defstruct [:class, :label, :rings]

  @type point :: {float(), float()}
  @type ring :: [point()]

  @type t :: %__MODULE__{
          class: non_neg_integer(),
          label: String.t() | nil,
          rings: [ring(), ...]
        }

  @doc false
  @spec valid?(term()) :: boolean()
  def valid?(%__MODULE__{class: class, label: label, rings: rings}),
    do: class?(class) and label?(label) and rings?(rings)

  def valid?(_other), do: false

  defp class?(class), do: is_integer(class) and class >= 0
  defp label?(label), do: is_nil(label) or is_binary(label)

  defp rings?([_ | _] = rings), do: Enum.all?(rings, &ring?/1)
  defp rings?(_rings), do: false

  defp ring?([_, _, _ | _] = points), do: Enum.all?(points, &point?/1)
  defp ring?(_points), do: false

  defp point?({x, y}), do: is_float(x) and is_float(y)
  defp point?(_point), do: false
end
