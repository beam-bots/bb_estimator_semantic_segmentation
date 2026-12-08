# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.Regions do
  @moduledoc """
  Traces a class map's regions as polygons in frame pixels.

  Each class present in the map is traced with OpenCV's `findContours/3`
  into outer boundaries and the holes in them, simplified by Douglas-Peucker
  (`approxPolyDP/3`), and mapped through the map's region to the frame.
  Regions and holes smaller than `:min_area` are dropped.

  Points are pixel centres, so a region's edge sits half a map pixel inside
  the boundary between its pixels and the next class's.
  """

  alias BB.Estimator.SemanticSegmentation.Codec.ClassMap
  alias BB.Message.Vision.Segmentation.Region
  alias Evision.Constant

  @doc """
  The regions of `map`, unlabelled, for a `width` x `height` frame.

  - `:simplify` - the Douglas-Peucker tolerance, in map pixels
  - `:min_area` - the area, in map pixels, below which a region or hole is
    dropped
  """
  @spec trace(ClassMap.t(), pos_integer(), pos_integer(), keyword()) :: [Region.t()]
  def trace(%ClassMap{} = map, width, height, opts) do
    mat = Evision.Mat.from_binary(map.classes, {:u, 8}, map.height, map.width, 1)
    to_frame = to_frame(map.region, width, height)
    simplify = Keyword.fetch!(opts, :simplify)
    min_area = Keyword.fetch!(opts, :min_area)

    mat
    |> present_classes()
    |> Enum.flat_map(&class_regions(mat, &1, to_frame, simplify, min_area))
  end

  defp present_classes(mat) do
    [mat]
    |> Evision.calcHist([0], Evision.Mat.empty(), [256], [0.0, 256.0])
    |> Evision.Mat.to_nx(Nx.BinaryBackend)
    |> Nx.to_flat_list()
    |> Enum.with_index()
    |> Enum.filter(fn {count, _class} -> count > 0 end)
    |> Enum.map(&elem(&1, 1))
  end

  # `RETR_CCOMP` gives two levels: outer boundaries, each with its holes as
  # children. An island inside a hole is an outer boundary of its own.
  defp class_regions(mat, class, to_frame, simplify, min_area) do
    case Evision.findContours(
           Evision.inRange(mat, class, class),
           Constant.cv_RETR_CCOMP(),
           Constant.cv_CHAIN_APPROX_SIMPLE()
         ) do
      {[], _hierarchy} ->
        []

      {contours, hierarchy} ->
        contours = List.to_tuple(contours)
        parents = parents(hierarchy, tuple_size(contours))
        large? = &(Evision.contourArea(elem(contours, &1)) >= min_area)
        ring = &ring(elem(contours, &1), simplify, to_frame)
        holes = holes_by_outer(parents)

        for {nil, index} <- Enum.with_index(parents),
            large?.(index),
            outer = ring.(index),
            length(outer) >= 3 do
          inner =
            holes
            |> Map.get(index, [])
            |> Enum.filter(large?)
            |> Enum.map(ring)
            |> Enum.filter(&(length(&1) >= 3))

          %Region{class: class, rings: [outer | inner]}
        end
    end
  end

  defp parents(hierarchy, count) do
    hierarchy
    |> Evision.Mat.to_nx(Nx.BinaryBackend)
    |> Nx.reshape({count, 4})
    |> Nx.to_list()
    |> Enum.map(fn [_next, _previous, _child, parent] -> if parent >= 0, do: parent end)
  end

  defp holes_by_outer(parents) do
    parents
    |> Enum.with_index()
    |> Enum.reject(fn {parent, _index} -> is_nil(parent) end)
    |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
  end

  defp ring(contour, simplify, to_frame) do
    contour
    |> Evision.approxPolyDP(simplify, true)
    |> Evision.Mat.to_nx(Nx.BinaryBackend)
    |> Nx.to_flat_list()
    |> Enum.chunk_every(2)
    |> Enum.map(fn [x, y] -> to_frame.(x, y) end)
  end

  # Contour points are pixel indices; adding a half is the pixel's centre.
  defp to_frame({region_x, region_y, region_width, region_height}, width, height) do
    scale_x = width / region_width
    scale_y = height / region_height

    fn x, y ->
      {clamp((x + 0.5 - region_x) * scale_x, width),
       clamp((y + 0.5 - region_y) * scale_y, height)}
    end
  end

  defp clamp(value, limit), do: value |> max(0.0) |> min(limit * 1.0) |> Float.round(1)
end
