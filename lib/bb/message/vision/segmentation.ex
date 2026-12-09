# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Message.Vision.Segmentation do
  @moduledoc """
  The classified regions of one camera frame.

  A reading, like `BB.Message.Vision.Detections`: one message per frame
  examined. The envelope is the frame's: `frame_id` is the camera that
  captured it, and `monotonic_time` and `wall_time` are when it was captured
  rather than when segmentation finished.

  ## Fields

  - `regions` - one `BB.Message.Vision.Segmentation.Region` per connected
    area of one class, as polygons in frame pixels
  - `width`, `height` - the dimensions of the frame, in pixels
  - `overlay_lifetime` - how long the annotation layer stays up after capture
    without a newer one, or `:infinity` to stay until replaced; 500
    milliseconds unless the publisher says otherwise

  Regions are traced from the model's output, which is usually far coarser
  than the frame, and simplified, so their edges are accurate to a pixel or
  so of the model's output rather than of the frame. Areas too small to be
  worth tracing are left out, so the regions needn't cover the whole frame.

  Every point lies within the frame: `0.0 <= x <= width` and
  `0.0 <= y <= height`. `c:BB.Message.validate/1` refuses a message with a
  point that doesn't, with `BB.Error.Invalid.Vision.RegionOutsideFrame`.
  """

  alias BB.Error.Invalid.Vision.RegionOutsideFrame
  alias BB.Message.Vision.Segmentation.Region

  import BB.Unit
  import BB.Unit.Option

  defstruct [:regions, :width, :height, :overlay_lifetime]

  use BB.Message,
    schema: [
      regions: [
        type: {:custom, __MODULE__, :validate_regions, []},
        required: true,
        doc: "The regions found, as `BB.Message.Vision.Segmentation.Region` structs"
      ],
      width: [type: :pos_integer, required: true, doc: "Frame width in pixels"],
      height: [type: :pos_integer, required: true, doc: "Frame height in pixels"],
      overlay_lifetime: [
        type: {:or, [unit_type(compatible: :second, min: ~u(0 second)), {:in, [:infinity]}]},
        default: ~u(500 millisecond),
        doc: "How long the annotation layer is shown after capture without a newer one"
      ]
    ]

  @type t :: %__MODULE__{
          regions: [Region.t()],
          width: pos_integer(),
          height: pos_integer(),
          overlay_lifetime: Localize.Unit.t() | :infinity
        }

  @impl BB.Message
  def validate(%__MODULE__{} = segmentation) do
    outside =
      for %Region{rings: rings} <- segmentation.regions,
          ring <- rings,
          point <- ring,
          not inside?(point, segmentation),
          do: point

    case outside do
      [] ->
        :ok

      [point | _] ->
        {:error,
         RegionOutsideFrame.exception(
           point: point,
           width: segmentation.width,
           height: segmentation.height
         )}
    end
  end

  @doc false
  @spec validate_regions(term()) :: {:ok, [Region.t()]} | {:error, String.t()}
  def validate_regions(regions) when is_list(regions) do
    case Enum.find_index(regions, &(not Region.valid?(&1))) do
      nil ->
        {:ok, regions}

      index ->
        {:error,
         "expected element #{index} to be a region with a non-negative integer class and " <>
           "at least one ring of three or more {x, y} float points, got: " <>
           inspect(Enum.at(regions, index))}
    end
  end

  def validate_regions(other), do: {:error, "expected a list, got: #{inspect(other)}"}

  defp inside?({x, y}, %{width: width, height: height}),
    do: x >= 0.0 and y >= 0.0 and x <= width and y <= height

  defimpl BB.Camera.Annotation do
    @moduledoc """
    Fills each region over the frame it was found in, in a colour for its
    class, and labels each class once, at the top of its largest region.

    A class's colour is fixed by its index, so it is the same in every
    frame and from every model with the same classes. The colours are a
    256-entry Glasbey palette: each chosen to be as far as possible, in
    CIELAB, from all those before it, so the first few classes - in most
    models the commonest - are the easiest to tell apart.
    """

    alias BB.Camera.Annotation.{Layer, Polygon, Text}

    @fill_alpha 0.4
    @outline_alpha 0.9
    @label_colour %{red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0}
    @label_background %{red: 0.0, green: 0.0, blue: 0.0, alpha: 0.6}
    @label_font_size 12.0
    @label_advance 0.6
    @label_descent 0.25

    # Generated with Glasbey, Heijden, Toh and Gray's greedy method
    # ("Colour displays for categorical images", 2007) over a 32-level RGB
    # grid, seeded with black and white so neither, nor anything near them,
    # is chosen: either would vanish against shadow or sky. The script is in
    # `AGENTS.md`.
    @palette [
               [0x0404FC, 0x04FC04, 0xFC0404, 0xFC2CB4, 0xFCCC04, 0x047CEC, 0x04843C, 0xAC6444],
               [0x048CA4, 0x54045C, 0x04FCE4, 0xD4FC94, 0xF4ACF4, 0xB45CFC, 0xD4044C, 0xCCFC04],
               [0x1CFC8C, 0x848404, 0xEC7C04, 0x6C546C, 0x040494, 0x2C3C04, 0x94A47C, 0x540414],
               [0x54B404, 0xFCC47C, 0x94BCFC, 0xBC4C84, 0xFC04FC, 0xFCB4B4, 0xAC2404, 0x043C7C],
               [0x84E4F4, 0x9C5CBC, 0x044444, 0x044CFC, 0x14A48C, 0xBCFCD4, 0xFC746C, 0xA404A4],
               [0x64D48C, 0xACA4B4, 0xFC84FC, 0xB4C41C, 0x1C042C, 0x6C5C44, 0xA414FC, 0xA46C04],
               [0x147CBC, 0x343CA4, 0xFCF4BC, 0x84B44C, 0xACFC64, 0x542C04, 0xA49CFC, 0xFCE46C],
               [0xA43444, 0x046444, 0x6C244C, 0x9C7CB4, 0xB4747C, 0x7C74FC, 0xFC4C94, 0x6C5C14],
               [0xFC945C, 0x04DC3C, 0x3C6404, 0x5C7C74, 0xFC84A4, 0x04C4FC, 0xF4D4FC, 0x04B44C],
               [0xFC5C34, 0xCCA424, 0xC49C7C, 0x245474, 0xFC043C, 0xBCBC6C, 0x442C2C, 0x7CEC04],
               [0xFCF40C, 0x04045C, 0x7C04BC, 0x940474, 0x7C240C, 0x0404C4, 0xEC3CDC, 0x6C4484],
               [0xFC7CCC, 0x04FCBC, 0xACCCC4, 0x04243C, 0x04240C, 0x5C148C, 0x7C443C, 0x2C8404],
               [0xBCDCFC, 0xAC8C44, 0x5C6CBC, 0xF4A404, 0x546C3C, 0xA44C0C, 0x6CA464, 0xE4CCBC],
               [0xAC0454, 0xD48CB4, 0x543CCC, 0x7CE474, 0x04CCCC, 0x748CB4, 0xECFC64, 0xCC4CB4],
               [0x2C2404, 0xEC947C, 0x3CA4FC, 0xC484FC, 0xBC04DC, 0x34041C, 0xACD494, 0xDC3C3C],
               [0x94D404, 0xCC1484, 0x6CDCBC, 0x9C5C84, 0x64ACAC, 0x848C44, 0xC474BC, 0x3C345C],
               [0x2C1C5C, 0x94847C, 0x74B4D4, 0x8444FC, 0x9444C4, 0xFC5C7C, 0xC4543C, 0x044C14],
               [0x047C74, 0xA40424, 0xE49C44, 0xACFCAC, 0x444C54, 0x7CA404, 0xC4ACEC, 0x3C4C34],
               [0x7C4C04, 0xCC5404, 0xD4140C, 0x7CFCF4, 0xA4D44C, 0x5C9474, 0x045CDC, 0xB4B43C],
               [0x646494, 0xD46C74, 0xC4FCF4, 0x3C1404, 0xCCC494, 0x04AC74, 0x74FC6C, 0xFC0474],
               [0x6C7484, 0x9C7C94, 0xECEC94, 0xFC6404, 0x8C3474, 0x8CC4A4, 0x44043C, 0x7C0434],
               [0xFCCCA4, 0x2CBCD4, 0xD4945C, 0x6C64CC, 0x1CDC84, 0xD4E4C4, 0xCC5CE4, 0x548C34],
               [0x8C7C4C, 0x8494DC, 0xA44C64, 0x7CFCC4, 0x8C2C94, 0x845C34, 0x242C24, 0xECDC3C],
               [0x3C34FC, 0x542C84, 0x04D4A4, 0xCC04A4, 0xCC7424, 0x046474, 0x5CB45C, 0x1C9CCC],
               [0xCC9CAC, 0x0C4CA4, 0x7C5C5C, 0x7C041C, 0xD4D4DC, 0xACAC9C, 0xFC7C3C, 0xD49CFC],
               [0xDCBC5C, 0x3C7C44, 0x241424, 0xCCDC64, 0x1C1484, 0xDCFCB4, 0xCCE41C, 0x4C3C04],
               [0x94D47C, 0xFC0C94, 0x64BC44, 0x04E4FC, 0xFCB4D4, 0x643444, 0x04749C, 0x6C04DC],
               [0xFC5CD4, 0x6C94A4, 0x7CFCA4, 0x648404, 0xACB4DC, 0x3CD454, 0x3C5CF4, 0x64BC8C],
               [0xCC4C6C, 0x6CDC34, 0x8C0C54, 0xD44C54, 0xA48414, 0x646C0C, 0x04442C, 0xFCBC4C],
               [0x049C0C, 0x047CD4, 0xE44CFC, 0x9C6C5C, 0xFC94CC, 0xC4B40C, 0xFCD4DC, 0xFC9CFC],
               [0x5CFC3C, 0x747C5C, 0x042C7C, 0x7CD4CC, 0x041C4C, 0x240C04, 0x6C4CC4, 0xBC9CC4],
               [0x046414, 0xCC8404, 0xD4046C, 0xCC6C8C, 0x045CA4, 0x643C64, 0x94E4AC, 0xB4FC84]
             ]
             |> List.flatten()
             |> List.to_tuple()

    def layer(segmentation) do
      Layer.new!(
        width: segmentation.width,
        height: segmentation.height,
        lifetime: segmentation.overlay_lifetime,
        primitives: Enum.map(segmentation.regions, &fill/1) ++ labels(segmentation)
      )
    end

    defp fill(region) do
      Polygon.new!(
        rings: region.rings,
        fill_color: colour(region.class, @fill_alpha),
        outline_color: colour(region.class, @outline_alpha),
        thickness: 1.0
      )
    end

    defp labels(segmentation) do
      segmentation.regions
      |> Enum.group_by(& &1.class)
      |> Enum.sort()
      |> Enum.map(fn {_class, regions} ->
        label(Enum.max_by(regions, &area/1), segmentation)
      end)
    end

    defp label(%{rings: [outer | _]} = region, frame) do
      text = region.label || Integer.to_string(region.class)
      {x, y} = Enum.min_by(outer, &elem(&1, 1))

      Text.new!(
        position: {clamp_x(x, text, frame.width), clamp_y(y, frame.height)},
        text: text,
        font_size: @label_font_size,
        text_color: @label_colour,
        background_color: @label_background
      )
    end

    defp clamp_x(x, text, frame_width) do
      estimated_width = String.length(text) * @label_font_size * @label_advance
      x |> min(frame_width - estimated_width) |> max(0.0)
    end

    defp clamp_y(y, frame_height) do
      y |> min(frame_height - @label_font_size * @label_descent) |> max(@label_font_size)
    end

    # The shoelace formula over the outer ring; holes don't change which
    # region of a class is the one to label.
    defp area(%{rings: [outer | _]}) do
      outer
      |> Enum.zip(tl(outer) ++ [hd(outer)])
      |> Enum.reduce(0.0, fn {{x1, y1}, {x2, y2}}, sum -> sum + x1 * y2 - x2 * y1 end)
      |> abs()
    end

    defp colour(class, alpha) do
      <<red, green, blue>> = <<elem(@palette, rem(class, tuple_size(@palette)))::24>>
      %{red: red / 255, green: green / 255, blue: blue / 255, alpha: alpha}
    end
  end
end
