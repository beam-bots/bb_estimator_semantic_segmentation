# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Message.Vision.SegmentationTest do
  use ExUnit.Case, async: true

  import BB.Unit

  alias BB.Camera.Annotation
  alias BB.Camera.Annotation.{Layer, Polygon, Text}
  alias BB.Error.Invalid.Vision.RegionOutsideFrame
  alias BB.Message.Vision.Segmentation
  alias BB.Message.Vision.Segmentation.Region

  @square [{10.0, 10.0}, {110.0, 10.0}, {110.0, 110.0}, {10.0, 110.0}]
  @hole [{40.0, 40.0}, {60.0, 40.0}, {60.0, 60.0}, {40.0, 60.0}]
  @small [{200.0, 300.0}, {220.0, 300.0}, {220.0, 320.0}, {200.0, 320.0}]

  @grass %Region{class: 3, label: "grass", rings: [@square, @hole]}
  @rock %Region{class: 4, label: nil, rings: [@hole]}
  @tuft %Region{class: 3, label: "grass", rings: [@small]}

  test "a valid message is built" do
    assert {:ok, %BB.Message{payload: %Segmentation{regions: [@grass]}}} =
             Segmentation.new(:camera, regions: [@grass], width: 640, height: 480)
  end

  test "an empty list is valid" do
    assert {:ok, _message} = Segmentation.new(:camera, regions: [], width: 640, height: 480)
  end

  test "a malformed region is refused, naming which" do
    bad = %{@rock | rings: [[{1.0, 1.0}, {2.0, 2.0}]]}

    assert {:error, error} =
             Segmentation.new(:camera, regions: [@grass, bad], width: 640, height: 480)

    assert Exception.message(error) =~ "expected element 1 to be a region"
  end

  test "a region without rings is refused" do
    assert {:error, _error} =
             Segmentation.new(:camera, regions: [%{@rock | rings: []}], width: 640, height: 480)
  end

  test "a point outside the frame is refused" do
    assert {:error, %RegionOutsideFrame{point: {110.0, 10.0}, width: 100}} =
             Segmentation.new(:camera, regions: [@grass], width: 100, height: 480)
  end

  describe "as an annotation" do
    test "fills each region, holes and all" do
      {:ok, message} =
        Segmentation.new(:camera, regions: [@grass, @rock], width: 640, height: 480)

      assert %Layer{width: 640, height: 480, primitives: primitives} =
               Annotation.layer(message.payload)

      assert [%Polygon{rings: [@square, @hole]}, %Polygon{rings: [@hole]}] =
               Enum.filter(primitives, &is_struct(&1, Polygon))
    end

    test "colours a class the same in every region, and classes differently" do
      {:ok, message} =
        Segmentation.new(:camera, regions: [@grass, @rock, @tuft], width: 640, height: 480)

      %Layer{primitives: primitives} = Annotation.layer(message.payload)
      [grass, rock, tuft] = Enum.filter(primitives, &is_struct(&1, Polygon))

      assert grass.fill_color == tuft.fill_color
      assert grass.fill_color != rock.fill_color
      assert grass.fill_color.alpha < grass.outline_color.alpha
    end

    test "labels each class once, at the top of its largest region" do
      {:ok, message} =
        Segmentation.new(:camera, regions: [@tuft, @grass, @rock], width: 640, height: 480)

      %Layer{primitives: primitives} = Annotation.layer(message.payload)

      assert [
               %Text{text: "grass", position: {10.0, 12.0}},
               %Text{text: "4", position: {40.0, 40.0}}
             ] =
               Enum.filter(primitives, &is_struct(&1, Text))
    end

    test "keeps a label touching the top edge inside the frame" do
      sky = %Region{class: 0, label: "sky", rings: [[{0.0, 0.0}, {640.0, 0.0}, {640.0, 100.0}]]}
      {:ok, message} = Segmentation.new(:camera, regions: [sky], width: 640, height: 480)

      assert [%Text{position: {_x, y}, font_size: font_size}] = labels(message)
      assert y >= font_size
    end

    test "keeps a label near the right edge inside the frame" do
      ground = %Region{
        class: 1,
        label: "natural_ground",
        rings: [[{630.0, 200.0}, {640.0, 480.0}, {500.0, 480.0}]]
      }

      {:ok, message} = Segmentation.new(:camera, regions: [ground], width: 640, height: 480)

      assert [%Text{position: {x, _y}, text: text, font_size: font_size}] = labels(message)
      assert x >= 0.0
      assert x + String.length(text) * font_size * 0.6 <= 640
    end

    test "pins a label wider than the frame to the left edge" do
      ground = %Region{
        class: 1,
        label: "natural_ground",
        rings: [[{30.0, 20.0}, {40.0, 40.0}, {20.0, 40.0}]]
      }

      {:ok, message} = Segmentation.new(:camera, regions: [ground], width: 40, height: 40)

      assert [%Text{position: {+0.0, _y}}] = labels(message)
    end

    test "lives 500 milliseconds by default" do
      {:ok, message} = Segmentation.new(:camera, regions: [@grass], width: 640, height: 480)

      assert %Layer{lifetime: lifetime} = Annotation.layer(message.payload)
      assert lifetime == ~u(500 millisecond)
    end

    test "lives for the message's overlay lifetime" do
      {:ok, message} =
        Segmentation.new(:camera,
          regions: [@grass],
          width: 640,
          height: 480,
          overlay_lifetime: :infinity
        )

      assert %Layer{lifetime: :infinity} = Annotation.layer(message.payload)
    end
  end

  defp labels(message) do
    %Layer{primitives: primitives} = Annotation.layer(message.payload)
    Enum.filter(primitives, &is_struct(&1, Text))
  end
end
