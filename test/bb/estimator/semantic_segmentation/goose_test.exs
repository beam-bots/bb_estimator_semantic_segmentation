# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.GooseTest do
  use ExUnit.Case, async: true

  alias BB.Estimator.SemanticSegmentation.Goose

  test "names the 64 classes and the 9 groups" do
    assert length(Goose.labels()) == 64
    assert length(Goose.groups()) == 9
    assert Enum.uniq(Goose.labels()) == Goose.labels()
  end

  test "sends every class to a group" do
    assert length(Goose.group_remap()) == 64
    assert Enum.all?(Goose.group_remap(), &(&1 in 0..8))
  end

  test "groups classes as the dataset does" do
    group = fn label ->
      index = Enum.find_index(Goose.labels(), &(&1 == label))
      Enum.at(Goose.groups(), Enum.at(Goose.group_remap(), index))
    end

    assert group.("asphalt") == "artificial_ground"
    assert group.("gravel") == "natural_ground"
    assert group.("person") == "human"
    assert group.("sky") == "sky"
    assert group.("building") == "artificial_structures"
    assert group.("bush") == "vegetation"
    assert group.("car") == "vehicle"
  end
end
