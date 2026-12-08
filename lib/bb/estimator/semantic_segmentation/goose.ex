# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.Estimator.SemanticSegmentation.Goose do
  @moduledoc """
  Labels for models trained on [GOOSE](https://goose-dataset.de/), the
  German Outdoor and Offroad Dataset: 64 classes of unstructured outdoor
  scenes, and the 9 category groups the GOOSE challenge folds them into.

  A model trained on GOOSE gives the 64 classes. Publish them as they are:

      codec {BB.Estimator.SemanticSegmentation.PixelClasses, std: 255.0}
      labels BB.Estimator.SemanticSegmentation.Goose.labels()

  or folded into the groups, which is usually what a robot steering by
  them wants - is this ground drivable, is that an obstacle:

      codec {BB.Estimator.SemanticSegmentation.PixelClasses,
             std: 255.0, remap: BB.Estimator.SemanticSegmentation.Goose.group_remap()}
      labels BB.Estimator.SemanticSegmentation.Goose.groups()

  Both are taken from the dataset's own label mapping.
  """

  @labels ~w(
    undefined traffic_cone snow cobble obstacle leaves street_light bikeway
    ego_vehicle pedestrian_crossing road_block road_marking car bicycle person
    bus forest bush moss traffic_light motorcycle sidewalk curb asphalt gravel
    boom_barrier rail_track tree_crown tree_trunk debris crops soil rider
    animal truck on_rails caravan trailer building wall rock fence guard_rail
    bridge tunnel pole traffic_sign misc_sign barrier_tape kick_scooter
    low_grass high_grass scenery_vegetation sky water wire outlier
    heavy_machinery container hedge barrel pipe tree_root military_vehicle
  )

  @groups ~w(
    other artificial_structures artificial_ground natural_ground obstacle
    vehicle vegetation human sky
  )

  @group_remap [
                 [0, 4, 3, 2, 4, 3, 4, 2, 0, 2, 4, 2, 5, 5, 7, 5],
                 [6, 6, 6, 4, 5, 2, 2, 2, 3, 4, 4, 6, 6, 4, 6, 3],
                 [7, 4, 5, 5, 5, 5, 1, 1, 4, 4, 4, 1, 1, 4, 4, 4],
                 [4, 5, 3, 6, 6, 8, 3, 4, 0, 5, 4, 6, 4, 4, 6, 5]
               ]
               |> List.flatten()

  @doc "The 64 GOOSE class names, by class index."
  @spec labels() :: [String.t()]
  def labels, do: @labels

  @doc "The 9 GOOSE category group names, by group index."
  @spec groups() :: [String.t()]
  def groups, do: @groups

  @doc """
  The group index of each GOOSE class, by class index: a
  `BB.Estimator.SemanticSegmentation.PixelClasses` `:remap`.
  """
  @spec group_remap() :: [0..8]
  def group_remap, do: @group_remap
end
