<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Why regions are polygons

A semantic segmentation model says the class of every pixel. The obvious
thing to publish is that: a class map, one byte per pixel.
`BB.Message.Vision.Segmentation` doesn't. It publishes each class's regions
as polygons, an outer boundary and the holes in it, in frame pixels. This
page explains why, and what that costs.

## What consumers want

Every use found for segmentation so far wants regions rather than pixels:

- a rover asks where the drivable ground is, and how far the obstacle in it
  reaches;
- a pick-and-place arm asks where the part is on the table;
- a warehouse robot asks which floor is free and which is pallet;
- an overlay draws each region in its class's colour.

Each of those would otherwise trace the class map itself. Tracing once, in
the estimator, means it happens once per frame however many subscribers
there are, and they all see the same regions.

## Size

A 512 by 512 class map is a quarter of a megabyte, every frame, copied to
every subscriber. The regions of a typical outdoor frame are 8 to 40
polygons and a few hundred to a thousand points. Polygons are also already
in the frame's pixels, where a class map is at the model's resolution and
needs the region it covers before it can be laid over the frame.

## Holes

A region can have holes: a rock in the grass, a puddle in a path. Each
region carries `rings: [outer | holes]`, and the overlay fills it by the
even-odd rule, so the rock is drawn as rock rather than painted over with
grass. A ring inside a hole - a tuft of grass on the rock - is a region of
its own.

## What is lost

Polygons are not a lossless encoding of the class map:

- **Edges are simplified.** Boundaries are smoothed by Douglas-Peucker, to
  within `:simplify` pixels of the model's output (one by default).
- **Small areas are dropped.** Regions and holes under `:min_area` pixels of
  the model's output (sixteen by default) are left out - the speckle every
  model leaves along its boundaries, but also anything genuinely that small.
- **Edges sit half a model pixel inside.** Points are pixel centres, so two
  neighbouring regions leave a sliver between them, and the regions don't
  tile the frame.

At the model's own resolution these are within its accuracy: a model whose
output is a quarter of the frame's width can't place an edge closer than
four frame pixels anyway. But a consumer that needs every pixel's class -
to build a costmap at full resolution, say - can't recover it from the
message. If that need appears, a class map can be added beside the
regions; it was left out until something asks for it.

## Colours

The overlay colours each class from a fixed 256-colour Glasbey palette,
indexed by class. Glasbey's method picks each colour to be as different as
possible from all those before it, so the first classes - in most label
sets, the commonest - are the easiest to tell apart. A class keeps its
colour in every frame, and there is no option to change it: colour is a
property of the overlay, not of the robot. Each class is labelled once, at
the top of its largest region.
