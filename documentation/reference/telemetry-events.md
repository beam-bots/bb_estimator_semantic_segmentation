<!--
SPDX-FileCopyrightText: 2026 James Harton

SPDX-License-Identifier: Apache-2.0
-->

# Telemetry Events Reference

`BB.Estimator.SemanticSegmentation` emits one `:telemetry` span per frame it
examines.

## Span events

A span is emitted with `:telemetry.span/3`, which emits:

- `[..., :start]` - when work on the frame begins
- `[..., :stop]` - when it completes, whether or not inference succeeded
- `[..., :exception]` - when it raises

Every event's metadata also carries `:telemetry_span_context`, which pairs a
`:start` with its `:stop` or `:exception`.

## `[:bb, :estimator, :semantic_segmentation]`

Segmenting one frame: preparing it, running the model, decoding the class
map, tracing its regions and labelling them. Publishing the result happens
after the span ends. Frames in formats other than `{:raw, :I420}` are
ignored without a span.

**Start Measurements:**

| Key | Type | Description |
|-----|------|-------------|
| `monotonic_time` | `integer` | Monotonic time at start |
| `system_time` | `integer` | System time at start |

**Stop Measurements:**

| Key | Type | Description |
|-----|------|-------------|
| `duration` | `native_time` | Time spent on the frame |
| `monotonic_time` | `integer` | Monotonic time at completion |

**Metadata:**

| Key | Type | Description |
|-----|------|-------------|
| `model` | `atom` | The model's name in the robot's `inference` section |
| `path` | `[atom]` | The estimator's path, such as `[:sensor, :base, :camera, :terrain]` |
| `robot` | `module` | Robot module |

**Stop Metadata (additional):**

| Key | Type | Description |
|-----|------|-------------|
| `regions` | `non_neg_integer` | Regions published; `0` when inference failed |

A failed inference still ends in `:stop`, with `regions: 0`; the estimator
then logs the error and stops.

**Exception Measurements:**

| Key | Type | Description |
|-----|------|-------------|
| `duration` | `native_time` | Time spent before the exception |
| `monotonic_time` | `integer` | Monotonic time at the exception |

**Exception Metadata (additional):**

| Key | Type | Description |
|-----|------|-------------|
| `kind` | `atom` | `:error`, `:exit` or `:throw` |
| `reason` | `term` | The exception or reason |
| `stacktrace` | `list` | Stacktrace |

## Nested events

Inside each frame's span, `BB.Inference.infer/4` emits its own spans,
`[:bb, :inference, :encode]`, `[:bb, :inference, :run]` and
`[:bb, :inference, :decode]`, with `%{robot: robot, model: model}` metadata.
The time left in the frame's span after those three is the tracing. They
are documented by `bb_inference`.

The estimator server that wraps every `BB.Estimator` emits its own events,
such as input-to-output latency; those are documented by `bb`.

## Example

```elixir
:telemetry.attach(
  "segmentation-timing",
  [:bb, :estimator, :semantic_segmentation, :stop],
  fn _event, %{duration: duration}, %{path: path, regions: count}, _config ->
    ms = System.convert_time_unit(duration, :native, :millisecond)
    IO.puts("#{inspect(path)}: #{count} regions in #{ms} ms")
  end,
  nil
)
```
