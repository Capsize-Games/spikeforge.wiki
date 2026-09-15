# spikeforge — long-form reference

This is the complete reference for **spikeforge**, a spiking-neural-network
toolkit built on [snnTorch](https://snntorch.readthedocs.io/) and PyTorch —
install paths, the CLI tools, the architecture, and every shipped capability
with an honest note on how far each one actually goes.

Where to start depends on why you are here:

- **Evaluating it** — [Quickstart](quickstart) for the first run, then
  [Features](features) for the inventory and
  [Implications and boundaries](implications-and-boundaries) for what the
  numbers do and do not mean.
- **Building on it** — [Architecture](architecture) and
  [Project layout](project-layout) are the map, then follow the capability
  you need from the tables below.
- **Contributing to it** — [Development](development), then
  [Plans](Plans) for the design records behind each workstream.

The documentation is implementation-oriented and deliberately detailed, which
is also what makes it the reference contributors and coding agents work from.
The top-level [README](Home) is the short entry point and links back
here.

> **Editing this documentation?** If you also see a `docs/` folder locally,
> that is a generated, git-ignored MkDocs build (`scripts/build_docs.sh`
> regenerates it from this folder plus `plans/`) and never appears on GitHub.
> This folder is the one source of truth to read or edit.

## Orientation

| Document | What it covers |
|---|---|
| [Quickstart](quickstart) | Install paths and the first run |
| [Requirements](requirements) | Dependencies, optional extras, and licensing |
| [Usage](usage) | Docker, local dev, CLI, and device selection |
| [Architecture](architecture) | The `TopologySpec` spine and the data flow |
| [Project layout](project-layout) | Module-by-module map and code conventions |
| [Development](development) | The `scripts/dev.sh` task runner |
| [Benchmarks](benchmarks) | What the reference configurations score, and how to reproduce it |

## Capabilities

- [Features](features) — the full feature inventory.
- [Benchmarks](benchmarks) — published accuracy for each shipped
  dataset/topology reference configuration, with reproduction commands.
- [Interpreter spine (Phase 1)](interpreter-spine) — topology presets, neuron registry, NIR export/validation.
- [Dual-mode introspection (Phase 2)](introspection) — educational/production execution, trajectory metrics, surrogate curves.
- [Dashboard (Phase 3)](dashboard) — panels, walkthroughs, and WebSocket actions.
- [Event datasets (Phase 4)](event-datasets) — N-MNIST, DVS, Tonic, and the event bridge.
- [Targets and interoperability (Phase 5)](targets-and-interop) — deployment targets, capability matrix, NIR round-trips.
- [Production workflows (Phase 6)](production-workflows) — manifests, model registry, scale-ups, benchmarks.
- [Model hub (WS-A)](model-hub) — curated catalog, downloads, inspect → compat → promote.
- [Backend execution (WS-B)](backend-execution) — substitutions and the reference/Norse/Lava backends.
- [Sequence primitives (WS-C)](sequence-primitives) — per-stage neurons and attention presets.
- [Streaming time series (UC-1)](streaming-timeseries) — windowing, a synthetic stream, train/eval, and bundle serving parity.
- [Event runtime and energy (WS-D)](event-runtime-and-energy) — sparse runner and SOP/MAC/AC accounting.
- [Operational maturity (WS-E)](operational-maturity) — persisted metrics, tracking sinks, determinism, docs site.
- [Interop fold-ins (WS-F)](interop-foldins) — event training, ONNX bridge, `nirtorch` extraction, quantization.
- [Model deployment: bundles and modules](model-deployment) — bundling a checkpoint, running it headless, and installing it as a standalone command.

## Honesty and limits

Read these before trusting a number:

- [Implications and boundaries](implications-and-boundaries) — the six cross-cutting limitations, *why* they exist, and *what* they imply.
- [Notes](notes) — phase-specific limitations and caveats.

## Related material

- [Project rules](https://github.com/Capsize-Games/spikeforge/blob/main/rules.md) — code style, hard limits, and design invariants.
- [Cookbook](Cookbook) — copy-pasteable recipes.
- [Examples](Examples) — fifteen runnable end-to-end scripts.
- [Protocol contract](https://github.com/Capsize-Games/spikeforge/tree/main/protocol/) — the WebSocket JSON Schema source of truth.
- [Open-source checklist](https://github.com/Capsize-Games/spikeforge/blob/main/OPEN_SOURCE_CHECKLIST.md) — pre-release readiness.
- `plans/` — the ARCH-0001 repository-split design, roadmaps, and workstream plans; use that folder's `index.md` as its table of contents.
