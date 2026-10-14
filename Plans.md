# spikeforge documentation

This site is generated from the authoritative design documents in `plans/`
and the project [README](Home). The markdown remains the single source
of truth; the site is a browsable rendering of it. For *user* documentation —
install, extras, CLI, and the honest limitations — start with the README.

> **Status — implemented.** The professionalization program (workstreams
> WS-A…WS-F) described here shipped. See the README's "Model hub",
> "Backend execution", "Sequence primitives", "Event runtime and energy",
> "Operational maturity", and "Interop fold-ins" sections for what is
> delivered and where the honest boundaries are.

## Roadmap

- [Professionalization roadmap](professional-roadmap) — the master
  program: six workstreams, interfaces, and the acceptance bar.
- [Ecosystem roadmap](ecosystem-roadmap) — the earlier ecosystem
  plan this program builds on.
- [Ecosystem listings](ecosystem-listings) — the two directories this
  field searches (NIR's framework table, Open Neuromorphic's software guide),
  what each currently lists, and drafted submissions for both.

## Architecture

- [Repo topology and split](repo-topology-plan) — the component
  inventory, dependency layers, and the staged recommendation for whether (and
  when) to split the client, server, and interpreter/deploy layers into
  separate repositories.

### ARCH-0001 — phased repo split

The architecture for one repository with multiple distributions, now
implemented. These documents are the design of record for the split; the
`spikeforge` rename, the `capsize-games` organization move, and the
`spikeforge-targets`, `spikeforge-hub`, and dashboard extractions have shipped.
The `spikeforge-server` extraction did not fire (T4 no-go).

- [ADR: repository topology](arch-0001-adr-repo-topology) — the
  accepted Option 0 decision, the comparison against Options 1–3, and the named
  extraction triggers.
- [Target topology](arch-0001-target-topology) — the distribution
  names, import roots, GitHub repository names, and dependency direction.
- [Core boundary](arch-0001-core-boundary) — the forbidden-import list
  and the CI checks that enforce a headless core install.
- [Protocol contract](arch-0001-protocol-contract) — the JSON Schema
  source of truth, the `protocol_version` field and compatibility policy, and TS
  type generation/validation.
- [Packaging and versioning](arch-0001-packaging-versioning) — the
  extras-to-package mapping, console-script ownership, pinning, and release
  automation.
- [Migration plan](arch-0001-migration-plan) — the reversible Phases
  1–4, test/fixture relocation, and the no-back-compat-alias policy.
- [Risk register](arch-0001-risk-register) — every split cost with a
  mitigation and an owner.
- [Decision metrics](arch-0001-decision-metrics) — the numeric
  thresholds that gate the next extraction.

## Focused workstream designs

- [Interpreter spine](interpreter-spine-plan) — the `TopologySpec`
  single source of truth and the NIR translation.
- [Model hub](model-hub-plan) — curated catalog, downloads, and
  import/inspect (WS-A).
- [Model-hub expansion](hub-expansion-plan) — taking the catalog from
  static-image reference checkpoints to event vision and audio, the dataset
  provenance the schema does not yet record, and the missing event train/test
  split that blocks both.
- [Backend execution](backend-execution-plan) — substitution
  execution and real backends (WS-B).
- [Sequence primitives](sequence-primitives-plan) — sequence/
  attention stage kinds and per-stage neurons (WS-C).
- [Event runtime](event-runtime-plan) — sparse execution and energy
  accounting (WS-D).
- [Operations](operations-plan) — persisted metrics, external
  tracking sinks, determinism, and this docs site (WS-E).
- [Interop fold-ins](interop-foldins-plan) — ONNX, `nirtorch`,
  quantization, and geometry (WS-F).
- [Hub accounts, quotas, and community uploads](hub-accounts-plan) —
  the hosted architecture for signing up at spikeforge.net, signing in from the
  desktop app, bounded per-account storage, and publishing or downloading a
  community model without touching the curated catalog.
- [C package contract](c-package-contract) — the plain-JSON artifact
  a bundle exports for torch-free targets: the graph shape, the quantized
  weight envelope, degenerate grids, and the readout tolerances.
- [NIR C-runtime export profile](nir-c-runtime-profile) — the
  node-kind set the C loader implements and the spikeforge-side validator
  gating exports against it.
- [NIR-unmappable stage decisions](nir-unmappable-decisions) —
  the per-kind verdict for every stage with no NIR rendering.

## Production use cases (PC-0)

The chip-less production-use-case program (issue #12). The shared toolkit every
use case consumes is the
[hardware-free production toolkit](production-toolkit-plan); the umbrella
and ticket seeds are [production use cases](production-use-cases). Each
use case has a full specification mirroring UC-1 (problem, reference architecture,
offline/online design, phases P0–P6 with MVP = P0–P4, dependencies, out of scope,
and a ready-to-file GitHub issue payload).

| # | Use case | Spec | Status |
|---|---|---|---|
| 1 | Streaming time-series classification / anomaly detection | [UC-1](use-case-streaming-timeseries) | implemented (spikeforge 0.3.0) |
| 2 | Always-on audio / keyword spotting / wake-word | [UC-2](use-case-audio-keyword-spotting) | scoped |
| 3 | Event-camera (DVS) vision | [UC-3](use-case-event-camera-vision) | scoped |
| 4 | Ultra-low-latency sensor-stream inference | [UC-4](use-case-low-latency-sensor-stream) | scoped |
| 5 | Anomaly / intrusion detection (IoT, network, grid) | [UC-5](use-case-intrusion-anomaly-detection) | scoped |
| 6 | Bio-signal & medical monitoring | [UC-6](use-case-biosignal-medical-monitoring) | scoped |
| 7 | RL for control & robotics | [UC-7](use-case-rl-control-robotics) | scoped |
| 8 | Efficient sequence models / spiking transformers | [UC-8](use-case-spiking-transformers) | scoped |
| 9 | Edge/mobile inference under power budgets | [UC-9](use-case-edge-power-budgets) | scoped |
| 10 | Computational neuroscience / neuromorphic R&D | [UC-10](use-case-computational-neuroscience) | scoped |

Recommended implementation order: UC-1 → UC-2/UC-5 → UC-3/UC-4 → UC-6/UC-7 →
UC-8/UC-9/UC-10.

## Memory-system research (issues #22-#26)

A research track, distinct from PC-0: one-shot, non-forgetting spiking
memory, not a scoped production feature.

- [Memory-system research](memory-system-research) — the
  held-out-digit POC (#22, shipped) and the camera-fed room memory
  pipeline design (#23, design only).

## Guides

- [Cookbook](Cookbook) — practical, runnable recipes for every shipped
  capability, organised by goal.
- [Examples](Examples) — small, runnable, offline-safe scripts,
  one per core journey, with the real output each one prints.
- [Open-source checklist](https://github.com/Capsize-Games/spikeforge/blob/main/OPEN_SOURCE_CHECKLIST.md) — the pre-release
  readiness checklist (licensing, community, CI, packaging, docs).

## Reference

- [Project rules](https://github.com/Capsize-Games/spikeforge/blob/main/rules.md) — the style and architecture contract.
- [Integration plan](integration-plan-historical) — the original
  integration notes (historical — superseded, kept for rationale).

## Building these docs

```bash
scripts/build_docs.sh          # build into build/docs
scripts/build_docs.sh --check  # fail on broken documentation links
```
