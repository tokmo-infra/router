# Shim backend migration

`develop/shim-backend-contract` starts from `xinhao-vllm-router` at
`c2b171e`. It is a shared Router branch for all model bindings. The original
branch retains the previous customer-facing compatibility behavior.

The Shim owns public model aliases, parameter defaults and conflicts, loose
Responses input compatibility, public response projection, customer history
and media compatibility. The Router owns worker selection, P/D execution,
KV handoff, actual usage, execution errors and cancellation.

## First migration stage

The following implementations have been removed, without a legacy switch or
a second policy implementation in the new branch:

| Rule | Effective input required from the Shim |
| --- | --- |
| DeepSeek thinking/temperature normalization | Resolved thinking controls and sampling values; Router does not force temperature to 1.0 |
| Messages `output_config.effort=none` compatibility | Native executable controls such as disabled thinking, chosen by the profile |
| Kimi Chat stream usage default | Profile-selected `stream_options`, including explicit false or absence |
| K31/DS media validation and conversion | Canonical media bytes from Shim Worker; no embedded Python/FFmpeg pool or image dependency in the new Router |
| Responses wrapped tools/choices and abbreviated assistant items | Canonical flat function definitions/choices and item discriminators; Shim handles public conflict errors |

The Router forwards effective values across models. Its internal P leg still
disables streaming and reduces the generation budget as required for KV
handoff. The D leg retains the effective generation request. These are
execution controls, not customer parameter policies.

## Remaining migration

Backend-owned Responses history remains in this branch. Media preprocessing
has moved to Shim Worker; the pool and all routing call sites have been removed.
The old media environment variables no longer activate work. Obsolete Python implementations and their standalone tests have also been
removed from `tokmo/*-inline-*`; the original production commit retains them.
Typed Chat media blocks and URL objects preserve extension fields such as uuid
so routing does not change the identity of unchanged history images.
Kimi string media URLs are expanded to canonical URL objects in Shim; the
Router no longer has a model-specific fallback parser for this spelling.
For bindings with Shim-owned history, expand the entire input and send
`store:false` without `previous_response_id`. Old IDs must stay with their
original history owner during migration.

Do not enable both owners for media or history. Once each rule is handed to
the Shim, remove its Router implementation and its obsolete configuration and
tests. Add no replacement compatibility implementation here. Inventory the
remaining public response projections at the same handoff; retain real
P/D measurements and execution-error propagation.

This branch is not a drop-in deployment for the old Shim. Release it only with
the corresponding Shim profile/adapter and joint acceptance cases. Development
and loopback tests do not authorize a rollout or a claim of GPU/KV recovery.

## Local validation

`tests/mooncake_dialogue_test.py` starts only loopback worker fixtures and a
locally built Router. It checks canonical Responses JSON/SSE, three-protocol
parameter forwarding for DeepSeek, Kimi and an arbitrary model, absent and
zero sampling values, explicit stream usage options, P/D cache handoff,
backend validation errors, and existing history/count behavior.

```sh
cargo build --locked --bin vllm-router
VLLM_ROUTER_BINARY="$PWD/target/debug/vllm-router" python3 tests/mooncake_dialogue_test.py
cargo test --locked --lib routers::http::vllm_pd_router::tests
cargo test --locked --lib routers::http::pd_usage::tests
```

The migration passes 9 HTTP tests (including 54 model/protocol/sampling
combinations and 4 explicit usage-option combinations), 26 P/D execution
tests, and 25 measured-usage tests on macOS arm64. The build retains two
pre-existing unused-policy-variable warnings. Python formatting and
`git diff --check` pass. No deployed worker or model weights are involved.

The vLLM Rust dependencies use the original v0.29.0 revision
`98dff2a81d747d1dba01a47f939f48c3526d4206`, with a committed Cargo lockfile.
They no longer require the author's missing sibling checkout. This changes
dependency location, not the vLLM version.
