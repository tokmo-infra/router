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
| Stop-list cardinality | Model-specific limits belong to Shim. The backend Router no longer imposes a universal four-stop limit, which rejected Kimi's valid fifth stop; empty stop strings remain invalid. |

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

## 2026-12-05：迁入线上 Prefill abort 补丁

迁入生产 `xinhao-vllm-router` 的 `3e398203e78601531cd609c2b793af30feedb22f`：
Prefill 可能返回 HTTP 200，但正文已报告 abort/error/failed/cancelled/canceled。
此时 KV 已可能被释放，Router 的静态地址和服务发现两条顺序交接路径都必须停止派发 Decode，
返回 503 / `prefill_aborted`。PD 调度与 KV 就绪检查属于共享 Router；Shim 只投影公开协议错误，
不复制检查，不自动重放已输出的请求。成功的 length/stop/tool_calls 交接继续保留。

本地两项 Rust 单测通过；10 项 HTTP 回归包含三协议 × 流式/非流式 × 七种故障的 42 次
拒绝及逐次恢复，故障时仅有 P 调用，恢复时恰有 P→D。该 HTTP 证据覆盖静态地址模式；
服务发现分支已迁入同一检查，但不把代码覆盖等同于其独立运行验收。
真实 Rust Shim 联调 51 项通过，含新增 18 项 abort/状态失败/error 正文的拒绝及恢复。
Shim 对 Chat/Responses 返回 503 / `service_unavailable`，Messages 返回 503 / `api_error`。
仅本机模拟 P/D，无线上部署变更，也不声称已完成真实 GPU 故障恢复验收。
