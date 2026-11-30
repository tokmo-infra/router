# Kimi K3.1 Chat API compatibility

The customer's dynamic-tool request was rejected before generation: the Router
required system content and discarded message-level tools; the backend also
validated `tool_choice=required` against only top-level tools. Counting zero tool
calls on that HTTP 400 does not measure model tool-choice compliance.

## Official API audit (2026-11-30)

| Contract | Fix / retained behavior |
| --- | --- |
| [Dynamic tool loading](https://platform.kimi.ai/docs/guide/use-dynamic-tool-loading) | Accept tools-only system messages. Preserve declarations in their original positions. Give the backend parser/grammar the union of global and dynamic tools, while the native tokenizer sees only the original global tools at the beginning. Serialization/revalidation must never hoist dynamic tools. Validate complete definitions and reject conflicting names. |
| [Tool choice](https://platform.kimi.ai/docs/guide/use-tool-choice) | Dynamic tools participate in `auto`, `none` and `required`. A named choice remains invalid with K31's mandatory thinking. Keep the existing non-K31 behavior. |
| [Partial mode](https://platform.kimi.ai/docs/guide/use-partial-mode-feature-of-kimi-api) | Preserve the last assistant's `partial` and `name`. Continue its native open response prefix; encode user text as ordinary text, including strings that resemble control tokens. Return only newly generated text. |
| [Tool calling best practices](https://platform.kimi.ai/docs/guide/kimi-k3-tool-calling-best-practice) | Retain reasoning history and dynamic declarations on subsequent turns. Keep tool-result ID validation/reordering; reject missing results as well as duplicate/unknown IDs. |
| [Response format](https://platform.kimi.ai/docs/guide/response_format) | Keep existing JSON schema enforcement. Preserve `function.strict` and future message/function extensions through the Router. |
| [Model parameters](https://platform.kimi.ai/docs/api/models-overview.md) | Retain K31 effort `low/high/max`, default `max`, mandatory thinking, fixed sampling parameters and the existing context/output limits. |
| [Chat API](https://platform.kimi.ai/docs/api/chat) | Keep existing SSE usage opt-in behavior. As a client compatibility extension, ignore `stream_options` on K31 non-streaming requests. Other models retain their existing validation. |

Dynamic tools and partial mode use the HTTP Kimi backend. The generic gRPC
preprocessor returns an explicit unsupported error rather than silently dropping
either feature. No changes are made to the GPU kernels, PD KV transfer, capacity
eviction, media preprocessing, Responses/Messages bridges or cache accounting.
Provider-hosted search, file storage, billing and time-based cache guarantees are
not implemented by this inference service; the existing capacity-based cache
semantics remain in force.

Partial mode currently supports text continuation. Combining it with JSON/schema
constraints returns an explicit 400 because the current engine cannot initialize
a constrained decoder from a consumed prefix. When retaining tool declarations
in a partial request, set `tool_choice: "none"`. These combinations must not
silently return a fresh JSON object or classify the continuation as reasoning.
This is a documented remaining difference from the provider's full API.

## Backend patch

`backend.patch` is an exact incremental patch against the K31 R7 production
runtime. `backend-manifest.json` records the before/after hashes of every changed
file. `apply_backend.py` stages, compiles and verifies all files before installing;
unknown or mixed baselines are refused. An already-patched runtime is a no-op.

```sh
python3 apply_backend.py --check
python3 apply_backend.py
K31_MODEL_PATH=/model python3 -m unittest discover -s . -v
```

For a source snapshot, pass `--root /path/containing/vllm`. A process restart is
required. Build immutable images from the pinned production images, roll one PD
worker at a time after draining it, and refresh the Router's prefill bootstrap
state after a Prefill restart. Keep rollback images and configuration until the
new revision passes online checks.

Router regression command:

```sh
cargo test --release --locked --lib --test test_extra_args_chat --test test_openai_routing
```

The backend tests use the actual request schema and model tokenizer on CPU.
Online acceptance additionally exercises dynamic required/auto/none, SSE tool
arguments, tool-result continuation, partial completion, JSON output and the
existing production protocol/cache/media checks.
