# Kimi cache write headers

The Mooncake PD route returns `Msh-Usage-Cache-Write-Tokens-5m` and
`Msh-Usage-Cache-Write-Tokens-1h` for successful K31 requests when the completed
prefill provides verified tier counters. This applies to Chat Completions,
Responses and Messages, with both JSON and SSE replies.

The engine's shared cache leases select and renew the original TTL; the Router
does not derive a tier from the current request. It verifies that the two tier
counts add up to the measured prefill cache write count, carries them to Decode,
and places them in response headers before consuming the Decode body. Streaming
does not wait for the final usage event, including when Chat usage is disabled.
Decode's local physical writes cannot override the prefill's public counters.

For an older engine without tier metadata, a measured zero determines both
headers as zero. Positive writes without tier metadata remain unreported in
these headers. Error responses do not acquire success usage headers. No token
counts are inferred from prompt length, request TTL, or retained response history.

See the [official cache guide](https://platform.kimi.com/docs/guide/context-caching).
Runtime TTL enforcement requires the matching vLLM cache lease implementation.

Validation: `cargo test --lib pd_usage` and
`VLLM_ROUTER_BINARY=target/debug/vllm-router python -m unittest discover -s tests -p mooncake_dialogue_test.py`.
The HTTP regression holds the first Decode body bytes until the client observes
the headers, covering all three APIs and zero/5m/1h counts.
