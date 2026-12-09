# Mooncake handoff metadata lock convoy

At high PD concurrency, the router could receive a complete P response and
then spend about 64 seconds waiting to prepare the D transfer metadata.
`build_decode_kv_transfer_params` had one suspension point: acquiring the
shared async mutex in `get_mooncake_info`. All P instances used that mutex,
including requests looking up different engine IDs.

The original fix removed that shared async mutex. Configured bootstrap addresses
remain immutable; handoffs do not hold a lock across network I/O.

## Prefill restart recovery

An engine ID cannot be cached for the lifetime of the Router. On 2026-12-09,
P59 restarted after a `sample_tokens` RPC timeout. D continued using the old
engine ID and connecting to old ZMQ ports, while the restarted producer retained
its KV for 600 seconds waiting for a pull. Store reads and writes still worked.

Both handoff paths now resolve the selected P's current engine ID after its
prefill response. Each query is independent, uses the pooled HTTP client, and
has a two-second deadline. A missing rank, empty ID, invalid response or failed
query fails before dispatch to D; it never falls back to the startup identity
or another DP rank. Dynamically registered workers use their registered bootstrap
port. Startup addresses remain available for already accepted requests draining
a removed worker. Cache accounting and token-ID validation are unchanged.

This adds one small bootstrap HTTP request per Mooncake handoff. A 12-query
production-network observation measured 1.8–7.3 ms including fresh Python HTTP
connections; this is not a peak-load latency qualification. The change fixes
stale handoffs after a restart, not the original engine RPC timeout.

## Runtime evidence

A passive capture matched 343 complete P/D requests. A complete P response was
acknowledged by TCP after 1.2 ms on average, followed by a mean 64.64-second gap
before D HTTP dispatch. This rules out missing P response tail packets as the
source of that gap.

A separate 110-second userspace function probe recorded repeated polls of the
same metadata future about 64.2 seconds apart. The mutex acquisition was the
only `await` in that function. This identifies metadata lock queueing directly;
a CPU profile alone would not expose the time spent waiting.

## Regression check

Build the release binary and run the CPU-only protocol regression:

```sh
cargo build --locked --release --bin vllm-router
python3 tests/mooncake_handoff_regression.py \
  --binary target/release/vllm-router \
  --output /tmp/mooncake-handoff-result.json \
  --requests 256 --concurrency 128
```

The script starts fake P2/D8 servers on loopback. Each request carries 262,144
input characters and reuses 131,072 prompt token IDs. It checks both P engine
ranks, forwarding of measured cached-token usage, length-cap isolation to P,
and rejection of invalid prompt IDs before D dispatch. Halfway through it changes
both P engine identities without restarting the Router or changing HTTP URLs.
It also rejects HTTP errors, missing ranks, empty IDs, malformed JSON, and a slow
bootstrap before D dispatch. It uses no model or GPU.

The isolated regression passed for the fixed binary. The existing NIXL token-ID
handoff contract also passed. This workload checks protocol compatibility; it
does not reproduce the long-running production lock queue or establish an
end-to-end production TTFT improvement. Recheck P-to-D dispatch timing after
rolling out the fixed router.
