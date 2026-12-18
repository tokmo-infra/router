# One Router for multiple elastic prefills

The direct Mooncake path supports a single Router process with several P workers and either a shared D or separate D workers. The existing single-P mode still uses `VLLM_ROUTER_PD_ELASTIC_STATE`. Multi-P mode and cross-P estimation are separately opt-in.

## Configuration

Pass one `--prefill URL BOOTSTRAP_PORT` per P and one `--decode URL`. Keep the normal service authentication, request limits, health checks and PD settings. An example of the topology arguments alone follows.

```sh
--vllm-pd-disaggregation --kv-connector mooncake \
--prefill http://p1:22580 32600 --prefill http://p2:21580 31600 \
--prefill http://p3:21580 31600 --decode http://d1:22581 \
--prefill-policy round_robin --decode-policy round_robin
```

Set these environment variables in the same Router container.

```sh
VLLM_ROUTER_PD_ELASTIC_STATES='{"http://p1:22580":"/feedback/p1/state.json","http://p2:21580":"/feedback/p2/state.json","http://p3:21580":"/feedback/p3/state.json"}'
VLLM_ROUTER_PD_UNC_SHADOW=1
```

- Use the exact static prefill URLs without a trailing slash. Each must have its own absolute state path. Mount each feedback **directory** read-only so atomic file replacement remains visible. The existing per-P feedback reader falls back to local reservations when feedback is missing or older than two seconds.
- Unset the singular state variable, the legacy UNC queue flag and token balancing. To turn off the comparison only, remove `VLLM_ROUTER_PD_UNC_SHADOW` and restart the Router. These settings are read at startup.
- All P workers must share the model, tokenizer, templates and KV store generation. Restart the Router on generation changes. The startup bootstrap check for all configured P workers still applies.

## Paired 2P2D

For independent P/D pairs, configure the P and D lists in matching order. The Router binds these by URL at startup. Registry order may subsequently change. Both members of a pair must be available before it can be selected. A failed D excludes its P. A mismatched number of configured workers prevents startup.

```sh
VLLM_ROUTER_PD_ELASTIC_STATES='{"http://p1:22580":"/feedback/p1/state.json","http://p2:21580":"/feedback/p2/state.json"}'
VLLM_ROUTER_PD_ELASTIC_PAIR_BY_ORDER=1
VLLM_ROUTER_API_KEY_FILE=/run/secrets/router
```

```sh
--vllm-pd-disaggregation --kv-connector mooncake \
--prefill http://p1:22580 32600 --prefill http://p2:21580 31600 \
--decode http://d1:22581 --decode http://d2:21581 \
--prefill-policy round_robin --decode-policy round_robin
```

The read-only credential file replaces `--api-key` for worker authorization. Inbound authentication settings are independent. To return to shared-D operation, unset the pair flag and configure the shared D. Role and bootstrap changes require restarting the Router with a matching list and state map.

## Scheduling and observation

Multi-P admission rotates through available configured URLs in command-line order per **request**. Each P owns its own 300-second local prefix history, live feedback and reservations. The selected P can reject a request at the existing 60-second threshold even if another P is idle. The Router does not retry that rejection on other P workers. An empty available set returns 503. A single process shares the D reservation accounting and is also a single point of failure.

The comparison runs only after the selected P's admission decision. It cannot select a worker, change the work reservation, bypass a rejection, affect KV handoff or alter measured token accounting. It preserves the current local estimator. A bounded background queue accepts only completed prefills with valid measured usage. It carries page digests, P index, completion time and density. No raw request data or KV leaves the process through this feature.

For namespaced text chat, the longest continuous extension from one other P within 30 seconds is a candidate. Cumulative SHA-256 digests reuse the original 4 KiB pages, including both tenant headers, model, cache salt and ordered request fields. Missing namespace, multimodal content and prompts over 1,024 full pages are skipped. Each worker has up to 65,536 shadow entries. Contention skips the affected table. Queue overflow drops the observation. Only a longer prefix triggers a second bounded suffix token sample. Estimated additional read volume is separate from compute. An observation cannot prove that remote KV was stored or retained.

## Guarded correction

Set `VLLM_ROUTER_PD_UNC_PEER_CORRECTION=1` instead of `VLLM_ROUTER_PD_UNC_SHADOW=1` to apply the estimate after admission. With both unset, the multi-P scheduler uses only local history. Both modes keep comparison metrics.

For the K31 512-token match unit, add 511 tokens of headroom to the sampled suffix and cap it at the local UNC estimate. A live correction requires an extension of at least 2,048 estimated tokens, a hint younger than 15 seconds, and lower estimated compute. The Router revises only the reservation with this request's ID, keeping half of the estimated savings in reserve for unmeasured read cost and uncertainty. The selected worker and the current 60-second rejection check have already been decided. The revised bucket and work may change **later** requests' predicted wait. Actual P feedback still supersedes estimates.

If an L/XL request would be promoted to S/M and P reports L/XL, corrections for that target P pause for 30 seconds. The affected request can still be underestimated. Keep tracking false promotions and long-tail latency. Each change in mode requires a Router restart.

## Monitoring

Use the same time window and the same measured requests for both estimates.

- `vllm_router_unc_corrected_total` counts applied work corrections by original and corrected bucket, including same-bucket adjustments. `vllm_router_unc_completed_total` compares the applied bucket with P usage.
- `vllm_router_unc_shadow_predictions_total` counts eligible predictions by live bucket, candidate, source and actual admission decision. Rejections have no ground truth.
- `vllm_router_unc_shadow_completed_total` adds the actual P bucket to the pair of predictions. A peer correction is a live L/XL and candidate S/M with actual S/M. The risky reverse case has actual L/XL. Use exact bucket comparisons as a separate accuracy metric.
- `vllm_router_unc_shadow_absolute_error_tokens_total` gives summed absolute UNC error for each estimate. Divide the increase by the count of completed comparisons for the same source.
- `vllm_router_unc_shadow_seconds`, `vllm_router_unc_shadow_age_seconds` and `vllm_router_unc_shadow_remote_tokens` report observation overhead, hint age and estimated extra read volume. Read volume does not measure transfer delay.
- `vllm_router_unc_shadow_events_total` records published, skipped, expired, busy false-short and queue-drop events. Compare coverage with `vllm_router_unc_completed_total`.

```promql
sum by (bucket, candidate, actual) (
  increase(vllm_router_unc_shadow_completed_total{source="peer"}[15m])
)
```

Run `cargo test --locked --lib routers::http::` for queue isolation, cancellation, feedback, worker availability and measured usage tests.

For a full loopback smoke test, build the binary with `cargo build --locked --bin vllm-router` and run `python3 tests/elastic_pd_regression.py`. The test compares both topologies with correction disabled, with shadow enabled and with correction enabled. It checks the actual P and D destinations, bootstrap identity, measured cache transfer and 429 response.

## Optional K31 local tail estimate

`VLLM_ROUTER_PD_UNC_LOCAL_TAIL` is read once at startup. It defaults to
`off`. Set `observe` with multi-P shadow or peer correction to record a
candidate without changing scheduling. Set `apply` only with multi-P peer
correction to revise the local reservation after the existing admission
check. Removing this option restores the original behavior. No model,
worker, cache service, or gateway changes are required.

Only namespaced text chat for `kimi-k3.1-pro` with measured, consistent
prefill usage can populate this history. In addition to existing full
4 KiB cumulative hashes, each P retains at most 4,096 entries containing
the last full page key, hash and byte length of the partial page, the
prompt token count modulo 512 and a timestamp. No plaintext or token IDs
are stored. Lookup must match both the full-page chain and the remaining
bytes up to the previous message boundary. The new request must repeat
or append to that exact prefix. An estimate with a peer extension never
receives a second discount.

The estimate reuses the existing suffix token density. For a verified
prefix extension, scale the old UNC by the ratio of novel bytes to the
original estimated suffix, round up, and add the previous partial
512-token block and 64 tokens of margin. This is a heuristic for the K31
512-token prefill match unit. Byte equality cannot guarantee KV residency.
Do not enable this mode on a different block size without recalibration.

- Keep the original estimate on contention, missing evidence, expired
  history or an unchanged bucket. S/M history lasts at most 90 seconds.
- L can move to a short bucket only within 15 seconds of the measured
  prefill and only at or below 8,064 estimated tokens. XL stays unchanged.
- Preserve half of the estimated compute savings in the reservation.
  An applied L-to-short change measured as L or XL pauses local changes
  on that P for 30 seconds. A rejected request never gets a reservation.
- `vllm_router_unc_local_tail_total` compares `base`, `candidate`, `applied`
  and `actual` on measured requests with a lower token candidate. Check
  the full cohort separately with `vllm_router_unc_completed_total`.
  `vllm_router_unc_local_tail_applied_total` counts revised reservations
  and `vllm_router_unc_local_tail_false_short_total` counts harmful applied
  promotions. Compare counter deltas over the same process lifetime.

Run the HTTP unit tests and the loopback regression described above.
Before promotion, check actual false-short rates, delayed responses,
throughput, CPU and admission errors against a matched baseline.
