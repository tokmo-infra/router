//! Read-only comparison for one Router with multiple independent P queues.
//! Only completed, measured text prefills enter these separate per-P tables.

use super::{elastic::bucket, tokens, Estimate, Page, RequestHeaders, LABEL, PAGE};
use lru::LruCache;
use parking_lot::Mutex;
use serde_json::Value;
use std::{num::NonZeroUsize, sync::Arc, time::Duration};
use tokio::{sync::mpsc, time::Instant};

const TTL: Duration = Duration::from_secs(30);
const MAX_PAGES: usize = 1024;
type Table = Mutex<LruCache<Page, (Instant, f64)>>;

#[derive(Debug)]
pub(super) struct Shadow {
    index: usize,
    tables: Arc<[Table]>,
    tx: mpsc::Sender<Publication>,
    cooldown: Mutex<Option<Instant>>,
}

struct Publication {
    index: usize,
    at: Instant,
    density: f64,
    pages: Vec<Page>,
}

pub(super) struct Comparison {
    base: usize,
    candidate: usize,
    source: &'static str,
    extra: f64,
    trusted: bool,
}

impl Comparison {
    pub(super) fn is_local(&self) -> bool {
        self.source == "local"
    }

    pub(super) fn correction(&self, e: &Estimate) -> Option<(usize, f64)> {
        if !self.trusted || self.candidate >= self.base {
            return None;
        }
        // Remote read latency is unmeasured. Discount only half the predicted
        // savings until actual P feedback replaces the reservation.
        let compute = super::prefill_work(self.candidate as f64, e.cached + self.extra);
        if compute >= e.work {
            return None;
        }
        Some((bucket(self.candidate), (e.work + compute) * 0.5))
    }
}

fn event(kind: &'static str) {
    metrics::counter!("vllm_router_unc_shadow_events_total","event"=>kind).increment(1);
}

// The existing cumulative hashes start with both tenant headers, model and
// cache_salt. Require these identifiers to fit completely in the first page,
// even with JSON escaping. Ignore multimodal or out-of-band prompt inputs.
fn eligible(r: &Value, headers: Option<&RequestHeaders>) -> bool {
    let Some(model) = r["model"].as_str() else {
        return false;
    };
    let Some(salt) = r["cache_salt"].as_str() else {
        return false;
    };
    let tenant_bytes: usize = ["x-tenant-id", "x-tokmo-tenant"]
        .iter()
        .filter_map(|&name| headers?.get(name))
        .map(String::len)
        .sum();
    if model.is_empty() || salt.is_empty() || tenant_bytes + model.len() + salt.len() > 640 {
        return false;
    }
    let text = |v: &Value| {
        v.is_null()
            || v.is_string()
            || v.as_array().is_some_and(|parts| {
                parts
                    .iter()
                    .all(|p| p["type"] == "text" && p["text"].is_string())
            })
    };
    [
        "input",
        "prompt",
        "multi_modal_data",
        "prompt_embeds",
        "mm_processor_kwargs",
        "truncate_prompt_tokens",
    ]
    .iter()
    .all(|&k| r[k].is_null())
        && text(&r["system"])
        && text(&r["instructions"])
        && r["messages"].as_array().is_some_and(|messages| {
            !messages.is_empty()
                && messages
                    .iter()
                    .all(|m| m["role"].is_string() && text(&m["content"]) && m["audio"].is_null())
        })
}

impl Shadow {
    pub(super) fn group(n: usize) -> Vec<Self> {
        let tables: Arc<[Table]> = (0..n)
            .map(|_| Mutex::new(LruCache::new(NonZeroUsize::new(65536).unwrap())))
            .collect();
        let (tx, mut rx) = mpsc::channel::<Publication>(64);
        let writer = tables.clone();
        tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                if msg.at.elapsed() >= TTL {
                    event("expired");
                    continue;
                }
                let mut cache = writer[msg.index].lock();
                for page in msg.pages {
                    if cache.peek(&page).is_none_or(|&(at, _)| at < msg.at) {
                        cache.put(page, (msg.at, msg.density));
                    }
                }
                drop(cache);
                event("published");
            }
        });
        (0..n)
            .map(|index| Self {
                index,
                tables: tables.clone(),
                tx: tx.clone(),
                cooldown: Mutex::new(None),
            })
            .collect()
    }

    // Find a continuous extension from a single other P. Do not stitch gaps
    // between different workers or count a local page twice.
    fn lookup(&self, e: &Estimate, since: Instant) -> Option<(usize, f64, Duration)> {
        let mut best = None;
        for (index, table) in self.tables.iter().enumerate() {
            if index == self.index {
                continue;
            }
            let Some(cache) = table.try_lock() else {
                event("busy");
                continue;
            };
            for (i, page) in e.pages.iter().enumerate().skip(e.local_bytes / PAGE) {
                let Some(&(at, density)) = cache.peek(page) else {
                    break;
                };
                let Some(age) = since.checked_duration_since(at) else {
                    break;
                };
                if age >= TTL {
                    event("expired");
                    break;
                }
                let bytes = (i + 1) * PAGE;
                if best
                    .is_none_or(|(old, _, old_age)| bytes > old || (bytes == old && age < old_age))
                {
                    best = Some((bytes, density, age));
                }
            }
        }
        best
    }

    pub(super) fn observe(
        &self,
        e: &Estimate,
        r: &Value,
        headers: Option<&RequestHeaders>,
        since: Instant,
        admitted: bool,
    ) -> Option<Comparison> {
        let start = Instant::now();
        if e.pages.len() > MAX_PAGES || !eligible(r, headers) {
            event("skipped");
            return None;
        }
        let mut result = Comparison {
            base: e.unc,
            candidate: e.unc,
            extra: 0.,
            trusted: false,
            source: if e.local_bytes > 0 { "local" } else { "cold" },
        };
        if e.pages.len() * PAGE > e.local_bytes {
            if let Some((bytes, density, age)) = self.lookup(e, since) {
                let suffix = &e.text[e.text.floor_char_boundary(bytes)..];
                // Leave up to one incomplete 512-token KV unit uncached.
                result.candidate = (tokens(suffix) + 511).min(e.unc);
                result.source = "peer";
                // Transfer volume is separate from uncached compute. We cannot
                // infer actual KV residency or transfer latency from P usage.
                let extra = (bytes - e.local_bytes) as f64 * density;
                result.extra = extra;
                result.trusted = age < Duration::from_secs(15)
                    && extra >= 2048.
                    && self.cooldown.lock().is_none_or(|until| since >= until);
                metrics::histogram!("vllm_router_unc_shadow_remote_tokens").record(extra);
                metrics::histogram!("vllm_router_unc_shadow_age_seconds").record(age.as_secs_f64());
            }
        }
        metrics::counter!("vllm_router_unc_shadow_predictions_total",
            "bucket"=>LABEL[e.k], "candidate"=>LABEL[bucket(result.candidate)],
            "source"=>result.source, "decision"=>if admitted { "admit" } else { "reject" })
        .increment(1);
        metrics::histogram!("vllm_router_unc_shadow_seconds").record(start.elapsed().as_secs_f64());
        Some(result)
    }

    pub(super) fn complete(&self, c: Comparison, actual: usize, pages: Vec<Page>, density: f64) {
        if c.source == "peer"
            && bucket(c.candidate) <= 1
            && bucket(c.base) > 1
            && bucket(actual) > 1
        {
            *self.cooldown.lock() = Some(Instant::now() + TTL);
            event("false_short");
        }
        metrics::counter!("vllm_router_unc_shadow_completed_total",
            "bucket"=>LABEL[bucket(c.base)], "candidate"=>LABEL[bucket(c.candidate)],
            "actual"=>LABEL[bucket(actual)], "source"=>c.source)
        .increment(1);
        for (name, q) in [("base", c.base), ("candidate", c.candidate)] {
            metrics::counter!("vllm_router_unc_shadow_absolute_error_tokens_total",
                "estimate"=>name, "source"=>c.source)
            .increment(actual.abs_diff(q) as u64);
        }
        if !pages.is_empty()
            && self
                .tx
                .try_send(Publication {
                    index: self.index,
                    at: Instant::now(),
                    density,
                    pages,
                })
                .is_err()
        {
            event("queue_drop");
        }
    }
}

#[cfg(test)]
mod tests;
