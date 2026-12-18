//! Bounded local refinement for append-only text chat. An observed prompt
//! is evidence about the length of a prefix, never proof of a retained KV.
use super::{elastic::bucket, prefill_work, Estimate, Page, PAGE};
use lru::LruCache;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::{num::NonZeroUsize, time::Duration};
use tokio::time::Instant;

// S and M use the same admission group. Changing a long reservation to
// short requires a much more recent exact prefix and an extra margin.
const AGE: Duration = Duration::from_secs(90);
const CROSS_AGE: Duration = Duration::from_secs(15);
const SHORT_LIMIT: usize = 8192 - 128;
const UNIT: usize = 512;
const GUARD: usize = 64;
const END: &[u8] = b"],null,null]";

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Mode {
    Observe,
    Apply,
}

impl Mode {
    pub(super) fn parse(
        value: Option<&std::ffi::OsStr>,
        shadow: bool,
        correct: bool,
    ) -> Result<Option<Self>, String> {
        let Some(value) = value else { return Ok(None) };
        match value.to_str() {
            Some("off") => Ok(None),
            Some("observe") if shadow || correct => Ok(Some(Self::Observe)),
            Some("apply") if correct => Ok(Some(Self::Apply)),
            _ => Err("VLLM_ROUTER_PD_UNC_LOCAL_TAIL expects off, observe (multi-P shadow or correction), or apply (multi-P correction only)".into()),
        }
    }
}

#[derive(Debug)]
pub(super) struct Tracker {
    mode: Mode,
    cooldown: Mutex<Option<Instant>>,
    recent: Mutex<LruCache<Page, Entry>>,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    at: Instant,
    residue: usize,
    tail_len: usize,
    digest: Page,
}

/// Only fixed-size data crosses the prefill await point.
pub(super) struct Observation {
    page: Page,
    digest: Page,
    tail_len: usize,
    candidate: Option<usize>,
    original: usize,
}

impl Tracker {
    pub(super) fn new(mode: Mode) -> Self {
        Self {
            mode,
            cooldown: Mutex::new(None),
            recent: Mutex::new(LruCache::new(NonZeroUsize::new(4096).unwrap())),
        }
    }

    pub(super) fn correction(&self, obs: &Observation, e: &Estimate) -> Option<(usize, f64)> {
        let q = obs.candidate?;
        let k = bucket(q);
        // Never convert an XL, change a peer estimate, or make a new
        // priority claim within 128 tokens of the short/long boundary.
        if self.mode != Mode::Apply || k >= e.k || e.k > 2 || (e.k == 2 && q > SHORT_LIMIT) {
            return None;
        }
        if self
            .cooldown
            .try_lock()?
            .is_some_and(|until| Instant::now() < until)
        {
            return None;
        }
        let work = prefill_work(q as f64, e.cached + (e.unc - q) as f64);
        (work < e.work).then_some((k, (e.work + work) * 0.5))
    }

    // estimate() serializes [..., messages, input, prompt]. The caller must
    // have checked shadow eligibility (nonempty text chat, no input/prompt).
    // Stop just before the closing bracket of the message array.
    pub(super) fn prepare(&self, e: &Estimate, local: bool) -> Option<Observation> {
        let prefix = e.text.as_bytes().strip_suffix(END)?;
        let offset = prefix.len() / PAGE * PAGE;
        let page = *e.pages.get((offset / PAGE).checked_sub(1)?)?;
        let tail = &prefix[offset..];
        let digest = Sha256::digest(tail).into();
        let candidate = if local && e.local_bytes > 0 && e.local_bytes <= offset {
            let key = e.pages.get(e.local_bytes / PAGE - 1)?;
            let previous = self
                .recent
                .try_lock()
                .and_then(|cache| cache.peek(key).copied());
            previous.and_then(|entry| {
                entry.refine(e, prefix, (offset == e.local_bytes).then_some(digest))
            })
        } else {
            None
        };
        Some(Observation {
            page,
            digest,
            tail_len: tail.len(),
            candidate,
            original: e.unc,
        })
    }

    pub(super) fn complete(&self, obs: Observation, prompt: usize, unc: usize, applied: usize) {
        if let Some(q) = obs.candidate {
            // Count every candidate below, but pause only for a real change.
            // A suppressed candidate must not prolong an existing cooldown.
            if bucket(obs.original) == 2 && applied < 2 && bucket(unc) > 1 {
                *self.cooldown.lock() = Some(Instant::now() + Duration::from_secs(30));
                metrics::counter!("vllm_router_unc_local_tail_false_short_total").increment(1);
            }
            metrics::counter!("vllm_router_unc_local_tail_total",
                "base"=>super::LABEL[bucket(obs.original)],"candidate"=>super::LABEL[bucket(q)],
                "actual"=>super::LABEL[bucket(unc)],"applied"=>super::LABEL[applied])
            .increment(1);
        }
        if let Some(mut recent) = self.recent.try_lock() {
            recent.put(
                obs.page,
                Entry {
                    at: Instant::now(),
                    residue: prompt % UNIT,
                    tail_len: obs.tail_len,
                    digest: obs.digest,
                },
            );
        }
    }
}

impl Entry {
    fn refine(&self, e: &Estimate, prefix: &[u8], current: Option<Page>) -> Option<usize> {
        let max_age = if e.k >= 2 { CROSS_AGE } else { AGE };
        if self.at.elapsed() >= max_age || self.tail_len == 0 {
            return None;
        }
        let rest = prefix.get(e.local_bytes..)?;
        let old = rest.get(..self.tail_len)?;
        let next = rest.get(self.tail_len..)?;
        if !next.is_empty() && !next.starts_with(b",{") {
            return None;
        }
        let digest = current
            .filter(|_| next.is_empty())
            .unwrap_or_else(|| Sha256::digest(old).into());
        if self.digest != digest {
            return None;
        }

        // Reuse the existing bounded tokenizer sample. The original suffix
        // may start a few bytes before the 4 KiB boundary for UTF-8.
        let bytes = e.text.len() - e.text.floor_char_boundary(e.local_bytes);
        let novel = next.len() + END.len();
        let q = e.unc.checked_mul(novel)?.div_ceil(bytes) + self.residue + GUARD;
        (q < e.unc).then_some(q)
    }
}

#[cfg(test)]
mod tests;
