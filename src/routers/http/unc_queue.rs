//! Opt-in, direct PD only. This schedules whole requests before decode admission.
//! Prefix observations are hints only. They never influence KV or token accounting.
mod elastic;
mod pool;
mod shadow;
mod tail;
use super::token_balance::{prefill_work, Reservation};
use crate::{core::Worker, policies::RequestHeaders};
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use lru::LruCache;
use parking_lot::Mutex;
pub(super) use pool::DirectQueue;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, VecDeque},
    num::NonZeroUsize,
    sync::Arc,
    time::Duration,
};
use tokio::{
    sync::Notify,
    time::{timeout_at, Instant},
};

const LIMIT: Duration = Duration::from_secs(90);
const PAGE: usize = 4096;
const LABEL: [&str; 4] = ["S", "M", "L", "XL"];
const L: usize = 2;
const XL: usize = 3;
// Each P can run two L prefills or one XL. S/M only count against the active limit.
const LARGE_CAPACITY: usize = 2;
const LARGE_SLOTS: [usize; 4] = [0, 0, 1, 2];
type Page = [u8; 32];

pub(super) enum PrefillAdmission {
    Token(Reservation),
    Unc(Permit),
}
impl PrefillAdmission {
    pub(super) fn complete_prefill(self, response: &Value) {
        match self {
            Self::Token(r) => r.complete_prefill(response),
            Self::Unc(p) => p.complete(response),
        }
    }
}

fn bucket(q: usize) -> usize {
    [16384, 65536, 262144].partition_point(|&n| q >= n)
}

// Bounded proxy tokenizer work even for long prompts. Spread samples across
// the novel suffix. Token IDs, request text and tenant IDs are never cached.
fn tokens(text: &str) -> usize {
    let parts = text.len().min(4096).div_ceil(512).max(1);
    let mut total = 0;
    let mut bytes = 0;
    for i in 0..parts {
        let begin = text.ceil_char_boundary(text.len() * i / parts);
        let end = text.floor_char_boundary((begin + 512).min(text.len() * (i + 1) / parts));
        let sample = &text[begin..end];
        bytes += sample.len();
        total += tiktoken_rs::o200k_base_singleton()
            .encode_ordinary(sample)
            .len();
    }
    (total * text.len() / bytes.max(1)).max(1)
}

#[derive(Debug)]
struct Ticket {
    since: Instant,
    wake: Notify,
    work: f64,
}

#[derive(Default, Debug)]
struct Load {
    work: f64,
    active: usize,
    large_slots: usize,
}

#[derive(Debug, Default)]
struct State {
    pending: [VecDeque<Arc<Ticket>>; 4],
    served: [f64; 4],
    virtual_time: f64,
    load: HashMap<String, Load>,
}

impl State {
    fn notify(&self) {
        for head in self.pending.iter().filter_map(|q| q.front()) {
            head.wake.notify_one();
        }
    }

    // Weighted fair service in units of estimated work, not request counts.
    // Idle queues earn no credit. A blocked class cannot stall another.
    fn next(&self, ps: &[Arc<dyn Worker>], now: Instant) -> Option<(usize, usize, f64)> {
        let age = |k: usize| {
            self.pending[k]
                .front()
                .map_or(0., |t| now.duration_since(t.since).as_secs_f64())
        };
        let short = age(0).max(age(1));
        let share = if short >= 1. {
            0.9
        } else if short < 0.5 && age(2).max(age(3)) >= 30. {
            0.7
        } else {
            0.8
        };
        let weights = [
            0.8 * share,
            0.2 * share,
            0.5 * (1. - share),
            0.5 * (1. - share),
        ];
        let finish = |k: usize| {
            self.pending[k]
                .front()
                .map(|head| self.served[k] + head.work / weights[k])
        };
        // Once XL is ahead of L, let one P finish its last L without refilling
        // it. A stable URL keeps the choice independent of S/M load and P order.
        let drain_for_xl = match (finish(L), finish(XL)) {
            (Some(l), Some(xl)) if xl < l => ps
                .iter()
                .filter(|w| w.is_available())
                .map(|w| w.url())
                .filter(|url| {
                    self.load
                        .get(*url)
                        .is_some_and(|load| load.large_slots == 1)
                })
                .min(),
            _ => None,
        };
        (0..4)
            .filter_map(|k| {
                let finish = finish(k)?;
                let (p, _) = ps
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.is_available())
                    .filter_map(|(p, w)| {
                        let empty = Load::default();
                        let load = self.load.get(w.url()).unwrap_or(&empty);
                        (load.active < 32
                            && load.large_slots + LARGE_SLOTS[k] <= LARGE_CAPACITY
                            && !(k == L && drain_for_xl == Some(w.url())))
                        .then_some((p, load.work + 256. * load.active as f64))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))?;
                Some((k, p, finish))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
    }

    fn depth(&self, k: usize) {
        metrics::gauge!("vllm_router_unc_waiting","bucket"=>LABEL[k])
            .set(self.pending[k].len() as f64);
    }
}

#[derive(Debug)]
pub(super) struct UncQueue {
    state: Mutex<State>,
    elastic: Option<elastic::Elastic>,
    shadow: Option<shadow::Shadow>,
    correct: bool,
    tail: Option<tail::Tracker>,
    // Only hashes of cumulative prefixes from completed prefills, shared across P.
    pages: Mutex<LruCache<Page, (Instant, f64)>>,
    limit: Duration,
}

struct Waiting<'a> {
    queue: &'a UncQueue,
    ticket: Arc<Ticket>,
    k: usize,
    queued: bool,
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        if self.queued {
            let mut state = self.queue.state.lock();
            state.pending[self.k].retain(|t| !Arc::ptr_eq(t, &self.ticket));
            state.depth(self.k);
            state.notify();
        }
    }
}

struct Estimate {
    k: usize,
    work: f64,
    pages: Vec<Page>,
    cached: f64,
    local_bytes: usize,
    unc: usize,
    text: String,
}

pub(super) struct Permit {
    owner: Arc<UncQueue>,
    slot: Option<u64>,
    worker: String,
    k: usize,
    work: f64,
    pages: Vec<Page>,
    bytes: usize,
    comparison: Option<shadow::Comparison>,
    tail: Option<tail::Observation>,
}

impl Drop for Permit {
    fn drop(&mut self) {
        if let (Some(elastic), Some(id)) = (&self.owner.elastic, self.slot) {
            elastic.release(id);
            return;
        }
        let mut s = self.owner.state.lock();
        let load = s.load.get_mut(&self.worker).unwrap();
        load.work = (load.work - self.work).max(0.);
        load.active -= 1;
        load.large_slots -= LARGE_SLOTS[self.k];
        if load.active == 0 {
            s.load.remove(&self.worker);
        }
        s.notify();
    }
}

impl Permit {
    fn complete(mut self, response: &Value) {
        let u = &response["usage"];
        let (n, read) = if response["type"] == "message" {
            let read = u["cache_read_input_tokens"].as_u64();
            (
                u["input_tokens"].as_u64().map(|v| {
                    v + read.unwrap_or(0) + u["cache_creation_input_tokens"].as_u64().unwrap_or(0)
                }),
                read,
            )
        } else if response["object"] == "response" {
            (
                u["input_tokens"].as_u64(),
                u["input_tokens_details"]["cached_tokens"].as_u64(),
            )
        } else {
            (
                u["prompt_tokens"].as_u64(),
                u["prompt_tokens_details"]["cached_tokens"].as_u64(),
            )
        };
        if let Some(n) = n.filter(|&n| n > 0) {
            if let Some(c) = read.filter(|&c| c <= n) {
                metrics::counter!("vllm_router_unc_completed_total","bucket"=>LABEL[self.k],"actual"=>LABEL[self.owner.classify((n-c) as usize)]).increment(1);
            }
            let now = Instant::now();
            let mut cache = self.owner.pages.lock();
            for &page in &self.pages {
                cache.put(page, (now, n as f64 / self.bytes as f64));
            }
            drop(cache);
            if let (Some(shadow), Some(comparison), Some(c)) = (
                &self.owner.shadow,
                self.comparison.take(),
                read.filter(|&c| c <= n),
            ) {
                // Reject incomplete or contradictory measurements just as the
                // Mooncake handoff does. The live LRU above is unchanged.
                if super::pd_usage::attach_mooncake_prefill_usage(response, &mut json!({})).is_err()
                {
                    return;
                }
                if let (Some(tracker), Some(obs)) = (&self.owner.tail, self.tail.take()) {
                    tracker.complete(obs, n as usize, (n - c) as usize, self.k);
                }
                shadow.complete(
                    comparison,
                    (n - c) as usize,
                    std::mem::take(&mut self.pages),
                    n as f64 / self.bytes as f64,
                );
            }
        }
    }
}

impl UncQueue {
    fn classify(&self, q: usize) -> usize {
        if self.elastic.is_some() {
            elastic::bucket(q)
        } else {
            bucket(q)
        }
    }

    fn new(limit: Duration) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::default(),
            elastic: None,
            shadow: None,
            correct: false,
            tail: None,
            pages: Mutex::new(LruCache::new(NonZeroUsize::new(262144).unwrap())),
            limit,
        })
    }

    fn estimate(&self, r: &Value, headers: Option<&RequestHeaders>) -> Estimate {
        let field = |name: &str| headers.and_then(|h| h.get(name));
        // ChatCompletionRequest reserializes this HashMap in random key order.
        // Sort only the estimator's copy. Tool schemas and messages can be order-sensitive.
        let mut template_kwargs = r["chat_template_kwargs"].clone();
        if let Some(kwargs) = template_kwargs.as_object_mut() {
            kwargs.sort_keys();
        }
        let text = serde_json::to_string(&(
            field("x-tenant-id"),
            field("x-tokmo-tenant"),
            &r["model"],
            &r["cache_salt"],
            &template_kwargs,
            &r["chat_template"],
            &r["reasoning_effort"],
            &r["tools"],
            &r["system"],
            &r["instructions"],
            &r["messages"],
            &r["input"],
            &r["prompt"],
        ))
        .expect("JSON values serialize");
        let mut hash = Sha256::new();
        let pages: Vec<Page> = text
            .as_bytes()
            .chunks_exact(PAGE)
            .map(|chunk| {
                hash.update(chunk);
                hash.clone().finalize().into()
            })
            .collect();
        let mut bytes = 0;
        let mut cached = 0.;
        {
            let cache = self.pages.lock();
            for page in &pages {
                let Some(&(time, density)) = cache.peek(page) else {
                    break;
                };
                if time.elapsed() >= Duration::from_secs(300) {
                    break;
                }
                bytes += PAGE;
                cached = bytes as f64 * density;
            }
        }
        let q = tokens(&text[text.floor_char_boundary(bytes)..]);
        Estimate {
            k: self.classify(q),
            work: prefill_work(q as f64, cached),
            pages,
            cached,
            local_bytes: bytes,
            unc: q,
            text,
        }
    }

    pub(super) async fn admit(
        self: &Arc<Self>,
        ps: &[Arc<dyn Worker>],
        r: &Value,
        headers: Option<&RequestHeaders>,
    ) -> Result<(usize, Permit), Response> {
        let since = Instant::now();
        let deadline = since + self.limit;
        let estimate = self.estimate(r, headers);
        let (k, work, bytes) = (estimate.k, estimate.work, estimate.text.len());
        metrics::histogram!("vllm_router_unc_estimate_seconds")
            .record(since.elapsed().as_secs_f64());
        if let Some(elastic) = &self.elastic {
            if ps.len() != 1 || !ps[0].is_available() {
                return Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    "need one available prefill worker",
                )
                    .into_response());
            }
            let worker = ps[0].url().to_owned();
            let slot = elastic.take(k, work, since);
            // Shadow observations cannot affect the live reservation or its deadline.
            let comparison = self
                .shadow
                .as_ref()
                .and_then(|shadow| shadow.observe(&estimate, r, headers, since, slot.is_some()));
            let Some(id) = slot else {
                return Err((
                    StatusCode::TOO_MANY_REQUESTS,
                    [("retry-after", "5")],
                    Json(json!({"error":{"type":"engine_overloaded_error",
                        "message":"Predicted prefill wait exceeds 60 seconds",
                        "code":"engine_overloaded_error"}})),
                )
                    .into_response());
            };
            // The original wait check has succeeded. A peer hint may discount
            // future backlog but cannot grant priority or undo a rejection.
            let tail = self.tail.as_ref().and_then(|tracker| {
                let c = comparison.as_ref()?;
                if r["model"].as_str() != Some("kimi-k3.1-pro") {
                    return None;
                }
                tracker.prepare(&estimate, c.is_local())
            });
            let (k, work) = if let Some((new_k, new_work)) = comparison
                .as_ref()
                .filter(|_| self.correct)
                .and_then(|c| c.correction(&estimate))
            {
                elastic.revise(id, new_k, new_work);
                metrics::counter!("vllm_router_unc_corrected_total","bucket"=>LABEL[k],"corrected"=>LABEL[new_k]).increment(1);
                (new_k, new_work)
            } else if let Some((new_k, new_work)) = self.tail.as_ref().and_then(|tracker| {
                tracker.correction(tail.as_ref()?, &estimate)
            }) {
                elastic.revise(id, new_k, new_work);
                metrics::counter!("vllm_router_unc_local_tail_applied_total","bucket"=>LABEL[k],"corrected"=>LABEL[new_k]).increment(1);
                (new_k, new_work)
            } else {
                (k, work)
            };
            let permit = Permit {
                owner: self.clone(),
                slot: Some(id),
                worker,
                k,
                work,
                pages: estimate.pages,
                bytes,
                comparison,
                tail,
            };
            metrics::counter!("vllm_router_unc_admitted_total","bucket"=>LABEL[k],"worker"=>permit.worker.clone()).increment(1);
            return Ok((0, permit));
        }
        let pages = estimate.pages;
        drop(estimate.text);
        let ticket = Arc::new(Ticket {
            since,
            wake: Notify::new(),
            work,
        });
        let mut waiting = Waiting {
            queue: self,
            ticket: ticket.clone(),
            k,
            queued: true,
        };
        {
            let mut s = self.state.lock();
            if s.pending[k].is_empty() {
                if s.pending.iter().all(VecDeque::is_empty) {
                    s.served = [0.; 4];
                    s.virtual_time = 0.;
                }
                s.served[k] = s.served[k].max(s.virtual_time);
            }
            s.pending[k].push_back(ticket.clone());
            s.depth(k);
        }
        loop {
            {
                let mut s = self.state.lock();
                let now = Instant::now();
                if now >= deadline {
                    metrics::counter!("vllm_router_unc_expired_total","bucket"=>LABEL[k])
                        .increment(1);
                    return Err((StatusCode::TOO_MANY_REQUESTS,[("retry-after","5")],Json(json!({"error":{
                        "type":"engine_overloaded_error","message":"Prefill queue deadline exceeded","code":"engine_overloaded_error"
                    }}))).into_response());
                }
                if !ps.iter().any(|w| w.is_available()) {
                    return Err(
                        (StatusCode::SERVICE_UNAVAILABLE, "no prefill workers").into_response()
                    );
                }
                if let Some((i, p, finish)) = s.next(ps, now) {
                    if i == k && Arc::ptr_eq(s.pending[k].front().unwrap(), &ticket) {
                        waiting.queued = false;
                        s.pending[k].pop_front();
                        s.depth(k);
                        s.virtual_time = s.virtual_time.max(s.served[k]);
                        s.served[k] = finish;
                        let worker = ps[p].url().to_owned();
                        let load = s.load.entry(worker.clone()).or_default();
                        load.active += 1;
                        load.large_slots += LARGE_SLOTS[k];
                        load.work += work;
                        s.notify();
                        drop(s);
                        metrics::histogram!("vllm_router_unc_queue_seconds","bucket"=>LABEL[k])
                            .record(now.duration_since(since).as_secs_f64());
                        metrics::counter!("vllm_router_unc_admitted_total","bucket"=>LABEL[k],"worker"=>worker.clone()).increment(1);
                        return Ok((
                            p,
                            Permit {
                                owner: self.clone(),
                                slot: None,
                                worker,
                                k,
                                work,
                                pages,
                                bytes,
                                comparison: None,
                                tail: None,
                            },
                        ));
                    }
                    // A different head may have become eligible during enqueue.
                    if Arc::ptr_eq(s.pending[k].front().unwrap(), &ticket) {
                        s.pending[i].front().unwrap().wake.notify_one();
                    }
                }
            }
            let _ = timeout_at(deadline, ticket.wake.notified()).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    fn workers(n: usize) -> Vec<Arc<dyn Worker>> {
        (0..n)
            .map(|i| {
                Arc::new(BasicWorker::new(
                    format!("http://p:{i}"),
                    WorkerType::Regular,
                )) as Arc<dyn Worker>
            })
            .collect()
    }
    fn request(salt: &str, n: usize) -> Value {
        json!({"model":"kimi-k3.1-pro","cache_salt":salt,"messages":[{"role":"user","content":" apple".repeat(n)}]})
    }

    #[test]
    fn boundaries_and_multibyte() {
        assert_eq!(
            [0, 16383, 16384, 65535, 65536, 262143, 262144].map(bucket),
            [0, 0, 1, 1, 2, 2, 3]
        );
        for n in [1, 172, 4095, 4111] {
            assert!(tokens(&"🍎".repeat(n)) > 0);
        }
    }

    #[test]
    fn dynamic_share_and_borrowing() {
        let now = Instant::now();
        let ps = workers(1);
        let next = |s: f64, l: f64, work: f64| {
            let mut state = State::default();
            for (k, age, w) in [(0, s, 100.), (2, l, work)] {
                state.pending[k].push_back(Arc::new(Ticket {
                    since: now - Duration::from_secs_f64(age),
                    work: w,
                    wake: Notify::new(),
                }));
            }
            state.next(&ps, now).unwrap().0
        };
        assert_eq!(next(0., 0., 10.), 2);
        assert_eq!(next(1., 0., 10.), 0);
        assert_eq!(next(0., 0., 20.), 0);
        assert_eq!(next(0., 30., 20.), 2);
        assert_eq!(next(0.5, 30., 20.), 0);
    }

    #[tokio::test]
    async fn completed_prefixes_only_and_isolation() {
        let q = UncQueue::new(LIMIT);
        let ps = workers(1);
        let mut r = request("tenant-a", 90000);
        let (_, p) = q.admit(&ps, &r, None).await.unwrap();
        assert_eq!(p.k, 2);
        drop(p);
        assert!(q.pages.lock().is_empty());
        let (_, p) = q.admit(&ps, &r, None).await.unwrap();
        p.complete(
            &json!({"usage":{"prompt_tokens":90000,"prompt_tokens_details":{"cached_tokens":0}}}),
        );
        r["stream"] = json!(true);
        r["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"user","content":"one more"}));
        assert_eq!(q.estimate(&r, None).k, 0);
        for field in [
            "cache_salt",
            "model",
            "tools",
            "chat_template_kwargs",
            "system",
        ] {
            let mut other = r.clone();
            other[field] = json!("different");
            assert_eq!(q.estimate(&other, None).k, 2);
        }
        for (_, entry) in q.pages.lock().iter_mut() {
            entry.0 -= Duration::from_secs(301);
        }
        assert_eq!(q.estimate(&r, None).k, 2);
    }

    #[tokio::test]
    async fn template_key_order_preserves_prefix_but_values_remain_isolated() {
        let q = UncQueue::new(LIMIT);
        let ps = workers(1);
        let mut r = request("tenant-a", 90000);
        r["chat_template_kwargs"] =
            json!({"thinking":true,"enable_thinking":true,"thinking_effort":"max"});
        let original = r.to_string();
        let (_, permit) = q.admit(&ps, &r, None).await.unwrap();
        assert_eq!(permit.k, L);
        permit.complete(
            &json!({"usage":{"prompt_tokens":90000,"prompt_tokens_details":{"cached_tokens":0}}}),
        );
        assert_eq!(r.to_string(), original);

        r["chat_template_kwargs"] =
            json!({"thinking_effort":"max","enable_thinking":true,"thinking":true});
        assert_ne!(r.to_string(), original);
        r["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role":"user","content":"next turn"}));
        assert_eq!(q.estimate(&r, None).k, 0);
        r["chat_template_kwargs"]["thinking_effort"] = json!("low");
        assert_eq!(q.estimate(&r, None).k, L);
    }

    #[tokio::test]
    async fn one_xl_per_worker_fifo_cancel_and_short_bypass() {
        let q = UncQueue::new(LIMIT);
        let ps = workers(2);
        let r = request("cold", 280000);
        let (a, first) = q.admit(&ps, &r, None).await.unwrap();
        let (b, second) = q.admit(&ps, &r, None).await.unwrap();
        assert_ne!(a, b);
        assert_eq!(first.k, 3);
        let mut cancelled = Box::pin(q.admit(&ps, &r, None));
        let mut third = Box::pin(q.admit(&ps, &r, None));
        let mut fourth = Box::pin(q.admit(&ps, &r, None));
        for f in [&mut cancelled, &mut third, &mut fourth] {
            assert!(futures::poll!(f.as_mut()).is_pending());
        }
        drop(cancelled);
        assert_eq!(q.state.lock().pending[3].len(), 2);
        let (_, small) = q.admit(&ps, &json!({"prompt":"ok"}), None).await.unwrap();
        assert_eq!(small.k, 0);
        drop(small);
        drop(first);
        assert!(futures::poll!(fourth.as_mut()).is_pending());
        let (c, third) = third.await.unwrap();
        assert_eq!(a, c);
        drop(second);
        let (d, fourth) = fourth.await.unwrap();
        assert_eq!(b, d);
        drop((third, fourth));
        let s = q.state.lock();
        assert!(s.load.is_empty() && s.pending.iter().all(VecDeque::is_empty));
        assert!(ps.iter().all(|w| w.load() == 0));
    }

    #[tokio::test]
    async fn two_l_per_worker_and_fifth_waits_for_a_release() {
        let q = UncQueue::new(LIMIT);
        let ps = workers(2);
        let r = request("cold", 80000);
        let mut active = Vec::new();
        for _ in 0..4 {
            let (p, permit) = q.admit(&ps, &r, None).await.unwrap();
            assert_eq!(permit.k, L);
            active.push((p, permit));
        }
        assert_ne!(active[0].0, active[1].0);
        assert!(ps
            .iter()
            .all(|w| q.state.lock().load[w.url()].large_slots == 2));
        let mut fifth = Box::pin(q.admit(&ps, &r, None));
        assert!(futures::poll!(fifth.as_mut()).is_pending());
        let (_, medium) = q.admit(&ps, &request("medium", 20000), None).await.unwrap();
        assert_eq!(medium.k, 1);
        drop(medium);
        assert!(futures::poll!(fifth.as_mut()).is_pending());
        let (p, permit) = active.pop().unwrap();
        drop(permit);
        let (next, fifth) = fifth.await.unwrap();
        assert_eq!(next, p);
        drop((active, fifth));
        assert!(q.state.lock().load.is_empty());
    }

    #[tokio::test]
    async fn xl_and_l_never_overlap_on_one_worker() {
        let q = UncQueue::new(LIMIT);
        let ps = workers(1);
        let l = request("L", 80000);
        let xl = request("XL", 280000);
        let (_, first) = q.admit(&ps, &l, None).await.unwrap();
        let mut large = Box::pin(q.admit(&ps, &xl, None));
        assert!(futures::poll!(large.as_mut()).is_pending());
        drop(first);
        let (_, held) = large.await.unwrap();
        assert_eq!(held.k, XL);
        let mut later = Box::pin(q.admit(&ps, &l, None));
        assert!(futures::poll!(later.as_mut()).is_pending());
        drop(held);
        drop(later.await.unwrap());
        assert!(q.state.lock().load.is_empty());
    }

    #[test]
    fn xl_turn_drains_one_worker_without_stalling_the_other() {
        let now = Instant::now();
        let mut ps = workers(2);
        let mut s = State::default();
        for w in &ps {
            let load = s.load.entry(w.url().to_owned()).or_default();
            load.active = 1;
            load.large_slots = 1;
        }
        for (k, work) in [(L, 1.), (XL, 10.)] {
            s.pending[k].push_back(Arc::new(Ticket {
                since: now,
                work,
                wake: Notify::new(),
            }));
        }
        // L still wins while its virtual finish time is lower.
        assert_eq!(s.next(&ps, now).unwrap().1, 0);
        s.served[L] = 200.;
        assert_eq!(s.next(&ps, now).unwrap().1, 1);
        ps.reverse();
        assert_eq!(s.next(&ps, now).unwrap().1, 0);
        // Both slots on the other P are now busy. Do not refill the draining P.
        s.load.get_mut(ps[0].url()).unwrap().large_slots = 2;
        assert!(s.next(&ps, now).is_none());
        s.load.remove(ps[1].url());
        let (k, p, _) = s.next(&ps, now).unwrap();
        assert_eq!((k, p), (XL, 1));
        s.pending[XL].clear();
        assert_eq!(s.next(&ps, now).unwrap().0, L);
    }

    #[tokio::test]
    async fn expiry_does_not_cancel_admitted_or_create_a_ghost() {
        tiktoken_rs::o200k_base_singleton();
        let q = UncQueue::new(Duration::from_millis(150));
        let ps = workers(1);
        let r = request("cold", 80000);
        let (_, first) = q.admit(&ps, &r, None).await.unwrap();
        let (_, second) = q.admit(&ps, &r, None).await.unwrap();
        let err = q.admit(&ps, &r, None).await.err().unwrap();
        assert_eq!(err.status(), 429);
        assert_eq!(err.headers()["retry-after"], "5");
        assert_eq!(q.state.lock().load[ps[0].url()].active, 2);
        assert_eq!(q.state.lock().load[ps[0].url()].large_slots, 2);
        drop((first, second));
        assert!(q.state.lock().pending.iter().all(VecDeque::is_empty));
        assert!(q.state.lock().load.is_empty());
        ps[0].set_healthy(false);
        assert_eq!(q.admit(&ps, &r, None).await.err().unwrap().status(), 503);
        assert!(q.state.lock().load.is_empty());
    }
}
