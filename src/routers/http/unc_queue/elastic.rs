//! Direct 1P1D. Serialize only accounting, never tokenization or I/O.
use super::*;
use std::{path::PathBuf, time::SystemTime};

const MAX_WAIT: f64 = 60.;
const LOOKAHEAD: usize = 64;
const INITIAL_RATE: f64 = 60_000.;

#[derive(Debug, serde::Deserialize)]
struct Feedback {
    enabled: bool,
    at: f64,
    rate: f64,
    running: [f64; 4],
    waiting: usize,
    active: usize,
    fetching: usize,
}

#[derive(Debug)]
pub(super) struct Elastic {
    path: PathBuf,
    book: Mutex<Book>,
}

#[derive(Default, Debug)]
struct Book {
    next: u64,
    jobs: VecDeque<(u64, usize, f64, Instant)>,
}

impl Book {
    fn predict(&self, k: usize, signal: Option<&Feedback>, now: Instant) -> f64 {
        let rate = signal.map_or(INITIAL_RATE, |s| s.rate.clamp(8_000., 200_000.));
        let mut total = 0.;
        let mut short = 0.;
        let mut outside = 0.;
        // Preserve reservations made since the last measurement. Replace only
        // the estimated running work, never an entire concurrently arriving burst.
        let mut confirmed = signal.map_or(0, |s| {
            if s.running.iter().any(|&r| r > 0.) {
                s.active.min(self.jobs.len().saturating_sub(s.waiting))
            } else {
                0
            }
        });
        let mut ahead = self.jobs.len().saturating_sub(LOOKAHEAD - 1);
        for &(_, bucket, work, start) in &self.jobs {
            if confirmed > 0 && now.duration_since(start).as_millis() > 400 {
                confirmed -= 1;
            } else {
                total += work;
                if ahead > 0 {
                    outside += work;
                } else if bucket <= 1 {
                    short += work;
                }
            }
            ahead = ahead.saturating_sub(1);
        }
        let mut transfer = 0.;
        if let Some(s) = signal {
            total += s.running.iter().sum::<f64>();
            short += s.running[0] + s.running[1];
            // A remote hit is not ready until the connector has completed.
            transfer = (s.fetching as f64 * 0.05).min(5.);
        }
        // Allow one busy step and an age turn. Only discount when the P
        // has advertised priority support and the request can reach its window.
        if k <= 1 && signal.is_some_and(|s| s.enabled) {
            let guard = 2. * prefill_work(32768., 131072.);
            total = total.min(outside + 4. * short + guard);
        }
        total / rate + transfer
    }

    fn reserve(&mut self, k: usize, work: f64, now: Instant, wait: f64) -> Option<u64> {
        if wait > MAX_WAIT {
            return None;
        }
        self.next += 1;
        self.jobs.push_back((self.next, k, work, now));
        Some(self.next)
    }

    fn release(&mut self, id: u64) {
        if let Some(i) = self.jobs.iter().position(|entry| entry.0 == id) {
            self.jobs.remove(i);
        }
    }
}

pub(super) fn bucket(tokens: usize) -> usize {
    [2048, 8192, 65536].partition_point(|&n| tokens > n)
}

impl Elastic {
    pub(super) fn new(path: PathBuf) -> Self {
        Self {
            path,
            book: Mutex::default(),
        }
    }

    fn signal(&self) -> Option<Feedback> {
        let s: Feedback = serde_json::from_slice(&std::fs::read(&self.path).ok()?).ok()?;
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .ok()?
            .as_secs_f64();
        ((0.0..=2.0).contains(&(now - s.at)) && s.rate > 0. && s.running.iter().all(|&n| n >= 0.))
            .then_some(s)
    }

    pub(super) fn take(&self, k: usize, work: f64, since: Instant) -> Option<u64> {
        let signal = self.signal();
        let mut b = self.book.lock();
        let now = Instant::now();
        let wait = b.predict(k, signal.as_ref(), now) + now.duration_since(since).as_secs_f64();
        let id = b.reserve(k, work, now, wait);
        drop(b);
        metrics::histogram!("vllm_router_elastic_predicted_seconds","bucket"=>LABEL[k])
            .record(wait);
        if id.is_none() {
            metrics::counter!("vllm_router_elastic_rejected_total","bucket"=>LABEL[k]).increment(1);
        }
        id
    }

    pub(super) fn revise(&self, id: u64, k: usize, work: f64) {
        if let Some(job) = self
            .book
            .lock()
            .jobs
            .iter_mut()
            .rev()
            .find(|job| job.0 == id)
        {
            job.1 = k;
            job.2 = work;
        }
    }

    pub(super) fn release(&self, id: u64) {
        self.book.lock().release(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limits() {
        assert_eq!(
            [2048, 2049, 8192, 8193, 65536, 65537].map(bucket),
            [0, 1, 1, 2, 2, 3]
        );
        let mut b = Book::default();
        let now = Instant::now();
        for _ in 0..61 {
            let wait = b.predict(3, None, now);
            assert!(b.reserve(3, INITIAL_RATE, now, wait).is_some());
        }
        assert_eq!(b.predict(3, None, now), 61.);
        assert!(b.reserve(3, 1., now, 61.).is_none());
        b.release(30);
        b.release(30);
        assert_eq!(b.predict(3, None, now), 60.);
        let s = Feedback {
            enabled: true,
            at: 0.,
            rate: INITIAL_RATE,
            running: [0.; 4],
            waiting: 60,
            active: 0,
            fetching: 0,
        };
        assert!(b.predict(0, Some(&s), now) < 3.);
        assert_eq!(b.predict(3, Some(&s), now), 60.);
        let latest = Feedback {
            waiting: 0,
            active: 1,
            running: [0., 0., 0., INITIAL_RATE / 2.],
            ..s
        };
        let later = now + Duration::from_secs(1);
        assert_eq!(b.predict(3, Some(&latest), later), 59.5);
        assert_eq!(b.predict(3, Some(&latest), now), 60.5);
    }
}
