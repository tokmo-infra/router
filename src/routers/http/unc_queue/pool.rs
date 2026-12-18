//! One Router can own several elastic queues. Keep reservations, feedback
//! and local prefix history pinned to a P URL across worker list reordering.
use super::*;
use std::{
    collections::HashSet,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

#[derive(Debug)]
pub(in crate::routers::http) enum DirectQueue {
    Standard(Arc<UncQueue>),
    Multi {
        lanes: Vec<(String, Arc<UncQueue>)>,
        next: AtomicUsize,
        pairs: HashMap<String, String>,
    },
}

impl DirectQueue {
    pub(in crate::routers::http) fn from_env(
        urls: &[(String, Option<u16>)],
        decodes: &[String],
    ) -> Result<Option<Arc<Self>>, String> {
        let path = std::env::var_os("VLLM_ROUTER_PD_ELASTIC_STATE");
        let states = std::env::var_os("VLLM_ROUTER_PD_ELASTIC_STATES");
        let legacy = std::env::var("VLLM_ROUTER_PD_UNC_QUEUE").as_deref() == Ok("1");
        let shadow = std::env::var("VLLM_ROUTER_PD_UNC_SHADOW").as_deref() == Ok("1");
        let correct = std::env::var("VLLM_ROUTER_PD_UNC_PEER_CORRECTION").as_deref() == Ok("1");
        let paired = std::env::var("VLLM_ROUTER_PD_ELASTIC_PAIR_BY_ORDER").as_deref() == Ok("1");
        let tail = super::tail::Mode::parse(
            std::env::var_os("VLLM_ROUTER_PD_UNC_LOCAL_TAIL").as_deref(), shadow, correct,
        )?;
        if (shadow || correct || paired) && states.is_none() {
            return Err("multi-P options require per-P elastic states".into());
        }
        if shadow && correct {
            return Err("choose shadow or live UNC correction".into());
        }
        match path.is_some() as u8 + states.is_some() as u8 + legacy as u8 {
            0 => return Ok(None),
            1 => (),
            _ => return Err("select only one UNC admission policy".into()),
        }
        if std::env::var_os("VLLM_ROUTER_PD_TOKEN_BALANCE_CONFIG").is_some() {
            return Err("UNC queue conflicts with token balancing".into());
        }
        tiktoken_rs::o200k_base_singleton();
        if let Some(states) = states {
            let states = serde_json::from_str(&states.to_string_lossy())
                .map_err(|_| "VLLM_ROUTER_PD_ELASTIC_STATES must map P URLs to state paths")?;
            let mut q = Self::multi(urls, states, shadow || correct)?;
            if let Self::Multi { lanes, pairs, .. } = &mut q {
                if paired {
                    if decodes.len() != lanes.len()
                        || decodes.iter().collect::<HashSet<_>>().len() != lanes.len()
                    {
                        return Err("paired elastic mode requires one distinct D per P in configuration order".into());
                    }
                    *pairs = lanes
                        .iter()
                        .map(|(url, _)| url.clone())
                        .zip(decodes.iter().cloned())
                        .collect();
                }
                for (_, lane) in lanes {
                    let queue = Arc::get_mut(lane).unwrap();
                    queue.correct = correct;
                    queue.tail = tail.map(super::tail::Tracker::new);
                }
            }
            return Ok(Some(Arc::new(q)));
        }
        let mut q = UncQueue::new(LIMIT);
        if let Some(path) = path {
            Arc::get_mut(&mut q).unwrap().elastic = Some(elastic::Elastic::new(path.into()));
        }
        Ok(Some(Arc::new(Self::Standard(q))))
    }

    fn multi(
        urls: &[(String, Option<u16>)],
        mut states: HashMap<String, PathBuf>,
        shadow: bool,
    ) -> Result<Self, String> {
        if urls.len() < 2
            || states.len() != urls.len()
            || states.values().any(|p| !p.is_absolute())
            || states.values().collect::<HashSet<_>>().len() != urls.len()
            || urls
                .iter()
                .map(|(url, _)| url)
                .collect::<HashSet<_>>()
                .len()
                != urls.len()
            || urls.iter().any(|(url, _)| !states.contains_key(url))
        {
            return Err(
                "need a distinct absolute feedback path for each configured prefill URL".into(),
            );
        }
        let mut observers = if shadow {
            shadow::Shadow::group(urls.len())
        } else {
            Vec::new()
        }
        .into_iter();
        let lanes = urls
            .iter()
            .map(|(url, _)| {
                let mut q = UncQueue::new(LIMIT);
                let inner = Arc::get_mut(&mut q).unwrap();
                inner.elastic = Some(elastic::Elastic::new(states.remove(url).unwrap()));
                inner.shadow = observers.next();
                (url.clone(), q)
            })
            .collect();
        Ok(Self::Multi {
            lanes,
            next: AtomicUsize::new(0),
            pairs: HashMap::new(),
        })
    }

    pub(in crate::routers::http) fn paired_decode(&self, p: &str) -> Option<&str> {
        match self {
            Self::Standard(_) => None,
            Self::Multi { pairs, .. } => pairs.get(p).map(String::as_str),
        }
    }

    pub(in crate::routers::http) async fn admit(
        &self,
        ps: &[Arc<dyn Worker>],
        ds: &[Arc<dyn Worker>],
        r: &Value,
        headers: Option<&RequestHeaders>,
    ) -> Result<(usize, Permit), Response> {
        match self {
            Self::Standard(q) => q.admit(ps, r, headers).await,
            Self::Multi { lanes, next, pairs } => {
                // Equal shares per request, independent of connection reuse.
                // Never use a shadow estimate for scheduling or retry a 429.
                let available: Vec<_> = lanes
                    .iter()
                    .filter(|(url, _)| {
                        pairs.get(url).is_none_or(|target| {
                            ds.iter().any(|d| d.url() == target && d.is_available())
                        })
                    })
                    .filter_map(|(url, q)| {
                        ps.iter()
                            .position(|p| p.url() == url && p.is_available())
                            .map(|p| (p, q))
                    })
                    .collect();
                if available.is_empty() {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        "no available configured prefill worker",
                    )
                        .into_response());
                }
                let (p, queue) = available[next.fetch_add(1, Ordering::Relaxed) % available.len()];
                let (_, permit) = queue.admit(&ps[p..=p], r, headers).await?;
                Ok((p, permit))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    #[test]
    fn requires_distinct_complete_feedback_mapping() {
        let urls = [("a".to_string(), None), ("b".to_string(), None)];
        for (a, b) in [("/one", "/one"), ("/one", "relative")] {
            assert!(DirectQueue::multi(
                &urls,
                HashMap::from([("a".into(), a.into()), ("b".into(), b.into())]),
                false
            )
            .is_err());
        }
        assert!(DirectQueue::multi(
            &urls,
            HashMap::from([("a".into(), "/one".into()), ("c".into(), "/two".into())]),
            false
        )
        .is_err());
    }

    #[tokio::test]
    async fn stable_identity_across_reorder_unavailability_and_separate_feedback() {
        let dir = tempfile::tempdir().unwrap();
        let urls = ["http://a:1", "http://b:2", "http://c:3"].map(|u| (u.to_owned(), None));
        let files = urls
            .iter()
            .enumerate()
            .map(|(i, (u, _))| (u.clone(), dir.path().join(i.to_string())))
            .collect();
        let pool = DirectQueue::multi(&urls, files, false).unwrap();
        let mut ps: Vec<Arc<dyn Worker>> = urls
            .iter()
            .map(|(u, _)| {
                Arc::new(BasicWorker::new(u.clone(), WorkerType::Regular)) as Arc<dyn Worker>
            })
            .collect();
        let r = json!({"model":"m","cache_salt":"s","messages":[{"role":"user","content":" apple".repeat(12000)}]});
        for i in 0..4 {
            ps.rotate_left(2);
            let (p, permit) = pool.admit(&ps, &[], &r, None).await.unwrap();
            assert_eq!(ps[p].url(), urls[i % 3].0);
            assert_eq!(permit.worker, ps[p].url());
            assert!(permit.comparison.is_none());
            assert_eq!(permit.k, if i == 3 { 0 } else { 2 });
            permit.complete(&json!({"usage":{"prompt_tokens":12000,"prompt_tokens_details":{"cached_tokens":0}}}));
        }
        use std::time::SystemTime;
        let signal = json!({"enabled":false,"at":SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs_f64(),
            "rate":10000,"running":[0,0,2000000,0],"waiting":0,"active":1,"fetching":0});
        std::fs::write(dir.path().join("1"), signal.to_string()).unwrap();
        assert_eq!(
            pool.admit(&ps, &[], &r, None).await.err().unwrap().status(),
            429
        );
        assert_eq!(
            pool.admit(&ps, &[], &r, None).await.unwrap().1.worker,
            urls[2].0
        );
        for p in &ps {
            p.set_healthy(p.url() == urls[2].0);
        }
        for _ in 0..3 {
            assert_eq!(
                pool.admit(&ps, &[], &r, None).await.unwrap().1.worker,
                urls[2].0
            );
        }
        for p in &ps {
            p.set_healthy(false);
        }
        assert_eq!(
            pool.admit(&ps, &[], &r, None).await.err().unwrap().status(),
            503
        );
    }
}

#[cfg(test)]
mod pair_tests {
    use super::*;
    use crate::core::{BasicWorker, WorkerType};

    #[tokio::test]
    async fn unhealthy_decode_excludes_only_its_paired_prefill() {
        let urls = ["http://a:1", "http://b:2"].map(|u| (u.to_owned(), None));
        let files = urls
            .iter()
            .enumerate()
            .map(|(i, (u, _))| (u.clone(), PathBuf::from(format!("/missing/{i}"))))
            .collect();
        let mut pool = DirectQueue::multi(&urls, files, false).unwrap();
        let worker = |u: &str| {
            Arc::new(BasicWorker::new(u.to_owned(), WorkerType::Regular)) as Arc<dyn Worker>
        };
        let ps = urls.iter().map(|(u, _)| worker(u)).collect::<Vec<_>>();
        let ds = [worker("http://d:4"), worker("http://c:3")];
        if let DirectQueue::Multi { pairs, .. } = &mut pool {
            pairs.insert(urls[0].0.clone(), ds[1].url().into());
            pairs.insert(urls[1].0.clone(), ds[0].url().into());
        }
        let r = json!({"prompt":"x"});
        ds[1].set_healthy(false);
        for _ in 0..3 {
            let (p, _permit) = pool.admit(&ps, &ds, &r, None).await.unwrap();
            assert_eq!(p, 1);
            assert_eq!(pool.paired_decode(ps[p].url()), Some(ds[0].url()));
        }
        ds[0].set_healthy(false);
        assert_eq!(
            pool.admit(&ps, &ds, &r, None).await.err().unwrap().status(),
            503
        );
    }
}
