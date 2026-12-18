use super::super::{elastic::Elastic, UncQueue, LIMIT};
use super::*;
use crate::core::{BasicWorker, Worker, WorkerType};
use serde_json::json;
use std::{fs, path::Path, time::SystemTime};
use tokio::time::{sleep, timeout};

fn queue(dir: &Path, shadow: Shadow) -> Arc<UncQueue> {
    let mut queue = UncQueue::new(LIMIT);
    let inner = Arc::get_mut(&mut queue).unwrap();
    inner.elastic = Some(Elastic::new(dir.join("signal")));
    inner.shadow = Some(shadow);
    queue
}
fn request() -> Value {
    json!({"model":"kimi-k3.1-pro","cache_salt":"isolated","messages":[{"role":"user","content":" apple".repeat(10000)}]})
}
fn workers() -> [Arc<dyn Worker>; 1] {
    [Arc::new(BasicWorker::new(
        "http://p:1".into(),
        WorkerType::Regular,
    ))]
}

#[tokio::test]
async fn shared_estimate_never_changes_admission_or_the_local_lru() {
    let dir = tempfile::tempdir().unwrap();
    let mut group = Shadow::group(2).into_iter();
    let a = queue(dir.path(), group.next().unwrap());
    let b = queue(dir.path(), group.next().unwrap());
    let ps = workers();
    let r = request();
    let baseline = b.estimate(&r, None);
    assert_eq!(baseline.k, 2);
    let valid =
        json!({"usage":{"prompt_tokens":10000,"prompt_tokens_details":{"cached_tokens":0}}});
    let (_, permit) = a.admit(&ps, &r, None).await.unwrap();
    permit.complete(&valid);
    let table = &b.shadow.as_ref().unwrap().tables[0];
    timeout(Duration::from_secs(2), async {
        while table.lock().len() != baseline.pages.len() {
            sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .unwrap();
    let (_, permit) = b.admit(&ps, &r, None).await.unwrap();
    let c = permit.comparison.as_ref().unwrap();
    assert_eq!((c.source, bucket(c.candidate)), ("peer", 0));
    assert_eq!((permit.k, permit.work), (baseline.k, baseline.work));
    drop(permit);
    assert!(b.pages.lock().is_empty());
    let signal = json!({"at":SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs_f64(),
        "enabled":true,"running":[0,0,6000000,0],"waiting":0,"active":1,"fetching":0,"rate":60000});
    fs::write(dir.path().join("signal"), signal.to_string()).unwrap();
    let response = b.admit(&ps, &r, None).await.err().unwrap();
    assert_eq!(response.status(), 429);
    assert_eq!(response.headers()["retry-after"], "5");
    assert!(b.pages.lock().is_empty());
    fs::remove_file(dir.path().join("signal")).unwrap();
    b.admit(&ps, &r, None).await.unwrap().1.complete(&valid);
    let (_, permit) = b.admit(&ps, &r, None).await.unwrap();
    assert_eq!(
        (permit.k, permit.comparison.as_ref().unwrap().source),
        (0, "local")
    );
}

#[tokio::test]
async fn no_publication_from_cancelled_unmeasured_or_invalid_prefills() {
    let (tx, mut rx) = mpsc::channel(1);
    let dir = tempfile::tempdir().unwrap();
    let mut q = queue(dir.path(), Shadow::group(3).pop().unwrap());
    Arc::get_mut(&mut q).unwrap().shadow.as_mut().unwrap().tx = tx;
    let ps = workers();
    let r = request();
    drop(q.admit(&ps, &r, None).await.unwrap());
    for response in [
        json!({}),
        json!({"usage":{"prompt_tokens":100}}),
        json!({"usage":{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":101}}}),
        json!({"usage":{"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":1}},
        "kv_transfer_params":{"remote_prefill_cached_tokens":2}}),
    ] {
        q.admit(&ps, &r, None).await.unwrap().1.complete(&response);
    }
    assert!(rx.try_recv().is_err());
    for _ in 0..2 {
        q.admit(&ps, &r, None).await.unwrap().1.complete(
            &json!({"usage":{"prompt_tokens":10000,"prompt_tokens_details":{"cached_tokens":0}}}),
        );
    }
    assert_eq!(rx.len(), 1); // bounded and non-blocking even with a stalled receiver
    assert_eq!(rx.try_recv().unwrap().pages, q.estimate(&r, None).pages);
}

#[tokio::test]
async fn partial_overlap_gap_staleness_contention_and_scope() {
    let dir = tempfile::tempdir().unwrap();
    let q = queue(dir.path(), Shadow::group(3).pop().unwrap());
    let s = q.shadow.as_ref().unwrap();
    let r = request();
    let mut e = q.estimate(&r, None);
    let t = Instant::now();
    let mut cache = s.tables[0].lock();
    for &page in &e.pages {
        cache.put(page, (t, 0.25));
    }
    assert!(s.lookup(&e, t).is_none());
    drop(cache);
    for field in ["chat_template_kwargs", "model", "tools", "cache_salt"] {
        let mut other = r.clone();
        other[field] = json!("changed");
        assert!(s.lookup(&q.estimate(&other, None), t).is_none());
    }
    let h = RequestHeaders::from([("x-tenant-id".into(), "other".into())]);
    assert!(s.lookup(&q.estimate(&r, Some(&h)), t).is_none());
    let mut cache = s.tables[0].lock();
    cache.pop(&e.pages[0]);
    cache.pop(&e.pages[4]);
    drop(cache);
    assert!(s.lookup(&e, t).is_none());
    // A second P knows only the missing page, so cannot fill the gap.
    s.tables[1].lock().put(e.pages[4], (t, 0.25));
    e.local_bytes = 2 * PAGE;
    assert_eq!(s.lookup(&e, t).unwrap().0, 4 * PAGE);
    assert!(s.lookup(&e, t + TTL).is_none());
    assert!(s.lookup(&e, t - Duration::from_millis(1)).is_none());
}

#[test]
fn only_namespaced_text_chat() {
    let mut r = request();
    assert!(eligible(&r, None));
    r["messages"][0]["content"] = json!([{"type":"text","text":"plain"}]);
    assert!(eligible(&r, None));
    r["messages"][0]["content"] = json!([{"type":"image_url","image_url":{"url":"x"}}]);
    assert!(!eligible(&r, None));
    for salt in [Value::Null, json!(""), json!("x".repeat(PAGE))] {
        let mut other = request();
        other["cache_salt"] = salt;
        assert!(!eligible(&other, None));
    }
}

#[tokio::test]
async fn live_correction_is_bounded_and_stops_after_a_false_short() {
    let dir = tempfile::tempdir().unwrap();
    let mut q = queue(dir.path(), Shadow::group(2).pop().unwrap());
    Arc::get_mut(&mut q).unwrap().correct = true;
    let r = request();
    let e = q.estimate(&r, None);
    let s = q.shadow.as_ref().unwrap();
    let table = &s.tables[0];
    let now = Instant::now();
    for &page in &e.pages {
        table.lock().put(page, (now, 0.16));
    }
    let ps = workers();
    let (_, p) = q.admit(&ps, &r, None).await.unwrap();
    assert_eq!((e.k, p.k), (2, 0));
    assert!(p.work >= 0.5 * e.work && p.work < e.work);
    let aged = s
        .observe(&e, &r, None, now + Duration::from_secs(16), true)
        .unwrap();
    assert_eq!(aged.source, "peer");
    assert!(aged.correction(&e).is_none());
    p.complete(
        &json!({"usage":{"prompt_tokens":10000,"prompt_tokens_details":{"cached_tokens":0}}}),
    );
    let after = s.observe(&e, &r, None, Instant::now(), true).unwrap();
    assert_eq!(after.source, "peer");
    assert!(after.correction(&e).is_none());
}
