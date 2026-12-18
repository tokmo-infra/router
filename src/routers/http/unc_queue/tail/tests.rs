use super::super::{elastic::Elastic, shadow::Shadow, UncQueue, LIMIT};
use super::*;
use crate::core::{BasicWorker, Worker, WorkerType};
use serde_json::{json, Value};
use std::{ffi::OsStr, sync::Arc};

fn queue(mode: Mode) -> Arc<UncQueue> {
    let mut q = UncQueue::new(LIMIT);
    let inner = Arc::get_mut(&mut q).unwrap();
    inner.elastic = Some(Elastic::new("absent-test-feedback".into()));
    inner.shadow = Shadow::group(2).pop();
    inner.correct = true;
    inner.tail = Some(Tracker::new(mode));
    q
}

fn workers() -> [Arc<dyn Worker>; 1] {
    [Arc::new(BasicWorker::new(
        "http://p:1".into(),
        WorkerType::Regular,
    ))]
}

fn seed() -> Value {
    json!({"model":"kimi-k3.1-pro", "cache_salt":"scope", "messages":[
        {"role":"user","content":" apple".repeat(1280)}]})
}

fn extend(mut r: Value, count: usize) -> Value {
    r["messages"]
        .as_array_mut()
        .unwrap()
        .push(json!({"role":"assistant","content":" orange".repeat(count)}));
    r
}

fn usage(n: usize, c: usize) -> Value {
    json!({"usage":{"prompt_tokens":n,"prompt_tokens_details":{"cached_tokens":c}}})
}

#[test]
fn mode_is_opt_in_and_requires_compatible_telemetry() {
    assert_eq!(Mode::parse(None, false, false).unwrap(), None);
    assert_eq!(
        Mode::parse(Some(OsStr::new("observe")), true, false).unwrap(),
        Some(Mode::Observe)
    );
    assert_eq!(
        Mode::parse(Some(OsStr::new("apply")), false, true).unwrap(),
        Some(Mode::Apply)
    );
    assert!(Mode::parse(Some(OsStr::new("apply")), true, false).is_err());
    assert!(Mode::parse(Some(OsStr::new("observe")), false, false).is_err());
    assert!(Mode::parse(Some(OsStr::new("typo")), false, true).is_err());
}

#[tokio::test]
async fn append_is_exact_and_observation_cannot_change_reservations() {
    for mode in [Mode::Observe, Mode::Apply] {
        let q = queue(mode);
        let ps = workers();
        let r = seed();
        q.admit(&ps, &r, None)
            .await
            .unwrap()
            .1
            .complete(&usage(1070, 0));
        let longer = extend(r.clone(), 1620);
        let e = q.estimate(&longer, None);
        let p = q.admit(&ps, &longer, None).await.unwrap().1;
        let candidate = p.tail.as_ref().unwrap().candidate.unwrap();
        assert_eq!((e.k, bucket(candidate)), (1, 0));
        if mode == Mode::Apply {
            assert_eq!(p.k, 0);
            assert!(p.work >= 0.5 * e.work && p.work < e.work);
        } else {
            assert_eq!((p.k, p.work), (e.k, e.work));
        }
        drop(p);
        let mut changed = r.clone();
        changed["messages"][0]["content"] = json!(" apple".repeat(1279) + " juice");
        let changed = extend(changed, 1620);
        assert!(q.estimate(&changed, None).local_bytes > 0);
        assert!(q
            .admit(&ps, &changed, None)
            .await
            .unwrap()
            .1
            .tail
            .as_ref()
            .unwrap()
            .candidate
            .is_none());
        for field in ["cache_salt", "model", "tools"] {
            let mut other = longer.clone();
            other[field] = json!("different");
            let p = q.admit(&ps, &other, None).await.unwrap().1;
            assert!(p.tail.as_ref().is_none_or(|x| x.candidate.is_none()));
        }
    }
}

#[tokio::test]
async fn rejects_invalid_or_unmeasured_usage_and_non_text() {
    let q = queue(Mode::Apply);
    let ps = workers();
    let r = seed();
    let h = q.tail.as_ref().unwrap();
    drop(q.admit(&ps, &r, None).await.unwrap());
    for v in [
        json!({}),
        usage(10, 20),
        json!({"usage":{"prompt_tokens":1000}}),
        json!({"usage":{"prompt_tokens":1000,"prompt_tokens_details":{"cached_tokens":1}},
        "kv_transfer_params":{"remote_prefill_cached_tokens":2}}),
    ] {
        q.admit(&ps, &r, None).await.unwrap().1.complete(&v);
    }
    assert!(h.recent.lock().is_empty());
    let mut image = r.clone();
    image["messages"][0]["content"] =
        json!([{"type":"image_url","image_url":{"url":"a".repeat(9000)}}]);
    let mut anonymous = r.clone();
    anonymous["cache_salt"] = Value::Null;
    for v in [image, anonymous] {
        assert!(q.admit(&ps, &v, None).await.unwrap().1.tail.is_none());
    }
}

#[tokio::test]
async fn expiry_contention_or_peer_leave_the_base_unchanged() {
    let q = queue(Mode::Apply);
    let ps = workers();
    let r = seed();
    q.admit(&ps, &r, None)
        .await
        .unwrap()
        .1
        .complete(&usage(1070, 0));
    let h = q.tail.as_ref().unwrap();
    let e = q.estimate(&extend(r, 1620), None);
    assert!(h.prepare(&e, true).unwrap().candidate.is_some());
    assert!(h.prepare(&e, false).unwrap().candidate.is_none());
    {
        let mut recent = h.recent.lock();
        assert!(h.prepare(&e, true).unwrap().candidate.is_none());
        for (_, entry) in recent.iter_mut() {
            entry.at -= AGE;
        }
    }
    assert!(h.prepare(&e, true).unwrap().candidate.is_none());
}

#[tokio::test]
async fn multi_byte_boundary_does_not_split_unicode_and_dangerous_miss_pauses_correction() {
    let q = queue(Mode::Apply);
    let ps = workers();
    let mut r = seed();
    r["messages"][0]["content"] = json!("漢".repeat(2530));
    q.admit(&ps, &r, None)
        .await
        .unwrap()
        .1
        .complete(&usage(2560, 0));
    let e = q.estimate(&extend(r, 7500), None);
    let h = q.tail.as_ref().unwrap();
    let mut obs = h.prepare(&e, true).unwrap();
    assert_eq!(e.k, 2);
    assert!(obs.candidate.is_some());
    obs.candidate = Some(8100);
    assert!(h.correction(&obs, &e).is_none());
    obs.candidate = Some(7600);
    assert_eq!(h.correction(&obs, &e).unwrap().0, 1);
    let mut suppressed = h.prepare(&e, true).unwrap();
    suppressed.candidate = Some(7600);
    h.complete(suppressed, 12000, 11000, 2);
    assert!(h.correction(&obs, &e).is_some());
    h.complete(obs, 12000, 11000, 1);
    let mut next = h.prepare(&e, true).unwrap();
    next.candidate = Some(7600);
    assert!(h.correction(&next, &e).is_none());
    *h.cooldown.lock() = Some(Instant::now() - Duration::from_secs(1));
    assert!(h.correction(&next, &e).is_some());
}

#[tokio::test]
async fn cross_group_age_limit_and_xl_guard() {
    let q = queue(Mode::Apply);
    let ps = workers();
    let r = seed();
    q.admit(&ps, &r, None)
        .await
        .unwrap()
        .1
        .complete(&usage(1536, 0));
    let t = q.tail.as_ref().unwrap();
    let short = q.estimate(&extend(r.clone(), 1620), None);
    let long = q.estimate(&extend(r.clone(), 7500), None);
    assert_eq!(long.k, 2);
    let fresh = t.prepare(&long, true).unwrap();
    assert_eq!(
        t.correction(&fresh, &long).map(|p| p.0),
        Some(1),
        "base {} candidate {:?}",
        long.unc,
        fresh.candidate
    );
    let xl = q.estimate(&extend(r, 66000), None);
    let mut candidate = t.prepare(&xl, true).unwrap();
    candidate.candidate = Some(100);
    assert!(t.correction(&candidate, &xl).is_none());
    for (_, e) in t.recent.lock().iter_mut() {
        e.at -= CROSS_AGE;
    }
    assert!(t.prepare(&short, true).unwrap().candidate.is_some());
    assert!(t.prepare(&long, true).unwrap().candidate.is_none());
}

#[tokio::test]
async fn original_rejection_cannot_be_overridden_by_the_tail() {
    use std::time::SystemTime;
    let mut q = queue(Mode::Apply);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("state");
    Arc::get_mut(&mut q).unwrap().elastic = Some(Elastic::new(path.clone()));
    let ps = workers();
    let r = seed();
    q.admit(&ps, &r, None)
        .await
        .unwrap()
        .1
        .complete(&usage(1536, 0));
    let long = extend(r, 7500);
    let state = json!({"at":SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_secs_f64(),
        "enabled":true,"running":[0,0,6000000,0],"waiting":0,"active":1,"fetching":0,"rate":60000});
    std::fs::write(path, state.to_string()).unwrap();
    let err = q.admit(&ps, &long, None).await.err().unwrap();
    assert_eq!(err.status(), 429);
    assert_eq!(err.headers()["retry-after"], "5");
}
