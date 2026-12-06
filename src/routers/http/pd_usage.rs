//! Forward measured P-side historical-cache usage through vLLM's existing
//! remote_prefill_cached_tokens protocol. This changes no KV data or routing.
use serde_json::{json, Value};

/// Use the completed prefill's accounting, before consuming any decode body.
/// The request selects an accounting bucket, not a retention policy.
pub fn attach_kimi_cache_write_headers(
    prefill: Option<&Value>,
    headers: &mut axum::http::HeaderMap,
    status: axum::http::StatusCode,
    request: &Value,
) -> Result<(), &'static str> {
    let Some(prefill) = prefill.filter(|p| {
        p["model"].as_str().is_some_and(|m| m.eq_ignore_ascii_case("kimi-k3.1-pro"))
    }) else { return Ok(()); };
    const NAMES: [&str; 2] = [
        "msh-usage-cache-write-tokens-5m",
        "msh-usage-cache-write-tokens-1h",
    ];
    // Decode may have its own physical writes; the public count belongs to P.
    for name in NAMES { headers.remove(name); }
    if !status.is_success() { return Ok(()); }
    let mut measured = json!({});
    attach_mooncake_prefill_usage_for_request(prefill, &mut measured, request)?;
    let tiers = match measured.get("k31_cache_writes") {
        Some(tiers) => [tiers[0].as_u64().unwrap(), tiers[1].as_u64().unwrap()],
        None if measured["remote_prefill_cache_creation_tokens"] == 0 => [0, 0],
        // Do not fabricate a count when measured accounting is unavailable.
        None => return Ok(()),
    };
    for (name, value) in NAMES.into_iter().zip(tiers) {
        headers.insert(name, value.to_string().parse().unwrap());
    }
    Ok(())
}

pub fn attach_mooncake_prefill_usage_for_request(
    prefill: &Value,
    params: &mut Value,
    request: &Value,
) -> Result<(), &'static str> {
    attach_mooncake_prefill_usage(prefill, params)?;
    if let Some(created) = params["remote_prefill_cache_creation_tokens"].as_u64() {
        let ttl = if prefill["type"] == "message" {
            &request["cache_control"]["ttl"]
        } else {
            &request["prompt_cache_options"]["ttl"]
        };
        params["k31_cache_writes"] = if ttl == "1h" {
            json!([0, created])
        } else {
            json!([created, 0])
        };
    }
    Ok(())
}

pub fn attach_mooncake_prefill_usage(
    prefill: &Value,
    params: &mut Value,
) -> Result<(), &'static str> {
    let usage = &prefill["usage"];
    let cached = if prefill["type"] == "message" {
        // Anthropic reports uncached, cache-read and cache-created tokens
        // separately. Only measured cache reads belong in the handoff.
        usage["input_tokens"]
            .as_u64()
            .ok_or("missing or invalid measured P input_tokens")?;
        usage["cache_read_input_tokens"]
            .as_u64()
            .ok_or("missing or invalid measured P cached_tokens")?
    } else {
        let (prompt, details, missing) = if prefill["object"] == "response" {
            (
                "input_tokens",
                "input_tokens_details",
                "missing or invalid measured P input_tokens",
            )
        } else {
            (
                "prompt_tokens",
                "prompt_tokens_details",
                "missing or invalid measured P prompt_tokens",
            )
        };
        let total = usage[prompt].as_u64().ok_or(missing)?;
        let cached = usage[details]["cached_tokens"]
            .as_u64()
            .ok_or("missing or invalid measured P cached_tokens")?;
        if cached > total {
            return Err("P cached_tokens exceeds prompt_tokens");
        }
        cached
    };
    if let Some(remote) = prefill.pointer("/kv_transfer_params/remote_prefill_cached_tokens") {
        if remote.as_u64() != Some(cached) {
            return Err("P usage and transfer metadata disagree on cached_tokens");
        }
    }
    if !params.is_object() {
        return Err("Mooncake transfer params must be an object");
    }
    if prefill["model"].as_str().is_some_and(|model| model.eq_ignore_ascii_case("kimi-k3.1-pro")) {
        let measured = if prefill["type"] == "message" {
            &usage["cache_creation_input_tokens"]
        } else if prefill["object"] == "response" {
            &usage["input_tokens_details"]["cache_write_tokens"]
        } else {
            let details = &usage["prompt_tokens_details"];
            details.get("cache_write_tokens").unwrap_or(&details["created_cache_tokens"])
        };
        let created = measured.as_u64().ok_or("missing or invalid measured P cache creation")?;
        params["remote_prefill_cache_creation_tokens"] = json!(created);
        // TTL is disabled. Neither stale lease limits nor lease write tiers
        // may constrain D. The request-aware wrapper only classifies writes.
        params.as_object_mut().unwrap().remove("k31_cache_read_limit");
        params["k31_cache_writes"] = json!([created, 0]);
    }
    params["remote_prefill_cached_tokens"] = json!(cached);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_headers_classify_measured_writes_without_enforcing_ttl() {
        use axum::http::{HeaderMap, StatusCode};
        let mut reply = json!({"model":"kimi-k3.1-pro", "object":"response",
            "usage":{"input_tokens":8192,"input_tokens_details":{
                "cached_tokens":0,"cache_write_tokens":4096}}});
        let mut headers = HeaderMap::new();
        headers.insert("msh-usage-cache-write-tokens-5m", "999".parse().unwrap());
        attach_kimi_cache_write_headers(Some(&reply), &mut headers, StatusCode::OK, &json!({})).unwrap();
        assert_eq!(headers["msh-usage-cache-write-tokens-5m"], "4096");
        assert_eq!(headers["msh-usage-cache-write-tokens-1h"], "0");
        reply["kv_transfer_params"] = json!({"k31_cache_read_limit":0,"k31_cache_writes":[0,4096]});
        let request = json!({"prompt_cache_options":{"mode":"implicit","ttl":"1h"}});
        attach_kimi_cache_write_headers(Some(&reply), &mut headers, StatusCode::OK, &request).unwrap();
        assert_eq!(headers["msh-usage-cache-write-tokens-5m"], "0");
        assert_eq!(headers["msh-usage-cache-write-tokens-1h"], "4096");
        attach_kimi_cache_write_headers(Some(&reply), &mut headers, StatusCode::BAD_REQUEST, &request).unwrap();
        assert!(headers.is_empty());
        reply["usage"]["input_tokens_details"]["cache_write_tokens"] = json!(0);
        attach_kimi_cache_write_headers(Some(&reply), &mut headers, StatusCode::OK, &request).unwrap();
        assert_eq!(headers["msh-usage-cache-write-tokens-5m"], "0");
        assert_eq!(headers["msh-usage-cache-write-tokens-1h"], "0");
    }
    fn response(cached: Value) -> Value {
        json!({"usage":{"prompt_tokens":80000,"prompt_tokens_details":{"cached_tokens":cached}}})
    }
    #[test]
    fn messages_uses_only_measured_cache_reads() {
        let mut reply = json!({"type":"message", "usage":{"input_tokens":2, "cache_creation_input_tokens":6}});
        let mut params = json!({});
        assert!(attach_mooncake_prefill_usage(&reply, &mut params).is_err());
        for read in [0, 23] {
            reply["usage"]["cache_read_input_tokens"] = json!(read);
            attach_mooncake_prefill_usage(&reply, &mut params).unwrap();
            assert_eq!(params["remote_prefill_cached_tokens"], read);
        }
        reply["kv_transfer_params"] = json!({"remote_prefill_cached_tokens":29});
        assert!(attach_mooncake_prefill_usage(&reply, &mut params).is_err());
    }
    #[test] fn cold_zero_is_observed_not_fabricated() {
        let mut p=json!({"transfer_id":"abc","remote_engine_id":"P0"});
        attach_mooncake_prefill_usage(&response(json!(0)),&mut p).unwrap();
        assert_eq!(p,json!({"transfer_id":"abc","remote_engine_id":"P0","remote_prefill_cached_tokens":0}));
    }
    #[test]
    fn accounting_drops_lease_bounds_and_uses_only_measured_total() {
        let mut reply = json!({"model":"kimi-k3.1-pro","usage":{"prompt_tokens":8193,
            "prompt_tokens_details":{"cached_tokens":4096,"cache_write_tokens":4096}},
            "kv_transfer_params":{"k31_cache_read_limit":4096,"k31_cache_writes":[0,4096]}});
        let mut transfer = json!({});
        attach_mooncake_prefill_usage(&reply, &mut transfer).unwrap();
        assert!(transfer.get("k31_cache_read_limit").is_none());
        assert_eq!(transfer["k31_cache_writes"], json!([4096,0]));
        reply["kv_transfer_params"]["k31_cache_writes"] = json!([4096,4096]);
        attach_mooncake_prefill_usage_for_request(&reply, &mut transfer,
            &json!({"prompt_cache_options":{"ttl":"1h"}})).unwrap();
        assert_eq!(transfer["k31_cache_writes"], json!([0,4096]));
        assert!(transfer.get("k31_cache_read_limit").is_none());
    }
    #[test]
    fn forwards_verified_cache_creation_from_opted_in_prefills() {
        for mut reply in [
            json!({"usage":{"prompt_tokens":64,"prompt_tokens_details":{"cached_tokens":0,"cache_write_tokens":56}}}),
            json!({"object":"response","usage":{"input_tokens":64,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":56}}}),
            json!({"type":"message","usage":{"input_tokens":8,"cache_read_input_tokens":0,"cache_creation_input_tokens":56}}),
        ] {
            reply["model"] = json!("kimi-k3.1-pro");
            let mut params = json!({});
            attach_mooncake_prefill_usage(&reply, &mut params).unwrap();
            assert_eq!(params["remote_prefill_cache_creation_tokens"], 56);
            assert_eq!(params["k31_cache_writes"], json!([56, 0]));
            assert!(params.get("k31_cache_read_limit").is_none());
            reply["model"] = json!("deepseek-v4.1-flash");
            let mut ds = json!({});
            attach_mooncake_prefill_usage(&reply, &mut ds).unwrap();
            assert!(ds.get("remote_prefill_cache_creation_tokens").is_none());
        }
    }
    #[test] fn warm_uses_exact_measured_count() {
        let mut p=json!({});attach_mooncake_prefill_usage(&response(json!(78400)),&mut p).unwrap();
        assert_eq!(p["remote_prefill_cached_tokens"],78400);
    }
    #[test] fn missing_usage_fails_closed() {
        assert!(attach_mooncake_prefill_usage(&json!({}),&mut json!({})).is_err());
    }
    #[test] fn missing_cache_details_fails_closed() {
        assert!(attach_mooncake_prefill_usage(&json!({"usage":{"prompt_tokens":80000}}),&mut json!({})).is_err());
    }
    #[test] fn negative_rejected() {
        assert!(attach_mooncake_prefill_usage(&response(json!(-1)),&mut json!({})).is_err());
    }
    #[test] fn string_rejected() {
        assert!(attach_mooncake_prefill_usage(&response(json!("0")),&mut json!({})).is_err());
    }
    #[test] fn float_rejected() {
        assert!(attach_mooncake_prefill_usage(&response(json!(0.0)),&mut json!({})).is_err());
    }
    #[test] fn boolean_rejected() {
        assert!(attach_mooncake_prefill_usage(&response(json!(false)),&mut json!({})).is_err());
    }
    #[test] fn greater_than_input_rejected() {
        assert!(attach_mooncake_prefill_usage(&response(json!(80001)),&mut json!({})).is_err());
    }
    #[test] fn metadata_disagreement_rejected() {
        let mut r=response(json!(0));r["kv_transfer_params"]=json!({"remote_prefill_cached_tokens":79999});
        assert!(attach_mooncake_prefill_usage(&r,&mut json!({})).is_err());
    }
    #[test] fn matching_metadata_accepted() {
        let mut r=response(json!(78400));r["kv_transfer_params"]=json!({"remote_prefill_cached_tokens":78400});
        let mut p=json!({});attach_mooncake_prefill_usage(&r,&mut p).unwrap();assert_eq!(p["remote_prefill_cached_tokens"],78400);
    }
    #[test] fn invalid_params_rejected() {
        assert!(attach_mooncake_prefill_usage(&response(json!(0)),&mut Value::Null).is_err());
    }

    fn responses(prompt: Value, cached: Value) -> Value {
        json!({"object":"response","usage":{
            "input_tokens":prompt,"input_tokens_details":{"cached_tokens":cached}}})
    }
    #[test] fn responses_cold_zero_is_measured() {
        let mut params=json!({"transfer_id":"abc","remote_engine_id":"P0"});
        attach_mooncake_prefill_usage(&responses(json!(80000),json!(0)),&mut params).unwrap();
        assert_eq!(params,json!({"transfer_id":"abc","remote_engine_id":"P0","remote_prefill_cached_tokens":0}));
    }
    #[test] fn responses_warm_uses_exact_measured_count() {
        let mut params=json!({});
        attach_mooncake_prefill_usage(&responses(json!(80000),json!(78400)),&mut params).unwrap();
        assert_eq!(params["remote_prefill_cached_tokens"],78400);
    }
    #[test] fn responses_missing_usage_fails_closed() {
        let mut params=json!({"transfer_id":"keep"});let original=params.clone();
        assert!(attach_mooncake_prefill_usage(&json!({"object":"response"}),&mut params).is_err());
        assert_eq!(params,original);
    }
    #[test] fn responses_invalid_input_tokens_rejected() {
        for input in [json!(-1),json!(0.0),json!("80000"),json!(true),Value::Null] {
            assert!(attach_mooncake_prefill_usage(&responses(input,json!(0)),&mut json!({})).is_err());
        }
    }
    #[test] fn responses_invalid_cached_tokens_rejected() {
        for cached in [json!(-1),json!(0.0),json!("0"),json!(true),json!(80001),Value::Null] {
            assert!(attach_mooncake_prefill_usage(&responses(json!(80000),cached),&mut json!({})).is_err());
        }
    }
    #[test] fn responses_missing_cache_details_rejected() {
        let r=json!({"object":"response","usage":{"input_tokens":80000}});
        assert!(attach_mooncake_prefill_usage(&r,&mut json!({})).is_err());
    }
    #[test] fn responses_cannot_fall_back_to_chat_fields() {
        let mut r=response(json!(0));r["object"]=json!("response");
        assert!(attach_mooncake_prefill_usage(&r,&mut json!({})).is_err());
        r["usage"]["input_tokens"]=json!(80000);
        assert!(attach_mooncake_prefill_usage(&r,&mut json!({})).is_err());
    }
    #[test] fn responses_matching_metadata_accepted() {
        let mut r=responses(json!(80000),json!(78400));
        r["kv_transfer_params"]=json!({"remote_prefill_cached_tokens":78400});
        let mut params=json!({});attach_mooncake_prefill_usage(&r,&mut params).unwrap();
        assert_eq!(params["remote_prefill_cached_tokens"],78400);
    }
    #[test] fn responses_metadata_disagreement_rejected() {
        let mut r=responses(json!(80000),json!(78400));
        r["kv_transfer_params"]=json!({"remote_prefill_cached_tokens":0});
        assert!(attach_mooncake_prefill_usage(&r,&mut json!({})).is_err());
    }
    #[test] fn chat_cannot_use_responses_cache_details() {
        let r=json!({"object":"chat.completion","usage":{
            "prompt_tokens":80000,"input_tokens_details":{"cached_tokens":0}}});
        assert!(attach_mooncake_prefill_usage(&r,&mut json!({})).is_err());
    }
}
