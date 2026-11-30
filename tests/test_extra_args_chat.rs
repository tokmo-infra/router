//! Tests that unknown/extra fields in ChatCompletionRequest are preserved through serde roundtrip.
use serde_json::json;
use vllm_router_rs::protocols::spec::ChatCompletionRequest;

#[test]
fn kimi_dynamic_declarations_survive_without_content_or_hoisting() {
    let tool = json!({"type":"function","function":{
        "name":"Calculator","description":"Calculate an expression",
        "parameters":{"type":"object","properties":{"expr":{"type":"string"}},"required":["expr"]},
        "strict":true
    }});
    let original = json!({"model":"kimi-k3.1-pro","tool_choice":"required", "messages":[
        {"role":"user","content":"Compute 23 * 47"},
        {"role":"system","tools":[tool.clone()]}
    ]});
    let request: ChatCompletionRequest = serde_json::from_value(original.clone()).unwrap();
    let forwarded = serde_json::to_value(&request).unwrap();
    assert_eq!(forwarded["messages"], original["messages"]);
    assert!(forwarded.get("tools").is_none());
    let routing = request.extract_full_history_routing_text();
    assert!(routing.find("user:").unwrap() < routing.find("system_tools:").unwrap());
    assert!(routing.contains("Calculator"));
}

#[test]
fn partial_history_and_strict_function_metadata_reach_backend() {
    let input = json!({"model":"kimi-k3.1-pro","messages":[
        {"role":"user","content":"Compute 2+2","partial":false},
        {"role":"assistant","content":null,"reasoning_content":"Use calculator", "tool_calls":[
            {"id":"call1","type":"function","function":{"name":"calc","arguments":"{}"}}
        ]},
        {"role":"tool","name":"calc","tool_call_id":"call1","content":"4"},
        {"role":"assistant","name":"Kimi","content":"The answer is ","partial":true}
    ],"tools":[{"type":"function","function":{
        "name":"calc","description":"Calculate","parameters":{"type":"object"},"strict":true
    }}]});
    let request: ChatCompletionRequest = serde_json::from_value(input.clone()).unwrap();
    let forwarded = serde_json::to_value(request).unwrap();
    assert_eq!(forwarded["messages"][0]["partial"], false);
    assert_eq!(forwarded["messages"][1]["reasoning"], "Use calculator");
    assert_eq!(forwarded["messages"][2], input["messages"][2]);
    assert_eq!(forwarded["messages"][3], input["messages"][3]);
    assert_eq!(forwarded["tools"], input["tools"]);
}

#[test]
fn malformed_assistant_calls_are_rejected_instead_of_silently_dropped() {
    for field in ["tool_calls", "function_call"] {
        let mut request = json!({"messages":[{"role":"assistant","content":"hello"}]});
        request["messages"][0][field] = json!(42);
        assert!(serde_json::from_value::<ChatCompletionRequest>(request).is_err());
    }
    let missing = json!({"messages":[{"role":"system"}]});
    assert!(serde_json::from_value::<ChatCompletionRequest>(missing).is_err());
}

#[test]
fn test_extra_fields_preserved_on_deserialize() {
    let json = r#"{
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 100,
        "return_token_ids": true,
        "some_custom_param": "value"
    }"#;

    let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();

    assert!(
        req.other.contains_key("return_token_ids"),
        "return_token_ids should be captured in other"
    );
    assert!(
        req.other.contains_key("some_custom_param"),
        "some_custom_param should be captured in other"
    );
    assert_eq!(
        req.other["some_custom_param"],
        serde_json::Value::String("value".to_string())
    );
}

#[test]
fn test_extra_fields_survive_roundtrip() {
    let json = r#"{
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 100,
        "return_token_ids": true
    }"#;

    let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
    let serialized = serde_json::to_string(&req).unwrap();
    let roundtrip: ChatCompletionRequest = serde_json::from_str(&serialized).unwrap();

    assert_eq!(roundtrip.other["return_token_ids"], serde_json::json!(true));
}

#[test]
fn test_extra_fields_appear_at_top_level_in_serialized_json() {
    let json = r#"{
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}],
        "return_token_ids": true
    }"#;

    let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
    let value: serde_json::Value = serde_json::to_value(&req).unwrap();

    assert!(
        value.get("return_token_ids").is_some(),
        "return_token_ids should be at the top level of the serialized JSON"
    );
    assert_eq!(value["return_token_ids"], serde_json::json!(true));
}

#[test]
fn test_no_other_fields_gives_empty_map() {
    let json = r#"{
        "model": "test-model",
        "messages": [{"role": "user", "content": "Hello"}]
    }"#;

    let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
    assert!(req.other.is_empty());
}
