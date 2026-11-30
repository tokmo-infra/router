"""Bounded real-model acceptance for the public Chat API or split render path."""

import argparse
from copy import deepcopy
import json
import time
import urllib.error
import urllib.request
import uuid

MODEL = "kimi-k3.1-pro"
TOOL = {
    "type": "function",
    "function": {
        "name": "Calculator",
        "description": "Calculate an arithmetic expression",
        "parameters": {
            "type": "object",
            "properties": {"expr": {"type": "string"}},
            "required": ["expr"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}
MESSAGES = [
    {
        "role": "user",
        "content": "Use Calculator: 50 litres for 600 km. Calculate litres per 100 km.",
    },
    {"role": "system", "tools": [TOOL]},
]
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def post(base, path, body):
    req = urllib.request.Request(
        base.rstrip("/") + path,
        json.dumps(body).encode(),
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer EMPTY",
            "X-Request-ID": "k31-api-compat-" + uuid.uuid4().hex,
        },
    )
    try:
        with HTTP.open(req, timeout=180) as response:
            text = response.read().decode()
            if not body.get("stream"):
                return response.status, json.loads(text)
            events = [
                line[5:].strip()
                for line in text.splitlines()
                if line.startswith("data:")
            ]
            assert events[-1] == "[DONE]", text[-1000:]
            chunks = [json.loads(line) for line in events[:-1]]
            assert not any("error" in chunk for chunk in chunks), chunks
            message, calls, finish = (
                {"role": "assistant", "content": "", "reasoning_content": ""},
                {},
                None,
            )
            for chunk in chunks:
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    for field in ("content", "reasoning_content"):
                        message[field] += delta.get(field) or ""
                    for item in delta.get("tool_calls") or []:
                        call = calls.setdefault(
                            item["index"],
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if item.get("id"):
                            call["id"] = item["id"]
                        for field in ("name", "arguments"):
                            call["function"][field] += (
                                item.get("function", {}).get(field) or ""
                            )
                    finish = choice.get("finish_reason") or finish
            if calls:
                message["tool_calls"] = [calls[i] for i in sorted(calls)]
            usages = [c["usage"] for c in chunks if isinstance(c.get("usage"), dict)]
            assert len(usages) == int(
                body.get("stream_options", {}).get("include_usage", False)
            ), usages
            return response.status, {
                "choices": [{"message": message, "finish_reason": finish}],
                "usage_frames": len(usages),
            }
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def run(args):
    rows = []

    def request(label, body, expected=200):
        body = {
            "model": MODEL,
            "max_tokens": 512,
            "reasoning_effort": "low",
            **deepcopy(body),
        }
        start = time.monotonic()
        if args.generate_base:
            status, rendered = post(args.base, "/v1/chat/completions/render", body)
            if status == 200:
                status, generated = post(
                    args.generate_base, "/inference/v1/generate", rendered
                )
                assert status == 200, generated
                status, result = post(
                    args.base,
                    "/v1/chat/completions/derender",
                    {
                        "model": MODEL,
                        "generate_response": generated,
                        "prompt_token_ids": rendered["token_ids"],
                        "chat_request": body,
                    },
                )
            else:
                result = rendered
        else:
            status, result = post(args.base, "/v1/chat/completions", body)
        assert status == expected, (label, status, result)
        row = {
            "case": label,
            "http": status,
            "seconds": round(time.monotonic() - start, 3),
        }
        if status == 200:
            choice = result["choices"][0]
            assert choice["finish_reason"] != "length", (label, result)
            message = choice["message"]
            row.update(
                finish=choice["finish_reason"],
                tool_calls=len(message.get("tool_calls") or []),
                content=message.get("content"),
                usage=result.get("usage"),
                usage_frames=result.get("usage_frames"),
            )
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        return result

    body = {
        "messages": MESSAGES,
        "tool_choice": "required",
        "stream": False,
        "stream_options": {"include_usage": True},
    }
    result = request("dynamic-required-with-nonstream-options", body)
    message = result["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    assert calls and calls[0]["function"]["name"] == "Calculator", result
    assert isinstance(json.loads(calls[0]["function"]["arguments"])["expr"], str)
    history = (
        MESSAGES
        + [message]
        + [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": "8.333333333333 litres per 100 km",
            }
            for call in calls
        ]
    )
    answer = request(
        "dynamic-tool-result-continuation", {"messages": history, "tool_choice": "none"}
    )
    assert "8.33" in answer["choices"][0]["message"]["content"], answer
    partial = request(
        "partial-assistant-prefix",
        {
            "messages": [
                {
                    "role": "user",
                    "content": "What is 6 times 7? Complete the sentence with just the number.",
                },
                {
                    "role": "assistant",
                    "name": "Kimi",
                    "content": "The result is ",
                    "partial": True,
                },
            ]
        },
    )
    content = partial["choices"][0]["message"]["content"]
    assert "42" in content and not content.startswith("The result is"), partial
    for label, extra in (
        ("dynamic-auto", {"tool_choice": "auto"}),
        (
            "global-and-dynamic",
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "search_tools",
                            "description": "Search tool inventory",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ]
            },
        ),
    ):
        result = request(label, {**body, **extra})
        message = result["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if label == "dynamic-auto":
            # Official auto semantics permit either a tool call or a direct
            # answer. Only required (including the mixed-tools case) mandates
            # tool_calls: https://platform.kimi.ai/docs/guide/use-tool-choice
            if calls:
                assert all(call["function"]["name"] == "Calculator" for call in calls)
                for call in calls:
                    assert isinstance(
                        json.loads(call["function"]["arguments"])["expr"], str
                    )
            else:
                assert "8.33" in (message.get("content") or ""), result
        else:
            assert calls, result
    result = request("dynamic-none", {**body, "tool_choice": "none"})
    assert not result["choices"][0]["message"].get("tool_calls"), result
    if not args.generate_base:
        # K31 sampling policy is applied by the Chat serving endpoint; the
        # generic render/token-generation endpoints do not apply that policy.
        for key, value in (
            ("temperature", 0.5),
            ("reasoning_effort", "medium"),
            ("thinking", {"type": "disabled"}),
        ):
            request("reject-" + key, {**body, key: value}, 400)
    request(
        "reject-incomplete-dynamic-tool",
        {
            **body,
            "messages": [
                {
                    "role": "system",
                    "tools": [{"type": "function", "function": {"name": "Calculator"}}],
                }
            ],
        },
        400,
    )
    request(
        "reject-missing-tool-result",
        {"messages": MESSAGES + [message], "tool_choice": "none"},
        400,
    )
    if not args.generate_base:
        for usage in (None, False, True):
            stream = {**body, "stream": True}
            stream.pop("stream_options", None)
            if usage is not None:
                stream["stream_options"] = {"include_usage": usage}
            result = request("dynamic-sse-usage-" + str(usage), stream)
            streamed = result["choices"][0]["message"].get("tool_calls") or []
            assert (
                streamed and json.loads(streamed[0]["function"]["arguments"])["expr"]
            ), result
    print(
        json.dumps(
            {
                "passed": len(rows),
                "base": args.base,
                "mode": "split" if args.generate_base else "chat",
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("--generate-base")
    run(parser.parse_args())
