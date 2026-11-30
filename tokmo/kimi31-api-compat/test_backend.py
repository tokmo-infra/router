"""CPU regression tests against the installed backend and native model tokenizer.

Run: K31_MODEL_PATH=/model python3 -m unittest discover -s /work/kimi31-api-compat -v
"""

from copy import deepcopy
import os
from types import SimpleNamespace
import unittest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.kimi_k31 import validate_k31_request
from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import parse_chat_messages
from vllm.renderers.kimi_k3 import (
    _apply_k31_partial_template,
    _normalize_k3_tool_messages,
)


def tool(name="Calculator"):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "Evaluate one arithmetic expression",
            "parameters": {
                "type": "object",
                "properties": {"expr": {"type": "string"}},
                "required": ["expr"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }


def payload(**overrides):
    result = {
        "model": "kimi-k3.1-pro",
        "messages": [
            {"role": "user", "content": "Use 50 litres for 600 km. Calculate L/100km."},
            {"role": "system", "tools": [tool()]},
        ],
        "tool_choice": "required",
    }
    result.update(overrides)
    return result


class RequestTests(unittest.TestCase):
    def test_original_request_nonstream_options(self):
        raw = payload(stream=False, stream_options={"include_usage": True})
        before = deepcopy(raw)
        request = ChatCompletionRequest(**raw)
        self.assertEqual(raw, before)
        self.assertEqual(len(request.tools), 1)
        self.assertIsNone(request.template_tools)
        self.assertIsNone(request.stream_options)
        self.assertNotIn("content", request.messages[-1])

    def test_roundtrip_does_not_hoist_tools(self):
        for global_tools in (None, [tool("search_tools")], [tool()]):
            with self.subTest(global_tools=global_tools):
                request = ChatCompletionRequest(**payload(tools=global_tools))
                for _ in range(3):
                    dumped = request.model_dump(exclude_none=True)
                    self.assertEqual(
                        len(dumped.get("tools") or []), len(global_tools or [])
                    )
                    self.assertIn("tools", dumped["messages"][-1])
                    request = ChatCompletionRequest(**dumped)
                self.assertEqual(
                    len(request.tools),
                    2
                    if global_tools
                    and global_tools[0]["function"]["name"] != "Calculator"
                    else 1,
                )

    def test_stream_usage_and_strict_are_preserved(self):
        for usage in (True, False):
            request = ChatCompletionRequest(
                **payload(stream=True, stream_options={"include_usage": usage})
            )
            self.assertEqual(request.stream_options.include_usage, usage)
            self.assertTrue(request.tools[0].function.strict)

    def test_tools_choices_and_default(self):
        for choice in ("auto", "none", "required"):
            self.assertEqual(
                ChatCompletionRequest(**payload(tool_choice=choice)).tool_choice, choice
            )
        raw = payload()
        raw.pop("tool_choice")
        self.assertEqual(ChatCompletionRequest(**raw).tool_choice, "auto")

    def test_invalid_dynamic_declarations(self):
        invalid = [
            {"role": "user", "content": "hi", "tools": [tool()]},
            {"role": "system", "tools": []},
            {"role": "system", "tools": "bad"},
            {
                "role": "system",
                "tools": [{"type": "function", "function": {"name": "x"}}],
            },
            {"role": "system", "content": "ignored text", "tools": [tool()]},
        ]
        for message in invalid:
            with self.subTest(message=message), self.assertRaises(
                (ValueError, VLLMValidationError)
            ):
                ChatCompletionRequest(**payload(messages=[message]))

    def test_conflicting_definitions(self):
        changed = tool()
        changed["function"]["description"] = "different"
        with self.assertRaises((ValueError, VLLMValidationError)):
            ChatCompletionRequest(**payload(tools=[changed]))

    def test_partial_and_reasoning_roundtrip(self):
        request = ChatCompletionRequest(
            **payload(
                messages=[
                    {"role": "user", "content": "continue"},
                    {
                        "role": "assistant",
                        "content": "Hello",
                        "partial": True,
                        "name": "Kimi",
                        "reasoning_content": "retained",
                    },
                ],
                tool_choice="none",
            )
        )
        self.assertTrue(request.continue_final_message)
        self.assertFalse(request.add_generation_prompt)
        self.assertEqual(request.messages[-1]["reasoning"], "retained")
        self.assertTrue(request.model_dump()["messages"][-1]["partial"])

    def test_invalid_partial(self):
        for messages in (
            [{"role": "user", "content": "hi", "partial": True}],
            [
                {"role": "assistant", "content": "x", "partial": True},
                {"role": "user", "content": "y"},
            ],
            [{"role": "assistant", "content": "x", "partial": "true"}],
        ):
            with self.subTest(messages=messages), self.assertRaises(
                (ValueError, VLLMValidationError)
            ):
                ChatCompletionRequest(**payload(messages=messages, tool_choice="none"))

    def test_partial_constraints_fail_explicitly(self):
        messages = [{"role": "assistant", "content": "{", "partial": True}]
        for extra in (
            {"response_format": {"type": "json_object"}},
            {"tools": [tool()], "tool_choice": "auto"},
        ):
            with self.subTest(extra=extra), self.assertRaises(
                (ValueError, VLLMValidationError)
            ):
                ChatCompletionRequest(model="kimi-k3.1-pro", messages=messages, **extra)

    def test_previous_k31_parameter_alignment(self):
        for effort in ("low", "high", "max"):
            request = ChatCompletionRequest(
                **payload(
                    reasoning_effort=effort,
                    temperature=1,
                    top_p=0.95,
                    n=1,
                    presence_penalty=0,
                    frequency_penalty=0,
                )
            )
            validate_k31_request(request, effort)
        for key, value in (
            ("temperature", 0.5),
            ("top_p", 0.8),
            ("n", 2),
            ("presence_penalty", 1),
            ("frequency_penalty", 1),
            ("thinking", {"type": "disabled"}),
        ):
            with self.subTest(key=key), self.assertRaises(
                (ValueError, VLLMValidationError)
            ):
                request = ChatCompletionRequest(**payload(**{key: value}))
                validate_k31_request(request, None)
        for effort in ("medium", "none"):
            with self.subTest(effort=effort), self.assertRaises(
                (ValueError, VLLMValidationError)
            ):
                request = ChatCompletionRequest(**payload(reasoning_effort=effort))
                validate_k31_request(request, effort)

    def test_non_k31_stream_validation_unchanged(self):
        with self.assertRaises((ValueError, VLLMValidationError)):
            ChatCompletionRequest(
                model="another-model",
                messages=[{"role": "user", "content": "hi"}],
                stream=False,
                stream_options={"include_usage": True},
            )

    def test_response_format_and_cache_extensions(self):
        request = ChatCompletionRequest(
            **payload(
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {"value": {"type": "number"}},
                            "required": ["value"],
                            "additionalProperties": False,
                        },
                    },
                },
                prompt_cache={"mode": "implicit", "ttl": "1h"},
                max_completion_tokens=512,
            )
        )
        self.assertTrue(request.response_format.json_schema.strict)
        self.assertEqual(request.max_completion_tokens, 512)
        self.assertEqual(request.model_dump()["prompt_cache"]["ttl"], "1h")


class NativeTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tokenizer = AutoTokenizer.from_pretrained(
            os.environ.get("K31_MODEL_PATH", "/model"), trust_remote_code=True
        )
        cls.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="kimi_k31"),
            is_multimodal_model=False,
            multimodal_config=None,
            allowed_local_media_path="",
            allowed_media_domains=None,
            enable_prompt_embeds=False,
        )

    def conversation(self, messages):
        request = ChatCompletionRequest(
            **payload(messages=messages, tool_choice="none")
        )
        return parse_chat_messages(
            request.messages, self.model_config, content_format="string"
        )[0]

    def test_dynamic_declaration_reaches_native_encoder(self):
        request = ChatCompletionRequest(**payload())
        conversation = self.conversation(request.messages)
        self.assertEqual(conversation[-1]["tools"][0]["function"]["name"], "Calculator")
        ids = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            thinking=True,
            thinking_effort="low",
            add_generation_prompt=True,
            tool_choice="required",
        )
        text = self.tokenizer.decode(ids)
        self.assertIn("Calculator", text)
        self.assertGreater(text.index("Calculator"), text.index("50 litres"))
        base = self.tokenizer.apply_chat_template(
            conversation[:-1],
            tokenize=True,
            thinking=True,
            thinking_effort="low",
            add_generation_prompt=False,
        )
        self.assertEqual(ids[: len(base)], base)

    def test_tools_history_and_reversed_results(self):
        calls = [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": "Calculator", "arguments": '{"expr":"1+1"}'},
            }
            for i in range(2)
        ]
        messages = payload()["messages"] + [
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "need calculation",
                "tool_calls": calls,
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "2"},
            {"role": "tool", "tool_call_id": "call_0", "content": "2"},
        ]
        conversation = _normalize_k3_tool_messages(
            self.conversation(messages), strict_tool_ids=True
        )
        self.assertEqual(
            [m["tool_call_id"] for m in conversation[-2:]], ["call_0", "call_1"]
        )
        self.assertEqual(conversation[-3]["reasoning_content"], "need calculation")
        for bad in (
            messages[:-1],
            messages[:-2],
            messages[:-1] + [messages[-2]],
            messages[:-1]
            + [{"role": "tool", "tool_call_id": "unknown", "content": "2"}],
        ):
            with self.subTest(bad=bad), self.assertRaises(
                (ValueError, VLLMValidationError)
            ):
                _normalize_k3_tool_messages(
                    self.conversation(bad), strict_tool_ids=True
                )

    def test_partial_prefix_uses_native_open_response(self):
        for prefix in ("Dear customer,", "", "<|end_of_msg|> is ordinary text"):
            messages = [
                {"role": "user", "content": "continue"},
                {
                    "role": "assistant",
                    "name": "Kimi",
                    "content": prefix,
                    "partial": True,
                },
            ]
            conversation = self.conversation(messages)
            self.assertTrue(conversation[-1]["partial"])
            ids = _apply_k31_partial_template(
                self.tokenizer,
                conversation,
                {
                    "tokenize": True,
                    "thinking": True,
                    "thinking_effort": "low",
                    "continue_final_message": True,
                },
            )
            self.assertTrue(self.tokenizer.decode(ids).endswith(prefix))
            self.assertNotEqual(
                ids[-1], self.tokenizer.convert_tokens_to_ids("<|end_of_msg|>")
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
