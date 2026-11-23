"""Verify GLM media and prefill validation via a local Router and two HTTP stubs."""

import binascii
import contextlib
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def encode64(raw):
    return binascii.b2a_base64(raw, newline=False)


def decode64(encoded):
    raw = binascii.a2b_base64(encoded)
    assert encode64(raw).decode("ascii") == encoded
    return raw


CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
COUNT = "/v1/messages/count_tokens"
SECRET = "private-prompt-and-inline-image"


def request(path, part, model="glm-test"):
    message = {
        "role": "user",
        "content": [
            {"type": "text" if path != RESPONSES else "input_text", "text": "image?"},
            part,
        ],
    }
    return {"model": model, "input" if path == RESPONSES else "messages": [message]}


def image(path, bytes_):
    data = encode64(bytes_).decode()
    url = "data:image/png;base64," + data
    if path == CHAT:
        return {"type": "image_url", "image_url": {"url": url, "detail": "low"}}
    if path == RESPONSES:
        return {
            "type": "input_image",
            "image_url": url,
            "detail": "low",
            "uuid": "old-id",
        }
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": data},
    }


def media(path, body):
    return body["input" if path == RESPONSES else "messages"][0]["content"][1]


class Worker(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, value):
        raw = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.reply(
            200,
            {"0": {"engine_id": "local-test-prefill"}}
            if self.path == "/query"
            else {"status": "healthy"},
        )

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append((self.path, body))
        self.server.trace_ids.append(self.headers.get("x-router-request-id"))
        if body.get("model") == "missing-model":
            error = {
                "type": "NotFoundError",
                "message": f"The model missing-model does not exist. {SECRET}",
            }
            if self.path not in (MESSAGES, COUNT):
                error["param"] = "model"
            self.reply(404, {"error": error})
        elif body.get("model") == "missing-route":
            self.reply(404, {"detail": f"Not Found {SECRET}"})
        elif body.get("model", "").startswith("status-"):
            status = int(body["model"].split("-")[1])
            self.reply(
                status,
                {
                    "detail": [
                        {
                            "loc": ["body", "messages", 0, SECRET],
                            "input": SECRET,
                            "msg": SECRET,
                        }
                    ]
                },
            )
        elif self.path == COUNT:
            self.reply(200, {"input_tokens": 1})
        else:
            self.reply(
                200,
                {
                    "id": "local-test-response",
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                },
            )


def main(binary):
    small = b"opaque image bytes from upstream"
    with contextlib.ExitStack() as stack:
        p, d = (
            stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Worker))
            for _ in range(2)
        )
        for backend in (p, d):
            backend.received = []
            backend.trace_ids = []
            threading.Thread(target=backend.serve_forever, daemon=True).start()
            stack.callback(backend.shutdown)

        def run_router():
            with socket.socket() as public, socket.socket() as metrics:
                public.bind(("127.0.0.1", 0))
                metrics.bind(("127.0.0.1", 0))
                port = public.getsockname()[1]
                metrics_port = metrics.getsockname()[1]
            env = {
                **os.environ,
                "NO_PROXY": "*",
                "no_proxy": "*",
                "TOKIO_WORKER_THREADS": "2",
            }
            for key in (
                "OPENAI_API_KEY",
                "VLLM_ROUTER_PD_REUSE_PROMPT_IDS",
            ):
                env.pop(key, None)
            proc = subprocess.Popen(
                [
                    binary,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--prometheus-host",
                    "127.0.0.1",
                    "--prometheus-port",
                    str(metrics_port),
                    "--vllm-pd-disaggregation",
                    "--kv-connector",
                    "mooncake",
                    "--prefill",
                    f"http://127.0.0.1:{p.server_port}",
                    str(p.server_port),
                    "--decode",
                    f"http://127.0.0.1:{d.server_port}",
                    "--disable-retries",
                    "--prefill-policy",
                    "round_robin",
                    "--decode-policy",
                    "round_robin",
                    "--log-level",
                    "warn",
                ],
                env=env,
            )

            def stop():
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

            stack.callback(stop)

            def call(path, body=None):
                client = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
                try:
                    client.request(
                        "GET" if body is None else "POST",
                        path,
                        body=None if body is None else json.dumps(body),
                        headers={
                            "Content-Type": "application/json",
                            "x-request-id": "glm-audit-trace",
                            "x-router-request-id": "not-the-trace",
                        },
                    )
                    reply = client.getresponse()
                    if path in (CHAT, RESPONSES, MESSAGES, COUNT):
                        assert reply.getheader("x-request-id") == "glm-audit-trace"
                        if path in (MESSAGES, COUNT):
                            assert reply.getheader("request-id") == "glm-audit-trace"
                    return reply.status, reply.read()
                finally:
                    client.close()

            for _ in range(150):
                assert proc.poll() is None, "local router exited"
                try:
                    status, raw = call("/workers")
                    if (
                        status == 200
                        and len(json.loads(raw)["workers"]) == 2
                        and all(
                            worker["is_healthy"]
                            for worker in json.loads(raw)["workers"]
                        )
                    ):
                        return call
                except OSError:
                    pass
                time.sleep(0.1)
            raise AssertionError("local workers not ready")

        call = run_router()
        for path in (CHAT, RESPONSES, MESSAGES, COUNT):
            for bytes_ in (small, b"x" * (4 * 1024 * 1024 + 1)):
                original = image(path, bytes_)
                before = len(d.received)
                status, raw = call(path, request(path, original))
                assert status == 200, (path, status, raw)
                assert p.received[-1][0] == path
                assert media(path, p.received[-1][1]) == original
                if path == COUNT:
                    assert len(d.received) == before
                else:
                    assert d.received[-1][0] == path
                    assert media(path, d.received[-1][1]) == original
        # Captured from inference-gateway 58108bec's Rust prepare::request
        # and real glm-video-v1 worker, using a synthetic MOV as the source.
        fixture = Path(__file__).with_name("glm_shim_mp4_wire.json")
        for path, body in json.loads(fixture.read_text()).items():
            before = len(d.received)
            expected = media(path, body)
            status, raw = call(path, body)
            assert status == 200, (path, status, raw)
            assert p.received[-1][0] == path
            assert media(path, p.received[-1][1]) == expected
            if path == COUNT:
                assert len(d.received) == before
            else:
                assert d.received[-1][0] == path
                assert media(path, d.received[-1][1]) == expected
        for path in (CHAT, RESPONSES, MESSAGES, COUNT):
            before = len(d.received)
            status, raw = call(
                path, request(path, image(path, small), model="missing-model")
            )
            assert status == 404 and SECRET.encode() not in raw, (path, status, raw)
            error = json.loads(raw)["error"]
            assert (
                error.get("code") == "model_not_found"
                if path in (CHAT, RESPONSES)
                else error["type"] == "not_found_error"
            )
            assert len(d.received) == before and p.trace_ids[-1] == "glm-audit-trace"
            status, raw = call(
                path, request(path, image(path, small), model="missing-route")
            )
            assert (
                status == 502
                and SECRET.encode() not in raw
                and len(d.received) == before
            )
        assert all(trace == "glm-audit-trace" for trace in d.trace_ids)
        for code in (400, 413, 415, 422):
            before = len(d.received)
            status, raw = call(
                CHAT, request(CHAT, image(CHAT, small), model=f"status-{code}")
            )
            assert status == code and json.loads(raw)["error"]["param"] == "messages", (
                status,
                raw,
            )
            assert SECRET.encode() not in raw and len(d.received) == before
        status, raw = call(CHAT, request(CHAT, {"type": "bad-content"}))
        assert (
            status == 400
            and json.loads(raw)["error"]["type"] == "invalid_request_error"
        )
        for part in (
            image(CHAT, small),
            {
                "type": "image_url",
                "image_url": {"url": "https://example.invalid/a.png"},
            },
        ):
            assert call(CHAT, request(CHAT, part))[0] == 200
            assert (
                media(CHAT, p.received[-1][1]) == media(CHAT, d.received[-1][1]) == part
            )
        body = {"model": "glm-test", "input": "Explain the string input_video."}
        assert call(RESPONSES, body)[0] == 200
        assert p.received[-1][1]["input"] == d.received[-1][1]["input"] == body["input"]
        print("GLM media regression passed: opaque P/D passthrough, count, and 4xx")


if __name__ == "__main__":
    main(sys.argv[1])
