"""CPU-only single-Router regression with loopback Mooncake P/D endpoints.

Run python3 tests/elastic_pd_regression.py after cargo build --bin vllm-router.
Set TEST_ROUTER to exercise an alternate binary.
"""

import collections
import contextlib
import json
import os
import pathlib
import re
import socket
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib import error, request

base = pathlib.Path(__file__).resolve().parents[1]
binary = pathlib.Path(
    os.getenv("TEST_ROUTER", base / "target/debug/vllm-router")
).resolve()
op = request.build_opener(request.ProxyHandler({}))
model = "kimi-k3.1-pro"


def get(url):
    with op.open(url, timeout=3) as f:
        return f.read().decode()


def free():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def metric(port):
    lines = get("http://127.0.0.1:%d/metrics" % port)
    return collections.Counter(
        {
            k: float(v)
            for k, v in re.findall(
                r"^(vllm_router_(?:unc|elastic)\S+) (\S+)", lines, re.M
            )
        }
    )


def one(diff, k):
    rows = [
        dict(re.findall(r'(\w+)="([^"]+)"', key))
        for key, v in diff.items()
        if key.startswith("vllm_router_" + k + "{") and v == 1
    ]
    assert len(rows) == 1, (k, rows, dict(diff))
    return rows[0]


class Backend(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, payload, code=200):
        data = (
            json.dumps(payload).encode() if not isinstance(payload, bytes) else payload
        )
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/query":
            return self.send({"0": {"engine_id": "p" + str(self.server.node)}})
        if self.path == "/metrics":
            return self.send(b'vllm:num_requests_running{engine="0"} 0\n')
        return self.send({"status": "healthy", "data": [{"id": model}]})

    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        case = self.server.case
        n, c = case["pr"], case["cached"]
        ids = [12] * n
        params = r.get("kv_transfer_params", {})
        if self.server.role == "P":
            assert r["cache_salt"] == case["salt"] and r["stream"] is False
            assert params["do_remote_decode"] and self.server.node == case["node"]
            self.server.calls += 1
        else:
            assert params["do_remote_prefill"] and params["prompt_token_ids"] == ids
            assert params["remote_prefill_cached_tokens"] == c and params[
                "remote_engine_id"
            ] == "p" + str(case["node"])
            self.server.calls += 1
        response = {
            "object": "chat.completion",
            "model": model,
            "id": "test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "OK"},
                    "finish_reason": "length",
                }
            ],
            "usage": {
                "prompt_tokens": n,
                "prompt_tokens_details": {"cached_tokens": c, "cache_write_tokens": 0},
                "completion_tokens": 1,
                "total_tokens": n + 1,
            },
        }
        if self.server.role == "P":
            response["prompt_token_ids"] = ids
        self.send(response)


@contextlib.contextmanager
def lab(enabled, paired=False, tail=None):
    with tempfile.TemporaryDirectory(dir="/tmp") as td, contextlib.ExitStack() as stack:
        root = pathlib.Path(td)
        order = [1, 2] if paired else [1, 2, 3]
        servers = {}
        states = {}
        flags = []

        def start(key):
            server = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
            server.node = key
            server.role = "P" if key in order else "D"
            server.calls = 0
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.server_close)
            stack.callback(server.shutdown)
            servers[key] = server
            return "http://127.0.0.1:%s" % server.server_port

        for key in order:
            p = start(key)
            states[p] = str(root / str(key))
            flags.extend(["--prefill", p, str(servers[key].server_port)])
        decodes = [start(4)]
        if paired:
            decodes.append(start(5))
        for d in decodes:
            flags.extend(["--decode", d])
        (root / "credential").write_text("EMPTY\n")
        env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_ROUTER_")}
        env.update(
            NO_PROXY="*",
            no_proxy="*",
            TOKIO_WORKER_THREADS="2",
            VLLM_ROUTER_PD_REUSE_PROMPT_IDS="1",
            VLLM_ROUTER_PD_PREFILL_FORCE_LENGTH_CAP="1",
            VLLM_ROUTER_PD_ELASTIC_STATES=json.dumps(states),
        )
        env["VLLM_ROUTER_API_KEY_FILE"] = str(root / "credential")
        if paired:
            env["VLLM_ROUTER_PD_ELASTIC_PAIR_BY_ORDER"] = "1"
        if enabled == "correct":
            env["VLLM_ROUTER_PD_UNC_PEER_CORRECTION"] = "1"
        elif enabled:
            env["VLLM_ROUTER_PD_UNC_SHADOW"] = "1"
        if tail:
            env["VLLM_ROUTER_PD_UNC_LOCAL_TAIL"] = tail
        http, m = free(), free()
        url = "http://127.0.0.1:%d" % http
        log = stack.enter_context((root / "router.log").open("w+"))
        proc = subprocess.Popen(
            [
                str(binary),
                "--host",
                "127.0.0.1",
                "--port",
                str(http),
                "--prometheus-host",
                "127.0.0.1",
                "--prometheus-port",
                str(m),
                "--vllm-pd-disaggregation",
                "--kv-connector",
                "mooncake",
                *flags,
                "--prefill-policy",
                "round_robin",
                "--decode-policy",
                "round_robin",
                "--disable-retries",
                "--log-level",
                "warn",
                "--worker-startup-timeout-secs",
                "20",
            ],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        def stop():
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        stack.callback(stop)
        for _ in range(250):
            if proc.poll() is not None:
                log.seek(0)
                raise AssertionError(log.read()[-1200:])
            try:
                workers = json.loads(get(url + "/workers"))["workers"]
                if len(workers) == 4 and all(w["is_healthy"] for w in workers):
                    break
            except OSError:
                pass
            time.sleep(0.1)
        else:
            raise TimeoutError("startup")
        assert {w["url"] for w in workers if w["worker_type"] == "prefill"} == set(
            states
        )
        assert {w["url"] for w in workers if w["worker_type"] == "decode"} == set(
            decodes
        )
        seq = []

        def direct(text, salt, n, c, reject=False, append=None):
            node = order[len(seq) % len(order)]
            state = root / str(node)
            for server in servers.values():
                server.case = {"node": node, "salt": salt, "pr": n, "cached": c}
            before = metric(m)
            count = {k: s.calls for k, s in servers.items()}
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": text}],
                "chat_template_kwargs": {"thinking": False},
                "cache_salt": salt,
                "max_tokens": 6,
                "temperature": 1.0,
                "top_p": 0.95,
                "stream": False,
            }
            if append is not None:
                payload["messages"].append({"role": "assistant", "content": append})
            req = request.Request(
                url + "/v1/chat/completions",
                json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer EMPTY",
                },
            )
            if reject:
                state.write_text(
                    json.dumps(
                        dict(
                            enabled=True,
                            at=time.time(),
                            rate=60000,
                            running=[0, 0, 6000000, 0],
                            waiting=0,
                            active=1,
                            fetching=0,
                        )
                    )
                )
            try:
                with op.open(req, timeout=10) as f:
                    assert not reject and f.status == 200
                    u = json.load(f)["usage"]
                    assert (
                        u["prompt_tokens"] == n
                        and u["prompt_tokens_details"]["cached_tokens"] == c
                    )
            except error.HTTPError as e:
                if not (reject and e.code == 429):
                    raise AssertionError((e.code, e.read()[:400]))
                assert e.headers["retry-after"] == "5"
                state.unlink()
            assert all(
                s.calls
                == count[k]
                + int(not reject and k in (node, 5 if paired and node == 2 else 4))
                for k, s in servers.items()
            )
            diff = metric(m) - before
            live = one(
                diff, "elastic_rejected_total" if reject else "unc_completed_total"
            )
            seq.append((node, 429 if reject else 200, live, n, c))
            if not enabled:
                assert not any("unc_shadow_" in k for k in diff)
                return live
            pred = one(diff, "unc_shadow_predictions_total")
            assert pred.pop("decision") == ("reject" if reject else "admit")
            if reject:
                assert live["bucket"] == pred["bucket"]
                assert not any("completed_total" in k for k in diff)
                return pred
            row = one(diff, "unc_shadow_completed_total")
            assert row == dict(pred, actual=row["actual"])
            if enabled == "correct":
                row["applied"] = live["bucket"]
                assert live["actual"] == row["actual"]
                if tail and append is not None:
                    observed = one(diff, "unc_local_tail_total")
                    assert observed == {
                        "base": "M",
                        "candidate": "S",
                        "actual": "S",
                        "applied": live["bucket"],
                    }, observed
            else:
                assert live == {"bucket": row["bucket"], "actual": row["actual"]}
            return row

        yield direct, seq


def exercise(mode, paired):
    with lab(mode, paired) as (call, seq):
        text = " apple" * 12000
        a = call(text, "cold", 12000, 0)
        b = call(text, "cold", 12000, 11776)
        if not paired:
            call(text, "cold", 12000, 11776)
        c = call(text, "cold", 12000, 11776)
        d = call(text, "another", 12000, 0, True)
        e = call(text, "another", 12000, 0)
        if mode:
            assert a["source"] == "cold"
            assert b["source"] == "peer" and b["candidate"] == "S"
            assert c["source"] == "local"
            assert e["source"] == "cold"
        if mode == "correct":
            assert [a["applied"], b["applied"], c["applied"], e["applied"]] == [
                "L",
                "S",
                "S",
                "L",
            ]
        else:
            assert b["bucket"] == "L"
        assert d["bucket"] == "L"
        assert [x[1] for x in seq][-2:] == [429, 200]
        return seq


def local_tail(mode, paired):
    with lab("correct", paired, tail=mode) as (call, seq):
        text = " apple" * 1280
        call(text, "chat", 1070, 0)
        # Rotate through all other lanes without warming this prefix there.
        for i in range(1 if paired else 2):
            call("other", "other" + str(i), 12, 0)
        r = call(text, "chat", 2700, 1024, append=" orange" * 1620)
        assert r["source"] == "local" and r["actual"] == "S"
        assert r["applied"] == ("S" if mode == "apply" else "M"), r
        return [(node, code, n, c) for node, code, _, n, c in seq]


if __name__ == "__main__":
    for paired in (False, True):
        control = exercise(False, paired)
        assert exercise("shadow", paired) == control
        exercise("correct", paired)
        assert local_tail("observe", paired) == local_tail("apply", paired)
        print("PASS", "paired 2P2D" if paired else "shared 3P1D")
