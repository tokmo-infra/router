"""CPU-only Mooncake PD handoff regression against a built router binary.

Run with --binary /path/to/vllm-router --output /new/result.json.
Fake P2/D8 endpoints validate engine rank, token IDs and measured cache usage.
No model, GPU, external network or production endpoints are used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--requests', type=int, default=256)
    parser.add_argument('--concurrency', type=int, default=128)
    args = parser.parse_args()
    output = Path(args.output)
    assert not output.exists(), output
    assert args.requests >= 4 and args.concurrency > 0
    tokens = list(range(131072))
    cached = 120000
    published, handoffs, errors, ranks = {}, [], [], set()
    lock = threading.Lock()
    bootstrap = {'generation': 0, 'failure': None, 'failure_calls': 0}
    counts = {'query': 0, 'P': 0, 'D': 0}
    responses = {}
    for bad in (False, True):
        responses[bad] = json.dumps({
            'id': 'fake-prefill', 'object': 'chat.completion', 'model': 'handoff-test',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'P'},
                         'finish_reason': 'length'}],
            'prompt_token_ids': [True] if bad else tokens,
            'usage': {'prompt_tokens': len(tokens), 'completion_tokens': 1,
                      'total_tokens': len(tokens) + 1,
                      'prompt_tokens_details': {'cached_tokens': cached}},
        }, separators=(',', ':')).encode()

    class Backend(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_):
            pass

        def reply(self, body, content_type='application/json', status=200):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/query':
                with lock:
                    generation, failure = bootstrap['generation'], bootstrap['failure']
                    counts['query'] += 1
                    bootstrap['failure_calls'] += 1
                    failure_call = bootstrap['failure_calls']
                if (failure in ('fin-always', 'rst-always') or
                        failure in ('fin-once', 'rst-once', 'fin-then-timeout') and failure_call == 1):
                    if failure == 'fin-then-timeout':
                        time.sleep(1.2)
                    self.close_connection = True
                    if failure.startswith('rst'):
                        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                                   struct.pack('ii', 1, 0))
                    else:
                        self.connection.shutdown(socket.SHUT_WR)
                    self.connection.close()
                    return
                if failure == 'http':
                    self.reply(b'{}', status=503)
                    return
                if failure in ('timeout', 'fin-then-timeout'):
                    time.sleep(3)
                if failure == 'truncated-body':
                    self.send_response(200)
                    self.send_header('Content-Length', '100')
                    self.end_headers()
                    self.wfile.write(b'{')
                    self.wfile.flush()
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_WR)
                    return
                body = json.dumps({str(i): {'engine_id': f'engine-{i}-g{generation}'}
                                   for i in range(2)}).encode()
                if failure == 'missing-rank':
                    body = b'{"99":{"engine_id":"wrong-rank"}}'
                elif failure == 'empty-id':
                    body = b'{"0":{"engine_id":""},"1":{"engine_id":""}}'
                elif failure == 'invalid-json':
                    body = b'not-json'
            elif self.path == '/metrics':
                body = '\n'.join(f'vllm:num_requests_running{{engine="{i}"}} 0'
                                 for i in range(self.server.ranks)).encode()
            else:
                body = b'{"status":"healthy","data":[{"id":"handoff-test"}]}'
            try:
                self.reply(body)
            except (BrokenPipeError, ConnectionResetError):
                # Expected when the bounded bootstrap query times out.
                pass

        def do_POST(self):
            arrived = time.monotonic()
            try:
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                request_id = self.headers['X-Request-Id']
                assert re.fullmatch(r'[0-9a-f]{32}', request_id), 'unexpected worker ID format'
                with lock:
                    counts[self.server.role] += 1
                if self.server.role == 'P':
                    assert body['stream'] is False
                    assert body['max_tokens'] == 1
                    assert body['min_tokens'] == 1 and body['ignore_eos'] is True
                    assert body['return_token_ids'] is True
                    assert body['stop'] is None and body['stop_token_ids'] == []
                    assert body['kv_transfer_params']['do_remote_decode'] is True
                    rank = self.headers.get('X-data-parallel-rank', '0')
                    with lock:
                        assert request_id not in published
                        published[request_id] = (time.monotonic(), rank, bootstrap['generation'],
                                                 body['kv_transfer_params']['transfer_id'])
                    self.reply(responses[body['messages'][0]['content'] == 'invalid-ids'])
                    return
                params = body['kv_transfer_params']
                ids = params['prompt_token_ids']
                assert ids == tokens
                assert body['max_tokens'] == 8 and body['min_tokens'] == 2
                assert body['ignore_eos'] is False
                assert body['stop'] == ['caller-stop'] and body['stop_token_ids'] == [271]
                assert params['remote_prefill_cached_tokens'] == cached
                assert params['do_remote_prefill'] is True
                assert params['transfer_id'].startswith('xfer-')
                assert body.get('return_token_ids') is not True
                with lock:
                    start, rank, generation, transfer_id = published[request_id]
                    assert params['transfer_id'] == transfer_id
                    expected = f'engine-{rank}-g{generation}'
                    assert params['remote_engine_id'] == expected, (params['remote_engine_id'], expected)
                    ranks.add(rank)
                    handoffs.append(arrived - start)
                result = {'id': 'chatcmpl-' + request_id, 'object': 'chat.completion', 'model': 'handoff-test',
                          'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'},
                                       'finish_reason': 'stop'}],
                          'usage': {'prompt_tokens': len(tokens), 'completion_tokens': 1,
                                    'total_tokens': len(tokens) + 1,
                                    'prompt_tokens_details': {'cached_tokens': cached}}}
                self.reply(json.dumps(result).encode())
            except Exception as error:
                with lock:
                    errors.append(repr(error))
                self.reply(json.dumps({'error': repr(error)}).encode(), status=500)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 1024

    servers = []
    for role, n in [('P', 2), ('D', 8)]:
        server = Server(('127.0.0.1', 0), Backend)
        server.role, server.ranks = role, n
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)

    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = {**os.environ, 'NO_PROXY': '*', 'no_proxy': '*',
           'VLLM_ROUTER_PD_REUSE_PROMPT_IDS': '1',
           'VLLM_ROUTER_PD_PREFILL_FORCE_LENGTH_CAP': '1',
           'TOKIO_WORKER_THREADS': '16'}
    report = {'passed': False, 'scope': 'CPU fake Mooncake P2/D8; no production requests',
              'requests': args.requests, 'concurrency': args.concurrency,
              'input_chars': 262144, 'prompt_token_ids': len(tokens)}
    started = time.monotonic()
    with output.with_suffix('.log').open('x') as log:
        proc = subprocess.Popen([
            args.binary, '--host', '127.0.0.1', '--port', str(port),
            '--vllm-pd-disaggregation', '--kv-connector', 'mooncake',
            '--prefill', f'http://127.0.0.1:{servers[0].server_port}', str(servers[0].server_port),
            '--decode', f'http://127.0.0.1:{servers[1].server_port}',
            '--prefill-policy', 'round_robin', '--decode-policy', 'round_robin',
            '--max-concurrent-requests', str(max(256, args.concurrency)),
            '--disable-retries', '--api-key', 'EMPTY', '--log-level', 'warn',
            '--worker-startup-timeout-secs', '20', '--request-timeout-secs', '90',
        ], env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(200):
                assert proc.poll() is None, 'Router exited during startup'
                try:
                    with op.open(f'http://127.0.0.1:{port}/workers', timeout=1) as response:
                        workers = json.load(response)['workers']
                    if len(workers) == 10 and all(w['is_healthy'] for w in workers):
                        break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(.1)
            else:
                raise TimeoutError('Expected 2 P and 8 D healthy workers')

            def call(content):
                body = {'model': 'handoff-test', 'messages': [{'role': 'user', 'content': content}],
                        'stream': False, 'max_tokens': 8, 'min_tokens': 2,
                        'ignore_eos': False, 'stop': ['caller-stop'], 'stop_token_ids': [271]}
                req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',
                                             data=json.dumps(body).encode(),
                                             headers={'Content-Type': 'application/json',
                                                      'Authorization': 'Bearer EMPTY'})
                with op.open(req, timeout=95) as response:
                    result = json.load(response)
                assert re.fullmatch(r'chatcmpl-[0-9a-f]{32}', result['id'])
                assert result['choices'][0]['message']['content'] == 'OK'
                assert result['usage']['prompt_tokens_details']['cached_tokens'] == cached

            # Keep the HTTP address and Router process unchanged while P restarts.
            # D rejects a startup-cached engine ID even though P's health is OK.
            with lock:
                healthy_counts = counts.copy()
            split = max(1, args.requests // 2)
            for generation, cases in [(0, range(split)), (1, range(split, args.requests))]:
                with lock:
                    bootstrap['generation'] = generation
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    list(pool.map(call, (f'case-{i}:' + 'x' * 262144 for i in cases)))
            assert not errors, errors
            assert len(handoffs) == args.requests
            assert ranks == {'0', '1'}, ranks
            with lock:
                healthy_delta = {key: counts[key] - healthy_counts[key] for key in counts}
            assert healthy_delta == {'query': args.requests, 'P': args.requests, 'D': args.requests}, healthy_delta
            try:
                call('invalid-ids')
            except urllib.error.HTTPError as error:
                assert error.code == 500
            else:
                raise AssertionError('Corrupt token IDs must fail before D dispatch')
            assert len(handoffs) == args.requests
            bootstrap_failures = {}
            bootstrap_recoveries = {}
            expected_handoffs = args.requests
            for failure in ['fin-once', 'rst-once', 'fin-always', 'rst-always',
                            'http', 'missing-rank', 'empty-id', 'invalid-json',
                            'truncated-body', 'timeout', 'fin-then-timeout']:
                with lock:
                    bootstrap['failure'] = failure
                    bootstrap['failure_calls'] = 0
                    before_counts = counts.copy()
                recovers = failure in ('fin-once', 'rst-once')
                before = time.monotonic()
                try:
                    call('bootstrap-failure')
                except urllib.error.HTTPError as error:
                    assert not recovers and error.code == 500, (failure, error.code)
                else:
                    assert recovers, f'{failure}: stale or wrong-rank identity reached D'
                    expected_handoffs += 1
                elapsed = time.monotonic() - before
                assert elapsed < 2.7, (failure, elapsed)
                if failure in ('timeout', 'fin-then-timeout'):
                    assert elapsed >= 1.8, (failure, elapsed)
                assert len(handoffs) == expected_handoffs
                with lock:
                    delta = {key: counts[key] - before_counts[key] for key in counts}
                expected_queries = 2 if failure.startswith(('fin-', 'rst-')) else 1
                assert delta == {'query': expected_queries, 'P': 1, 'D': int(recovers)}, (failure, delta)
                (bootstrap_recoveries if recovers else bootstrap_failures)[failure] = {
                    'elapsed_s': elapsed, 'calls': delta}
            with lock:
                bootstrap['failure'] = None
            # The process remains healthy after both transient and terminal errors.
            call('after-bootstrap-errors')
            assert len(handoffs) == expected_handoffs + 1
            ordered = sorted(handoffs)
            report.update(passed=True, elapsed_s=time.monotonic() - started,
                          handoff_publish_to_D_mean_s=statistics.fmean(handoffs),
                          handoff_publish_to_D_p99_s=ordered[min(len(ordered)-1, int(len(ordered)*.99))],
                          handoff_publish_to_D_max_s=ordered[-1],
                          engine_ranks=sorted(ranks), invalid_ids_rejected=True,
                          prefill_restart_without_router_restart=True,
                          healthy_request_calls=healthy_delta,
                          bootstrap_transient_failures_recovered=bootstrap_recoveries,
                          bootstrap_failures_rejected_before_decode=bootstrap_failures,
                          backend_errors=errors,
                          timing_note='Fake P publish start to D HTTP handler entry; includes HTTP transport, not production TTFT')
        finally:
            report.update(observed_handoffs=len(handoffs), backend_errors=errors,
                          final_bootstrap_generation=bootstrap['generation'])
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            for server in servers:
                server.shutdown()
                server.server_close()
            output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
