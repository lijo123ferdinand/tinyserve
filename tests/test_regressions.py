"""Regression tests: each one failed before its fix."""
import http.client
import json
import socket
import time

import pytest

from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.sampling import SamplingParams
from tinyserve.server import Server


@pytest.fixture
def server(model, tok):
    # one server per test: a bug here can kill the engine thread for good
    eng = LLMEngine(model, tok, EngineConfig(num_blocks=256, block_size=8))
    srv = Server(eng, port=0).start_background()
    yield srv
    srv.shutdown()


def request(conn, body, path="/v1/completions"):
    conn.request("POST", path, body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    return resp.status, resp.read()


def connect(srv):
    return http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)


@pytest.mark.parametrize("bad", [
    {"stop": [5]}, {"stop": [""]}, {"seed": "abc"}, {"seed": 1.5},
    {"temperature": float("nan")}, {"repetition_penalty": float("nan")},
    {"max_tokens": float("inf")},
])
def test_bad_input_is_a_400_and_the_engine_survives(server, bad):
    status, _ = request(connect(server), json.dumps({"prompt": "A", "max_tokens": 4, **bad}))
    assert status == 400
    status, _ = request(connect(server), json.dumps({"prompt": "A", "max_tokens": 4}))
    assert status == 200


def test_unread_body_does_not_poison_a_keepalive_connection(server):
    conn = connect(server)
    assert request(conn, json.dumps({"prompt": "A"}), path="/nope")[0] == 404
    assert request(conn, json.dumps({"prompt": "A", "max_tokens": 2}))[0] == 200


def test_disconnect_aborts_a_non_streaming_request(server):
    engine = server.loop.engine
    step = engine.step

    def slow_step():              # keep the request in flight while we hang up
        time.sleep(0.02)
        return step()

    engine.step = slow_step
    body = json.dumps({"prompt": "A", "max_tokens": 250, "seed": 1}).encode()
    s = socket.create_connection(("127.0.0.1", server.port), timeout=5)
    s.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n"
              % len(body) + body)
    time.sleep(0.2)
    assert engine.has_unfinished()
    s.close()
    deadline = time.time() + 1.5          # 250 steps x 20 ms = 5 s if not aborted
    while engine.has_unfinished() and time.time() < deadline:
        time.sleep(0.02)
    assert not engine.has_unfinished()
    assert engine.bm.alloc.num_used == 0


def test_forked_samples_respect_max_num_seqs(model, tok):
    eng = LLMEngine(model, tok, EngineConfig(block_size=8, max_num_seqs=4))
    with pytest.raises(ValueError):
        eng.add_request("A", SamplingParams(n=5))
    for _ in range(3):
        eng.add_request("ROMEO:", SamplingParams(n=3, max_tokens=6, seed=1))
    while eng.has_unfinished():
        eng.step()
        assert len(eng.scheduler.running) <= 4
