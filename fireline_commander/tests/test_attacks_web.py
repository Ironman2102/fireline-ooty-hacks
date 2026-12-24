"""Requests built to break the dashboard server. The simulation itself is replaced, so these are quick."""
import json
import socket
import threading
import time
from functools import partial
from http.server import ThreadingHTTPServer
import pytest
from fireline import server as S

G = dict(cells=[2015], strategy="trained_rule", wind_ms=6, wind_from=90, turn=0, success=1, world=3, delay=0)


@pytest.fixture()
def port(monkeypatch):
    def fake(ops, strategy, world, cells, wind, delay=0, **kw):
        time.sleep(fake.wait); return {"echo": dict(strategy=strategy, world=world, cells=cells, delay=delay, U=ops.U, success=ops.success, **kw)}
    fake.wait = 0; monkeypatch.setattr(S, "replay", fake)
    s = ThreadingHTTPServer(("127.0.0.1", 0), partial(S.Handler, directory=str(S.ROOT / "web"))); s.fake = fake
    threading.Thread(target=s.serve_forever, daemon=True).start(); yield s; s.shutdown(); s.server_close()


def raw(s, b):
    c = socket.create_connection(("127.0.0.1", s.server_port), timeout=12); c.sendall(b); d = b""
    while x := c.recv(65536): d += x
    c.close(); h, _, body = d.partition(b"\r\n\r\n")
    return int(h.split()[1]), body


def post(s, q, path="/api/run", head=""):
    b = q if isinstance(q, bytes) else json.dumps(q).encode()
    code, body = raw(s, f"POST {path} HTTP/1.0\r\n{head}Content-Length: {len(b)}\r\n\r\n".encode() + b)
    return code, json.loads(body)


BAD = [("cells", v) for v in ("2015", [2015.9], [True], [2015, 1000, 1], [2015, -5], [4096], [], None, 2015, [[2015]], [float("nan")])] + [("wind_ms", v) for v in (1000, -5, "6", True, None, float("nan"))] + \
      [("strategy", v) for v in ("x", None, ["trained_rule"])] + [("success", 0), ("success", 2), ("delay", .5), ("delay", 37), ("world", 1.7), ("world", 10000), ("world", 10 ** 400), ("wind_from", 1e308), ("turn", None), ("standby", "false")] + \
      [(k, v) for k in ("crews", "embers", "flare") for v in (float("nan"), float("inf"), float("-inf"), -1, 5, "x", None)]


@pytest.mark.parametrize("k,v", BAD)
def test_wrong_values_are_refused_by_name_and_never_changed(k, v):
    for f in (S.setup, S.simulate, S.what_wins):
        with pytest.raises(S.Refused, match=k): f(G | {k: v})


def test_a_refusal_is_both_kinds_of_error_and_names_every_mistake():
    assert issubclass(S.Refused, AssertionError) and issubclass(S.Refused, ValueError)
    with pytest.raises(S.Refused) as e: S.setup({})
    assert all(k in str(e.value) for k in ("strategy", "cells", "wind_ms", "wind_from", "turn", "delay", "success", "world"))


def test_fire_cannot_start_on_rock_in_either_calculation():
    rock = sorted(S.rock()); assert set((~S.Operations().e.burnable).flatten().nonzero()[:, 0].tolist()) == set(rock)
    for f in (S.simulate, S.what_wins):
        with pytest.raises(S.Refused, match="rock"): f(G | {"cells": [2015, rock[0]]})


def test_everything_the_page_can_send_is_accepted_unchanged(port):
    for ch in (dict(wind_ms=0), dict(wind_ms=16), dict(wind_from=350, turn=180), dict(delay=12), dict(success=.4), dict(success=.7), dict(world=0), dict(world=999), dict(crews=3), dict(standby=True), dict(embers=.01, flare=.01), dict(cells=[2015, 1000])):
        code, j = post(port, G | dict(crews=1, standby=False, embers=0, flare=0) | ch); e = j["echo"]
        assert code == 200 and all(e[k] == (G | ch)[k] for k in ("cells", "world", "delay", "success", "strategy")) and e["U"] == 6 * ch.get("crews", 1)


@pytest.mark.parametrize("head", ["", "Content-Length: -1\r\n", "Content-Length: 5000\r\n", "Content-Length: " + "9" * 30 + "\r\n", "Content-Length: 1.5\r\n", "Content-Length: 2\r\nContent-Length: 9\r\n", "Transfer-Encoding: chunked\r\n"])
def test_a_wrong_length_is_answered_in_seconds(port, head):
    t = time.time(); code, body = raw(port, b"POST /api/report HTTP/1.0\r\n" + head.encode() + b'\r\n{"message":"fire at C2015"}')
    assert code == 400 and "error" in json.loads(body) and time.time() - t < 8


def test_messages_must_be_text_and_are_never_cut(port):
    for m in (None, 5, ["fire at C2015"], {"a": "fire at C2015"}, "a" * 401): assert post(port, {"message": m}, "/api/report")[0] == 400
    assert post(port, {"message": "fire at C2015 <img src=x>"}, "/api/report")[1]["record"]["cell"] == "C2015"
    assert post(port, {"message": "a" * 5_000_000}, "/api/report")[0] == 400


def test_another_website_cannot_start_work(port):
    for o in ("https://evil.example", "null", "http://localhost:1", f"http://127.0.0.1.evil.example:{port.server_port}"): assert post(port, G, head=f"Origin: {o}\r\n")[0] == 403
    for h in ("127.0.0.1", "localhost"): assert post(port, G, head=f"Origin: http://{h}:{port.server_port}\r\n")[0] == 200


def test_inside_errors_stay_inside(port, monkeypatch):
    def boom(*a, **k): raise RuntimeError("CUDA out of memory C:\\secret")
    monkeypatch.setattr(S, "replay", boom)
    for _ in range(6): code, j = post(port, G); assert code == 500 and "secret" not in j["error"] and "Fireline" in j["error"]
    monkeypatch.setattr(S, "replay", lambda *a, **k: {"x": float("nan")}); assert post(port, G)[0] == 500


def test_a_crowd_is_told_to_wait_and_the_server_recovers(port):
    port.fake.wait = .4; got = []; T = [threading.Thread(target=lambda: got.append(post(port, G)[0])) for _ in range(9)]
    [t.start() for t in T]; [t.join() for t in T]; port.fake.wait = 0
    assert sorted(got) == [200] * 4 + [503] * 5 and post(port, G)[0] == 200


def test_addresses_and_ranges(port):
    get = lambda p, h="": raw(port, f"GET {p} HTTP/1.0\r\n{h}\r\n".encode())
    for p in ("/%00", "/film.mp4%00", "/\\evil.example", "/%5c%5cevil.example", "/data/", "/..%2fREADME.md"): assert get(p)[0] == 404
    film = (S.ROOT / "web/film.mp4").read_bytes()
    assert get("/film.mp4", "Range: bytes=-500\r\n") == (206, film[-500:]) and get("/film.mp4", "Range: bytes=-0\r\n")[0] == 416
