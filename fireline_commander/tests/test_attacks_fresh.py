"""A judge's first start on another computer: strange folders, no or wrong Python, missing files, busy ports, and a zip that must not leak.
No simulation runs here. Every case builds its own small new folder, so the project itself is never changed."""
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
WIN = pytest.mark.skipif(os.name != "nt", reason="the .bat files are for Windows")
SYS = os.path.expandvars(r"%SystemRoot%\System32") + os.pathsep + os.path.expandvars("%SystemRoot%")
SKIP = {"__pycache__", ".pytest_cache", "experiments"}
OURS = [p.relative_to(ROOT) for d in ("adaption", "data", "demo", "fireline", "models", "outputs", "reports", "tests", "web") for p in (ROOT / d).rglob("*") if p.is_file() and not SKIP & set(p.relative_to(ROOT).parts)] + \
       [Path(f) for f in ("README.md", "package.py", "requirements.txt", "run_all.bat", "run_fireline.bat")]
SETS = ["README.md", "17_nilgiris_weather/weather_daily.csv", *(f"02_nasa_firms/modis_{y}_India.csv" for y in range(2021, 2025)), "04_uci_algeria/Algerian_forest_fires_dataset_UPDATE.csv", "18_blackout_synthetic/truth.csv.gz"]
STUB = {"store": "@echo Python was not found; run without arguments to install from the Microsoft Store.\n@exit /b 9009\n",
        "old": "@echo Python 3.9 stand-in\n@exit /b 1\n",
        "shim": f'@"{sys.executable}" %*\n'}


def tree(top, real=False, change=None, without=()):
    """A new copy of the project. real: true contents (without the film); otherwise a small stand-in for each file."""
    p = top / "fireline_commander"
    files = {str(f).replace("\\", "/"): None for f in OURS} | {"../datasets/" + f: b"x" for f in SETS} | {k: v if isinstance(v, bytes) else v.encode() for k, v in (change or {}).items()}
    for f, b in files.items():
        if f in without: continue
        q = p / f; q.parent.mkdir(parents=True, exist_ok=True)
        if b is None and (real and not f.endswith((".mp4", ".pdf")) or f.endswith((".py", ".bat"))): shutil.copyfile(ROOT / f, q)
        else: q.write_bytes(b"x" if b is None else b)
    return p


def say(r): return r.returncode, (r.stdout + r.stderr).decode("utf8", "replace")


def bat(where, name="run_fireline.bat", path="", args=(), **env):
    """Run a start file from another folder, as on a computer that has only the Pythons we give it."""
    e = {k: v for k, v in os.environ.items() if k.upper() not in ("PY", "PATH", "USERPROFILE", "VIRTUAL_ENV", "PYTHONPATH")}
    e |= {"PATH": f"{path}{os.pathsep}{SYS}" if path else SYS, "USERPROFILE": str(where)} | env
    return say(subprocess.run(f'cmd /d /c ""{Path(where) / name}" {" ".join(args)}"', cwd=os.environ["SystemRoot"], env=e, stdin=subprocess.DEVNULL, capture_output=True, timeout=60))


@pytest.fixture()
def small(tmp_path):
    """The start files with a stand-in program that only says where it runs."""
    def make(name="p"):
        d = tmp_path / name; (d / "fireline").mkdir(parents=True); (d / "fireline/__init__.py").write_text("")
        (d / "fireline/server.py").write_text("import os,sys\nprint('STARTED', ascii(os.getcwd()), sys.argv[1:])\n")
        for f in ("run_fireline.bat", "run_all.bat"): (d / f).write_text((ROOT / f).read_text())
        return d
    return make


@pytest.fixture()
def stubs(tmp_path):
    for k, v in STUB.items():
        (tmp_path / "bin" / k).mkdir(parents=True); (tmp_path / "bin" / k / "python.bat").write_text(v)
    return tmp_path / "bin"


FOLDERS = ["with space", "fire & rain", "copy (1)", "[team] 245", "\u0a8a\u0c9f\u0bbf \u00e9\u5c71", "100% done!", "it's ^here", "a;b,c=d", "deep " + "x" * 90]


@WIN
@pytest.mark.parametrize("name", FOLDERS, ids=ascii)
def test_start_file_works_in_any_folder_and_from_any_other(small, name):
    code, out = bat(d := small(name), path=Path(sys.executable).parent)
    assert code == 0 and "STARTED" in out and ascii(str(d)) in out, out


@WIN
@pytest.mark.parametrize("k", ["store", "old", None])
def test_no_usable_python_gives_the_next_step(small, stubs, k):
    code, out = bat(small(), path=stubs / k if k else "")
    assert code and "3.12" in out and "python.org" in out and "Traceback" not in out, out


@WIN
@pytest.mark.parametrize("py", [r"C:\not here\python.exe", '"' + sys.executable + '"', "", "  "])
def test_a_wrong_quoted_or_empty_py_setting_does_not_stop_the_start(small, stubs, py):
    code, out = bat(small(), path=stubs / "shim", PY=py)
    assert code == 0 and "STARTED" in out, out


@WIN
def test_a_python_that_is_itself_a_batch_file_returns_control(small, stubs):
    out = bat(small(), path=stubs / "shim")[1]; assert "".join(out.partition("STARTED")[2].splitlines()[1:]).strip(), out      # pyenv for Windows works like this; the "press any key" line must follow


@WIN
@pytest.mark.parametrize("name", ["run_fireline.bat", "run_all.bat"])
def test_opened_inside_the_zip_says_extract_first(tmp_path, name):
    shutil.copyfile(ROOT / name, tmp_path / name)
    code, out = bat(tmp_path, name, PY=sys.executable)
    assert code and "xtract" in out and "Traceback" not in out, out


@WIN
def test_rebuild_names_the_missing_datasets_folder_first(small):
    code, out = bat(small(), "run_all.bat", PY=sys.executable)
    assert code and "datasets" in out and "Traceback" not in out and "No module" not in out, out


FILES = ["data/clean/terrain.parquet", "web/data/static.json", "web/data/BLIND02.json", "models/dispatch_rule.json", "reports/ignition_model.json", "web/index.html", "data/raw/core_reference/resources.csv"]


@pytest.mark.parametrize("f,how", [(f, h) for f in FILES for h in ("missing", "cut", "empty") if h != "cut" or not f.endswith((".html", ".csv"))])      # a cut text file cannot be told from a whole one
def test_missing_or_damaged_file_is_named_before_anything_slow(tmp_path, f, how):
    b = (ROOT / f).read_bytes()
    p = tree(tmp_path, True, without=[f]) if how == "missing" else tree(tmp_path, True, {f: b[:len(b) // 2] if how == "cut" else b""})
    # -S hides the installed packages, so this stops at once even if the file check does not work
    code, out = say(subprocess.run([sys.executable, "-S", "-m", "fireline.server", "--no-browser"], cwd=p, capture_output=True, timeout=60))
    assert code and Path(f).name in out and "Traceback" not in out and "xtract" in out, out[-600:]


@pytest.mark.parametrize("cmd", [("-m", "fireline.server"), ("fireline/server.py",)], ids=["module", "file"])
def test_missing_packages_are_listed_with_the_command_that_adds_them(tmp_path, cmd):
    code, out = say(subprocess.run([sys.executable, "-S", *cmd, "--no-browser"], cwd=tree(tmp_path, True), capture_output=True, timeout=60))
    assert code and all(n in out for n in ("numpy", "torch", "pip install -r")) and "Traceback" not in out, out[-600:]


def test_start_code_can_be_read_by_an_old_python_so_it_can_say_so():
    t = (ROOT / "fireline/server.py").read_text(encoding="utf8"); ast.parse(t, feature_version=(3, 8)); assert "3, 12" in t


# ---------- package.py
def pack(p):
    """Build the zip in this copy. Returns (exit code, text, names in the zip)."""
    code, out = say(subprocess.run([sys.executable, "package.py"], cwd=p, capture_output=True, timeout=60))
    z = p.parent / "submission/Team245_Fireline.zip"
    return code, out, zipfile.ZipFile(z).namelist() if z.exists() else []


H = "a1b2c3d4e5f6" * 4                                                # every "secret" is invented, and split so that this file passes the check itself
U, AT = "Us" + "ers", "@"
LEAKS = {"adaption key": "pt_li" + "ve_" + H, "other key": "sk-" + "ant-api03-" + H, "github token": "gh" + "p_" + H[:36], "google key": "AI" + "za" + "Sy" + H[:33], "aws key": "AK" + "IA" + "ABCDEFGHIJKLMNOP", "hugging face": "hf" + "_" + H[:34],
         "private key": "-----BEGIN RSA PRI" + "VATE KEY-----", "named key": "ADAPTION_API" + f"_KEY = '{H}'",
         "gmail": "fake.name" + AT + "gmail.com", "college mail": "fake.name" + AT + "college.edu.in", "gmail capitals": "Fake" + AT + "GMAIL.COM",
         "path": f"C:\\{U}\\fake\\x", "json path": json.dumps(f"C:\\{U}\\fake\\x"), "small letters": f"c:/{U.lower()}/fake/x", "name with a space": f"C:\\{U}\\fake name\\x", "path at the end": f"C:/{U}/fake", "name with a dot": f"C:/{U}/f.ake/x", "linux": "/ho" + "me/fake/x", "file link": f"file:///C:/{U}/f%20ake/x"}


@pytest.mark.parametrize("k", LEAKS)
def test_package_stops_on_private_text(tmp_path, k):
    code, out, names = pack(tree(tmp_path, change={"reports/note.md": f"text {LEAKS[k]}\n"}))
    assert code and not names and "note.md" in out and LEAKS[k] not in out, out      # the secret itself is not printed


@pytest.mark.parametrize("f", ["reports/NOTE.MD", "reports/a.log", "fireline/a.yml", "adaption/a.ipynb", "reports/noext", "models/a.joblib", "web/a.svg", "reports/utf16.txt", "data/clean/x.parquet"])
def test_private_text_never_travels_in_any_kind_of_file(tmp_path, f):
    code, out, names = pack(tree(tmp_path, change={f: LEAKS["path"].encode("utf-16" if "utf16" in f else "utf8")}))
    assert not any(n.endswith("/" + f) for n in names), out


@pytest.mark.parametrize("f", [".env", "fireline/.env", ".git/config", ".venv/pyvenv.cfg", "node_modules/a.js", "resume.pdf", "my notes/a.txt", "photo.jpg", ".claude/settings.json", "adaption/key.pem", "data/raw/organisers.zip", "web/film.mp4.bak", "demo/PITCH.md"])
def test_personal_files_are_left_out(tmp_path, f):
    code, out, names = pack(tree(tmp_path, change={f: "harmless"})); assert code == 0 and names and not any(n.endswith("/" + f) for n in names), out


@pytest.mark.parametrize("f", ["web/data/CAL01.json", "models/corrector.pt", "data/clean/terrain.parquet", "run_fireline.bat", "outputs/blind_predictions.csv", "../datasets/17_nilgiris_weather/weather_daily.csv", "../datasets/02_nasa_firms/modis_2024_India.csv"])
def test_package_stops_when_a_needed_file_is_missing(tmp_path, f):
    code, out, names = pack(tree(tmp_path, without=[f])); assert code and not names and "Traceback" not in out and Path(f).name in out, out


def test_a_stopped_package_says_the_zip_there_is_an_old_one(tmp_path):
    p = tree(tmp_path, change={"reports/note.md": LEAKS["gmail"]}); z = tmp_path / "submission/Team245_Fireline.zip"; z.parent.mkdir(); z.write_bytes(b"old")
    code, out = say(subprocess.run([sys.executable, "package.py"], cwd=p, capture_output=True)); assert code and "old" in out.lower() and z.read_bytes() == b"old" and len(list(z.parent.iterdir())) == 1, out


def test_package_works_inside_a_folder_with_a_skipped_name(tmp_path):
    code, out, names = pack(tree(tmp_path / "experiments")); assert code == 0 and len(names) > 100, out


# ---------- README, requirements and the zip agree
def test_every_file_the_readme_names_is_in_the_zip(tmp_path):
    code, out, names = pack(tree(tmp_path)); assert code == 0, out
    have = {n.split("/", 1)[1] for n in names}
    for name in ("README.md", "adaption/DATA_CARD.md"):
        for f in re.findall(r"`([\w/.]+\.(?:py|md|bat|csv|json|mp4|txt|pdf))(?:::\w+)?`", (ROOT / name).read_text(encoding="utf8")):
            assert any(h.endswith("/" + f) for h in have), f"{name} names {f}"


def test_every_module_command_in_the_readme_exists_and_tests_use_the_form_that_works():
    text = (ROOT / "README.md").read_text(encoding="utf8")
    for m in re.findall(r"python -m (fireline\.\w+)", text): assert (ROOT / (m.replace(".", "/") + ".py")).exists(), m
    assert not re.search(r"`pytest", text), "plain pytest cannot find the fireline folder; python -m pytest can"


def test_readme_tells_a_new_user_how_to_install():
    text = (ROOT / "README.md").read_text(encoding="utf8"); assert "3.12" in text and "pip install -r requirements.txt" in text


def test_every_import_has_a_line_in_requirements():
    text = (ROOT / "requirements.txt").read_text().lower().replace("scikit-learn", "sklearn").replace("kokoro-onnx", "kokoro_onnx")
    files = [f for f in OURS if f.suffix == ".py"]; own = {f.stem for f in files} | {"fireline"}
    for f in files:
        for n in ast.walk(ast.parse((ROOT / f).read_text(encoding="utf8"))):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and not n.level else []
            for m in {m.split(".")[0] for m in mods} - set(sys.stdlib_module_names) - own: assert re.search(rf"^#? ?{m}\b", text, re.M), f"{f.name} needs {m}"


# ---------- second round: invented after the first fixes
STEPS = ["preprocess", "ignition", "risk", "blackout", "train_rule 12", "compare prompt 12", *(f"compare {c} 8" for c in ("wind_reversal", "late_60min", "two_fires", "treatment_70pct", "everything_hard")), "compare new_places 24", "limits", "stress 12", "standby",
         "message_model full", "story static", "story CAL01", "story BLIND01", "story BLIND02", "register"]


@WIN
@pytest.mark.parametrize("fail", [None, "ignition", "compare", "register"])
def test_rebuild_runs_every_step_in_order_and_stops_at_the_first_failure(tmp_path, fail):
    d = tmp_path / "fire & rain (1)/fireline_commander"; (d / "fireline").mkdir(parents=True); (d / "tests").mkdir(); (d / "tests/test_x.py").write_text("def test_x(): pass\n"); shutil.copyfile(ROOT / "run_all.bat", d / "run_all.bat")
    for n in {"server", "__init__", *(x.split()[0] for x in STEPS)}: (d / f"fireline/{n}.py").write_text(f"import sys\nif __name__ == '__main__': print('STEP', ' '.join([{n!r}, *sys.argv[1:]])); sys.exit({n == fail})\n")
    for f in SETS: (q := d.parent / "datasets" / f).parent.mkdir(parents=True, exist_ok=True); q.write_bytes(b"x")
    (d / "models").mkdir(); (d / "models/messages_adaption_v2.joblib").write_bytes(b"both rounds"); (d / "models/messages.joblib").write_bytes(b"first round")
    code, out = bat(d, "run_all.bat", PY=sys.executable); done = [x[5:].strip() for x in out.splitlines() if x.startswith("STEP")]
    want = STEPS if not fail else STEPS[:next(i for i, x in enumerate(STEPS) if x.split()[0] == fail) + 1]
    assert done == want and bool(code) == bool(fail) and ("Every step finished" in out) == (not fail) and ("Stopped" in out) == bool(fail), out
    assert (d / "models/messages.joblib").read_bytes() == (b"both rounds" if fail in (None, "register") else b"first round")   # the app keeps the model trained on both rounds


@WIN
@pytest.mark.parametrize("env", [{"PYTHONUTF8": "0", "PYTHONIOENCODING": "cp437"}, {"PYTHONIOENCODING": "ascii"}, {"PYTHONDONTWRITEBYTECODE": "1"}])
def test_messages_survive_an_old_console_and_a_foreign_folder_name(tmp_path, env):
    p = tree(tmp_path / "\u0a8a\u0c9f\u0bbf \u5c71", True); code, out = say(subprocess.run([sys.executable, "-S", "-m", "fireline.server"], cwd=p, env=os.environ | env, capture_output=True))
    assert code and "pip install -r" in out and "Traceback" not in out, out


@WIN
def test_exit_code_and_options_pass_through_the_start_file(small):
    d = small(); (d / "fireline/server.py").write_text("import sys\nprint('STARTED', sys.argv[1:])\nsys.exit(7)\n")
    code, out = bat(d, args=("--port", "9000"), PY=sys.executable); assert code == 7 and "['--port', '9000']" in out, out


def test_a_secret_in_a_file_name_or_the_datasets_or_a_large_file_stops_the_package(tmp_path):
    for i, (f, b) in enumerate({f"reports/{LEAKS['gmail']}.txt": "x", "../datasets/README.md": LEAKS["path"], "web/film.mp4": b"\0" * 31_000_000 + LEAKS["path"].encode(), "outputs/blind_predictions.csv": "1,2\n" * 8_000_000 + LEAKS["google key"]}.items()):
        code, out, names = pack(tree(tmp_path / str(i), change={f: b})); assert code and not names and "Private text" in out, (f, out)


@pytest.mark.parametrize("t", ["see https://example.com/a@2x", "@media (max-width: 900px)", "def f(x): return a@b", "from C:/Users/Public/x", "%USERPROFILE%\\OotyHacks", "token = read(1)", "a homework/user story", "sk-learn is scikit-learn", "Path.home() / 'x'"])
def test_harmless_text_does_not_stop_the_package(tmp_path, t):
    code, out, names = pack(tree(tmp_path, change={"reports/note.md": t})); assert code == 0 and names, out


def test_zip_explains_itself_and_opens_into_one_folder(tmp_path):
    names = pack(tree(tmp_path))[2]; assert {n.split("/")[0] for n in names} == {"Team245_Fireline"} and "Team245_Fireline/START_HERE.txt" in names and max(map(len, names)) < 110 and len(names) == len(set(names))


def test_package_says_so_when_the_old_zip_cannot_be_replaced(tmp_path):
    p = tree(tmp_path); (tmp_path / "submission/Team245_Fireline.zip").mkdir(parents=True)      # stands in for a zip held open by another program
    code, out = say(subprocess.run([sys.executable, "package.py"], cwd=p, capture_output=True)); assert code and "Traceback" not in out and "Team245_Fireline" in out, out


# ---------- third round: ports, two starts and the browser. A simulation is never run; the page itself is real.
@pytest.fixture(scope="module")
def S():
    from fireline import server
    return server


@pytest.fixture()
def running(S):
    """Start servers on free ports and stop them at the end."""
    import threading
    all_ = []
    def go(s):
        threading.Thread(target=s.serve_forever, daemon=True).start(); all_.append(s); return s
    yield go
    for s in all_: s.shutdown(); s.server_close()


def free():
    import socket
    with socket.socket() as c: c.bind(("127.0.0.1", 0)); return c.getsockname()[1]


def test_a_second_start_finds_the_first_and_does_not_share_its_port(S, running):
    s, p = S.listen(free()); running(s); assert S.listen(p) == (None, p)


def test_an_older_fireline_cannot_take_the_port_from_us(S, running):
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    s, p = S.listen(free()); running(s)
    with pytest.raises(OSError): ThreadingHTTPServer(("127.0.0.1", p), SimpleHTTPRequestHandler)      # the earlier version was started this way


@pytest.mark.parametrize("kind", ["silent", "other page", "not a web server", "all addresses"])
def test_a_port_used_by_another_program_is_passed_over(S, running, kind, capsys):
    import socket, threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    if kind == "other page":
        class H(BaseHTTPRequestHandler):
            def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b"<title>Jupyter</title>")
            def log_message(self, *a): pass
        o = running(HTTPServer(("127.0.0.1", 0), H)); p = o.server_port; o2 = None
    else:
        o2 = socket.socket(); o2.bind(("" if kind == "all addresses" else "127.0.0.1", 0)); o2.listen(); p = o2.getsockname()[1]
        if kind == "not a web server": threading.Thread(target=lambda: o2.accept()[0].sendall(b"220 mail ready\r\n"), daemon=True).start()
    s, q = S.listen(p); running(s); assert S.ours(q)                # the address we show must open our page
    if kind != "all addresses": assert q > p and str(p) in capsys.readouterr().out      # Windows may give us 127.0.0.1 on that port; then we are the one who answers there
    if o2: o2.close()


@pytest.mark.parametrize("v", ["0", "65536", "-1", "abc", "", None, "80 80", "\u0663", "9" * 5000, "8e3"])
def test_a_wrong_port_is_refused_in_plain_words(S, v, capsys):
    with pytest.raises(SystemExit) as e: S.main(["--port"] + [v] * (v is not None))
    assert e.value.code == 1 and "whole number" in capsys.readouterr().out


def test_the_last_port_in_use_ends_with_advice(S, capsys):
    import socket
    try: o = socket.create_server(("127.0.0.1", 65535))
    except OSError: pytest.skip("port 65535 is not available here")
    with o, pytest.raises(SystemExit): S.listen(65535)
    assert "--port" in capsys.readouterr().out


@pytest.mark.parametrize("how", ["raises", "blocks", "none"])
def test_a_browser_that_does_not_open_never_stops_the_server(S, monkeypatch, how):
    import time
    monkeypatch.setattr(S.webbrowser, "open", {"raises": lambda u: 1 / 0, "blocks": lambda u: time.sleep(3), "none": lambda u: False}[how])
    t = time.time(); S.show("http://127.0.0.1:1"); assert time.time() - t < 1


def test_ctrl_c_ends_without_an_error_text(S, monkeypatch, capsys):
    def stop(self): raise KeyboardInterrupt
    monkeypatch.setattr(S.Server, "serve_forever", stop); monkeypatch.setattr(S, "Operations", lambda: None); opened = []; monkeypatch.setattr(S, "show", opened.append)
    S.main(["--port", str(p := free())]); out = capsys.readouterr().out; assert "has stopped" in out and str(p) in out and opened == [f"http://127.0.0.1:{p}"]


def test_a_model_from_other_package_versions_gets_advice(S, monkeypatch, capsys):
    def bad(m): raise AttributeError("made by another version")
    monkeypatch.setattr(S, "Operations", lambda: None); monkeypatch.setattr(S, "read", bad)
    with pytest.raises(SystemExit): S.main(["--no-browser"])
    assert "requirements.txt" in capsys.readouterr().out


# ---------- fourth round
@WIN
@pytest.mark.parametrize("env", ["moved .venv", "PY too old", "unfinished .venv"])
def test_a_broken_python_nearby_is_skipped_for_a_good_one(small, stubs, env):
    d = small(); kw = {}
    if env == "PY too old": kw["PY"] = str(stubs / "old/python.bat")
    else:
        (d / ".venv/Scripts").mkdir(parents=True); env[0] == "u" or shutil.copyfile(sys.executable, d / ".venv/Scripts/python.exe"); (d / ".venv/pyvenv.cfg").write_text("home = C:\\other computer\\Python312\n")
    code, out = bat(d, path=stubs / "shim", **kw); assert code == 0 and "STARTED" in out, out


@pytest.mark.parametrize("t", ["ADAPTION_API" + f"_KEY={H}", "set MY_TO" + f"KEN={H}", "Authorization: Bea" + f"rer {H}", "https://user:" + f"{H[:12]}{AT}github.com/x/y", f"\\{U}\\fake\\x"])
def test_keys_without_quotes_also_stop_the_package(tmp_path, t):
    code, out, names = pack(tree(tmp_path, change={"adaption/run.txt": t})); assert code and not names and t not in out, out


@pytest.mark.parametrize("f", ["demo/pitch.md", "demo/PITCH copy.md", "demo/PITCH (1).txt", "web/Thumbs.db", "demo/~$notes.docx", "data/.DS_Store", "reports/old.zip", "experiments/a.py"])
def test_more_personal_files_are_left_out(tmp_path, f):
    code, out, names = pack(tree(tmp_path, change={f: "harmless"})); assert code == 0 and names and not any(n.endswith("/" + f) for n in names), out


def test_package_can_be_started_from_another_folder(tmp_path):
    p = tree(tmp_path); code, out = say(subprocess.run([sys.executable, str(p / "package.py")], cwd=os.environ.get("SystemRoot", "/"), capture_output=True)); assert code == 0 and (tmp_path / "submission/Team245_Fireline.zip").exists(), out


def test_an_empty_needed_file_stops_the_package(tmp_path):
    code, out, names = pack(tree(tmp_path, change={"web/app.js": ""})); assert code and not names and "web/app.js" in out, out


def test_private_text_inside_packed_data_stops_the_package(tmp_path):
    import gzip
    code, out, names = pack(tree(tmp_path, change={"../datasets/18_blackout_synthetic/truth.csv.gz": gzip.compress(LEAKS["path"].encode())})); assert code and not names and "truth.csv.gz" in out, out


def test_a_damaged_packed_file_is_named_and_not_shipped(tmp_path):
    import gzip
    code, out, names = pack(tree(tmp_path, change={"../datasets/18_blackout_synthetic/truth.csv.gz": gzip.compress(b"a,b" * 900)[:20]})); assert code and not names and "truth.csv.gz" in out and "Traceback" not in out, out
