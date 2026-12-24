"""Attacks on the dashboard itself, in a real headless Edge with a throwaway profile. The server's answers are faked, so no fire is calculated here."""
import json
import re
import shutil
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pytest

WEB = Path(__file__).resolve().parents[1] / "web"
EDGE = next((p for p in (Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"), Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")) if p.exists()), None)
PAGE = r"""<!doctype html><meta charset=utf8><iframe id=f src="/index.html" width=1300 height=800></iframe><script>
const out={},wait=ms=>new Promise(r=>setTimeout(r,ms)),errs=[];
const until=async(f,ms=20000)=>{const t=Date.now();while(Date.now()-t<ms){try{if(f())return true}catch(e){}await wait(30)}return false};
f.onload=async()=>{const w=f.contentWindow,$=i=>w.document.getElementById(i),E=s=>w.eval(s),T=i=>$(i).textContent,rec=(n,ok,got="")=>out[n]=[!!ok,String(got).slice(0,200)];
w.addEventListener("error",e=>errs.push(e.message));w.addEventListener("unhandledrejection",e=>errs.push("rejected "+e.reason));
const set=(i,v)=>{const e=$(i);if(e.type==="checkbox")e.checked=v;else e.value=v;for(const k of["input","change"])e.dispatchEvent(new w.Event(k,{bubbles:true}))},tab=t=>w.document.querySelector(`[data-tab=${t}]`).click();
const click=(id,c)=>{const b=$(id).getBoundingClientRect();$(id).dispatchEvent(new w.MouseEvent("click",{bubbles:true,clientX:b.left+(c%64+.5)/64*b.width,clientY:b.top+(63-(c>>6)+.5)/64*b.height}))};
const press=(id,key)=>$(id).dispatchEvent(new w.KeyboardEvent("keydown",{key,bubbles:true,cancelable:true}));
try{
 await until(()=>E("S&&R&&D.CAL01"));const real=w.fetch.bind(w),api={},data={},J=(b,s=200)=>new w.Response(typeof b==="string"?b:JSON.stringify(b),{status:s});let runs=0;
 w.fetch=async(p,i)=>{for(const k in api)if(p===k)return api[k](JSON.parse(i.body));for(const k in data)if(p===k)return data[k]();return real(p,i)};
 const first=await(await real("data/static.json")).json().then(s=>s.first);
 api["/api/run"]=async q=>{runs++;await wait(300);return J({...first,result:{...first.result,burned_ha:1000+q.wind_ms},seconds:1})};
 api["/api/win"]=async q=>{await wait(200);return J({seconds:1,rows:[{crews:6,delay_min:0,stopped:8,fires:32,burned_ha:9}]})};
 const done=()=>until(()=>!$("run").disabled);
 tab("sim");$("run").click();$("run").click();await wait(30);rec("both buttons wait for one run",runs===1&&$("win").disabled&&$("run").disabled,runs);set("s_spd",12);await done();
 rec("a result for earlier settings says so",/earlier/.test(T("s_oldR"))&&/1006/.test(T("s_res")),T("s_oldR"));
 $("run").click();await done();rec("a fresh result does not",!T("s_oldR")&&/1012/.test(T("s_res")),T("s_oldR"));
 $("win").click();await done();const w0=T("s_oldW");set("s_strat","no_action");const w1=T("s_oldW");set("s_spd",3);rec("the crews table is marked old only when it is",!w0&&!w1&&/earlier/.test(T("s_oldW")),[w0,w1,T("s_oldW")]);
 set("s_two","2");rec("no playback without a run",$("s_play").disabled&&T("s_play")==="Play",T("s_play"));
 click("smap",1500);click("smap",1500);const c=E("startCells.join()");rec("two fires are in two cells",new Set(c.split(",")).size===2,c);
 const s0=E("startCells[0]");press("smap","ArrowUp");press("smap","Enter");rec("start point by keyboard",E("startCells[0]")===s0+64,E("startCells[0]"));
 api["/api/run"]=async()=>J({...first,units:[]});$("run").click();await done();rec("a damaged answer is refused in plain words",/did not run/.test(T("s_msg"))&&!/undefined|TypeError/.test(T("s_msg")),T("s_msg"));
 tab("command");click("map",2015);const cell=T("cell");data["data/BLIND01.json"]=async()=>{await wait(400);return J("{}")};set("sc","BLIND01");
 rec("no old facts under a new scenario name",/C2015/.test(cell)&&!/ha burning/.test(T("posture"))&&!/U1/.test(T("orders"))&&!/C2015/.test(T("cell")),T("posture"));
 await until(()=>/could not/.test(T("posture")));rec("damaged scenario file is said plainly",/BLIND01 could not be opened/.test(T("posture"))&&$("brief").disabled,T("posture"));
 delete data["data/BLIND01.json"];$("again").click();await until(()=>/U1/.test(T("orders")));rec("and can be tried again",/U1/.test(T("orders")),T("posture"));
 data["data/BLIND02.json"]=async()=>{await wait(500);return real("data/BLIND02.json")};set("sc","BLIND02");set("sc","CAL01");const p0=T("posture");await wait(900);rec("a slow scenario does not replace a newer choice",T("posture")===p0&&/ha burning/.test(p0),T("posture"));
 const b=w.document.querySelector("#orders [data-v=ok]");b.focus();b.click();rec("Approve keeps the keyboard focus",w.document.activeElement.dataset.v==="ok"&&w.document.activeElement.getAttribute("aria-pressed")==="true",w.document.activeElement.tagName);
 press("map","ArrowUp");rec("cells by keyboard",/C\d{4}/.test(T("cell")),T("cell"));
 set("t","5");set("truth",true);rec("says when the real fire is known",/checkpoints/.test(T("hint"))&&!$("hint").hidden,T("hint"));set("t","4");rec("quiet at a checkpoint",$("hint").hidden,T("hint"));
 $("play").click();tab("reports");rec("a hidden map stops playing",T("play")==="Play",T("play"));
 const R=o=>({record:{cell:"C2015",minutes_ago:0,observation:"smoke",confidence:"low",model_certainty:.9,...o}}),read=async()=>{$("r_out").innerHTML="";$("r_form").requestSubmit();await until(()=>T("r_out"))};
 api["/api/report"]=async()=>J({record:null});await read();rec("a refused message is never called safe",/Do not ignore/.test(T("r_out"))&&/does not mean there is no fire/.test(T("r_out"))&&/questions/.test(T("r_out")),T("r_out"));
 api["/api/report"]=async()=>J(R({minutes_ago:300}));await read();$("r_ok").click();rec("a message from before the start keeps its time",/2 h 00 min before the start, CAL01/.test(T("r_list")),T("r_list"));
 rec("confirming names the scenario and the time",/CAL01/.test(T("r_out"))&&/3 h 00 min/.test(T("r_out")),T("r_out"));
 let k=0;api["/api/report"]=async()=>{const m=++k;await wait(m===1?400:20);return J(R({cell:"C000"+m}))};$("r_form").requestSubmit();$("r_form").requestSubmit();await wait(700);rec("a slow first reading does not replace the newer one",/C0002/.test(T("r_out")),T("r_out"));
 rec("no script errors",!errs.length,errs.join(" | "));
}catch(x){rec("harness",false,x.stack)}
await fetch("/__result",{method:"POST",body:JSON.stringify(out)})}</script>"""
CASES = re.findall(r'rec\("([^"]+)",(?!false)', PAGE)


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    if EDGE is None:
        pytest.skip("Microsoft Edge is not installed")
    got, done = {}, threading.Event()

    class H(SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/__h":
                return super().do_GET()
            b = PAGE.encode(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def do_POST(self):
            got.update(json.loads(self.rfile.read(int(self.headers["Content-Length"])))); self.send_response(200); self.end_headers(); done.set()

        def log_message(self, *a): pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), partial(H, directory=str(WEB))); threading.Thread(target=s.serve_forever, daemon=True).start()
    prof = tmp_path_factory.mktemp("edge")
    p = subprocess.Popen([str(EDGE), "--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions", "--disable-background-networking", "--disable-sync", "--disable-component-update",
                          "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", f"--user-data-dir={prof}", f"http://127.0.0.1:{s.server_port}/__h"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        finished = done.wait(90)
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)       # only the browser started above
        s.shutdown(); shutil.rmtree(prof, ignore_errors=True)
    assert finished, "the browser did not finish"
    assert "harness" not in got, got["harness"][1]
    return got


@pytest.mark.parametrize("case", CASES)
def test_screen(result, case):
    ok, seen = result[case]
    assert ok, seen


def test_page_needs_no_internet():
    for name in ("index.html", "app.js", "home.js", "scene.js", "style.css"):
        assert not re.search(r"""(?:src|href|url\(|import|fetch\()\s*=?\s*["'(]?\s*(?:https?:)?//""", (WEB / name).read_text("utf8")), name
