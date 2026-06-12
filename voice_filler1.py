"""
voice_filler1.py - Universal Voice Form Filler (Edge)
Run: python voice_filler1.py https://demoqa.com/automation-practice-form
"""
import os, sys, time, tempfile, base64, json, subprocess
import urllib.request
import requests
import sounddevice as sd
from scipy.io.wavfile import write as wav_write, read as wav_read
from groq import Groq
import google.generativeai as genai
import dateparser
from dotenv import load_dotenv
from selenium import webdriver
from selenium.webdriver.edge.service import Service as EdgeService
from selenium.webdriver.edge.options import Options as EdgeOptions
from webdriver_manager.microsoft import EdgeChromiumDriverManager

load_dotenv()
GROQ_API_KEY   = os.getenv("groq_api_key")
GEMINI_API_KEY = os.getenv("Gemini_API_KEY_3")
GOOEY_API_KEY  = os.getenv("GOOEY_API_KEY_1")
FACE_IMAGE       = r"C:\Users\sneha\Automatic-Form-Filling-with-Voice\cropped_half_body.jpg"
RECORDING_DEVICE = 2
RECORD_SECONDS   = 5
TTS_MODEL        = "canopylabs/orpheus-v1-english"
TTS_VOICE        = "hannah"
EDGE_PATHS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
EDGE_DEBUG_PROFILE = r"C:\EdgeDebugProfile"
EDGE_DEBUG_PORT    = 9222

client = Groq(api_key=GROQ_API_KEY)
genai.configure(api_key=GEMINI_API_KEY)
gemini = genai.GenerativeModel("gemini-2.5-flash")

# ── EDGE ──
def find_edge():
    for p in EDGE_PATHS:
        if os.path.exists(p): return p
    import shutil
    f = shutil.which("msedge") or shutil.which("microsoft-edge")
    if f: return f
    raise FileNotFoundError("Edge not found.")

def launch_edge(url):
    edge = find_edge()
    os.makedirs(EDGE_DEBUG_PROFILE, exist_ok=True)
    proc = subprocess.Popen([
        edge,
        "--remote-debugging-port=9222",
        "--user-data-dir=" + EDGE_DEBUG_PROFILE,
        "--no-first-run", "--no-default-browser-check",
        "--disable-popup-blocking",
        "--disable-notifications",
        "--disable-infobars",
        url
    ])
    time.sleep(4)
    return proc

def connect():
    opts = EdgeOptions()
    opts.add_experimental_option("debuggerAddress", "localhost:9222")
    return webdriver.Edge(
        service=EdgeService(EdgeChromiumDriverManager().install()),
        options=opts
    )

# ── TTS ──
def tts(text):
    try:
        r = client.audio.speech.create(
            model=TTS_MODEL, voice=TTS_VOICE,
            input=text[:200], response_format="wav")
        t = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        r.write_to_file(t.name); t.close()
        rate, data = wav_read(t.name)
        return t.name, len(data)/rate
    except Exception as e:
        print(f"TTS error: {e}"); return None, 3.0

# ── LIPSYNC ──
def lipsync(text):
    audio, dur = tts(text)
    if not audio: return None, dur
    for attempt in range(3):
        try:
            with open(FACE_IMAGE,"rb") as img, open(audio,"rb") as aud:
                r = requests.post(
                    "https://api.gooey.ai/v2/Lipsync/form/",
                    headers={"Authorization": f"Bearer {GOOEY_API_KEY}"},
                    files=[("input_face",img),("input_audio",aud)],
                    data={"json": json.dumps({})}, timeout=120)
            if r.status_code == 429:
                w = 130 if attempt==0 else 60
                print(f"Rate limit, waiting {w}s..."); time.sleep(w); continue
            if not r.ok: print(f"Gooey error {r.status_code}"); break
            vurl = r.json().get("output",{}).get("output_video")
            if not vurl: break
            out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            urllib.request.urlretrieve(vurl, out.name); out.close()
            os.unlink(audio)
            return out.name, dur
        except Exception as e:
            print(f"Lipsync error: {e}"); break
    if audio and os.path.exists(audio): os.unlink(audio)
    return None, dur

# ── AUDIO ──
def listen(duration=RECORD_SECONDS):
    print(f"   🎤 Listening {duration}s... speak now")
    rec = sd.rec(int(duration*16000), samplerate=16000,
                 channels=1, dtype="int16", device=RECORDING_DEVICE)
    sd.wait()
    t = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav_write(t.name, 16000, rec); t.close()
    return t.name

def transcribe(path):
    try:
        with open(path,"rb") as f:
            r = client.audio.transcriptions.create(
                file=f, model="whisper-large-v3", language="en")
        text = getattr(r,"text","").strip()
        print(f'   Heard: "{text}"')
        return text
    except Exception as e:
        print(f"STT error: {e}"); return ""

# ── LLM ──
def safe_text(resp):
    try:
        c = resp.candidates[0] if resp.candidates else None
        if not c or c.finish_reason != 1: return ""
        parts = c.content.parts if c.content else []
        return "".join(p.text for p in parts if hasattr(p,"text")).strip()
    except Exception: return ""

def ask_question(label, ftype):
    try:
        r = gemini.generate_content(
            f'Short friendly question max 12 words for field "{label}" type {ftype}. Return question only.',
            generation_config=genai.types.GenerationConfig(temperature=0.3, max_output_tokens=30))
        q = safe_text(r)
        return q if q else f"Please enter your {label}."
    except Exception: return f"Please enter your {label}."

def extract(label, raw):
    if not raw or raw.strip() in (".","","none"): return ""
    try:
        r = gemini.generate_content(
            f'Field "{label}". User said "{raw}". Extract only the value. Return value only.',
            generation_config=genai.types.GenerationConfig(temperature=0, max_output_tokens=50))
        v = safe_text(r)
        return v if v else raw
    except Exception: return raw

def process(label, raw):
    val = extract(label, raw)
    low = label.lower()
    if any(k in low for k in ("birth","dob")):
        dt = dateparser.parse(val)
        return str(dt.date()) if dt else val
    if any(k in low for k in ("date","time","appointment")):
        dt = dateparser.parse(val)
        return str(dt) if dt else val
    return val

# ── OVERLAY (safe string, no escape issues) ──
def build_overlay_js():
    return """
(function(){
if(document.getElementById('__vf__'))return;
var d=document.createElement('div');
d.id='__vf__';
d.setAttribute('style','position:fixed;bottom:20px;right:20px;z-index:2147483647;width:310px;background:#0f172a;border-radius:20px;box-shadow:0 20px 60px rgba(0,0,0,0.5);overflow:hidden;font-family:Arial,sans-serif;');
d.innerHTML='<div style="background:linear-gradient(135deg,#1d4ed8,#7c3aed);padding:10px 14px;display:flex;align-items:center;justify-content:space-between"><div style="display:flex;align-items:center;gap:8px"><div id="__vf_dot" style="width:8px;height:8px;border-radius:50%;background:#4ade80"></div><span style="color:#fff;font-weight:700;font-size:13px">Voice Assistant</span></div><span id="__vf_prog" style="color:rgba(255,255,255,0.7);font-size:11px"></span></div><div id="__vf_media" style="background:#000;overflow:hidden;display:none"><video id="__vf_vid" style="width:100%;display:block" autoplay></video><img id="__vf_img" style="width:100%;height:180px;object-fit:cover;display:none"/></div><div style="padding:14px"><div id="__vf_lbl" style="font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:#94a3b8;margin-bottom:6px"></div><div id="__vf_q" style="font-size:14px;font-weight:600;color:#f1f5f9;min-height:40px;line-height:1.5"></div><div style="margin-top:10px;display:flex;align-items:center;gap:8px"><span id="__vf_icon" style="font-size:16px">-</span><span id="__vf_msg" style="font-size:12px;color:#94a3b8"></span></div><div style="margin-top:8px;height:3px;background:#1e293b;border-radius:2px"><div id="__vf_bar" style="height:3px;background:linear-gradient(90deg,#3b82f6,#8b5cf6);width:0%;transition:width .5s ease"></div></div><div id="__vf_ans" style="display:none;margin-top:10px;padding:8px 12px;background:#0d2b1e;border:1px solid #166534;border-radius:8px;font-size:12px;color:#4ade80"></div></div>';
document.body.appendChild(d);
})();
"""

# ── SCAN JS (100% safe — no regex, no escapes) ──
def build_scan_js():
    return """
(function(){
var skip={'hidden':1,'submit':1,'button':1,'reset':1,'image':1,'checkbox':1,'radio':1};
var all=document.querySelectorAll('input,textarea,select,[role="textbox"],[role="combobox"]');
var inputs=[];
for(var i=0;i<all.length;i++){
    var el=all[i];
    var vis=!!(el.offsetWidth||el.offsetHeight||el.getClientRects().length);
    var t=(el.type||'').toLowerCase();
    if(vis && !skip[t] && !el.readOnly) inputs.push(el);
}
var result=[];
for(var i=0;i<inputs.length;i++){
    var el=inputs[i];
    var label='';
    var al=el.getAttribute('aria-label');
    if(al) label=al;
    if(!label){
        var alby=el.getAttribute('aria-labelledby');
        if(alby){var t2=document.getElementById(alby);if(t2)label=t2.innerText;}
    }
    if(!label && el.id){
        var lfor=document.querySelector('label[for="'+el.id+'"]');
        if(lfor) label=lfor.innerText;
    }
    if(!label && el.placeholder) label=el.placeholder;
    if(!label && el.getAttribute('formcontrolname')) label=el.getAttribute('formcontrolname');
    if(!label && el.name) label=el.name;
    if(!label){var pl=el.closest('label');if(pl)label=pl.innerText;}
    if(!label){
        var sib=el.previousElementSibling;
        var tries=0;
        while(sib&&tries<3){
            var st=sib.innerText?sib.innerText.trim():'';
            if(st&&st.length>1&&st.length<80){label=st;break;}
            sib=sib.previousElementSibling;tries++;
        }
    }
    if(!label){
        var wrap=el.closest('.form-group,.field,.p-field,.mat-form-field');
        if(wrap){var wl=wrap.querySelector('label,legend');if(wl)label=wl.innerText;}
    }
    if(!label) label='field_'+i;
    label=label.replace(/\s+/g,' ').trim().substring(0,80);
    result.push({pos:i,label:label,type:el.type||el.tagName.toLowerCase()});
}
return result;
})();
"""

# ── DRIVER HELPERS ──
def set_face(driver, image_path):
    with open(image_path,"rb") as f:
        b64=base64.b64encode(f.read()).decode()
    ext=image_path.rsplit(".",1)[-1].lower()
    mime="image/jpeg" if ext in ("jpg","jpeg") else "image/png"
    driver.execute_script(
        "var m=document.getElementById('__vf_media'),"
        "i=document.getElementById('__vf_img'),"
        "v=document.getElementById('__vf_vid');"
        "if(m&&i){m.style.display='block';v.style.display='none';"
        "i.style.display='block';i.src='data:"+mime+";base64,"+b64+"';}"
    )

def play_video(driver, video_path):
    with open(video_path,"rb") as f:
        b64=base64.b64encode(f.read()).decode()
    driver.execute_script(
        "var m=document.getElementById('__vf_media'),"
        "v=document.getElementById('__vf_vid'),"
        "i=document.getElementById('__vf_img');"
        "if(m&&v){m.style.display='block';i.style.display='none';"
        "v.style.display='block';"
        "v.src='data:video/mp4;base64,"+b64+"';v.play();"
        "v.onended=function(){v.style.display='none';i.style.display='block';};}"
    )

def set_field(driver, label, question, idx, total):
    driver.execute_script(
        "document.getElementById('__vf_lbl').textContent=arguments[0];"
        "document.getElementById('__vf_q').textContent=arguments[1];"
        "document.getElementById('__vf_bar').style.width=arguments[2]+'%';"
        "document.getElementById('__vf_prog').textContent=arguments[3];"
        "var a=document.getElementById('__vf_ans');a.style.display='none';a.textContent='';",
        f"Field {idx+1}/{total} - {label}", question,
        int(idx/max(total,1)*100), f"{idx+1}/{total}"
    )

def set_status(driver, icon, msg):
    driver.execute_script(
        "document.getElementById('__vf_icon').textContent=arguments[0];"
        "document.getElementById('__vf_msg').textContent=arguments[1];",
        icon, msg
    )

def show_answer(driver, value):
    driver.execute_script(
        "var a=document.getElementById('__vf_ans');"
        "a.textContent=arguments[0];a.style.display='block';",
        "✓  " + str(value)
    )

def fill_field(driver, pos, value, label=""):
    return driver.execute_script("""
var value=arguments[0], pos=arguments[1], label=(arguments[2]||'').toLowerCase();
var skip={hidden:1,submit:1,button:1,reset:1,image:1,checkbox:1,radio:1};
var all=document.querySelectorAll('input,textarea,select');
var inputs=[];
for(var i=0;i<all.length;i++){
    var el=all[i];
    if(!!(el.offsetWidth||el.offsetHeight||el.getClientRects().length)
       && !skip[(el.type||'').toLowerCase()]) inputs.push(el);
}
var el=inputs[pos]||null;
// Also try label match as fallback
if(label){
    for(var i=0;i<inputs.length;i++){
        var inp=inputs[i];
        var attrs=[
            inp.getAttribute('aria-label')||'',
            inp.getAttribute('placeholder')||'',
            inp.getAttribute('name')||'',
            inp.id||''
        ].join(' ').toLowerCase();
        var lblText='';
        if(inp.id){
            var lbl=document.querySelector('label[for="'+inp.id+'"]');
            if(lbl) lblText=lbl.innerText.toLowerCase();
        }
        var combined=attrs+' '+lblText;
        var words=label.split(' ').filter(function(w){return w.length>2;});
        var match=words.some(function(w){return combined.indexOf(w)>=0;});
        if(match){el=inp;break;}
    }
}
if(!el) return 'not_found';
el.scrollIntoView({behavior:'smooth',block:'center'});
el.focus();
if(el.tagName==='SELECT'){
    var val=value.toLowerCase();
    for(var i=0;i<el.options.length;i++){
        var o=el.options[i];
        if(o.text.toLowerCase().indexOf(val)>=0||o.value.toLowerCase().indexOf(val)>=0){
            el.value=o.value;
            el.dispatchEvent(new Event('change',{bubbles:true}));
            break;
        }
    }
} else {
    var proto=el.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;
    var desc=Object.getOwnPropertyDescriptor(proto,'value');
    if(desc&&desc.set) desc.set.call(el,value); else el.value=value;
    var evts=['input','change','keyup','blur'];
    for(var i=0;i<evts.length;i++) el.dispatchEvent(new Event(evts[i],{bubbles:true}));
}
el.style.outline='2.5px solid #3b82f6';
el.style.boxShadow='0 0 0 4px rgba(59,130,246,0.15)';
setTimeout(function(){el.style.outline='';el.style.boxShadow='';},3000);
return 'ok';
""", value, pos, label)

# ── SMART SCAN ──
def smart_scan(driver):
    scan_js = build_scan_js()
    for attempt in range(25):
        time.sleep(1)
        if attempt in (2,5,10):
            try:
                driver.execute_script("window.scrollTo(0,300);")
                time.sleep(0.3)
                driver.execute_script("window.scrollTo(0,0);")
            except Exception:
                pass
        try:
            fields = driver.execute_script(scan_js)
            if fields:
                print(f"   Found {len(fields)} field(s) after {attempt+1}s")
                return fields
        except Exception as e:
            print(f"   Scan error at {attempt+1}s: {e}")
            return []
        print(f"   [{attempt+1}s] Waiting...", end="\r")
    return []

# ── MAIN ──
def run(url):
    edge_proc = launch_edge(url)

    print("Connecting to Edge...")
    driver = None
    for i in range(8):
        try:
            driver = connect()
            print("Connected!")
            break
        except Exception:
            print(f"   Retrying ({i+1}/8)...")
            time.sleep(2)
    if not driver:
        print("Could not connect to Edge.")
        edge_proc.terminate(); return

    try:
        print(f"\nOpened: {url}")
        print("Log in if needed, navigate to the form, then press Enter.\n")
        input("Press Enter when form is ready...")

        # Check browser still alive
        try:
            _ = driver.current_url
        except Exception:
            print("Browser closed unexpectedly. Please don't close the Edge window.")
            return

        # Inject overlay
        driver.execute_script(build_overlay_js())
        set_face(driver, FACE_IMAGE)
        set_status(driver, "search", "Scanning fields...")

        print("\nScanning form fields...")
        fields = smart_scan(driver)

        if not fields:
            print("No fields auto-detected.")
            print("Make sure the form is visible, then press Enter...")
            input()
            try:
                fields = driver.execute_script(build_scan_js())
            except Exception as e:
                print(f"Scan failed: {e}"); return

        if not fields:
            print("No fields found. Exiting."); return

        print(f"\n{len(fields)} field(s) found:")
        for f in fields:
            print(f"   [{f['pos']}] {f['label']} ({f['type']})")

        # Generate questions
        set_status(driver, "gear", f"Preparing {len(fields)} questions...")
        questions = {}
        for f in fields:
            questions[f["pos"]] = ask_question(f["label"], f["type"])
            print(f"   {f['label']} -> {questions[f['pos']]}")

        filled = 0
        total  = len(fields)

        for idx, field in enumerate(fields):
            pos   = field["pos"]
            label = field["label"]
            q     = questions[pos]

            print(f"\n[{idx+1}/{total}] {label}")
            set_field(driver, label, q, idx, total)

            # Avatar speaks
            set_status(driver, "wait", "Preparing avatar...")
            vid, dur = lipsync(f"[friendly] {q}"[:200])
            if vid:
                play_video(driver, vid)
                try: os.unlink(vid)
                except Exception: pass
                print(f"   Avatar speaking {dur:.1f}s...")
                time.sleep(dur + 0.8)
            else:
                set_face(driver, FACE_IMAGE)
                time.sleep(1.0)

            # Listen
            set_status(driver, "mic", "Listening... speak now")
            wav = listen(RECORD_SECONDS)
            set_status(driver, "gear", "Processing...")
            raw = transcribe(wav)
            try: os.unlink(wav)
            except Exception: pass

            # Manual fallback if voice not heard
            if not raw or raw.strip() in (".",""):
                print(f"   Voice not detected.")
                print(f"   Type manually (or Enter to skip): ", end="", flush=True)
                manual = input().strip()
                if manual:
                    raw = manual
                else:
                    set_status(driver, "skip", "Skipped"); continue

            value = process(label, raw)
            print(f"   -> {value}")

            result = fill_field(driver, pos, value, label)
            if result == "ok":
                filled += 1
                show_answer(driver, value)
                set_status(driver, "ok", str(value))
            else:
                print(f"   Fill failed: {result}")
                set_status(driver, "warn", "Could not fill - try manually")

            time.sleep(0.4)

        # Done
        driver.execute_script(
            "document.getElementById('__vf_q').textContent=arguments[0];"
            "document.getElementById('__vf_bar').style.width='100%';"
            "document.getElementById('__vf_dot').style.background='#4ade80';",
            f"Done! {filled}/{total} filled. Review and submit!"
        )
        print(f"\nDone! {filled}/{total} fields filled.")
        input("Press Enter to close Edge...")

    finally:
        try: driver.quit()
        except Exception: pass
        try: edge_proc.terminate()
        except Exception: pass

if __name__ == "__main__":
    print("=" * 52)
    print("  Universal Voice Form Filler (Edge)")
    print("=" * 52)
    url = sys.argv[1] if len(sys.argv)>1 else input("\nPaste URL: ").strip()
    if not url.startswith("http"): url = "https://" + url
    run(url)