"""
╔══════════════════════════════════════════════════════════╗
║     AUTOMATIC FORM FILLING WITH VOICE — FINAL PROJECT    ║
║     Streamlit UI + Avatar + Voice/Manual + Edge Filler   ║
╚══════════════════════════════════════════════════════════╝

Run:  streamlit run app_final.py
"""

import os, sys, time, tempfile, base64, json, subprocess, threading
import urllib.request
import requests
import sounddevice as sd
import streamlit as st
from dotenv import load_dotenv
from scipy.io.wavfile import write as wav_write, read as wav_read
from groq import Groq
import google.generativeai as genai
import dateparser
from concurrent.futures import ThreadPoolExecutor, as_completed
from selenium import webdriver
from selenium.webdriver.edge.service import Service as EdgeService
from selenium.webdriver.edge.options import Options as EdgeOptions
from webdriver_manager.microsoft import EdgeChromiumDriverManager

# ──────────────────────────── CONFIG ────────────────────────────
load_dotenv()
GROQ_API_KEY   = os.getenv("groq_api_key")
GEMINI_API_KEY = os.getenv("Gemini_API_KEY_3")
GOOEY_API_KEY  = os.getenv("GOOEY_API_KEY_1")

FACE_IMAGE       = r"C:\Users\sneha\Automatic-Form-Filling-with-Voice\cropped_half_body.jpg"
RECORDING_DEVICE = 2
RECORD_SECONDS   = 5
TTS_MODEL        = "canopylabs/orpheus-v1-english"
TTS_VOICE        = "hannah"
EDGE_PATHS       = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
EDGE_DEBUG_PROFILE = r"C:\EdgeDebugProfile"

client = Groq(api_key=GROQ_API_KEY)
genai.configure(api_key=GEMINI_API_KEY)
gemini = genai.GenerativeModel("gemini-2.5-flash")

# ──────────────────────────── FIELDS ────────────────────────────
FIELD_PROMPTS = {
    "Patient Name":                "[friendly] Please tell me your full name.",
    "Age/Date of Birth":           "[friendly] What is your date of birth?",
    "Gender":                      "[friendly] What is your gender?",
    "Contact Number":              "[friendly] Please share your contact number.",
    "Reason for Visit / Symptoms": "[friendly] Please describe your symptoms.",
    "Speciality":                  "[friendly] Which medical speciality do you need?",
    "Doctor Name":                 "[friendly] Any preferred doctor? Say none if not.",
    "Date and Time":               "[friendly] When would you like your appointment?",
}
FIELDS = list(FIELD_PROMPTS.keys())

# ──────────────────────────── TTS ────────────────────────────
def generate_tts(text):
    try:
        resp = client.audio.speech.create(
            model=TTS_MODEL, voice=TTS_VOICE,
            input=text[:200], response_format="wav")
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        resp.write_to_file(tmp.name); tmp.close()
        rate, data = wav_read(tmp.name)
        return tmp.name, len(data)/rate
    except Exception as e:
        print(f"TTS error: {e}"); return None, 3.0

# ──────────────────────────── LIPSYNC ────────────────────────────
def generate_lipsync(text):
    audio, dur = generate_tts(text)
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
                print(f"Gooey rate limit, waiting {w}s..."); time.sleep(w); continue
            if not r.ok: print(f"Gooey {r.status_code}"); break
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

def pregenerate_videos():
    print("Pre-generating lipsync videos (2 at a time)...")
    videos = {}
    with ThreadPoolExecutor(max_workers=2) as ex:
        futures = {ex.submit(generate_lipsync, FIELD_PROMPTS[f]): f for f in FIELDS}
        for future in as_completed(futures):
            field = futures[future]
            try: videos[field] = future.result()
            except Exception: videos[field] = (None, 3.0)
    ready = sum(1 for v,_ in videos.values() if v)
    print(f"Pre-generation done. {ready}/{len(FIELDS)} videos ready")
    return videos

# ──────────────────────────── STT ────────────────────────────
def listen(duration=RECORD_SECONDS):
    rec = sd.rec(int(duration*16000), samplerate=16000,
                 channels=1, dtype="int16", device=RECORDING_DEVICE)
    sd.wait()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav_write(tmp.name, 16000, rec); tmp.close()
    return tmp.name

def transcribe(path):
    try:
        with open(path,"rb") as f:
            r = client.audio.transcriptions.create(
                file=f, model="whisper-large-v3", language="en")
        text = getattr(r,"text","").strip()
        print(f'Heard: "{text}"'); return text
    except Exception as e:
        print(f"STT error: {e}"); return ""

# ──────────────────────────── LLM ────────────────────────────
def safe_text(resp):
    try:
        c = resp.candidates[0] if resp.candidates else None
        if not c or c.finish_reason != 1: return ""
        parts = c.content.parts if c.content else []
        return "".join(p.text for p in parts if hasattr(p,"text")).strip()
    except Exception: return ""

def extract_value(field, raw):
    if not raw or raw.strip() in (".","","none"): return ""
    try:
        r = gemini.generate_content(
            f'Field "{field}". User said "{raw}". Extract only the value. Return value only.',
            generation_config=genai.types.GenerationConfig(temperature=0, max_output_tokens=50))
        v = safe_text(r)
        return v if v else raw
    except Exception: return raw

def process_value(field, raw):
    val = extract_value(field, raw)
    low = field.lower()
    if any(k in low for k in ("birth","dob")):
        dt = dateparser.parse(val)
        return str(dt.date()) if dt else val
    if any(k in low for k in ("date","time","appointment")):
        dt = dateparser.parse(val)
        return str(dt) if dt else val
    return val

# ──────────────────────────── STREAMLIT AVATAR ────────────────────────────
def show_video(video_path, ph):
    with open(video_path,"rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ph.markdown(
        f'<video width="300" autoplay>'
        f'<source src="data:video/mp4;base64,{b64}" type="video/mp4"></video>',
        unsafe_allow_html=True)

def show_static(ph):
    if os.path.exists(FACE_IMAGE):
        ph.image(FACE_IMAGE, caption="Voice Assistant", width=280)

# ──────────────────────────── EDGE BROWSER ────────────────────────────
def find_edge():
    for p in EDGE_PATHS:
        if os.path.exists(p): return p
    import shutil
    return shutil.which("msedge") or shutil.which("microsoft-edge")

def launch_edge(url):
    edge = find_edge()
    if not edge:
        return None, "Edge not found. Update EDGE_PATHS in config."
    os.makedirs(EDGE_DEBUG_PROFILE, exist_ok=True)
    proc = subprocess.Popen([
        edge,
        "--remote-debugging-port=9222",
        "--user-data-dir=" + EDGE_DEBUG_PROFILE,
        "--no-first-run", "--no-default-browser-check",
        "--disable-popup-blocking", "--disable-notifications",
        url
    ])
    time.sleep(4)
    return proc, None

def connect_edge():
    opts = EdgeOptions()
    opts.add_experimental_option("debuggerAddress", "localhost:9222")
    return webdriver.Edge(
        service=EdgeService(EdgeChromiumDriverManager().install()),
        options=opts)

# ──────────────────────────── BROWSER JS ────────────────────────────
def build_overlay():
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

def build_scan():
    return """
(function(){
var skip={hidden:1,submit:1,button:1,reset:1,image:1,checkbox:1,radio:1};
var all=document.querySelectorAll('input,textarea,select,[role="textbox"],[role="combobox"]');
var inputs=[];
for(var i=0;i<all.length;i++){
    var el=all[i];
    if(!!(el.offsetWidth||el.offsetHeight||el.getClientRects().length)
       && !skip[(el.type||'').toLowerCase()] && !el.readOnly) inputs.push(el);
}
var result=[];
for(var i=0;i<inputs.length;i++){
    var el=inputs[i]; var label='';
    var al=el.getAttribute('aria-label'); if(al) label=al;
    if(!label){var alby=el.getAttribute('aria-labelledby');
        if(alby){var t=document.getElementById(alby);if(t)label=t.innerText;}}
    if(!label&&el.id){var lf=document.querySelector('label[for="'+el.id+'"]');if(lf)label=lf.innerText;}
    if(!label&&el.placeholder) label=el.placeholder;
    if(!label&&el.getAttribute('formcontrolname')) label=el.getAttribute('formcontrolname');
    if(!label&&el.name) label=el.name;
    if(!label){var pl=el.closest('label');if(pl)label=pl.innerText;}
    if(!label){var sib=el.previousElementSibling,tr=0;
        while(sib&&tr<3){var st=sib.innerText?sib.innerText.trim():'';
            if(st&&st.length>1&&st.length<80){label=st;break;}
            sib=sib.previousElementSibling;tr++;}}
    if(!label){var wr=el.closest('.form-group,.field,.p-field,.mat-form-field');
        if(wr){var wl=wr.querySelector('label,legend');if(wl)label=wl.innerText;}}
    if(!label) label='field_'+i;
    label=label.replace(/\s+/g,' ').trim().substring(0,80);
    result.push({pos:i,label:label,type:el.type||el.tagName.toLowerCase()});
}
return result;
})();
"""

def d_set_face(driver, image_path):
    with open(image_path,"rb") as f: b64=base64.b64encode(f.read()).decode()
    ext=image_path.rsplit(".",1)[-1].lower()
    mime="image/jpeg" if ext in ("jpg","jpeg") else "image/png"
    driver.execute_script(
        "var m=document.getElementById('__vf_media'),i=document.getElementById('__vf_img'),v=document.getElementById('__vf_vid');"
        "if(m&&i){m.style.display='block';v.style.display='none';i.style.display='block';i.src='data:"+mime+";base64,"+b64+"';}")

def d_play_video(driver, vpath):
    with open(vpath,"rb") as f: b64=base64.b64encode(f.read()).decode()
    driver.execute_script(
        "var m=document.getElementById('__vf_media'),v=document.getElementById('__vf_vid'),i=document.getElementById('__vf_img');"
        "if(m&&v){m.style.display='block';i.style.display='none';v.style.display='block';"
        "v.src='data:video/mp4;base64,"+b64+"';v.play();"
        "v.onended=function(){v.style.display='none';i.style.display='block';};}")

def d_set_field(driver, label, question, idx, total):
    driver.execute_script(
        "document.getElementById('__vf_lbl').textContent=arguments[0];"
        "document.getElementById('__vf_q').textContent=arguments[1];"
        "document.getElementById('__vf_bar').style.width=arguments[2]+'%';"
        "document.getElementById('__vf_prog').textContent=arguments[3];"
        "var a=document.getElementById('__vf_ans');a.style.display='none';a.textContent='';",
        f"Field {idx+1}/{total} - {label}", question,
        int(idx/max(total,1)*100), f"{idx+1}/{total}")

def d_status(driver, icon, msg):
    driver.execute_script(
        "document.getElementById('__vf_icon').textContent=arguments[0];"
        "document.getElementById('__vf_msg').textContent=arguments[1];",
        icon, msg)

def d_answer(driver, value):
    driver.execute_script(
        "var a=document.getElementById('__vf_ans');a.textContent=arguments[0];a.style.display='block';",
        "✓  "+str(value))

def d_fill(driver, pos, value, label=""):
    return driver.execute_script("""
var value=arguments[0],pos=arguments[1],label=(arguments[2]||'').toLowerCase();
var skip={hidden:1,submit:1,button:1,reset:1,image:1,checkbox:1,radio:1};
var all=document.querySelectorAll('input,textarea,select');
var inputs=[];
for(var i=0;i<all.length;i++){
    var el=all[i];
    if(!!(el.offsetWidth||el.offsetHeight||el.getClientRects().length)
       && !skip[(el.type||'').toLowerCase()]) inputs.push(el);
}
var el=inputs[pos]||null;
if(label){
    for(var i=0;i<inputs.length;i++){
        var inp=inputs[i];
        var attrs=[inp.getAttribute('aria-label')||'',inp.getAttribute('placeholder')||'',
                   inp.getAttribute('name')||'',inp.id||''].join(' ').toLowerCase();
        var lblText='';
        if(inp.id){var lbl=document.querySelector('label[for="'+inp.id+'"]');if(lbl)lblText=lbl.innerText.toLowerCase();}
        var combined=attrs+' '+lblText;
        var words=label.split(' ').filter(function(w){return w.length>2;});
        if(words.some(function(w){return combined.indexOf(w)>=0;})){el=inp;break;}
    }
}
if(!el) return 'not_found';
el.scrollIntoView({behavior:'smooth',block:'center'});el.focus();
if(el.tagName==='SELECT'){
    var val=value.toLowerCase();
    for(var i=0;i<el.options.length;i++){
        var o=el.options[i];
        if(o.text.toLowerCase().indexOf(val)>=0||o.value.toLowerCase().indexOf(val)>=0){
            el.value=o.value;el.dispatchEvent(new Event('change',{bubbles:true}));break;}}
}else{
    var proto=el.tagName==='TEXTAREA'?HTMLTextAreaElement.prototype:HTMLInputElement.prototype;
    var desc=Object.getOwnPropertyDescriptor(proto,'value');
    if(desc&&desc.set)desc.set.call(el,value);else el.value=value;
    var evts=['input','change','keyup','blur'];
    for(var i=0;i<evts.length;i++)el.dispatchEvent(new Event(evts[i],{bubbles:true}));
}
el.style.outline='2.5px solid #3b82f6';el.style.boxShadow='0 0 0 4px rgba(59,130,246,0.15)';
setTimeout(function(){el.style.outline='';el.style.boxShadow='';},3000);
return 'ok';
""", value, pos, label)

def smart_scan(driver):
    scan = build_scan()
    for attempt in range(25):
        time.sleep(1)
        if attempt in (2,5,10):
            try:
                driver.execute_script("window.scrollTo(0,300);")
                time.sleep(0.3)
                driver.execute_script("window.scrollTo(0,0);")
            except Exception: pass
        try:
            fields = driver.execute_script(scan)
            if fields:
                return fields
        except Exception as e:
            print(f"Scan error: {e}"); return []
    return []

# ──────────────────────────── EDGE FILL WORKER (background thread) ────────────────────────────
def edge_fill_worker(url, form_data, log, stop_ev):
    def lg(msg):
        log.append(msg); print(msg)

    proc, err = launch_edge(url)
    if err: lg(f"ERROR: {err}"); return

    driver = None
    for i in range(8):
        try: driver = connect_edge(); break
        except Exception:
            time.sleep(2)
    if not driver:
        lg("ERROR: Could not connect to Edge."); return

    try:
        lg(f"READY: Edge opened. Log in if needed, then come back here.")

        # Wait for user to click Ready in Streamlit
        while not stop_ev.is_set():
            time.sleep(0.5)
        stop_ev.clear()  # reset for next use

        try: _ = driver.current_url
        except Exception:
            lg("ERROR: Browser was closed."); return

        driver.execute_script(build_overlay())
        d_set_face(driver, FACE_IMAGE)
        d_status(driver, "🔍", "Scanning fields...")
        lg("SCANNING: Scanning form fields...")

        fields = smart_scan(driver)
        if not fields:
            lg("WAITING: No fields found. Make sure form is visible.")
            while not stop_ev.is_set():
                time.sleep(0.5)
            stop_ev.clear()
            fields = driver.execute_script(build_scan())

        if not fields:
            lg("ERROR: No fields found."); return

        field_labels = [f["label"] for f in fields]
        lg("FIELDS:" + json.dumps(field_labels))

        filled = 0
        total  = len(fields)

        for idx, field in enumerate(fields):
            if stop_ev.is_set():
                break
            pos   = field["pos"]
            label = field["label"]

            # Get value from form_data (already collected via voice/manual)
            # Match by label similarity
            value = ""
            label_low = label.lower()
            for k, v in form_data.items():
                if any(word in label_low for word in k.lower().split() if len(word)>2):
                    value = str(v); break
            if not value:
                # Fallback: ask for manual input via log signal
                lg(f"MANUAL_INPUT:{idx}:{label}")
                # Wait for value to be set
                waited = 0
                while f"VALUE:{idx}:" not in "\n".join(log) and waited < 60:
                    time.sleep(0.5); waited += 0.5
                for entry in log:
                    if entry.startswith(f"VALUE:{idx}:"):
                        value = entry.split(":",2)[2]; break

            if not value:
                lg(f"SKIP:{idx}:{label}"); continue

            d_set_field(driver, label, f"Filling: {label}", idx, total)
            result = d_fill(driver, pos, value, label)
            if result == "ok":
                filled += 1
                d_answer(driver, value)
                d_status(driver, "✅", str(value))
                lg(f"FILLED:{label}:{value}")
            else:
                d_status(driver, "⚠️", "Could not fill")
                lg(f"FAILED:{label}")
            time.sleep(0.4)

        driver.execute_script(
            "document.getElementById('__vf_q').textContent=arguments[0];"
            "document.getElementById('__vf_bar').style.width='100%';"
            "document.getElementById('__vf_dot').style.background='#4ade80';",
            f"Done! {filled}/{total} filled. Review and submit!")
        lg(f"DONE:{filled}:{total}")

    finally:
        try: driver.quit()
        except Exception: pass
        try: proc.terminate()
        except Exception: pass

# ──────────────────────────── STREAMLIT UI ────────────────────────────
st.set_page_config(
    page_title="Auto Form Filler with Voice",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CSS
st.markdown("""
<style>
    .main { background: #0f172a; }
    .stApp { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); }
    h1 { color: #f1f5f9 !important; }
    .stCaption { color: #94a3b8 !important; }
    .field-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 12px 16px;
        margin: 4px 0;
    }
    .field-label { color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 1px; }
    .field-value { color: #f1f5f9; font-size: 15px; font-weight: 600; margin-top: 4px; }
    .field-empty { color: #475569; font-size: 14px; margin-top: 4px; }
    .status-box {
        background: #1e293b;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
        color: #f1f5f9;
    }
    div[data-testid="stButton"] button {
        background: linear-gradient(135deg, #1d4ed8, #7c3aed) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 0.6rem 1.2rem !important;
    }
</style>
""", unsafe_allow_html=True)

# Session state init
defaults = {
    "form": {f: "" for f in FIELDS},
    "filling": False,
    "collected": False,
    "edge_log": [],
    "edge_stop": None,
    "edge_worker": None,
    "edge_running": False,
    "edge_fields": [],
    "manual_pending": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── HEADER ──
col_title, col_logo = st.columns([3,1])
with col_title:
    st.title("🎙️ Automatic Form Filling with Voice")
    st.caption("Speak your details • Avatar asks questions • Fills any website automatically")
with col_logo:
    if os.path.exists(FACE_IMAGE):
        st.image(FACE_IMAGE, width=120)

st.divider()

# ── TWO COLUMNS: LEFT = form, RIGHT = avatar + controls ──
left, right = st.columns([3, 2])

with left:
    st.subheader("📋 Collected Data")
    cols = st.columns(2)
    field_placeholders = []
    for i, field in enumerate(FIELDS):
        with cols[i % 2]:
            ph = st.empty()
            val = st.session_state.form.get(field, "")
            if val:
                ph.markdown(
                    f'<div class="field-card">'
                    f'<div class="field-label">{field}</div>'
                    f'<div class="field-value">{val}</div>'
                    f'</div>', unsafe_allow_html=True)
            else:
                ph.markdown(
                    f'<div class="field-card">'
                    f'<div class="field-label">{field}</div>'
                    f'<div class="field-empty">Not filled yet</div>'
                    f'</div>', unsafe_allow_html=True)
            field_placeholders.append(ph)

with right:
    st.subheader("🤖 Voice Assistant")
    avatar_ph = st.empty()
    show_static(avatar_ph)
    status_ph = st.empty()

st.divider()

# ── STEP 1: VOICE / MANUAL COLLECTION ──
st.subheader("Step 1 — Collect Your Details")
input_mode = st.radio(
    "Input mode",
    ["🎙️ Voice (speak answers)", "⌨️ Manual (type answers)", "🔀 Mixed (voice with manual fallback)"],
    horizontal=True,
    label_visibility="collapsed"
)

if not st.session_state.filling:
    if st.button("▶️ Start Collecting Details", use_container_width=True):
        st.session_state.filling = True
        st.rerun()

if st.session_state.filling and not st.session_state.collected:
    # Determine which fields still need filling
    pending = [f for f in FIELDS if not st.session_state.form.get(f)]
    if not pending:
        st.session_state.collected = True
        st.session_state.filling   = False
        st.rerun()

    current = pending[0]
    question = FIELD_PROMPTS[current].replace("[friendly] ", "")
    done_count = len(FIELDS) - len(pending)
    progress = done_count / len(FIELDS)

    st.progress(progress, text=f"Field {done_count+1} of {len(FIELDS)}: **{current}**")
    status_ph.markdown(
        f'<div class="status-box">❓ {question}</div>',
        unsafe_allow_html=True)

    use_voice = "Voice" in input_mode or "Mixed" in input_mode

    if use_voice:
        # Pre-generate lipsync for this field only (faster than pre-generating all)
        with st.spinner("Preparing avatar..."):
            video, dur = generate_lipsync(FIELD_PROMPTS[current])
        if video:
            show_video(video, avatar_ph)
            try: os.unlink(video)
            except Exception: pass
            time.sleep(dur + 0.5)
        show_static(avatar_ph)

        status_ph.markdown(
            f'<div class="status-box">🎤 Listening... speak your answer now</div>',
            unsafe_allow_html=True)
        wav = listen(RECORD_SECONDS)
        raw = transcribe(wav)
        try: os.unlink(wav)
        except Exception: pass

        if raw and raw.strip() not in (".",""):
            value = process_value(current, raw)
        else:
            if "Mixed" in input_mode:
                status_ph.markdown(
                    f'<div class="status-box">⌨️ Voice not detected. Type your answer below:</div>',
                    unsafe_allow_html=True)
                value = st.text_input(f"Enter {current}:", key=f"manual_{current}")
                if not st.button("✅ Confirm", key=f"confirm_{current}"):
                    st.stop()
            else:
                value = ""
    else:
        # Pure manual
        value = st.text_input(f"Enter {current}:", key=f"manual_{current}")
        if not st.button("✅ Confirm", key=f"confirm_{current}"):
            st.stop()
        value = process_value(current, value)

    if value:
        st.session_state.form[current] = value
        # Update display
        idx = FIELDS.index(current)
        field_placeholders[idx].markdown(
            f'<div class="field-card">'
            f'<div class="field-label">{current}</div>'
            f'<div class="field-value">{value}</div>'
            f'</div>', unsafe_allow_html=True)

    st.rerun()

# Show completion
if st.session_state.collected:
    status_ph.markdown(
        '<div class="status-box" style="border-color:#22c55e">✅ All details collected!</div>',
        unsafe_allow_html=True)

st.divider()

# ── STEP 2: FILL ON WEBSITE ──
st.subheader("Step 2 — Fill on Any Website")

if not st.session_state.collected:
    st.info("💡 Complete Step 1 first to collect your details.")
else:
    url_col, btn_col = st.columns([4, 1])
    with url_col:
        target_url = st.text_input(
            "Website URL",
            placeholder="https://demoqa.com/automation-practice-form",
            key="target_url",
            label_visibility="collapsed"
        )
    with btn_col:
        start_fill = st.button(
            "🚀 Fill Website",
            disabled=not target_url or st.session_state.edge_running,
            use_container_width=True
        )

    st.caption("Works with: Hospital booking • IRCTC (after login) • Facebook • Any web form")

    # Edge fill log display
    log_ph    = st.empty()
    ready_ph  = st.empty()
    manual_ph = st.empty()

    if start_fill and target_url:
        st.session_state.edge_log     = []
        st.session_state.edge_running = True
        stop_ev = threading.Event()
        st.session_state.edge_stop = stop_ev

        worker = threading.Thread(
            target=edge_fill_worker,
            args=(target_url, st.session_state.form,
                  st.session_state.edge_log, stop_ev),
            daemon=True
        )
        worker.start()
        st.session_state.edge_worker = worker
        st.rerun()

    if st.session_state.edge_running:
        log = st.session_state.edge_log
        worker = st.session_state.get("edge_worker")

        # Check for signals in log
        latest = "\n".join(log[-5:]) if log else ""

        if "READY:" in latest:
            ready_ph.markdown(
                '<div class="status-box">🌐 Edge is open. Log in if needed, then click Ready.</div>',
                unsafe_allow_html=True)
            if st.button("✅ Ready — Start Filling", key="edge_ready"):
                st.session_state.edge_stop.set()
                st.rerun()

        elif "WAITING:" in latest:
            ready_ph.markdown(
                '<div class="status-box">⚠️ No fields found. Navigate to form page, then click Scan.</div>',
                unsafe_allow_html=True)
            if st.button("🔍 Scan Again", key="edge_scan"):
                st.session_state.edge_stop.set()
                st.rerun()

        elif "MANUAL_INPUT:" in latest:
            for entry in reversed(log):
                if entry.startswith("MANUAL_INPUT:"):
                    parts = entry.split(":",2)
                    fidx, flabel = parts[1], parts[2]
                    manual_val = manual_ph.text_input(
                        f"Enter value for '{flabel}':", key=f"edge_manual_{fidx}")
                    if st.button("✅ Submit", key=f"edge_manual_btn_{fidx}"):
                        log.append(f"VALUE:{fidx}:{manual_val}")
                        st.rerun()
                    break

        elif "DONE:" in latest:
            for entry in log:
                if entry.startswith("DONE:"):
                    parts = entry.split(":")
                    ready_ph.success(f"🎉 Done! {parts[1]}/{parts[2]} fields filled. Submit in the browser.")
                    break
            st.session_state.edge_running = False

        elif "ERROR:" in latest:
            ready_ph.error(latest)
            st.session_state.edge_running = False

        # Show live log
        if log:
            display_log = [l for l in log if not any(
                l.startswith(p) for p in ["FIELDS:","VALUE:","MANUAL_INPUT:","READY:","WAITING:","DONE:"])]
            if display_log:
                log_ph.text_area("Live log", "\n".join(display_log[-20:]), height=150)

        # Check if worker died
        if worker and not worker.is_alive() and st.session_state.edge_running:
            st.session_state.edge_running = False
            st.rerun()

        if st.session_state.edge_running:
            time.sleep(1)
            st.rerun()

    # Stop button
    if st.session_state.edge_running:
        if st.button("⏹️ Stop", key="edge_stop_btn"):
            if st.session_state.edge_stop:
                st.session_state.edge_stop.set()
            st.session_state.edge_running = False
            st.rerun()

st.divider()

# ── STEP 3: EDIT / RESET ──
with st.expander("✏️ Edit Collected Data"):
    edited = {}
    ecols = st.columns(2)
    for i, field in enumerate(FIELDS):
        with ecols[i % 2]:
            edited[field] = st.text_input(
                field,
                value=st.session_state.form.get(field, ""),
                key=f"edit_{field}"
            )
    if st.button("💾 Save Changes"):
        st.session_state.form = edited
        st.session_state.collected = any(v for v in edited.values())
        st.success("Saved!")
        st.rerun()

if st.button("🔄 Reset Everything"):
    for k in defaults:
        st.session_state[k] = defaults[k]
    st.rerun()