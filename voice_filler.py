"""
voice_filler.py — Universal Live Voice Form Filler
Uses Selenium (no asyncio) — works perfectly on Windows Python 3.12

Run: python voice_filler.py https://www.irctc.co.in/nget/train-search
  or: python voice_filler.py   (will prompt for URL)

Install deps (one time):
    pip install selenium webdriver-manager groq google-generativeai sounddevice scipy dateparser python-dotenv requests
"""

import os, sys, time, tempfile, base64, json
import urllib.request
import requests
import sounddevice as sd
from scipy.io.wavfile import write as wav_write, read as wav_read
from groq import Groq
import google.generativeai as genai
import dateparser
from dotenv import load_dotenv

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import Select
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# ─────────────────────────── CONFIG ───────────────────────────
load_dotenv()
GROQ_API_KEY   = os.getenv("groq_api_key")
GEMINI_API_KEY = os.getenv("Gemini_API_KEY_3")
GOOEY_API_KEY  = os.getenv("GOOEY_API_KEY_1")

FACE_IMAGE       = r"C:\Users\sneha\Automatic-Form-Filling-with-Voice\cropped_half_body.jpg"
RECORDING_DEVICE = 2
RECORD_SECONDS   = 5
TTS_MODEL        = "canopylabs/orpheus-v1-english"
TTS_VOICE        = "hannah"

client = Groq(api_key=GROQ_API_KEY)
genai.configure(api_key=GEMINI_API_KEY)
gemini = genai.GenerativeModel("gemini-2.5-flash")

# ─────────────────────────── TTS + LIPSYNC ───────────────────────────
def generate_tts(text: str):
    try:
        resp = client.audio.speech.create(
            model=TTS_MODEL, voice=TTS_VOICE,
            input=text[:200], response_format="wav",
        )
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        resp.write_to_file(tmp.name)
        tmp.close()
        rate, data = wav_read(tmp.name)
        return tmp.name, len(data) / rate
    except Exception as e:
        print(f"   ❌ TTS: {e}")
        return None, 3.0

def generate_lipsync(text: str):
    audio, duration = generate_tts(text)
    if not audio:
        return None, duration
    for attempt in range(3):
        try:
            with open(FACE_IMAGE, "rb") as img, open(audio, "rb") as aud:
                r = requests.post(
                    "https://api.gooey.ai/v2/Lipsync/form/",
                    headers={"Authorization": f"Bearer {GOOEY_API_KEY}"},
                    files=[("input_face", img), ("input_audio", aud)],
                    data={"json": json.dumps({})}, timeout=120,
                )
            if r.status_code == 429:
                w = 130 if attempt == 0 else 60
                print(f"   ⚠️  Gooey rate limit, waiting {w}s...")
                time.sleep(w); continue
            if not r.ok:
                print(f"   ❌ Gooey {r.status_code}"); break
            url = r.json().get("output", {}).get("output_video")
            if not url: break
            out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            urllib.request.urlretrieve(url, out.name)
            out.close()
            os.unlink(audio)
            print(f"   ✅ Lipsync {duration:.1f}s")
            return out.name, duration
        except Exception as e:
            print(f"   ❌ Lipsync: {e}"); break
    if audio and os.path.exists(audio):
        os.unlink(audio)
    return None, duration

# ─────────────────────────── AUDIO ───────────────────────────
def listen(duration=RECORD_SECONDS) -> str:
    print(f"   🎤 Listening {duration}s...")
    rec = sd.rec(int(duration * 16000), samplerate=16000,
                 channels=1, dtype="int16", device=RECORDING_DEVICE)
    sd.wait()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    wav_write(tmp.name, 16000, rec)
    tmp.close()
    return tmp.name

def transcribe(path: str) -> str:
    try:
        with open(path, "rb") as f:
            r = client.audio.transcriptions.create(
                file=f, model="whisper-large-v3", language="en"
            )
        text = getattr(r, "text", "").strip()
        print(f"   ✅ Heard: \"{text}\"")
        return text
    except Exception as e:
        print(f"   ❌ STT: {e}"); return ""

# ─────────────────────────── LLM ───────────────────────────
def safe_text(resp) -> str:
    try:
        c = resp.candidates[0] if resp.candidates else None
        if not c or c.finish_reason != 1: return ""
        parts = c.content.parts if c.content else []
        return "".join(p.text for p in parts if hasattr(p, "text")).strip()
    except Exception: return ""

def generate_question(label: str, ftype: str) -> str:
    try:
        r = gemini.generate_content(
            f'Write a short friendly question (max 12 words) asking for "{label}" '
            f'(input type: {ftype}). Return only the question.',
            generation_config=genai.types.GenerationConfig(temperature=0.3, max_output_tokens=30),
        )
        q = safe_text(r)
        return q if q else f"Please enter your {label}."
    except Exception:
        return f"Please enter your {label}."

def extract_value(label: str, raw: str) -> str:
    if not raw or raw.strip() in (".", ""):
        return ""
    try:
        r = gemini.generate_content(
            f'Field: "{label}". User said: "{raw}". '
            f'Extract only the value for this field. Return value only, no explanation.',
            generation_config=genai.types.GenerationConfig(temperature=0, max_output_tokens=50),
        )
        v = safe_text(r)
        return v if v else raw
    except Exception:
        return raw

def process_value(label: str, raw: str) -> str:
    value = extract_value(label, raw)
    low   = label.lower()
    if any(k in low for k in ("birth", "dob")):
        dt = dateparser.parse(value)
        return str(dt.date()) if dt else value
    if any(k in low for k in ("date", "time", "appointment")):
        dt = dateparser.parse(value)
        return str(dt) if dt else value
    return value

# ─────────────────────────── OVERLAY JS ───────────────────────────
OVERLAY_JS = """
(function() {
    if (document.getElementById('__vf__')) return;
    const d = document.createElement('div');
    d.id = '__vf__';
    d.style.cssText = `
        position:fixed;bottom:20px;right:20px;z-index:2147483647;
        width:300px;background:#0f172a;border-radius:20px;
        box-shadow:0 20px 60px rgba(0,0,0,0.5);overflow:hidden;
        font-family:-apple-system,BlinkMacSystemFont,sans-serif;
    `;
    d.innerHTML = `
        <div style="background:linear-gradient(135deg,#1d4ed8,#7c3aed);padding:10px 14px;display:flex;align-items:center;justify-content:space-between">
            <div style="display:flex;align-items:center;gap:8px">
                <div id="__vf_dot__" style="width:8px;height:8px;border-radius:50%;background:#4ade80"></div>
                <span style="color:#fff;font-weight:700;font-size:13px">🎙️ Voice Assistant</span>
            </div>
            <span id="__vf_prog__" style="color:rgba(255,255,255,0.7);font-size:11px"></span>
        </div>
        <div id="__vf_media__" style="background:#000;height:180px;overflow:hidden;display:none">
            <video id="__vf_vid__" style="width:100%;display:block" autoplay></video>
            <img  id="__vf_img__" style="width:100%;height:180px;object-fit:cover;display:none" />
        </div>
        <div style="padding:14px">
            <div id="__vf_label__" style="font-size:10px;font-weight:700;letter-spacing:1px;text-transform:uppercase;color:#94a3b8;margin-bottom:6px"></div>
            <div id="__vf_q__" style="font-size:14px;font-weight:600;color:#f1f5f9;min-height:40px;line-height:1.5"></div>
            <div style="margin-top:10px;display:flex;align-items:center;gap:8px">
                <span id="__vf_icon__" style="font-size:16px">⏳</span>
                <span id="__vf_msg__"  style="font-size:12px;color:#94a3b8"></span>
            </div>
            <div style="margin-top:8px;height:3px;background:#1e293b;border-radius:2px">
                <div id="__vf_bar__" style="height:3px;background:linear-gradient(90deg,#3b82f6,#8b5cf6);width:0%;transition:width .5s ease"></div>
            </div>
            <div id="__vf_ans__" style="display:none;margin-top:10px;padding:8px 12px;
                background:#0d2b1e;border:1px solid #166534;border-radius:8px;
                font-size:12px;color:#4ade80"></div>
        </div>
    `;
    document.body.appendChild(d);
})();
"""

def js_set_face(driver, image_path: str):
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ext  = image_path.rsplit(".", 1)[-1].lower()
    mime = "image/jpeg" if ext in ("jpg","jpeg") else "image/png"
    driver.execute_script(f"""
        var m = document.getElementById('__vf_media__');
        var i = document.getElementById('__vf_img__');
        var v = document.getElementById('__vf_vid__');
        if (m && i) {{
            m.style.display='block';
            v.style.display='none';
            i.style.display='block';
            i.src='data:{mime};base64,{b64}';
        }}
    """)

def js_play_video(driver, video_path: str):
    with open(video_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    driver.execute_script(f"""
        var m = document.getElementById('__vf_media__');
        var v = document.getElementById('__vf_vid__');
        var i = document.getElementById('__vf_img__');
        if (m && v) {{
            m.style.display='block';
            i.style.display='none';
            v.style.display='block';
            v.src='data:video/mp4;base64,{b64}';
            v.play();
            v.onended = function() {{
                v.style.display='none';
                i.style.display='block';
            }};
        }}
    """)

def js_set_field(driver, label, question, idx, total):
    q   = question.replace("'", "\\'")
    lbl = label.replace("'", "\\'")
    pct = int(idx / max(total, 1) * 100)
    driver.execute_script(f"""
        document.getElementById('__vf_label__').textContent = 'Field {idx+1}/{total} · {lbl}';
        document.getElementById('__vf_q__').textContent     = '{q}';
        document.getElementById('__vf_bar__').style.width   = '{pct}%';
        document.getElementById('__vf_prog__').textContent  = '{idx+1}/{total}';
        var a = document.getElementById('__vf_ans__');
        a.style.display='none'; a.textContent='';
    """)

def js_status(driver, icon, msg):
    m = msg.replace("'", "\\'")
    driver.execute_script(f"""
        document.getElementById('__vf_icon__').textContent = '{icon}';
        document.getElementById('__vf_msg__').textContent  = '{m}';
    """)

def js_show_answer(driver, value):
    v = str(value).replace("'", "\\'")
    driver.execute_script(f"""
        var a = document.getElementById('__vf_ans__');
        a.textContent = '✓  {v}'; a.style.display='block';
    """)

def js_fill(driver, pos: int, value: str):
    v = str(value).replace("'","\'").replace("`","").replace("\n"," ")
    result = driver.execute_script(f"""
        const skip = ['hidden','submit','button','reset','image','checkbox','radio'];
        const inputs = Array.from(document.querySelectorAll('input,textarea,select'))
            .filter(el => !!(el.offsetWidth||el.offsetHeight||el.getClientRects().length))
            .filter(el => !skip.includes((el.type||'').toLowerCase()));
        const el = inputs[{pos}];
        if (!el) return 'not_found';
        el.scrollIntoView({{behavior:'smooth',block:'center'}});
        if (el.tagName === 'SELECT') {{
            const val = '{v}'.toLowerCase();
            const opt = Array.from(el.options).find(o =>
                o.text.toLowerCase().includes(val)||o.value.toLowerCase().includes(val));
            if (opt) {{ el.value=opt.value; el.dispatchEvent(new Event('change',{{bubbles:true}})); }}
        }} else {{
            const desc = Object.getOwnPropertyDescriptor(
                el.tagName==='TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype,
                'value');
            if (desc && desc.set) desc.set.call(el, '{v}');
            else el.value = '{v}';
            ['input','change','keyup'].forEach(t =>
                el.dispatchEvent(new Event(t, {{bubbles:true}})));
        }}
        el.style.outline='2.5px solid #3b82f6';
        el.style.boxShadow='0 0 0 4px rgba(59,130,246,0.15)';
        setTimeout(()=>{{el.style.outline='';el.style.boxShadow='';}},3000);
        return 'ok';
    """)
    return result

# ─────────────────────────── FIELD SCANNER ───────────────────────────
SCAN_JS = """
(function() {
    const skip = ['hidden','submit','button','reset','image','checkbox','radio'];
    const inputs = Array.from(document.querySelectorAll('input,textarea,select,p-autocomplete input,p-calendar input'))
        .filter(el => !!(el.offsetWidth||el.offsetHeight||el.getClientRects().length))
        .filter(el => !skip.includes((el.type||'').toLowerCase()));

    return inputs.map((el, i) => {
        let label = '';

        // 1. aria-label / aria-labelledby
        if (el.getAttribute('aria-label')) label = el.getAttribute('aria-label');
        else if (el.getAttribute('aria-labelledby')) {
            const t = document.getElementById(el.getAttribute('aria-labelledby'));
            if (t) label = t.innerText.trim();
        }
        // 2. <label for="id">
        if (!label && el.id) {
            const l = document.querySelector('label[for="' + el.id + '"]');
            if (l) label = l.innerText.trim();
        }
        // 3. placeholder
        if (!label && el.placeholder) label = el.placeholder;
        // 4. Angular formControlName / ng-reflect-name
        if (!label && el.getAttribute('formcontrolname'))
            label = el.getAttribute('formcontrolname').replace(/([a-z])([A-Z])/g,'$1 $2').replace(/[_-]/g,' ');
        if (!label && el.getAttribute('ng-reflect-name'))
            label = el.getAttribute('ng-reflect-name').replace(/([a-z])([A-Z])/g,'$1 $2').replace(/[_-]/g,' ');
        // 5. name attr
        if (!label && el.name)
            label = el.name.replace(/[_\\-]/g,' ').replace(/([a-z])([A-Z])/g,'$1 $2');
        // 6. wrapping label
        if (!label) { const p = el.closest('label'); if (p) label = p.innerText.trim(); }
        // 7. preceding sibling text
        if (!label) {
            let sib = el.previousElementSibling;
            while (sib) {
                const t = sib.innerText?.trim();
                if (t && t.length < 80 && t.length > 1) { label = t; break; }
                sib = sib.previousElementSibling;
            }
        }
        // 8. parent container label (PrimeNG, Material etc.)
        if (!label) {
            const p = el.closest('.p-field,.mat-form-field,.form-group,.field,.input-group,div');
            if (p) {
                const lbl = p.querySelector('label,span.label,.label,legend');
                if (lbl) label = lbl.innerText.trim();
            }
        }
        if (!label) label = 'field_' + i;

        return {
            pos:   i,
            label: label.replace(/[\\n\\r\\t]+/g,' ').trim().substring(0,80),
            type:  el.type || el.tagName.toLowerCase(),
        };
    });
})();
"""

# ─────────────────────────── MAIN ───────────────────────────
def run(url: str):
    print("\n🚀 Launching Chrome...")
    opts = Options()
    opts.add_argument("--start-maximized")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)

    # Uncomment to reuse your existing Chrome profile (keeps logins):
    # opts.add_argument(r"--user-data-dir=C:\Users\sneha\AppData\Local\Google\Chrome\User Data")
    # opts.add_argument("--profile-directory=Default")

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=opts,
    )
    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})"
    })

    try:
        print(f"🌐 Opening: {url}")
        driver.get(url)

        # ── Smart wait: poll until fields appear (handles Angular/React/IRCTC) ──
        print("⏳ Waiting for page and dynamic fields to load...")
        fields = []
        for attempt in range(20):          # up to 20s total
            time.sleep(1)

            # Scroll down and back up to trigger lazy rendering
            if attempt in (2, 5, 8):
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
                time.sleep(0.3)
                driver.execute_script("window.scrollTo(0, 0);")

            # Click on the page body once to dismiss any splash screens
            if attempt == 3:
                try:
                    driver.find_element(By.TAG_NAME, "body").click()
                except Exception:
                    pass

            fields = driver.execute_script(SCAN_JS)
            if fields:
                print(f"✅ Fields detected after {attempt+1}s")
                break
            else:
                print(f"   [{attempt+1}s] No fields yet...", end="\r")

        # Inject overlay now that page is ready
        driver.execute_script(OVERLAY_JS)
        js_set_face(driver, FACE_IMAGE)
        js_status(driver, "🔍", "Scanning form fields...")

        if not fields:
            # Last resort: ask user to navigate manually then press Enter
            print("\n⚠️  Fields not auto-detected.")
            print("   The page may need login or manual navigation first.")
            print("   → Navigate to the form in the browser, then press Enter here.")
            input("Press Enter once the form is visible...")
            fields = driver.execute_script(SCAN_JS)

        if not fields:
            print("❌ Still no fields found. Exiting.")
            input("Press Enter to close...")
            return

        print(f"\n📋 Found {len(fields)} field(s):")
        for f in fields:
            print(f"   [{f['pos']}] {f['label']} ({f['type']})")

        # Generate questions
        js_status(driver, "⚙️", f"Preparing {len(fields)} questions...")
        print("\n⚙️  Generating questions...")
        questions = {}
        for f in fields:
            q = generate_question(f["label"], f["type"])
            questions[f["pos"]] = q
            print(f"   {f['label']} → {q}")

        filled = 0
        total  = len(fields)

        for idx, field in enumerate(fields):
            pos      = field["pos"]
            label    = field["label"]
            question = questions[pos]

            print(f"\n── {idx+1}/{total}: {label} ──")
            js_set_field(driver, label, question, idx, total)

            # Generate + play lipsync
            js_status(driver, "⏳", "Generating avatar response...")
            video, duration = generate_lipsync(f"[friendly] {question}"[:200])

            if video:
                js_play_video(driver, video)
                try: os.unlink(video)
                except Exception: pass
                wait = duration + 0.8
                print(f"   ⏳ Avatar speaking ({duration:.1f}s)...")
                time.sleep(wait)
            else:
                js_set_face(driver, FACE_IMAGE)
                time.sleep(1.5)

            # Record
            js_status(driver, "🎤", "Listening... speak now")
            wav = listen(RECORD_SECONDS)
            js_status(driver, "⚙️", "Processing...")

            raw = transcribe(wav)
            try: os.unlink(wav)
            except Exception: pass

            if not raw or raw.strip() in (".", ""):
                print(f"   ⚠️  No answer, skipping")
                js_status(driver, "⏭️", "Skipped — no answer detected")
                continue

            value = process_value(label, raw)
            print(f"   📌 {label}: {value}")

            result = js_fill(driver, pos, value)
            if result == "ok":
                filled += 1
                js_show_answer(driver, value)
                js_status(driver, "✅", str(value))
            else:
                print(f"   ⚠️  Could not fill field (result: {result})")
                js_status(driver, "⚠️", "Could not fill this field")

            time.sleep(0.4)

        # Done
        driver.execute_script(f"""
            document.getElementById('__vf_q__').textContent    = '✅ {filled}/{total} fields filled. Review and submit!';
            document.getElementById('__vf_bar__').style.width  = '100%';
            document.getElementById('__vf_dot__').style.background = '#4ade80';
            document.getElementById('__vf_prog__').textContent = 'Done';
        """)
        print(f"\n🎉 Done! {filled}/{total} fields filled.")
        print("   Review in browser and submit manually.")
        input("Press Enter to close the browser...")

    finally:
        driver.quit()


if __name__ == "__main__":
    print("=" * 50)
    print("  🎙️  Universal Voice Form Filler")
    print("=" * 50)
    if len(sys.argv) > 1:
        url = sys.argv[1]
    else:
        url = input("\nPaste website URL: ").strip()
        if not url.startswith("http"):
            url = "https://" + url
    run(url)