"""
Voice-based Form Filler
- Pre-generates ALL lipsync videos before recording starts (fixes avatar delay)
- Robust Gemini text extraction with safe .text access
- Fills forms on ANY website using Playwright
"""

import os, tempfile, time, base64, json, wave
import urllib.request
import requests
import sounddevice as sd
import streamlit as st
from dotenv import load_dotenv
from scipy.io.wavfile import write as wav_write
from groq import Groq
import google.generativeai as genai
import dateparser
from concurrent.futures import ThreadPoolExecutor, as_completed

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

# ─────────────────────────── FIELD CONFIG ───────────────────────────
# All prompts strictly under 200 chars (Orpheus hard limit)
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

# ─────────────────────────── TTS ───────────────────────────
def generate_tts(text: str) -> str | None:
    try:
        resp = client.audio.speech.create(
            model=TTS_MODEL, voice=TTS_VOICE,
            input=text[:200], response_format="wav",
        )
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        resp.write_to_file(tmp.name)
        tmp.close()
        return tmp.name
    except Exception as e:
        print(f"❌ TTS error: {e}")
        return None

# ─────────────────────────── GOOEY LIPSYNC ───────────────────────────
def get_wav_duration(wav_path: str) -> float:
    """Return WAV file duration in seconds using scipy (handles all WAV encodings)."""
    try:
        from scipy.io.wavfile import read as wav_read
        import numpy as np
        rate, data = wav_read(wav_path)
        return len(data) / rate
    except Exception:
        return 3.0

def generate_lipsync(text: str):
    """Returns (mp4_path, audio_duration_seconds) or (None, duration)."""
    audio = generate_tts(text)
    if not audio:
        return None, 3.0
    duration = get_wav_duration(audio)
    print(f"   TTS duration: {duration:.1f}s for: {text[:40]}")

    max_retries = 3
    for attempt in range(max_retries):
        try:
            with open(FACE_IMAGE, "rb") as img, open(audio, "rb") as aud:
                r = requests.post(
                    "https://api.gooey.ai/v2/Lipsync/form/",
                    headers={"Authorization": f"Bearer {GOOEY_API_KEY}"},
                    files=[("input_face", img), ("input_audio", aud)],
                    data={"json": json.dumps({})},
                    timeout=120,
                )
            if r.status_code == 429:
                wait = 130 if attempt == 0 else 60
                print(f"⚠️  Gooey rate limit hit — waiting {wait}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
                continue   # retry
            if not r.ok:
                print(f"❌ Gooey {r.status_code}: {r.text[:200]}")
                break
            video_url = r.json().get("output", {}).get("output_video")
            if not video_url:
                break
            out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            urllib.request.urlretrieve(video_url, out.name)
            out.close()
            os.unlink(audio)
            print(f"✅ Lipsync ready ({duration:.1f}s): {text[:40]}...")
            return out.name, duration
        except Exception as e:
            print(f"❌ Lipsync error (attempt {attempt+1}): {e}")
            break

    if os.path.exists(audio):
        os.unlink(audio)
    return None, duration

def pregenenerate_all_videos() -> dict:
    """
    Generate lipsync videos sequentially in pairs to respect Gooey's
    limit of 2 concurrent runs per 30 minutes.
    Returns {field: (mp4_path_or_None, duration_seconds)}
    """
    print("⏳ Pre-generating lipsync videos (2 at a time, respecting rate limit)...")
    videos = {}
    # Process in pairs — Gooey allows max 2 concurrent
    with ThreadPoolExecutor(max_workers=2) as ex:
        futures = {ex.submit(generate_lipsync, FIELD_PROMPTS[f]): f for f in FIELDS}
        for future in as_completed(futures):
            field = futures[future]
            try:
                videos[field] = future.result()
            except Exception as e:
                print(f"❌ Failed for {field}: {e}")
                videos[field] = (None, 3.0)
    ready = sum(1 for v, _ in videos.values() if v)
    print(f"✅ Pre-generation done. {ready}/{len(FIELDS)} videos ready")
    return videos

# ─────────────────────────── AVATAR DISPLAY ───────────────────────────
def show_avatar_video(video_path: str, placeholder):
    with open(video_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    placeholder.markdown(
        f'<video width="300" autoplay loop>'
        f'<source src="data:video/mp4;base64,{b64}" type="video/mp4">'
        f'</video>',
        unsafe_allow_html=True,
    )

def show_static_avatar(placeholder):
    if os.path.exists(FACE_IMAGE):
        placeholder.image(FACE_IMAGE, caption="Virtual Assistant", width=280)

# ─────────────────────────── AUDIO / STT ───────────────────────────
def listen(duration=RECORD_SECONDS) -> str:
    print(f"🎤 Recording {duration}s...")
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
            result = client.audio.transcriptions.create(
                file=f, model="whisper-large-v3", language="en"
            )
        text = getattr(result, "text", "").strip()
        print(f"✅ Heard: {text}")
        return text
    except Exception as e:
        print(f"❌ STT error: {e}")
        return ""

# ─────────────────────────── LLM EXTRACTION ───────────────────────────
def safe_gemini_text(resp) -> str | None:
    """
    Safely extract text from Gemini response.
    Avoids the .text accessor bug when content parts are empty.
    """
    try:
        candidate = resp.candidates[0] if resp.candidates else None
        if not candidate:
            return None
        if candidate.finish_reason != 1:   # not STOP
            return None
        # Access via parts list instead of .text shortcut
        parts = candidate.content.parts if candidate.content else []
        text = "".join(p.text for p in parts if hasattr(p, "text")).strip()
        return text if text else None
    except Exception:
        return None

def extract_entities(field_name: str, raw: str) -> str:
    if not raw or raw.strip() in (".", ""):
        return ""
    try:
        prompt = (
            f'From this spoken answer extract only the "{field_name}" value. '
            f'Return just the value, nothing else. Answer: "{raw}"'
        )
        resp = gemini.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(temperature=0, max_output_tokens=64),
        )
        result = safe_gemini_text(resp)
        if result:
            return result
        print(f"⚠️  Gemini empty for '{field_name}', using raw")
        return raw
    except Exception as e:
        print(f"❌ LLM error: {e}")
        return raw

def process_value(field: str, raw: str) -> str:
    if not raw or raw.strip() in (".", ""):
        return ""
    extracted = extract_entities(field, raw)
    if "birth" in field.lower() or "date and time" in field.lower():
        dt = dateparser.parse(extracted)
        if dt:
            return str(dt.date()) if "birth" in field.lower() else str(dt)
    return extracted

# ─────────────────────────── PLAYWRIGHT FILLER ───────────────────────────
FIELD_KEYWORDS = {
    "Patient Name":                ["name", "full name", "patient", "your name"],
    "Age/Date of Birth":           ["dob", "date of birth", "birth", "age"],
    "Gender":                      ["gender", "sex"],
    "Contact Number":              ["phone", "mobile", "contact", "number", "tel"],
    "Reason for Visit / Symptoms": ["reason", "symptom", "complaint", "problem", "visit", "message"],
    "Specialaity":                  ["speciality", "specialty", "department"],
    "Doctor Name":                 ["doctor", "physician", "dr", "preferred"],
    "Date and Time":               ["appointment", "date", "time", "schedule", "booking"],
}

AVATAR_OVERLAY_JS = """
(function() {
    if (document.getElementById('__va__')) return;
    const d = document.createElement('div');
    d.id = '__va__';
    d.style.cssText = `position:fixed;bottom:24px;right:24px;z-index:999999;
        background:white;border-radius:16px;box-shadow:0 8px 32px rgba(0,0,0,0.2);
        padding:14px 18px;min-width:240px;font-family:sans-serif;font-size:14px;
        border:1px solid #e2e8f0;`;
    d.innerHTML = `
        <div style="font-weight:700;color:#1e293b;margin-bottom:8px">🤖 Voice Assistant</div>
        <div id="__va_s__" style="color:#64748b;font-size:13px">Filling your form...</div>
        <div id="__va_f__" style="color:#2563eb;font-weight:600;margin-top:6px;font-size:13px"></div>
        <div id="__va_v__" style="color:#16a34a;margin-top:3px;font-size:13px"></div>
        <div id="__va_p__" style="margin-top:8px;height:4px;background:#e2e8f0;border-radius:2px">
          <div id="__va_bar__" style="height:4px;background:#2563eb;border-radius:2px;width:0%;transition:width 0.4s"></div>
        </div>`;
    document.body.appendChild(d);
})();
"""

def score_element(el, field: str) -> int:
    keywords = FIELD_KEYWORDS.get(field, [field.lower()])
    attrs = " ".join([
        el.get_attribute("name") or "",
        el.get_attribute("id") or "",
        el.get_attribute("placeholder") or "",
        el.get_attribute("aria-label") or "",
        el.get_attribute("autocomplete") or "",
        el.get_attribute("class") or "",
    ]).lower()
    score = sum(3 if kw in attrs else 0 for kw in keywords)
    try:
        label = el.evaluate("""el => {
            if (el.id) {
                const lbl = document.querySelector('label[for="' + el.id + '"]');
                if (lbl) return lbl.textContent.toLowerCase();
            }
            const p = el.closest('label,.form-group,.field,.form-item,div');
            return p ? p.textContent.toLowerCase() : '';
        }""")
        score += sum(2 if kw in label else 0 for kw in keywords)
    except Exception:
        pass
    return score

def _playwright_worker(url: str, form_data: dict, log: list):
    """
    Runs in a plain thread — no Streamlit context, no event loop conflict.
    Appends status strings to `log` list so the main thread can read them.
    """
    from playwright.sync_api import sync_playwright as _sync_playwright

    total  = len([v for v in form_data.values() if v and str(v).lower() not in ("none","n/a","")])
    filled = 0

    try:
        with _sync_playwright() as p:
            browser = p.chromium.launch(headless=False, slow_mo=60)
            page    = browser.new_page()

            log.append(f"🌐 Opening {url}...")
            page.goto(url, wait_until="domcontentloaded", timeout=30000)
            page.wait_for_timeout(1500)
            page.evaluate(AVATAR_OVERLAY_JS)

            for field, value in form_data.items():
                if not value or str(value).lower() in ("none", "n/a", ""):
                    continue
                log.append(f"🔍 Filling: **{field}** → {value}")

                candidates = page.query_selector_all(
                    "input:not([type=hidden]):not([type=submit]):not([type=button])"
                    ":not([type=reset]):not([type=checkbox]):not([type=radio])"
                    ", textarea, select"
                )
                best_el, best_score = None, 0
                for el in candidates:
                    try:
                        if not el.is_visible(): continue
                        s = score_element(el, field)
                        if s > best_score:
                            best_score, best_el = s, el
                    except Exception:
                        continue

                if best_el and best_score > 0:
                    tag = best_el.evaluate("el => el.tagName.toLowerCase()")
                    try:
                        if tag == "select":
                            best_el.select_option(label=str(value))
                        else:
                            best_el.scroll_into_view_if_needed()
                            best_el.click()
                            best_el.fill("")
                            best_el.type(str(value), delay=35)
                        filled += 1
                        pct = int(filled / total * 100)
                        page.evaluate(f"""
                            document.getElementById('__va_f__').textContent = '📋 {field}';
                            document.getElementById('__va_v__').textContent = '✓ {value}';
                            document.getElementById('__va_bar__').style.width = '{pct}%';
                        """)
                        print(f"✅ Filled '{field}' (score={best_score})")
                    except Exception as e:
                        print(f"⚠️  Could not fill '{field}': {e}")
                else:
                    print(f"⚠️  No match for '{field}'")

                page.wait_for_timeout(250)

            page.evaluate("""
                document.getElementById('__va_s__').textContent = '✅ Done! Review and submit.';
                document.getElementById('__va_s__').style.color = '#16a34a';
                document.getElementById('__va_bar__').style.width = '100%';
                setTimeout(() => { var d=document.getElementById('__va__'); if(d) d.remove(); }, 6000);
            """)
            log.append(f"✅ Filled {filled}/{total} fields. Submit manually in the browser.")
            # Keep browser open — user closes it manually
            import time as _t
            _t.sleep(300)   # stay open 5 min, then auto-close
            browser.close()
    except Exception as e:
        log.append(f"❌ Browser error: {e}")
        print(f"❌ Playwright error: {e}")


def fill_on_website(url: str, form_data: dict, status_cb=None):
    """
    Launch Playwright in a separate thread to avoid Streamlit's asyncio conflict.
    Streams status messages back via a shared log list.
    """
    import threading
    log = []

    t = threading.Thread(target=_playwright_worker, args=(url, form_data, log), daemon=True)
    t.start()

    # Poll log while thread runs, updating Streamlit status
    seen = 0
    while t.is_alive() or seen < len(log):
        while seen < len(log):
            if status_cb:
                status_cb(log[seen])
            seen += 1
        time.sleep(0.5)

# ─────────────────────────── VOICE COLLECTION ───────────────────────────
def collect_voice_data(avatar_ph, status_ph, form_placeholders):
    t0 = time.time()

    # Pre-generate ALL videos first so avatar is instant during recording
    status_ph.info("⏳ Preparing avatar videos for all questions... (one-time ~30s)")
    videos = pregenenerate_all_videos()

    for i, field in enumerate(FIELDS):
        status_ph.info(f"🎙️ **{field}** — {FIELD_PROMPTS[field]}")
        print(f"\n─── {field} ───")

        video_path, audio_dur = videos.get(field, (None, 3.0))

        if video_path:
            show_avatar_video(video_path, avatar_ph)
            # Wait for avatar to finish speaking + 0.8s buffer before mic opens
            wait = audio_dur + 0.8
            print(f"⏳ Waiting {wait:.1f}s for avatar to finish speaking...")
            time.sleep(wait)
            try: os.unlink(video_path)
            except Exception: pass
        else:
            show_static_avatar(avatar_ph)
            time.sleep(1.5)   # brief pause even without video

        status_ph.info(f"🎙️ **{field}** — Now listening...")
        wav = listen()
        show_static_avatar(avatar_ph)

        raw = transcribe(wav)
        try: os.unlink(wav)
        except Exception: pass

        value = process_value(field, raw) if raw else ""
        print(f"📌 {field}: {value}")
        st.session_state.form[field] = value
        form_placeholders[i].text_input(
            field, value=str(value), key=f"live_{i}", disabled=True
        )

    elapsed = time.time() - t0
    print(f"\n⏱️ Total: {elapsed:.1f}s")
    status_ph.success(f"✅ Done in {elapsed:.1f}s")
    show_static_avatar(avatar_ph)

# ─────────────────────────── STREAMLIT UI ───────────────────────────
st.set_page_config(page_title="Voice Form Filler", page_icon="🎙️", layout="centered")
st.title("🎙️ Voice Form Filler")
st.caption("Speak your details → avatar asks questions → fills any website automatically")

for k, v in [("form", {f: "" for f in FIELDS}), ("filling", False), ("collected", False)]:
    if k not in st.session_state:
        st.session_state[k] = v

avatar_ph = st.empty()
show_static_avatar(avatar_ph)

st.divider()
cols = st.columns(2)
form_placeholders = []
for i, field in enumerate(FIELDS):
    with cols[i % 2]:
        ph = st.empty()
        ph.text_input(field, value=str(st.session_state.form[field]),
                      key=f"init_{i}", disabled=True)
        form_placeholders.append(ph)

status_ph = st.empty()

st.divider()
if st.button("🎙️ Start Voice Collection", disabled=st.session_state.filling):
    st.session_state.filling = True
    collect_voice_data(avatar_ph, status_ph, form_placeholders)
    st.session_state.filling   = False
    st.session_state.collected = True

# ── Website targeting — always visible ──
st.divider()
st.subheader("🌐 Fill on Any Website")
st.caption("After collecting voice data, paste any website URL and the avatar will fill its form automatically.")

col1, col2 = st.columns([3, 1])
with col1:
    target_url = st.text_input(
        "Target website URL",
        placeholder="https://hospital-site.com/book-appointment",
        key="target_url",
        label_visibility="collapsed",
    )
with col2:
    go = st.button(
        "🚀 Fill Website",
        disabled=(not target_url) or (not st.session_state.collected),
        help="Complete voice collection first, then enter a URL",
    )

if not st.session_state.collected:
    st.info("💡 Complete voice collection first, then fill any website.")

if go and target_url:
    fill_on_website(
        target_url,
        st.session_state.form,
        status_cb=lambda m: status_ph.info(m),
    )