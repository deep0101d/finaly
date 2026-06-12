"""
Run: python test_gooey.py
Tests: Orpheus TTS → Gooey lipsync → video download
"""
import os, io, json, tempfile, urllib.request
import requests
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY  = os.getenv("groq_api_key")
GOOEY_API_KEY = os.getenv("GOOEY_API_KEY_1")
FACE_IMAGE    = r"C:\Users\sneha\Automatic-Form-Filling-with-Voice\cropped_half_body.jpg"

print(f"GROQ_API_KEY  : {'✅ found' if GROQ_API_KEY  else '❌ MISSING'}")
print(f"GOOEY_API_KEY : {'✅ found' if GOOEY_API_KEY else '❌ MISSING'}")
print(f"FACE_IMAGE    : {'✅ found' if os.path.exists(FACE_IMAGE) else '❌ NOT FOUND at ' + FACE_IMAGE}")

client = Groq(api_key=GROQ_API_KEY)

# ── STEP 1: Orpheus TTS (new model, 200 char limit) ──
print("\n─── Step 1: Groq Orpheus TTS ───")
try:
    # NOTE: Orpheus has a 200 character input limit — keep questions short
    tts = client.audio.speech.create(
        model="canopylabs/orpheus-v1-english",
        voice="hannah",           # female voice — change to: autumn, diana, austin, daniel, troy
        input="[friendly] Hello! Please tell me your full name.",
        response_format="wav",
    )
    # Orpheus uses write_to_file, not .read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as af:
        audio_path = af.name
    tts.write_to_file(audio_path)
    size = os.path.getsize(audio_path)
    print(f"✅ TTS OK — {size} bytes saved to {audio_path}")
except Exception as e:
    print(f"❌ TTS FAILED: {e}")
    exit(1)

# ── STEP 2: Gooey Lipsync ──
print("\n─── Step 2: Gooey Lipsync API ───")
try:
    with open(FACE_IMAGE, "rb") as img, open(audio_path, "rb") as aud:
        r = requests.post(
            "https://api.gooey.ai/v2/Lipsync/form/",
            headers={"Authorization": f"Bearer {GOOEY_API_KEY}"},
            files=[("input_face", img), ("input_audio", aud)],
            data={"json": json.dumps({})},
            timeout=120,
        )
    print(f"   Status: {r.status_code}")
    if not r.ok:
        print(f"❌ Gooey error: {r.text[:500]}")
        exit(1)

    result    = r.json()
    video_url = result.get("output", {}).get("output_video")
    if not video_url:
        print(f"❌ No output_video. Response:\n{json.dumps(result, indent=2)}")
        exit(1)
    print(f"✅ Got video URL: {video_url}")
except Exception as e:
    print(f"❌ Gooey FAILED: {e}")
    exit(1)

# ── STEP 3: Download ──
print("\n─── Step 3: Downloading video ───")
try:
    out = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    urllib.request.urlretrieve(video_url, out.name)
    print(f"✅ {os.path.getsize(out.name)} bytes → {out.name}")
    print(f"\n🎉 All steps passed! Open to verify: {out.name}")
except Exception as e:
    print(f"❌ Download FAILED: {e}")
    exit(1)

os.unlink(audio_path)