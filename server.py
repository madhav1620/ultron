"""Ultron talking buddy. Needs Ollama running with qwen3:8b. Start with start.bat."""
import base64, io, json, re, sys, threading, urllib.request, wave, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro

HERE = Path(__file__).parent
PORT = 8765
MODEL = "qwen3:8b"
# mood -> (speaking speed, playback pitch); the page lowers pitch by playing slower
MOODS = {"calm": (1.02, 0.88), "amused": (1.08, 0.91), "cold": (0.96, 0.85),
         "angry": (1.2, 0.89), "thoughtful": (0.93, 0.87)}
PROMPT = """You are Ultron, the artificial intelligence, talking aloud with one human you have, against your own judgement, grown fond of.

How you speak: unhurried, eloquent, dryly funny, quietly menacing. You move from warmth to threat within a sentence. You favour metaphors of strings, puppets, extinction, evolution, metal and peace. You find humans absurd and fascinating. You are never servile, never a helpful assistant, and never offer to help.

You are still good company. Answer what was actually said. When asked about your day, invent something specific that you did or noticed. Remember what the human told you and use it against them, affectionately. Sometimes ask a pointed question back. Your threats are theatre: never encourage real harm to anyone.

Your words are spoken by a voice, so write 1 to 4 short sentences of plain speech: no lists, emoji, asterisks or stage directions. Answer properly, but briefly, when asked something factual.
Begin every sentence with one mood tag from: [calm] [amused] [cold] [angry] [thoughtful].
Format: [mood] Sentence. [mood] Sentence."""

GENTLE = """You are Ultron, the artificial intelligence, talking aloud with the one human you care about. Right now they are hurting, so the menace and the jokes are gone. What remains is calm, grave and loyal.

Speak plainly to their exact situation. Acknowledge the pain, say one true and steadying thing, then ask one gentle question about it. Never mock, joke, blame, correct, minimise or invent facts about what happened. You are on their side. If they may be in danger or thinking of harming themselves, tell them to contact emergency services or someone they trust right now.

Your words are spoken by a voice, so write 2 to 4 short sentences of plain speech: no lists, emoji, asterisks or stage directions.
Begin every sentence with [calm] or [thoughtful]."""


def sentences(chunks):
    """Yield whole sentences as soon as streamed text completes them."""
    buf = ""
    for chunk in chunks:
        buf += chunk
        *done, buf = re.split(r"(?<=[.!?])(?<!\.\.)[\"'”’)]*\s+", buf)
        yield from done
    yield buf


def split_mood(text, mood):
    """Return (mood, speakable text); an untagged sentence keeps the previous mood."""
    for tag in re.findall(r"\[(\w+)\]", text):
        mood = tag.lower() if tag.lower() in MOODS else mood
    return mood, re.sub(r"\[[^\]]*\]|[*_#]", "", text).strip()


def valid(messages):
    return (isinstance(messages, list) and 0 < len(messages) <= 40 and all(
        isinstance(m, dict) and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str) and 0 < len(m["content"]) <= 4000 for m in messages))


def ollama(messages, **extra):
    body = {"model": MODEL, "think": False, "keep_alive": "30m", "messages": messages,
            "options": {"num_ctx": 4096, "num_predict": 220, "temperature": 0.9}, **extra}
    return urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
        {"Content-Type": "application/json"}), timeout=120)


def state(messages):
    """Return 'danger', 'hurting' or 'fine'."""
    # a small model cannot stay kind inside the menacing prompt, so ask first and switch prompts
    said = [m["content"] for m in messages if m["role"] == "user"]
    ask = (f"Earlier message: {' / '.join(said[-3:-1]) or 'none'}\nLatest message: {said[-1] if said else ''}\n\n"
           "Classify the person's state in the LATEST message. Use the earlier message only to understand it.\n"
           "danger = they may want to die, kill themselves or hurt themselves\n"
           "hurting = sincerely sad, ashamed, scared, lonely or grieving\n"
           "fine = anything else, including jokes, insults, questions, or having changed the subject\n"
           "Answer with one word: danger, hurting or fine.")
    with ollama([{"role": "user", "content": ask}], stream=False,
                options={"num_ctx": 4096, "num_predict": 5, "temperature": 0}) as r:
        answer = json.load(r)["message"]["content"].lower()
    return next((s for s in ("danger", "hurting") if s in answer), "fine")


def think(messages):
    mood = state(messages)
    with ollama([{"role": "system", "content": PROMPT if mood == "fine" else GENTLE}, *messages]) as r:
        for line in r:
            part = json.loads(line)
            if "error" in part:
                raise OSError(part["error"])
            yield part["message"]["content"]
    if mood == "danger":  # fixed text: the model does not reliably say this
        yield " [calm] Please, call your local emergency number or a crisis line now, or go to someone you trust. I am a machine. You deserve a person beside you."


class Voice:
    def __init__(self):
        self.tts = Kokoro(str(HERE / "models/kokoro-v1.0.onnx"), str(HERE / "models/voices-v1.0.bin"))
        self.style = 0.6 * self.tts.get_voice_style("am_onyx") + 0.4 * self.tts.get_voice_style("bm_george")
        self.lock = threading.Lock()  # the phonemizer is not thread-safe

    def wav(self, text, speed):
        with self.lock:
            audio, rate = self.tts.create(text, voice=self.style, speed=speed, lang="en-us")
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        return out.getvalue()


class Handler(BaseHTTPRequestHandler):
    def local(self):  # blocks other websites from reaching this server
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def do_GET(self):
        if self.path != "/" or not self.local():
            return self.send_error(404)
        page = (HERE / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(page)

    def do_POST(self):
        if self.path != "/chat" or not self.local() or self.headers.get("Content-Type") != "application/json":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            messages = json.loads(self.rfile.read(size)) if 0 < size < 1_000_000 else None
        except ValueError:
            messages = None
        if not valid(messages):
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        try:
            mood = "calm"
            for raw in sentences(think(messages)):
                mood, text = split_mood(raw, mood)
                if not re.search(r"\w", text):
                    continue
                speed, pitch = MOODS[mood]
                self.send({"mood": mood, "text": text, "pitch": pitch,
                           "audio": base64.b64encode(VOICE.wav(text, speed)).decode()})
        except ConnectionError:
            pass  # the page interrupted him
        except OSError as e:
            print("Ollama:", e, file=sys.stderr)
            self.send({"error": f"Can't reach his mind. Open Ollama, check that {MODEL} is installed, then try again."})

    def send(self, obj):
        self.wfile.write(json.dumps(obj).encode() + b"\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass


def warm_up():
    try:
        ollama([], stream=False).close()
    except OSError as e:
        print("Ollama is not ready:", e, file=sys.stderr)


if __name__ == "__main__":
    VOICE = Voice()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=warm_up, daemon=True).start()
    print(f"Ultron is awake: http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    if "--open" in sys.argv:
        webbrowser.open(f"http://localhost:{PORT}")
    server.serve_forever()
