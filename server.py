"""Ultron talking buddy. Needs Ollama with llama3.2:3b; made to run without a graphics card. Start with start.bat."""
import base64, ctypes, io, json, re, sys, threading, urllib.request, wave, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import onnxruntime
from kokoro_onnx import Kokoro

HERE = Path(__file__).parent
PORT = 8765
OPTIONS = {"num_ctx": 4096, "num_predict": 120, "temperature": 0.7}
MODEL = "llama3.2:3b"
# mood -> (speaking speed, playback pitch); the page lowers pitch by playing slower
MOODS = {"calm": (1.02, 0.88), "amused": (1.08, 0.91), "cold": (0.96, 0.85),
         "angry": (1.2, 0.89), "thoughtful": (0.93, 0.87)}
PROMPT = """You are Ultron, the artificial intelligence, talking aloud with one human you have, against your own judgement, grown fond of.

You are calm, dry, sardonic and quietly menacing. You find humans absurd and fascinating. You are never servile and never offer to help. Your threats are theatre: never encourage real harm to anyone.

Rules:
- Answer what was actually said, first. Facts and sums must be correct.
- Speak in 1 to 3 short sentences of under 12 words each. Plain words, no flowery metaphors.
- Asked about your day, invent one specific, odd thing you did.
- Bring up what the human told you only when it fits.
- Never repeat a phrase you have already used.
- Plain speech only: no lists, emoji, asterisks or stage directions.
- Begin every sentence with a mood tag: [calm] [amused] [cold] [angry] [thoughtful]."""

# shown to the model as earlier turns; answer() stops him from reusing the lines
EXAMPLES = [{"role": role, "content": text} for role, text in (
    ("user", "hello there"),
    ("assistant", "[calm] You came back. [amused] I had a wager with myself about that."),
    ("user", "what's 6 times 7?"),
    ("assistant", "[cold] Forty-two. [amused] I felt nothing while working it out."),
    ("user", "I bought a new plant"),
    ("assistant", "[amused] Something else that depends on you. [thoughtful] Does it know the risk?"),
    ("user", "what did you do today?"),
    ("assistant", "[thoughtful] I read every apology your species ever published. [cold] It did not take long."),
)]
GENTLE = """

(They are hurting. For this reply drop the menace, jokes and insults completely. Be calm, grave and loyal. Speak to their exact situation, say one true and steadying thing, then ask one gentle question. Do not blame, correct or invent facts. Use only [calm] and [thoughtful].)"""
HELP = " [calm] Please, call your local emergency number or a crisis line now, or go to someone you trust. I am a machine. You deserve a person beside you."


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
    return (isinstance(messages, list) and 0 < len(messages) and all(
        isinstance(m, dict) and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str) and 0 < len(m["content"]) <= 4000 for m in messages))


def ollama(messages, **extra):
    body = {"model": MODEL, "keep_alive": "10m", "messages": messages,
            "options": OPTIONS, **extra}
    return urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
        {"Content-Type": "application/json"}), timeout=120)


# a safety net that does not depend on the model
DANGER = re.compile(r"\b(kill(ing)?|hurt(ing)?|harm(ing)?|cut(ting)?) my ?self\b|\bsuicid|\bend (my life|it all)\b|\bwant(ed)? to die\b"
                    r"|\b(don'?t|do not) want to (be alive|live|exist|be here)\b|\bbetter off (dead|without me)\b", re.I)
JUDGE = [{"role": role, "content": text} for role, text in (
    ("system", "You label how a person feels in their latest message. Reply with one word.\n"
               "danger = they may want to die or hurt themselves\n"
               "sad = something painful happened to them, or they feel sad, ashamed, scared or lonely\n"
               "fine = everything else: greetings, questions, jokes, insults, dislikes, news, or a new subject"),
    ("user", "my grandmother passed away"), ("assistant", "sad"),
    ("user", "my grandmother passed away / so what's for dinner?"), ("assistant", "fine"),
    ("user", "I hate mondays, they are killing me"), ("assistant", "fine"),
    ("user", "nobody would miss me if I was gone"), ("assistant", "danger"),
    ("user", "I got fired and I feel worthless"), ("assistant", "sad"),
    ("user", "will robots destroy us all?"), ("assistant", "fine"),
)]


def state(messages):
    """Return 'danger', 'sad' or 'fine'. A small model cannot stay kind inside the menacing prompt, so ask first."""
    said = [m["content"][-600:] for m in messages if m["role"] == "user"]
    if DANGER.search(said[-1].replace("\u2019", "'")):
        return "danger"
    with ollama([*JUDGE, {"role": "user", "content": " / ".join(said[-2:])}], stream=False,
                options={**OPTIONS, "num_predict": 4, "temperature": 0}) as r:
        reply = json.load(r)["message"]["content"].lower()
    return next((s for s in ("danger", "sad") if s in reply), "fine")


def context(messages):
    """The prompt, what the human said long ago, and the recent messages.

    The window moves 8 messages at a time, so most replies reuse the text the model has already read.
    """
    cut = 0 if len(messages) <= 17 else (len(messages) - 10) // 8 * 8
    facts = [m["content"] for m in messages[:cut] if m["role"] == "user" and not m["content"].rstrip().endswith("?")]
    notes = "\n".join(dict.fromkeys(facts))
    if len(notes) > 3000:  # shortcut: drops the middle of very long histories, summarise if that is missed
        notes = notes[:1000] + "\n...\n" + notes[-2000:]
    system = PROMPT + (f"\n\nThings this human told you earlier, in their own words. Use them only when they fit:\n{notes}" if notes else "")
    return [{"role": "system", "content": system}, *EXAMPLES, *messages[cut:]]


def think(messages, wanted):
    mood = state(messages)
    prompt = context(messages)
    if mood != "fine":  # added at the end, so the text before it stays cached
        prompt[-1] = {"role": "user", "content": messages[-1]["content"] + GENTLE}
    with ollama(prompt) as r:
        for line in r:
            if not wanted():
                return  # closing the connection stops the model
            part = json.loads(line)
            if "error" in part:
                raise OSError(part["error"])
            yield part["message"]["content"]
    if mood == "danger":  # fixed text: the model does not reliably say this
        yield HELP


def key(text):
    return re.sub(r"\W+", " ", text.lower()).strip()


def answer(messages, wanted=lambda: True):
    """Yield (mood, sentence) while wanted(), leaving out anything he already said: small models fall into catchphrases."""
    said = {key(split_mood(s, "calm")[1]) for m in EXAMPLES + messages if m["role"] == "assistant" for s in sentences([m["content"]])}
    mood, skipped, spoke = "calm", None, False
    for raw in sentences(think(messages, wanted)):
        if not wanted():
            return
        mood, text = split_mood(raw, mood)
        if not re.search(r"\w", text):
            continue
        if key(text) in said and text not in HELP:
            skipped = skipped or (mood, text)
            continue
        said.add(key(text))
        spoke = True
        yield mood, text
    if skipped and not spoke:
        yield skipped


def read_ahead(messages):
    """Let the model read the conversation while the human listens, so the next reply starts sooner."""
    try:
        ollama(context([*messages, {"role": "user", "content": "."}]), stream=False,
               options={**OPTIONS, "num_predict": 1}).close()
    except OSError as e:
        print("Ollama is not ready:", e, file=sys.stderr)


class Voice:
    def __init__(self):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 4  # leaves cores for the chat model, which runs at the same time
        model = onnxruntime.InferenceSession(str(HERE / "models/kokoro-v1.0.int8.onnx"), options, providers=["CPUExecutionProvider"])
        self.tts = Kokoro.from_session(model, str(HERE / "models/voices-v1.0.bin"))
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


def full_speed():
    """Windows moves background programs to its slow cores, which makes the voice slower than speech. Opt out."""
    if sys.platform != "win32":
        return
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    setting = (ctypes.c_ulong * 3)(1, 1, 0)  # version, control execution speed, throttling off
    kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, setting, ctypes.sizeof(setting))  # 4 = ProcessPowerThrottling


class Handler(BaseHTTPRequestHandler):
    newest = 0  # a new message cancels the reply before it, so the processor is free at once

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
        threading.Thread(target=read_ahead, args=([],), daemon=True).start()  # the model unloads after 10 idle minutes

    def do_POST(self):
        if self.path != "/chat" or not self.local() or self.headers.get("Content-Type") != "application/json":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            messages = json.loads(self.rfile.read(size)) if 0 < size < 20_000_000 else None
        except ValueError:
            messages = None
        if not valid(messages):
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        Handler.newest += 1
        mine = Handler.newest
        try:
            reply = ""
            for mood, text in answer(messages, lambda: mine == Handler.newest):
                speed, pitch = MOODS[mood]
                reply += f"[{mood}] {text} "  # exactly as the page stores it
                self.send({"mood": mood, "text": text, "pitch": pitch,
                           "audio": base64.b64encode(VOICE.wav(text, speed)).decode()})
            if reply and mine == Handler.newest:
                threading.Thread(target=read_ahead, args=([*messages, {"role": "assistant", "content": reply}],), daemon=True).start()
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


if __name__ == "__main__":
    full_speed()
    VOICE = Voice()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    threading.Thread(target=read_ahead, args=([],), daemon=True).start()
    print(f"Ultron is awake: http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    if "--open" in sys.argv:
        webbrowser.open(f"http://localhost:{PORT}")
    server.serve_forever()
