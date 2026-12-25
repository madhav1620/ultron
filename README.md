# Ultron

A talking buddy with an Ultron-style personality, a metallic voice and a moving face. He runs on an ordinary Windows PC, with no graphics card.

## Run him on your PC

You need Windows 10 or 11, 8 GB of memory (16 GB is comfortable) and about 6 GB of free disk space.

1. Open PowerShell and install the two tools he needs:

   ```powershell
   winget install Ollama.Ollama
   winget install astral-sh.uv
   ```

2. Download this project (green **Code** button, then **Download ZIP**) and unzip it.
3. Open Ollama once, then double-click `start.bat`.

The first start downloads about 2.5 GB. After that he works without internet, apart from the Speak button, which uses your browser's speech service and may send audio to the browser's maker. He uses about 3 GB of memory while awake and frees most of it after 10 idle minutes.

He remembers the whole conversation until you reload the page. Only have him open in one tab at a time.

The voice is a synthetic stock voice with effects, not a recording or clone of any actor.

## Browser version

`docs/` is an experimental version for https://madhav1620.github.io/ultron/ that needs no installation, but does need a graphics card with at least 6 GB of memory. It has not been fully tested.

## Tests

`.venv\Scripts\python.exe test_server.py` and `node test.mjs`

Built with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), [Ollama](https://ollama.com), Llama 3.2 and [WebLLM](https://github.com/mlc-ai/web-llm).
