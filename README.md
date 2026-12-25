# Ultron

A talking buddy with an Ultron-style personality, a metallic voice and a moving face.

**Talk to him: https://madhav1620.github.io/ultron/**

He runs entirely in your browser, on your own graphics card. Use Chrome or Edge on a computer with a graphics card that has at least 6 GB of memory. The first visit downloads about 3 GB; after that he wakes in seconds. What you type stays on your computer. The Speak button uses your browser's speech service, which may send audio to the browser's maker.

The voice is a synthetic stock voice with effects, not a recording or clone of any actor.

## Files

- `docs/` is the website, served by GitHub Pages. `node test.mjs` tests its text handling.
- `server.py`, `index.html` and `start.bat` are an offline Windows version that uses [Ollama](https://ollama.com) with `qwen3:8b`. To set it up:

  ```
  uv venv --python 3.12 .venv
  uv pip install --python .venv/Scripts/python.exe kokoro-onnx
  ```

  Then put `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [kokoro-onnx release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) in `models/`, and run `start.bat`.

Built with [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M), [WebLLM](https://github.com/mlc-ai/web-llm) and Qwen3.
