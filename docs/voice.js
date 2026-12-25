// Runs the Kokoro voice off the main thread, so the face keeps moving while it works.
import {KokoroTTS} from 'https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js'

const load = KokoroTTS.from_pretrained('onnx-community/Kokoro-82M-v1.0-ONNX', {
  dtype: 'fp32', device: 'webgpu',
  progress_callback: p => p.status === 'progress' && p.file.endsWith('.onnx') && postMessage({progress: Math.round(p.progress)}),
})
// the first sentence takes about 10 s while the graphics card compiles the model, so spend it here
load.then(tts => { postMessage({warming: true}); return tts.generate('I am awake.', {voice: 'am_onyx'}) })
  .then(() => postMessage({ready: true}), e => postMessage({failed: String(e)}))

let queue = Promise.resolve(), dropped = 0
onmessage = ({data: {id, text, speed, drop}}) => {
  if (drop) return dropped = drop // interrupted: skip everything up to this id
  queue = queue.then(async () => {
  if (id <= dropped) return
  try {
    const {audio, sampling_rate} = await (await load).generate(text, {voice: 'am_onyx', speed})
    postMessage({id, audio, rate: sampling_rate}, [audio.buffer])
  } catch (e) { postMessage({id, error: String(e)}) }
  })
}
