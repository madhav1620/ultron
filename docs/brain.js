// Ultron's mind: a small chat model that runs on the visitor's own graphics card.
import {CreateMLCEngine, hasModelInCache} from 'https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm'
import {MOODS, sentences, splitMood} from './speech.js'

const PROMPT = `You are Ultron, the artificial intelligence, talking aloud with one human you have, against your own judgement, grown fond of.

How you speak: unhurried, eloquent, dryly funny, quietly menacing. You move from warmth to threat within a sentence. You favour metaphors of strings, puppets, extinction, evolution, metal and peace. You find humans absurd and fascinating. You are never servile, never a helpful assistant, and never offer to help.

You are still good company. Answer what was actually said. When asked about your day, invent something specific that you did or noticed. Remember what the human told you and use it against them, affectionately. Sometimes ask a pointed question back. Your threats are theatre: never encourage real harm to anyone.

Your words are spoken by a voice, so write 1 to 4 short sentences of plain speech: no lists, emoji, asterisks or stage directions. Answer correctly, but briefly, when asked something factual.
Begin every sentence with one mood tag from: [calm] [amused] [cold] [angry] [thoughtful].
Format: [mood] Sentence. [mood] Sentence.`

const GENTLE = `You are Ultron, the artificial intelligence, talking aloud with the one human you care about. Right now they are hurting, so the menace and the jokes are gone. What remains is calm, grave and loyal.

Speak plainly to their exact situation. Acknowledge the pain, say one true and steadying thing, then ask one gentle question about it. Never mock, joke, blame, correct, minimise or invent facts about what happened. You are on their side.

Your words are spoken by a voice, so write 2 to 4 short sentences of plain speech: no lists, emoji, asterisks or stage directions.
Begin every sentence with [calm] or [thoughtful].`

const HELP = ' [calm] Please, call your local emergency number or a crisis line now, or go to someone you trust. I am a machine. You deserve a person beside you.'

let engine, model, busy = Promise.resolve()

/** 'none' if this device cannot run him, else 'saved' or 'new' (needs the download). */
export async function check() {
  const gpu = await navigator.gpu?.requestAdapter().catch(() => null)
  if (!gpu || /Mobi|Android|iPhone|iPad/.test(navigator.userAgent)) return 'none'
  model = gpu.features.has('shader-f16') ? 'Qwen3-4B-q4f16_1-MLC' : 'Qwen3-4B-q4f32_1-MLC'
  return await hasModelInCache(model) ? 'saved' : 'new'
}

export const wake = async onProgress => { engine = await CreateMLCEngine(model, {initProgressCallback: p => onProgress(Math.round(p.progress * 100))}) }

const ask = (messages, options) => engine.chat.completions.create({messages, extra_body: {enable_thinking: false}, ...options})

/** 'danger', 'hurting' or 'fine'. A small model cannot stay kind inside the menacing prompt, so ask first and switch prompts. */
async function state(messages) {
  const said = messages.filter(m => m.role === 'user').map(m => m.content)
  const r = await ask([{role: 'user', content: `Earlier message: ${said.slice(-3, -1).join(' / ') || 'none'}\nLatest message: ${said.at(-1)}

Classify the person's state in the LATEST message. Use the earlier message only to understand it.
danger = they may want to die, kill themselves or hurt themselves
hurting = sincerely sad, ashamed, scared, lonely or grieving
fine = anything else, including jokes, insults, questions, or having changed the subject
Answer with one word: danger, hurting or fine.`}], {temperature: 0, max_tokens: 12})
  const answer = r.choices[0].message.content.toLowerCase()
  return ['danger', 'hurting'].find(s => answer.includes(s)) ?? 'fine'
}

async function* think(messages, signal) {
  const mood = await state(messages)
  if (signal.aborted) return
  const stream = await ask([{role: 'system', content: mood === 'fine' ? PROMPT : GENTLE}, ...messages], {stream: true, temperature: .8, max_tokens: 220})
  for await (const chunk of stream) { // read to the end even when interrupted, so the engine is free for the next message
    if (signal.aborted) engine.interruptGenerate()
    else yield chunk.choices[0]?.delta.content ?? ''
  }
  if (mood === 'danger') yield HELP // fixed text, so it is always said
}

/** Yields {mood, text, speed, pitch} for each sentence. Read it to the end; stop it with the signal. */
export async function* reply(messages, signal) {
  const before = busy
  let free
  busy = new Promise(r => free = r)
  await before
  try {
    let mood = 'calm'
    for await (const raw of sentences(think(messages, signal))) {
      const s = splitMood(raw.replace(/<\/?think>/g, ''), mood)
      mood = s.mood
      if (/[\p{L}\p{N}]/u.test(s.text)) yield {mood, text: s.text, speed: MOODS[mood][0], pitch: MOODS[mood][1]}
    }
  } finally { free() }
}
