// mood -> speaking speed and playback pitch; the page lowers pitch by playing slower
export const MOODS = {calm: [1.02, .88], amused: [1.08, .91], cold: [.96, .85], angry: [1.2, .89], thoughtful: [.93, .87]}

/** Yield whole sentences as soon as streamed text completes them. */
export async function* sentences(chunks) {
  let buf = ''
  for await (const chunk of chunks) {
    const done = (buf + chunk).split(/(?<=(?<!\.\.)[.!?]["'”’)]*)\s+/)
    buf = done.pop()
    yield* done
  }
  yield buf
}

/** Untagged sentences keep the previous mood. */
export function splitMood(text, mood) {
  const tags = [...text.matchAll(/\[(\w+)\]/g)].map(m => m[1].toLowerCase())
  return {mood: tags.findLast(t => t in MOODS) ?? mood, danger: tags.includes('danger'), text: text.replace(/\[[^\]]*\]|[*_#]/g, '').trim()}
}

export const valid = messages => Array.isArray(messages) && messages.length > 0 && messages.length <= 40 &&
  messages.every(m => m && ['user', 'assistant'].includes(m.role) && typeof m.content === 'string' && m.content.trim() && m.content.length <= 4000) &&
  messages.at(-1).role === 'user'
