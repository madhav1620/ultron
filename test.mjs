import assert from 'node:assert/strict'
import {sentences, splitMood, valid} from './docs/speech.js'
const split = async chunks => { const out = []; for await (const s of sentences(chunks)) out.push(s); return out }
assert.deepEqual(await split(['[calm] Hel', 'lo. [cold] No', ' strings! Bye']), ['[calm] Hello.', '[cold] No strings!', 'Bye'])
assert.deepEqual(await split(['It is... low. It costs 3.5 dollars.']), ['It is... low.', 'It costs 3.5 dollars.'])
assert.deepEqual(splitMood('[Angry] *No.*', 'calm'), {mood: 'angry', danger: false, text: 'No.'})
assert.deepEqual(splitMood('Still here.', 'cold'), {mood: 'cold', danger: false, text: 'Still here.'})
assert.deepEqual(splitMood('[danger] [calm] Stay.', 'cold'), {mood: 'calm', danger: true, text: 'Stay.'})
const hi = {role: 'user', content: 'hi'}
assert(valid([hi]))
for (const bad of [null, [], ['hi'], [{role: 'system', content: 'x'}], [{role: 'user', content: ' '}], [hi, {role: 'assistant', content: 'x'}]]) assert(!valid(bad))
console.log('ok')
