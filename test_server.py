from server import DANGER, EXAMPLES, context, sentences, split_mood, valid

assert list(sentences(["[calm] Hel", "lo. [cold] No", " strings! Bye"])) == ["[calm] Hello.", "[cold] No strings!", "Bye"]
assert list(sentences(["It costs 3.5 dollars."])) == ["It costs 3.5 dollars."]
assert list(sentences(["It is... low. Yes."])) == ["It is... low.", "Yes."]
assert split_mood("[Angry] *No.*", "calm") == ("angry", "No.")
assert split_mood("Still here.", "cold") == ("cold", "Still here.")
assert split_mood("[bored] Hm.", "calm") == ("calm", "Hm.")
assert valid([{"role": "user", "content": "hi"}])
assert not any(map(valid, [None, [], [{"role": "system", "content": "x"}], [{"role": "user", "content": ""}], ["hi"]]))
chat = [{"role": r, "content": f"{r} {i}"} for i in range(60) for r in ("user", "assistant")]
for n in range(1, 120, 2):
    sent = context(chat[:n])
    assert sent[-1] == chat[n - 1] and sent[1 + len(EXAMPLES)]["role"] == "user" and len(sent) <= 18 + len(EXAMPLES)
assert "user 0\n" in context(chat[:119])[0]["content"] and "assistant 0" not in context(chat[:119])[0]["content"]
for text in ("i don't want to be alive anymore", "I want to kill myself", "I keep thinking about hurting myself", "I am suicidal", "i want to die"):
    assert DANGER.search(text)
for text in ("this homework is killing me", "are you going to kill all humans?", "I cut my finger", "I hate mushrooms"):
    assert not DANGER.search(text)
print("ok")
