from server import sentences, split_mood, valid

assert list(sentences(["[calm] Hel", "lo. [cold] No", " strings! Bye"])) == ["[calm] Hello.", "[cold] No strings!", "Bye"]
assert list(sentences(["It costs 3.5 dollars."])) == ["It costs 3.5 dollars."]
assert list(sentences(["It is... low. Yes."])) == ["It is... low.", "Yes."]
assert split_mood("[Angry] *No.*", "calm") == ("angry", "No.")
assert split_mood("Still here.", "cold") == ("cold", "Still here.")
assert split_mood("[bored] Hm.", "calm") == ("calm", "Hm.")
assert valid([{"role": "user", "content": "hi"}])
assert not any(map(valid, [None, [], [{"role": "system", "content": "x"}], [{"role": "user", "content": ""}], ["hi"]]))
print("ok")
