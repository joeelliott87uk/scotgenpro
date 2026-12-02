"""
The one engine under the studio's assistants: asking a served model, and reading what it answers.

Adam, Gwen and Penny each had their own way of doing these two things, and the copies drifted: a fault put right
in one was still there in the others. Everything that talks to a served model goes through here, so a fix is made
once. What each assistant does with an answer (its workflow, its rules, its tools) stays its own.

Usage:
    python -m scotgen.engine --self-test
"""

import json
import re
import time
import urllib.error
import urllib.request


# ============================================================
# READING AN ANSWER
# ============================================================

def read_json(text):
    """
    The first JSON object in a model's answer, or None. Thinking written before it is ignored, and so are words
    and code fences around it. The standard decoder reads it, so quotation marks, backslashes and braces inside
    a string are read rightly: a pattern match from the first brace to the last, or a scanner written by hand,
    gets those wrong and refuses answers that are perfectly good.
    """
    text = re.sub(r"<think>.*?</think>", " ", text or "", flags=re.S).split("</think>")[-1]
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            value, _ = decoder.raw_decode(text, start)
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
        start = text.find("{", start + 1)
    return None


def words(value, most=None):
    """A list of plain strings from what should be a list. A bare string is ONE item, never its letters; anything else is nothing."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out = [str(item).strip() for item in value if isinstance(item, (str, int, float)) and str(item).strip()]
    return out[:most] if most else out


# ============================================================
# ASKING A SERVED MODEL
# ============================================================

class Refusal(RuntimeError):
    """The model's server would not take the request. `code` is its HTTP status and `said` its own words."""

    def __init__(self, code, said):
        super().__init__(f"The model's server refused: {code} {said}")
        self.code, self.said = code, said


class Answer(str):
    """
    What a model answered. It is the text itself, with what the server said about it kept alongside:
    `cut_off` is True when the answer was ended for want of room, `usage` is the server's token counts,
    and `seconds` how long it took. A caller that only wants the words can treat it as a string.
    """

    def __new__(cls, text, finish=None, usage=None, seconds=0.0):
        made = super().__new__(cls, text or "")
        made.finish, made.usage, made.seconds = finish, usage or {}, seconds
        return made

    @property
    def cut_off(self):
        return self.finish == "length"


def without_thinking(text):
    """An answer without the thinking that came before it, which a server may hand back inside the answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    if "</think>" in text:                           # the opening mark is sometimes left off
        text = text.split("</think>")[-1]
    return text.strip()


def ask(body, url="http://127.0.0.1:8011/v1/chat/completions", timeout=900, post=None):
    """
    Put one request to a served model and return its Answer. `body` is the request as the server takes it.
    Raises Refusal if the server would not take it; anything else (a timeout, a dropped line) is raised as it is.
    """
    def send(payload):
        request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.loads(reply.read())
        except urllib.error.HTTPError as error:
            said = error.read().decode(errors="replace")[:600] if hasattr(error, "read") else ""
            raise Refusal(error.code, said) from None

    began = time.time()
    reply = (post or send)(body)
    choice = (reply.get("choices") or [{}])[0]
    return Answer(without_thinking((choice.get("message") or {}).get("content") or ""), choice.get("finish_reason"),
                  reply.get("usage"), time.time() - began)


# ============================================================
# FITTING A CONVERSATION TO THE ROOM THERE IS
# ============================================================

class TooLong(RuntimeError):
    """What must be said (the instructions and the request itself) does not fit the model as it is served here."""


PICTURE_TOKENS = 1500               # what one picture is reckoned to take: on the generous side, so nothing overruns


def tokens_of(message) -> int:
    """About how much of the model's room one message takes. Counted generously (three characters a token), because
    running over is a refused request and running under only leaves a little room unused."""
    content, total = message.get("content"), 8
    if isinstance(content, str):
        return total + len(content) // 3 + 1
    for part in content or []:
        total += PICTURE_TOKENS if part.get("type") in ("image_url", "picture") else len(str(part.get("text") or "")) // 3 + 1
    return total


def fit(messages, window, answer_room):
    """
    The conversation, cut to what the model served HERE can take, with room left for its answer. The window is the
    one this server was started with, which may be much smaller than the model's own.

    What is kept, in order: every instruction (the system messages) and the request being answered now, always and
    whole; then as much of the conversation before it as fits, the most recent first. Earlier turns that do not fit
    are left out from the oldest end, and a line says so in their place, so she knows there was more. Instructions
    and the request are never trimmed: if they alone do not fit, that is TooLong, said plainly, not a silent cut.
    Returns (messages, how many earlier messages were left out).
    """
    room = int(window) - int(answer_room) - 256             # a margin for the template around the messages
    must = [index for index, message in enumerate(messages) if message.get("role") == "system"]
    if messages and (len(messages) - 1) not in must:
        must.append(len(messages) - 1)
    used = sum(tokens_of(messages[index]) for index in must)
    if used > room:
        raise TooLong(f"The instructions and the request need about {used:,} tokens, and this card has room for {max(room, 0):,} "
                      f"after leaving {answer_room:,} for the answer.")
    kept = set(must)
    for index in range(len(messages) - 2, -1, -1):          # the most recent first
        if index in kept:
            continue
        cost = tokens_of(messages[index])
        if used + cost > room:
            break                                           # nothing older is taken once one does not fit: no gaps in the middle
        kept.add(index)
        used += cost
    left_out = len(messages) - len(kept)
    out = [messages[index] for index in sorted(kept)]
    if left_out:
        after = max((position for position, message in enumerate(out) if message.get("role") == "system"), default=-1) + 1
        out.insert(after, {"role": "user", "content": f"(The {left_out} earliest messages of this conversation are not shown here: "
                                                      "there was not room for them. What follows is the most recent part.)"})
    return out, left_out


# ============================================================
# SELF-TEST
# ============================================================

def self_test():
    # Code inside a string, quotes and braces and backslashes and all, is read. So is an answer with words round it.
    awkward = {"tool": "create", "args": {"text": 'pattern = "{"\npath = "C:\\\\x"\nclose = "}"'}}
    assert read_json("Here: " + json.dumps(awkward) + " Done.") == awkward
    assert read_json("```json\n" + json.dumps({"options": ["a {b}"]}) + "\n```") == {"options": ["a {b}"]}
    assert read_json("{not json} then " + json.dumps({"ok": True})) == {"ok": True}
    assert read_json('<think>{"wrong": 1}</think>{"right": 2}') == {"right": 2}
    assert read_json("no object here") is None and read_json("") is None and read_json(None) is None
    assert read_json("[1, 2]") is None and read_json('{"cut": "off') is None
    # Two objects one after the other: the first. (A match from the first brace to the last read neither.)
    assert read_json('{"a": 1} {"b": 2}') == {"a": 1}

    # A string where a list was asked for is one item, not its letters.
    assert words("Rain") == ["Rain"] and words(["a", " ", "b", 3, None, {"x": 1}]) == ["a", "b", "3"]
    assert words(None) == [] and words({"a": 1}) == [] and words(["a", "b", "c"], 2) == ["a", "b"]

    # An answer is its words, and says when it was cut off for want of room.
    full = ask({}, post=lambda body: {"choices": [{"message": {"content": "<think>hm</think>Hello."}, "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 9, "completion_tokens": 2}})
    assert full == "Hello." and not full.cut_off and full.usage["prompt_tokens"] == 9 and full.strip() == "Hello."
    short = ask({}, post=lambda body: {"choices": [{"message": {"content": '{"items": ['}, "finish_reason": "length"}]})
    assert short.cut_off and short == '{"items": ['
    assert ask({}, post=lambda body: {"choices": [{"message": {"content": None}}]}) == ""
    try:
        raise Refusal(400, "context length")
    except RuntimeError as refused:
        assert "refused: 400 context length" in str(refused) and refused.code == 400
    # A long conversation is cut to the room this card has, from the oldest end, and it is said. Instructions and the
    # request are never cut.
    talk = [{"role": "system", "content": "You are Penny. The World is Gleann Sith."}]
    for turn in range(40):
        talk += [{"role": "user", "content": f"Question {turn}: " + "word " * 200}, {"role": "assistant", "content": f"Answer {turn}: " + "word " * 200}]
    talk.append({"role": "user", "content": "Now make the last one shorter."})
    fitted, left_out = fit(talk, window=16384, answer_room=4000)
    assert left_out > 0 and fitted[0] == talk[0] and fitted[-1] == talk[-1] and "not shown here" in fitted[1]["content"]
    assert sum(tokens_of(message) for message in fitted) <= 16384 - 4000
    assert fitted[2:] == talk[-(len(fitted) - 2):]                         # the most recent part, whole and in order
    assert fit(talk[:3], 16384, 4000) == (talk[:3], 0)                     # one that fits is left exactly as it is
    try:
        fit([{"role": "system", "content": "x" * 60000}, {"role": "user", "content": "go"}], 16384, 4000)
        raise AssertionError("instructions that do not fit must be said, not cut")
    except TooLong as too_long:
        assert "has room for" in str(too_long)
    assert tokens_of({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "abc"}]}) > PICTURE_TOKENS
    print("ENGINE SELF-TEST PASSED")


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        self_test()
