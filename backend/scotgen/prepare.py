"""
Photo preparation: turns stored photos into what the trainer reads.

For every photo waiting in Data Hearth this writes one file to R2 holding
  * a caption (Qwen2.5-VL describes the photo)
  * the caption's text states (Qwen3-4B, the text encoder ScotGen reads)
  * the photo's latent (KVAE-3D, the frozen codec)
  * DINOv2-L features on the same grid as the model's tokens (the REPA target)
The latent and features are made at full size and again at half and quarter
size, so training can show the model whole pictures cheaply as well as
full-resolution detail.

It works in three passes so only one large model is in memory at a time:
captions, then text states, then latents and features. A photo counts as ready
only when its file is in storage, so a machine that stops part-way loses
nothing: the unfinished photos are simply picked up by the next run.

Run on a GPU machine (the lab does this for you):
    bash scripts/prepare.sh
    python -m scotgen.prepare --limit 20
Check the plumbing on any machine, no models or network needed:
    python -m scotgen.prepare --self-test
"""

import argparse
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from scotgen.report import patiently
from scotgen.storage import r2_client

FORMAT = 2                      # bump when the file layout changes
SCALES = (1, 2, 4, 8)           # the frame as it is, at half, quarter and eighth size
SMALL_SCALE = 8                 # the size that gives a 4K photo its 512 px whole picture, for the first stage of training
SMALLEST_SIDE = 256             # a scale is skipped once its short side would drop below this
TOKEN_PIXELS = 32               # one model token covers 32 x 32 image pixels
MAX_SIDE = 4096
CAPTION_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
TEXT_MODEL = "Qwen/Qwen3-4B"
TEACHER_MODEL = "facebook/dinov2-large"
CODEC_MODEL = "kandinskylab/KVAE-3D-2.0-t4s16"
TEXT_LAYER = -2                 # second-to-last layer: less tied to next-word prediction
CAPTION_ROOM = 640              # tokens the captioner may write: the house rules can ask for 250 words, with explicit detail
LONG_WORDS = 300                # a caption beyond this is noted as long
TEXT_TOKENS = 384               # room for a 150-word caption with explicit detail

CAPTION_PROMPT = """You are captioning a photograph for an image library. Write ONE paragraph of 90 to 150 words in plain, literal English. Name the main subject of the photograph in the first sentence. Cover these in this order, and leave out any that do not apply:

1. Shot type and framing first: extreme close-up, close-up, medium close-up, medium shot, three-quarter, full-body, wide or aerial; then the camera angle (eye level, low, high, overhead) and orientation.
2. Who or what is in it. If there are people: how many; for each, man or woman, age as a range (for example "a man in his late twenties to mid thirties"), build, skin tone, hair colour and style, facial hair, and distinguishing features such as tattoos or freckles. For animals, the species and breed if clear. For an object or a scene, what it is and the state it is in (for example a crashed car: the damage, deployed airbags, broken glass).
3. What they are wearing, named specifically. If anyone is nude or partly nude, say so and then name every intimate body part that is visible, using plain anatomical words: penis (and whether it is flaccid or erect, circumcised or uncircumcised), testicles, pubic hair, buttocks, anus, breasts, nipples, vulva. Say how much body hair there is and where. If a sexual act is shown, state plainly what it is and who is doing what. Never soften this to "nude" or "exposed" alone, and never use euphemisms. In a close-up of a body part, that body part is the subject: say what it is.
4. Pose, action, expression, where they are looking, and what their hands are doing.
5. The setting. If a landmark, building or place is clearly recognisable, name it and its city or region (for example "the Scott Monument in Edinburgh"). Otherwise describe the kind of place. Mention notable objects and any readable text.
6. Light and time of day: natural or artificial, direction, hard or soft, colour of the light.
7. The look of the photograph: depth of field, focal feel (wide-angle, normal, telephoto), dominant colours, and whether it reads as a phone snapshot, a studio photograph, an editorial or a documentary image.

Rules:
- Describe only what is visible. Never mention a person, object or piece of clothing that is not in the photograph. If no people are visible, write "No people are visible" and say nothing else about people.
- Describe clear visible details directly. Natural qualifications are allowed when they describe visible appearance, limited visibility, approximate age or physique: for example, "Distant hills appear blue through haze" or "The object is partly obscured by shadow". Do not invent an identity, occupation, intention, hidden detail or event and shelter the guess behind "perhaps" or "likely". Omit unsupported claims; never turn a guess into a confident assertion merely by removing uncertainty words. No word alone makes an otherwise grounded description wrong.
- If a person's sex is clear from the face or body, write "a man" or "a woman". If it is not clear, write "a person" and move on.
- An unclothed body is nude. Do not describe clothing on it.
- Name a body part only if it can actually be seen in this frame. A part hidden by the pose, by clothing, by a hand, by shadow, or cut off by the edge of the frame is not visible: do not name it, and do not work out that it must be there from the rest of the body.
- State the camera angle and the framing from what the frame shows (where the horizon or floor sits, how much of the body is in frame, whether the subject is seen from above, below, the front, the side or behind). If you cannot tell the angle, give the framing only.
- This is an adult image library, so explicit content is described as exactly as everything else.
- Never name or guess the identity of a person. Do not describe mood or meaning. Do not use lists or headings. Do not start with "The image", "This image" or "A photo of"."""

# Asked before the caption is written: the plain facts, counted and named. The caption is then
# written to agree with them, and anything in the caption that disagrees is a reason for doubt.
FACTS_PROMPT = """Look at this photograph and note the plain facts before anything is written about it. Answer with JSON only, in exactly this shape:
{"people": 0, "sexes": [], "nudity": "none", "sexual_act": false, "main_subject": "", "setting": "", "notable": []}

people: how many people are visible, counting anyone partly in frame. Count only people you can actually see: an empty car, room or street has 0.
sexes: one entry per person: "man", "woman" or "unclear". Go by what is visible, including the body where it is shown.
nudity: "none", "partial" (underwear, lingerie, topless, or intimate parts partly showing) or "full" (genitals showing, or a fully unclothed body).
sexual_act: true only if a sexual act is shown.
main_subject: the one thing the photograph is of, in a few words (for example "a crashed silver car", "an erect penis in close-up", "a woman playing guitar").
setting: where it is, in a few words.
notable: up to five visible things a careful viewer would mention (for example "deployed airbags", "broken windscreen", "tattoo on left forearm")."""

AGREED_FACTS = ("\n\nThese facts were noted from the photograph first, and the caption must agree with them: "
                "{facts}")

# The model reads its own caption back against the photograph. Anything it finds is fixed
# once; anything still found after that is kept as a reason for the owner to look.
CHECK_PROMPT = """Here is a description written for this photograph:

"{caption}"

Check it against the photograph. Answer with JSON only, in exactly this shape: {{"wrong": [], "missing": []}}
wrong: each thing the description says that is not visible in the photograph or is incorrect (a person who is not there, the wrong sex, clothing that is not worn, an object that is not present, a body part that is named but is hidden, covered or out of frame, the wrong camera angle, the wrong framing, the wrong side or hand). Go through every body part the description names and look for it in the photograph. A few words each.
missing: important visible things the description leaves out (the main subject, nudity, a visible intimate body part, an obvious object). A few words each.
Leave both empty if the description is accurate. Do not list matters of style. Natural qualifications about visible appearance, limited visibility, approximate age or physique are allowed. Words such as "appears", "likely" and "suggesting" are not faults by themselves. Report an unsupported or contradictory claim itself, not the presence of an uncertainty word."""

CHECK_HOUSE = ("\n\nThe studio's house rules for captions follow, so you know what the description was asked to do. "
               "Do not list as wrong anything a house rule asked for.\n{house}")


# Where the owner has said a check was itself wrong. The check that marks her exams is given these; the check on
# the real captions was not, so it went on making a mistake the owner had already corrected.
CHECK_LESSONS = "\n\nWhere earlier checks like this one were wrong, so you do not repeat it:\n{lessons}"


def well_formed(found):
    """Whether a self-check came back as the object asked for: wrong and missing, each a list. Anything else is no check at all."""
    return isinstance(found, dict) and all(isinstance(found.get(kind, []), list) for kind in ("wrong", "missing")) \
        and ("wrong" in found or "missing" in found)


FIX_FAULTS = ("\n\nAn earlier caption for this photograph was rejected for these reasons: {problems}. "
              "Write the caption again with every one of them put right.")

# What the owner typed when asking for a caption to be written again.
OWNER_HINT = ("\n\nThe owner of this photograph has looked at it and says: \"{hint}\". Treat that as true; "
              "it overrides what you thought you saw.")


# The studio's own way of writing captions: the rules the owner keeps in Gwen's Office, with what her graded
# exams taught. They are put last, so where they differ from the general instructions they win.
HOUSE_RULES = ("\n\nThe studio's house rules for captions follow. Where they differ from the instructions above, "
               "the house rules win. They change how the caption is worded and ordered; they never excuse leaving "
               "out what is visible.\n{house}")

# Added to the caption request when the owner has said something is true of every photo
# in a group, such as where it was taken. The model cannot see that in the picture.
KNOWN_FACT = ("\n\nThe owner of this photograph states as fact: \"{known}\". Treat it as true and state it "
              "in the caption where it belongs (a place goes with the setting), keeping any names exactly "
              "as written. Still describe everything visible as instructed above.")

# Asked about any photo whose caption mentions nudity. The model's judgement of age is
# rough, so a "yes" does not delete anything: the photo is held back for the owner to look
# at, and the owner can release it. Only a clear "yes" holds a photo back.
# What small specialist models saw before the captioner looked: they count and classify better than
# a language model does, so their findings are put to it as facts.
SEEN_PEOPLE = ("\n\nA people detector looked at this photograph first and found {count}. It is reliable for "
               "people who are clearly visible; go by it unless you can plainly see that it is wrong.")
SEEN_NUDITY = ("\n\nA classifier looked at this photograph first and judged that it {verdict}. "
               "Go by it unless you can plainly see that it is wrong.")


def seen_words(seen):
    """What the detectors found, as sentences for the captioner. `seen` is {"people": n, "nudity": 0..1}."""
    if not seen:
        return ""
    words = ""
    if isinstance(seen.get("people"), int):
        count = seen["people"]
        words += SEEN_PEOPLE.format(count="no people" if count == 0 else "1 person" if count == 1 else f"{count} people")
    if isinstance(seen.get("nudity"), (int, float)) and (seen["nudity"] >= 0.85 or seen["nudity"] <= 0.15):
        words += SEEN_NUDITY.format(verdict="shows nudity or sexual content" if seen["nudity"] >= 0.85
                                    else "shows no nudity")
    return words


ADULT_CHECK = ("Does anyone in this photograph look like a child or a teenager under 18? "
               "Answer with one word: yes or no.")
EXPLICIT_WORDS = ("nude", "naked", "penis", "testicles", "vulva", "nipple", "breasts", "buttocks",
                  "anus", "pubic", "topless", "underwear", "lingerie")
# What each of the starting groups means, to help the model choose. A group the owner
# adds later is offered by its name alone.
GROUP_HINTS = {
    "lifestyle": "people going about ordinary life: at home, out with friends, travelling, working, eating",
    "adult": "nudity, lingerie or sexual content",
    "music": "concerts, gigs, musicians, instruments, stages, studios",
    "ugc": "a casual phone-style photo someone took of themselves or of something they are holding: "
           "selfies, mirror shots, product in hand",
    "places": "landscapes, cities, streets, buildings and rooms where the place is the subject",
    "animals": "an animal is the main subject",
    "details": "close-ups of objects, food, interiors, hands, textures",
}


def group_question(groups):
    lines = [f"{number}. {group['name']}" + (f" ({GROUP_HINTS[group['id']]})" if group["id"] in GROUP_HINTS else "")
             for number, group in enumerate(groups, 1)]
    return ("Which one of these groups does this photograph belong in?\n" + "\n".join(lines)
            + "\nIf anyone is nude or the photo is sexual, choose the group for that if there is one. "
              "Answer with the number only.")


def read_group(answer, groups):
    """The group id the model chose, or None if its answer cannot be read."""
    import re
    number = re.search(r"\d+", answer)
    if number and 1 <= int(number.group()) <= len(groups):
        return groups[int(number.group()) - 1]["id"]
    wanted = answer.strip().lower()
    return next((group["id"] for group in groups if group["name"].lower() in wanted), None)


from scotgen.engine import read_json           # noqa: E402  (the one reader, shared by every assistant)


def tidy_facts(facts):
    """The fact sheet with every field present and of the expected kind, or None."""
    if not isinstance(facts, dict):
        return None
    try:
        people = max(0, int(facts.get("people", 0)))
    except (TypeError, ValueError):
        return None
    def words(value, most):
        return [str(item)[:80] for item in value if str(item).strip()][:most] if isinstance(value, list) else []
    nudity = str(facts.get("nudity", "none")).strip().lower()
    return {"people": people,
            "sexes": [sex for sex in (str(item).strip().lower() for item in words(facts.get("sexes"), 12))
                      if sex in ("man", "woman", "unclear")],
            "nudity": nudity if nudity in ("none", "partial", "full") else "none",
            "sexual_act": facts.get("sexual_act") is True,
            "main_subject": str(facts.get("main_subject") or "")[:120],
            "setting": str(facts.get("setting") or "")[:120],
            "notable": words(facts.get("notable"), 5)}


DOUBTFUL = 30                   # a caption scoring this or more has a hard fault: written again, and flagged if it stays
RETRIES = 2                     # how many more times a doubtful caption is written before it is left for the owner
PERSON_WORDS = (r"\b(man|men|woman|women|person|people|persons|boy|boys|girl|girls|guy|lady|male|female|"
                r"driver|drivers|passenger|passengers|couple|child|children|someone|he|she|his|her)\b")
MAN_WORDS = r"\b(man|men|male|he|his|him)\b"
WOMAN_WORDS = r"\b(woman|women|female|she|her|hers)\b"
COUNTED = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
SMALL_WORDS = {"with", "from", "that", "this", "into", "over", "under", "close", "view", "photo", "shot",
               "left", "right", "front", "back", "side", "near", "large", "small", "some"}


def doubts(caption, facts, faults=None, tries=1, seen=None):
    """
    How much a caption should be doubted, 0 (nothing noticed) to 100, and why, in plain words.

    The score only orders the review list: the captions most worth a look come first. It
    is made from things that can be checked without seeing the photograph: whether the
    caption agrees with the facts counted first, and what the model
    found when it read its own caption back.
    """
    import re
    text = caption.lower()
    # "No people are visible" is the caption doing as it was told, not a person being mentioned.
    people_text = re.sub(r"\bno (people|person|one|humans?)\b[^.]*", " ", text)
    score, soft, notes = 0, 0, []

    def doubt(points, note, hard=True):
        """A factual or malformed-output fault sends a caption for a look; style alone does not."""
        nonlocal score, soft
        if hard:
            score += points
        else:
            soft += points
        notes.append(note)

    count = len(caption.split())
    if count < 60:
        doubt(15, f"Short ({count} words)", hard=False)
    elif count > LONG_WORDS:
        doubt(10, f"Long ({count} words)", hard=False)
    if text.startswith(("the image", "this image", "a photo of", "the photo")):
        doubt(10, "Starts by saying it is an image", hard=False)

    if facts is None:
        doubt(20, "The facts could not be counted first", hard=False)
    else:
        mentioned = re.search(PERSON_WORDS, people_text)
        if facts["people"] == 0 and mentioned:
            doubt(45, f'Mentions "{mentioned.group()}", but no people were counted')
        if facts["people"] > 0 and not mentioned:
            doubt(30, f"{facts['people']} counted, but the caption mentions no one")
        said = re.search(r"\b(two|three|four|five|six)\s+(?:\w+\s+){0,2}"
                         r"(men|women|people|persons|drivers|passengers|figures|girls|boys)\b", people_text)
        if said and COUNTED[said.group(1)] > facts["people"] > 0:
            doubt(35, f'Says "{said.group()}", but {facts["people"]} counted')
        sexes = set(facts["sexes"])
        if sexes and "unclear" not in sexes:
            if "man" not in sexes and re.search(MAN_WORDS, people_text):
                doubt(35, "Says a man, but only women were counted")
            if "woman" not in sexes and re.search(WOMAN_WORDS, people_text):
                doubt(35, "Says a woman, but only men were counted")
        def says(words):
            return any(re.search(rf"\b{word}", text) for word in words)
        bare = says(EXPLICIT_WORDS)
        if (facts["nudity"] == "full" or facts["sexual_act"]) and not bare:
            doubt(45, "Counted as nude or sexual, but the caption does not say so")
        elif facts["nudity"] == "partial" and not bare:
            doubt(30, "Counted as partly nude, but the caption does not say so")
        elif facts["nudity"] == "none" and says(EXPLICIT_WORDS[:11]):         # all but underwear and lingerie
            doubt(30, "Describes nudity, but none was counted")

        def absent(phrase):
            wanted = [word for word in re.findall(r"[a-z]{4,}", phrase.lower()) if word not in SMALL_WORDS]
            return bool(wanted) and not any(word[:5] in text for word in wanted)
        if absent(facts["main_subject"]):
            doubt(20, f'Leaves out the main subject ("{facts["main_subject"]}")', hard=False)
        left_out = [item for item in facts["notable"] if absent(item)]
        if left_out:
            doubt(min(24, 8 * len(left_out)), "Leaves out: " + ", ".join(left_out[:3]), hard=False)

    # The detectors against the facts the captioner settled on: a disagreement is worth a look.
    if seen and facts is not None:
        counted = seen.get("people")
        if isinstance(counted, int) and counted != facts["people"] and (counted < 6 or facts["people"] < counted):
            doubt(30, f"The people detector found {counted}, but the caption's facts say {facts['people']}")
        nudity = seen.get("nudity")
        if isinstance(nudity, (int, float)):
            if nudity >= 0.85 and facts["nudity"] == "none" and not facts["sexual_act"]:
                doubt(35, "The classifier found nudity, but the caption's facts say none")
            elif nudity <= 0.15 and facts["nudity"] == "full":
                doubt(30, "The classifier found no nudity, but the caption's facts say nude")

    # What she found reading her own caption back against the photograph. Something the caption says that is not
    # so is a fault of fact: it counts as a hard one, so the caption is written again. (It used to count as a small
    # thing, under the line, so she could find her own mistake and never be given the chance to put it right.)
    # Something left out is a smaller matter. A check that could not be read at all is said plainly: the caption
    # is unchecked, which is not the same as checked and found clean.
    wrong = [str(item)[:80] for item in (faults or {}).get("wrong") or []]
    missing = [str(item)[:80] for item in (faults or {}).get("missing") or []]
    if wrong:
        doubt(30, "Its own check says this is wrong: " + "; ".join(wrong[:3]))
    if missing:
        doubt(15, "Its own check says this is left out: " + "; ".join(missing[:3]), hard=False)
    if (faults or {}).get("status") == "unavailable":
        doubt(20, "Its own check could not be read, so this caption has not been checked", hard=False)
    if (faults or {}).get("cut_off"):
        doubt(40, "The caption was cut off before it finished")
    if tries > 1 and score:
        notes.append(f"Still doubted after {tries} tries")
    # Without a hard fault the smaller things together stay under the line: they are notes, not a reason to look.
    return (min(score + soft, 100) if score else min(soft, DOUBTFUL - 5)), notes


def write_caption(ask, known="", hint="", seen=None, house="", way="full", checker=""):
    """
    One photograph's caption, made in steps: the facts are counted, the caption is written
    to agree with them, and the model reads it back against the photograph. A caption
    that comes out doubtful (it disagrees with the facts or fails its own factual check)
    is written again with the reasons put to the model, up to RETRIES more times; the
    least doubted attempt is kept. `ask(question, max_new_tokens)` puts a question about
    the photograph to the model. `seen` is what the detectors found first, if they were run:
    it is put to the model as fact and checked against what it writes.
    `way` is "full" for all of that, or "quick" for captions alone with bounded fault correction.
    Returns {"caption", "facts", "doubt", "notes", "tries"}.
    """
    owner = (OWNER_HINT.format(hint=hint.replace('"', "'")) if hint else "") + seen_words(seen)
    if way == "quick":
        question = CAPTION_PROMPT + (KNOWN_FACT.format(known=known.replace('"', "'")) if known else "") + owner \
            + (HOUSE_RULES.format(house=house.strip()) if house and house.strip() else "")
        best, problems, previous = None, [], ""
        for attempt in range(1, RETRIES + 2):
            correction = (f"\n\nPrevious caption (attempt {attempt - 1}):\n{previous}\n" + FIX_FAULTS.format(problems="; ".join(problems)) +
                          " Omit unsupported guesses entirely; do not just remove uncertainty words and assert the guess as fact."
                          if problems else "")
            answer = ask(question + correction, CAPTION_ROOM)
            previous = str(answer)
            score, notes = doubts(str(answer), None, {"cut_off": bool(getattr(answer, "cut_off", False))}, attempt, seen)
            notes = [note for note in notes if not note.startswith("The facts could not")]
            if best is None or score < best["doubt"]:
                best = {"caption": str(answer), "facts": None, "doubt": score, "notes": notes, "checked": "not asked for"}
            problems = [note for note in notes if not note.startswith("Still doubted")][:8]
            if score < DOUBTFUL or not problems:
                break
        return {**best, "tries": attempt}
    facts = tidy_facts(read_json(ask(FACTS_PROMPT + owner, 200)))
    if facts is None:                               # not JSON: asked once more, plainly
        facts = tidy_facts(read_json(ask(FACTS_PROMPT + owner + "\n\nAnswer with the JSON object and nothing else.", 200)))
    question = CAPTION_PROMPT + (KNOWN_FACT.format(known=known.replace('"', "'")) if known else "") + owner \
        + (AGREED_FACTS.format(facts=json.dumps(facts)) if facts else "") \
        + (HOUSE_RULES.format(house=house.strip()) if house and house.strip() else "")

    # The checker is told what the writer was told: what the owner states as fact, and the house rules. Without them
    # it can call a stated fact wrong (it cannot see a place name in a picture) or fault what a house rule asked for.
    told = ((KNOWN_FACT.format(known=known.replace('"', "'")) if known else "") + owner
            + (CHECK_HOUSE.format(house=house.strip()) if house and house.strip() else "")
            + (CHECK_LESSONS.format(lessons=checker.strip()) if checker and checker.strip() else ""))

    def check(text):
        """Her caption read back against the photograph: {"status": passed | faults | unavailable, "wrong": [...], "missing": [...]}."""
        question = CHECK_PROMPT.format(caption=text.replace('"', "'")) + told
        found = read_json(ask(question, 200))
        if not well_formed(found):                  # not the object asked for: asked once more, plainly
            found = read_json(ask(question + '\n\nAnswer with the JSON object and nothing else: {"wrong": [], "missing": []}', 200))
        if not well_formed(found):
            return {"status": "unavailable", "wrong": [], "missing": []}
        faults = {kind: [str(item) for item in found.get(kind) or [] if str(item).strip()][:5] for kind in ("wrong", "missing")}
        return {"status": "faults" if faults["wrong"] or faults["missing"] else "passed", **faults}

    best, problems = None, []
    for attempt in range(1, RETRIES + 2):
        caption = ask(question + (FIX_FAULTS.format(problems="; ".join(problems)) if problems else ""), CAPTION_ROOM)
        faults = {**check(caption), "cut_off": bool(getattr(caption, "cut_off", False))}
        caption = str(caption)
        score, notes = doubts(caption, facts, faults, attempt, seen)
        if best is None or score < best["doubt"]:
            best = {"caption": caption, "facts": facts, "doubt": score, "notes": notes, "checked": faults["status"]}
        # What the model is told is wrong: its own findings in its own words, then what the rules noticed.
        problems = ([f"it says {item}, which is wrong" for item in faults["wrong"]]
                    + [f"it leaves out {item}" for item in faults["missing"]]
                    + (["it stopped before it was finished: write it shorter, and finish it"] if faults["cut_off"] else [])
                    + [note for note in notes
                       if not note.startswith(("Its own check", "Still doubted", "The facts could not", "The caption was cut off"))])[:8]
        if score < DOUBTFUL or not problems:        # good enough, or nothing a rewrite could put right
            break
    return {**best, "tries": attempt}


def text_name(revision):
    """A photo's words are stored as text.pt at first; each corrected caption gets a file of its own."""
    return f"text.r{int(revision)}" if revision else "text"


HELD_BACK = "Held back: someone in this photo may be under 18. Check it and remove it if so."


# ============================================================
# THE LAB (which photos are waiting, and reporting back)
# ============================================================

class SourceChanged(Exception):
    """The owner or captioner changed an input; leave it queued without overwriting its current status."""


class Lab:
    def __init__(self, url=None, token=None, share=None):
        self.url = (url or os.environ.get("LAB_API_URL", "")).rstrip("/")
        self.token = token or os.environ.get("LAB_API_TOKEN", "")
        # One of several cards working together: "2/3" is the second of three. Each gets its own photos.
        self.share = share
        # True when a captioner has already been through the photos on its own card: this machine
        # is then given only photos whose words are settled, and loads no captioner itself.
        self.captioned = False

    def call(self, method, path, body=None):
        def once():
            request = urllib.request.Request(
                self.url + path, method=method,
                data=None if body is None else json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=30 if path == "/data/prep/captions/batch" else 180) as response:
                return json.loads(response.read())
        # Progress is a courtesy and comes round again; everything else waits out a lab restart.
        if path.endswith("/progress"):
            return once()
        return patiently(once, waits=(5, 15) if path == "/data/prep/captions/batch" else (5, 15, 30, 60))

    def waiting(self, limit):
        mine = (f"&share={self.share}" if self.share else "") + ("&captioned=true" if self.captioned else "")
        return self.call("GET", f"/data/prep/next?limit={int(limit)}{mine}")

    def caption(self, photo_id, caption, details=None):
        """Keep a caption with what is known about it. Returns the caption's revision number."""
        details = {key: (details or {}).get(key) for key in ("facts", "doubt", "notes", "by")}
        return self.call("POST", f"/data/prep/{photo_id}/caption", {"caption": caption, **details}).get("rev", 0)

    def corrections(self, limit=5000):
        """Prepared photos whose caption changed, or is to be written again: only their words are redone."""
        return self.call("GET", f"/data/prep/words?limit={int(limit)}" + ("&captioned=true" if self.captioned else ""))

    def age_checked(self, photo_id):
        """An owner-written caption that mentions nudity has had the age check, and passed."""
        self.call("POST", f"/data/prep/{photo_id}/age-checked")

    def words(self, photo_id, details):
        self.call("POST", f"/data/prep/{photo_id}/words", details)

    def groups(self):
        """The owner's groups: [{"id", "name", "known"}, ...]."""
        return self.call("GET", "/data/groups")

    def group(self, photo_id, group):
        self.call("POST", f"/data/prep/{photo_id}/group", {"group": group})

    def done(self, photo_id, details):
        try:
            reply = self.call("POST", f"/data/prep/{photo_id}/done", details)
        except urllib.error.HTTPError as error:
            if error.code == 409:
                raise SourceChanged("Photo changed or is still being checked; newer details are preserved") from error
            raise
        if reply.get("ok") is False:
            raise SourceChanged("The photo changed during encoding; its result was not accepted")

    def sizes(self, limit=100000):
        """Prepared photos that were encoded before the eighth size existed and are big enough to have one."""
        mine = f"&share={self.share}" if self.share else ""
        return self.call("GET", f"/data/prep/sizes?limit={int(limit)}{mine}")

    def size(self, photo_id, details):
        self.call("POST", f"/data/prep/{photo_id}/size", details)

    def failed(self, photo_id, error):
        self.call("POST", f"/data/prep/{photo_id}/failed", {"error": str(error)[:500]})

    def statistics(self, totals):
        self.call("POST", "/data/prep/stats", totals)

    def progress(self, state):
        self.call("POST", "/data/prep/progress", {**state, "share": self.share})

    # ---- sets (photos of the same subject) ----
    def undescribed(self, limit=2000):
        """Prepared photos with no description yet: [{"id", "folder", "scale"}, ...]."""
        return self.call("GET", f"/data/sets/missing?limit={int(limit)}")

    def describe(self, items):
        self.call("POST", "/data/sets/descriptors", items)

    def find_sets(self):
        return self.call("POST", "/data/sets/find", {})


class TimeLeft:
    """
    Roughly how long a preparation run has left, from how long each pass is taking.

    Describing and encoding are where the time goes, so those two are timed per photo
    as the run goes; until a pass has been timed, the figures from the first real run
    on an A40 stand in (22 s a photo, 13.6 s of it encoding). Swapping models between
    passes adds a fixed amount per chunk.
    """

    SWAPS = 90.0                                    # seconds per chunk spent loading models

    def __init__(self, total, clock=time.time):
        self.total, self.clock = total, clock
        self.per_photo = {"describing": 8.4, "encoding": 13.6}
        self.timed = set()
        self.marks = {}

    def at(self, stage, done, base, size):
        """Seconds left, given `done` photos through `stage` of the chunk starting at `base`."""
        now = self.clock()
        if stage in self.per_photo:
            began, first = self.marks.setdefault((stage, base), (now, done))
            if done - first >= 5 and now > began:
                self.per_photo[stage] = (now - began) / (done - first)
                self.timed.add(stage)
        describing, encoding = self.per_photo["describing"], self.per_photo["encoding"]
        if stage == "encoding":
            here = (size - done) * encoding
        elif stage == "reading captions":
            here = size * encoding
        elif stage == "describing":
            here = (size - done) * describing + size * encoding
        else:
            here = size * (describing + encoding)
        later = max(self.total - base - size, 0)
        chunks = -(-later // max(size, 1))
        return here + later * (describing + encoding) + chunks * self.SWAPS

    def measured(self):
        """Seconds per photo, once both passes have been timed in this run; else None."""
        return sum(self.per_photo.values()) if len(self.timed) == 2 else None


class Store:
    """Originals come from the media bucket; prepared files go to the data bucket."""

    def __init__(self, client=None):
        self.client = client or r2_client()
        self.media = os.environ.get("R2_BUCKET_MEDIA")
        self.data = os.environ.get("R2_BUCKET_DATA")
        self.prefix = os.environ.get("R2_PREFIX", "scotgen").strip("/")

    def original(self, key):
        return self.client.get_object(Bucket=self.media, Key=key)["Body"].read()

    def folder(self, photo_id):
        return f"{self.prefix}/data/prepared/v{FORMAT}/{photo_id:07d}/"

    def save(self, photo_id, name, payload):
        """One part of a prepared photo: 'text', or 's1', 's2', 's4' for each scale."""
        key = f"{self.folder(photo_id)}{name}.pt"
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        data = buffer.getvalue()
        # The upload closes the file it is given, so it gets its own copy to close and the
        # size is taken from the bytes, never asked of the file afterwards.
        self.client.upload_fileobj(io.BytesIO(data), self.data, key)
        return key, len(data)


# ============================================================
# IMAGES
# ============================================================

def open_photo(data):
    """bytes -> an upright RGB picture."""
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = 250_000_000
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def training_frame(picture, max_side=MAX_SIDE):
    """
    The frame the codec encodes: never enlarged, shrunk only above 4K, and
    centre-cropped so both sides are whole tokens.
    """
    from PIL import Image
    if max(picture.size) > max_side:
        ratio = max_side / max(picture.size)
        picture = picture.resize((round(picture.width * ratio), round(picture.height * ratio)),
                                 Image.Resampling.LANCZOS)
    width = picture.width // TOKEN_PIXELS * TOKEN_PIXELS
    height = picture.height // TOKEN_PIXELS * TOKEN_PIXELS
    if width == 0 or height == 0:
        raise ValueError("the photo is smaller than one token")
    left, top = (picture.width - width) // 2, (picture.height - height) // 2
    return picture.crop((left, top, left + width, top + height))


def scaled_frames(picture):
    """
    The frame at each scale the trainer uses: {1: full, 2: half size, 4: quarter size, 8: eighth size}.
    Smaller scales let the model see the whole picture cheaply; they are made by
    shrinking the photo, never by shrinking a latent.
    """
    from PIL import Image
    full = training_frame(picture)
    frames = {1: full}
    for scale in SCALES[1:]:
        width, height = round(full.width / scale), round(full.height / scale)
        if min(width, height) < SMALLEST_SIDE:
            break
        frames[scale] = training_frame(full.resize((width, height), Image.Resampling.LANCZOS))
    return frames


def to_tensor(picture):
    """A picture -> [1, 3, H, W] in -1..1."""
    import numpy as np
    return (torch.from_numpy(np.array(picture)).permute(2, 0, 1).float() / 127.5 - 1.0).unsqueeze(0)


# ============================================================
# THE FOUR FROZEN MODELS (each loaded only for its own pass)
# ============================================================

def model_files(repo):
    """
    Where a model's files are on this card. The verified cache is asked first. On a card's own disk (no shared storage
    was required) a cache that downloaded the files and then would not vouch for them must not end the run: the model
    is loaded by name, from the same files, as it was before the cache existed. What the cache objected to is printed.
    """
    from scotgen import model_cache
    try:
        return model_cache.prepare(repo)[0]
    except model_cache.CacheError as error:
        code = getattr(error, "code", None) or str(error)
        if code != "cache_snapshot_verification_failed" or os.environ.get("LUVIO_MODEL_CACHE_REQUIRED") == "1":
            raise
        print(f"The model cache would not vouch for {repo} ({code}); loading it by name instead.", flush=True)
        return repo


class Captioner:
    def __init__(self, device, repo=CAPTION_MODEL):
        snapshot = model_files(repo)
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.repo, self.device = repo, device
        # About 1,000 px on the long side is plenty to describe a photo.
        self.processor = AutoProcessor.from_pretrained(
            snapshot, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            snapshot, torch_dtype=torch.bfloat16).eval().to(device)

    @torch.no_grad()
    def ask(self, picture, question, max_new_tokens):
        picture = picture.copy()
        picture.thumbnail((1344, 1344))
        messages = [{"role": "user", "content": [{"type": "image", "image": picture},
                                                 {"type": "text", "text": question}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[picture], padding=True,
                                return_tensors="pt").to(self.device)
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        answer = self.processor.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                             skip_special_tokens=True)[0]
        return " ".join(answer.split())

    def __call__(self, picture, known="", hint=""):
        described = write_caption(lambda question, tokens: self.ask(picture, question, tokens), known, hint)
        return {**described, "by": self.repo.split("/")[-1]}

    def group(self, picture, groups):
        return read_group(self.ask(picture, group_question(groups), 8), groups)

    def all_adults(self, picture):
        """False if the model thinks anyone in the photo could be under 18."""
        answer = self.ask(picture, ADULT_CHECK, 5).strip().lower()
        return not answer.startswith("yes")          # held back only on a clear yes


class TextEncoder:
    def __init__(self, device, repo=TEXT_MODEL):
        snapshot = model_files(repo)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.repo, self.device = repo, device
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot)
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot, torch_dtype=torch.bfloat16).eval().to(device)
        self.width = self.model.config.hidden_size

    @torch.no_grad()
    def __call__(self, caption):
        """A caption -> its token states [T, width], half precision, on the CPU."""
        tokens = self.tokenizer(caption, return_tensors="pt", truncation=True,
                                max_length=TEXT_TOKENS).to(self.device)
        states = self.model(**tokens, output_hidden_states=True).hidden_states[TEXT_LAYER]
        return states[0].float().half().cpu()


DESCRIPTION_SIZE = 256


def describe(features):
    """
    A photograph in 256 numbers, for finding photographs of the same subject.

    The DINOv2 features of the whole picture are averaged, then squeezed from 1,024
    numbers to 256 by a fixed random projection (which keeps how alike two pictures
    are, near enough). Returned as base64 half-precision floats, about 700 characters.
    """
    import base64
    flat = features.float().reshape(-1, features.shape[-1]).mean(0)
    generator = torch.Generator().manual_seed(2026)            # the same projection every time, everywhere
    projection = torch.randn(flat.shape[0], DESCRIPTION_SIZE, generator=generator) / DESCRIPTION_SIZE ** 0.5
    return base64.b64encode((flat @ projection).half().numpy().tobytes()).decode()


class Teacher:
    """DINOv2-L, read on the same grid as ScotGen's tokens."""

    PATCH = 14

    def __init__(self, device, repo=TEACHER_MODEL):
        from transformers import AutoModel
        self.repo, self.device = repo, device
        self.model = AutoModel.from_pretrained(repo, torch_dtype=torch.bfloat16).eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, frame):
        """[1, 3, H, W] in -1..1 -> features [H/32, W/32, 1024], half precision."""
        rows, columns = frame.shape[-2] // TOKEN_PIXELS, frame.shape[-1] // TOKEN_PIXELS
        pixels = torch.nn.functional.interpolate(
            (frame + 1) / 2, size=(rows * self.PATCH, columns * self.PATCH),
            mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        pixels = ((pixels - self.mean) / self.std).to(self.device, torch.bfloat16)
        patches = self.model(pixel_values=pixels).last_hidden_state[0, -rows * columns:]
        return patches.reshape(rows, columns, -1).float().half().cpu()


class Codec:
    """KVAE-3D on single frames, in overlapping tiles (a whole 4K frame exceeds its limit)."""

    def __init__(self, device, repo=CODEC_MODEL):
        from scotgen.codec_test import KVAECodec
        self.repo = repo
        self.codec = KVAECodec(repo, os.environ.get("KVAE_CODE", "/workspace/kvae"), device)

    def __call__(self, frame):
        """[1, 3, H, W] in -1..1 -> latent [64, H/16, W/16], half precision."""
        return encode_in_tiles(self.codec.encode, frame)[0].half()


TILE_SIZES = (1536, 1024, 768, 512)
TILE_OVERLAP = 128


def encode_in_tiles(encode, frame, sizes=TILE_SIZES):
    """
    Encode a frame the one way that is known to work on a real card: in pieces no
    larger than a tile. A frame that fits inside one tile goes through whole.
    Whatever goes wrong at one tile size (out of memory, the codec's own size
    limit, a library error on a very large layer), the next size down is tried;
    only if every size fails does the photo fail, with the last error.
    """
    from scotgen.codec_test import tiled
    last = None
    for tile in sizes:
        try:
            if max(frame.shape[-2:]) <= tile:
                return encode(frame)
            # Overlap and tile positions stay whole latent pixels (multiples of 16).
            overlap = min(TILE_OVERLAP, tile // 4) // 16 * 16
            return tiled(encode, frame, tile, overlap, 1 / 16)
        except (AssertionError, RuntimeError) as error:       # out-of-memory is a RuntimeError too
            last = error
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise last


def release(*things):
    for thing in things:
        del thing
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# THE THREE PASSES
# ============================================================

CHUNK = 100                     # photos taken through all three passes together
HANDS = max(1, int(os.environ.get("PREP_HANDS", "8")))      # downloads, openings and uploads going on at once
AHEAD = max(1, int(os.environ.get("PREP_AHEAD", "6")))      # photos opened before the card wants them (about 150 MB each at 4K)
STOP_AFTER_IN_A_ROW = 8         # this many failures running means something is broken, not one bad photo
STOP_AFTER_MOST = 15            # or this many failures while they outnumber the successes


class PreparationStopped(Exception):
    """Raised when photos are failing in numbers, so the machine stops instead of spending on."""


class Watch:
    """Counts successes and failures across a run and stops it when failure is the pattern."""

    def __init__(self):
        self.good = self.bad = self.running = 0

    def ok(self):
        self.good += 1
        self.running = 0

    def fail(self, stage, error):
        self.bad += 1
        self.running += 1
        if self.running >= STOP_AFTER_IN_A_ROW:
            raise PreparationStopped(f"{self.running} photos in a row failed while {stage}. The last error was: {error}")
        if self.bad >= STOP_AFTER_MOST and self.bad > self.good:
            raise PreparationStopped(f"{self.bad} photos have failed against {self.good} that worked, "
                                     f"most recently while {stage}. The last error was: {error}")


def prepare(lab, store, make, limit=500, folder="/workspace/prep", log=print, chunk=CHUNK):
    """
    Prepare up to `limit` waiting photos. `make` builds each model on demand:
    make.captioner(), make.text_encoder(), make.codec(), make.teacher().

    The photos are worked through a chunk at a time, each chunk going through all
    three passes before the next begins. So finished photos appear steadily, and a
    machine that stops loses at most one chunk's work. Swapping the models between
    passes costs a minute or two per chunk.
    Returns how many photos were finished and how many failed.
    """
    started = time.time()
    # Changed captions are read again by one card only (the first), so no two cards redo the same words.
    share = getattr(lab, "share", None)
    corrected = correct_words(lab, store, make, log) if not share or share.startswith("1/") else {}
    if share:
        log(f"Card {share.replace('/', ' of ')}: this card prepares its own share of the photos.")
    corrected = {**corrected, **add_small_size(lab, store, make, log)}
    photos = lab.waiting(limit)
    if not photos:
        log("No photos are waiting.")
        return {"ready": 0, "failed": 0, "seconds": time.time() - started, **corrected}
    log(f"{len(photos)} photos to prepare, {chunk} at a time.")
    encoding_check(store, make, photos, log)
    ready = failed = 0
    watch = Watch()
    left = TimeLeft(len(photos))
    for start in range(0, len(photos), chunk):
        part = photos[start:start + chunk]

        def progress(stage, done, base=start, size=len(part)):
            try:
                lab.progress({"stage": stage, "done": base + done, "total": len(photos),
                              "chunk": [base + 1, base + size],
                              "seconds_left": round(left.at(stage, done, base, size)),
                              "per_photo": left.measured()})
            except Exception:
                pass                                 # progress is a courtesy; never stop work for it

        if len(photos) > chunk:
            log(f"\nPhotos {start + 1} to {start + len(part)} of {len(photos)}")
        result = prepare_chunk(lab, store, make, part, folder, log, progress, watch)
        ready, failed = ready + result["ready"], failed + result["failed"]
    seconds = time.time() - started
    log(f"\n{ready} photos ready, {failed} failed, in {seconds / 60:.1f} minutes "
        f"({seconds / max(ready, 1):.1f}s per photo).")
    try:                                             # new photos may belong with others: look for sets again
        found = lab.find_sets()
        log(f"Sets: {found['sets']} found automatically, holding {found['photos']} photos.")
    except Exception as error:
        log(f"Sets were not looked for ({type(error).__name__}: {error}).")
    return {"ready": ready, "failed": failed, "seconds": seconds, **corrected}


def correct_words(lab, store, make, log):
    """
    Captions that changed on photos already prepared. The picture has not changed, so its
    latents and features are left alone: only the words are read again, and they are
    stored beside the old ones under a new name. A dataset frozen earlier goes on reading
    the words it was frozen with; the next version picks up the new ones.

    A caption the owner asked to have written again is written first (with their hint, if
    they gave one). Nothing here marks a photo as failed: one that cannot be done is left
    as it is and tried again by the next run.
    """
    photos = lab.corrections()
    if not photos:
        return {"reworded": 0}
    began = time.time()
    log(f"{len(photos)} prepared photos have a caption to read again.")

    def progress(stage, done):
        try:
            lab.progress({"stage": stage, "done": done, "total": len(photos), "chunk": [1, len(photos)]})
        except Exception:
            pass

    skipped = set()
    look = [] if getattr(lab, "captioned", False) else [
        photo for photo in photos if photo.get("redo") or photo.get("check_age")]
    if look:
        log(f"Writing {sum(1 for photo in look if photo.get('redo'))} captions again...")
        captioner = make.captioner()
        for number, photo in enumerate(look):
            if number % 5 == 0:
                progress("describing again", number)
            try:
                image = open_photo(store.original(photo["key"]))
                if photo.get("redo"):
                    described = captioner(image, known=photo.get("known") or "", hint=photo.get("hint") or "")
                    photo["caption"] = described["caption"]
                    photo["rev"] = lab.caption(photo["id"], photo["caption"], described) or photo.get("rev", 0)
                explicit = any(word in photo["caption"].lower() for word in EXPLICIT_WORDS)
                if explicit and not photo.get("age_ok") and not captioner.all_adults(image):
                    skipped.add(photo["id"])
                    log(f"  {photo['name']}: held back for an age check")
                    lab.failed(photo["id"], HELD_BACK)
            except PreparationStopped:
                raise
            except Exception as error:
                skipped.add(photo["id"])
                log(f"  {photo['name']}: left for the next run ({type(error).__name__}: {error})")
        release(captioner)

    rest = [photo for photo in photos if photo["id"] not in skipped]
    done = 0
    if rest:
        encoder = make.text_encoder()
        for number, photo in enumerate(rest):
            if number % 20 == 0:
                progress("reading captions again", number)
            try:
                text = encoder(photo["caption"])
                name = text_name(photo.get("rev"))
                store.save(photo["id"], name, {
                    "format": FORMAT, "photo_id": photo["id"], "caption": photo["caption"], "text": text,
                    "text_encoder": encoder.repo, "text_layer": TEXT_LAYER})
                lab.words(photo["id"], {"rev": photo.get("rev", 0), "text": name, "text_tokens": int(text.shape[0])})
                done += 1
            except PreparationStopped:
                raise
            except Exception as error:
                log(f"  {photo['name']}: left for the next run ({type(error).__name__}: {error})")
        release(encoder)
    log(f"{done} captions read again in {(time.time() - began) / 60:.1f} minutes.")
    return {"reworded": done}


def add_small_size(lab, store, make, log):
    """
    Photos prepared before the eighth size existed are given it now. Nothing else of theirs is touched: the photo
    is opened, shrunk and encoded once more at that one size, which takes a fraction of the time of a full encode.
    One that cannot be done is left as it is and tried again by the next run.
    """
    try:
        photos = lab.sizes()
    except Exception as error:
        log(f"The photos owed the 512 px size could not be listed ({type(error).__name__}: {error}).")
        return {"sized": 0}
    if not photos:
        return {"sized": 0}
    began = time.time()
    log(f"{len(photos)} prepared photos are given the 512 px size.")
    codec, teacher = make.codec(), make.teacher()
    done = 0
    try:
        for number, photo in enumerate(photos):
            if number % 20 == 0:
                try:
                    lab.progress({"stage": "adding the 512 px size", "done": number, "total": len(photos), "chunk": [1, len(photos)]})
                except Exception:
                    pass
            try:
                image = scaled_frames(open_photo(store.original(photo.get("source_key") or photo["key"]))).get(SMALL_SCALE)
                if image is None:                    # too small to have one after all: said once, not asked again
                    lab.size(photo["id"], {"scale": SMALL_SCALE, "grid": None, "bytes": 0})
                    continue
                frame = to_tensor(image)
                latent, features = codec(frame), teacher(frame)
                size = store.save(photo["id"], f"s{SMALL_SCALE}", {
                    "format": FORMAT, "photo_id": photo["id"], "scale": SMALL_SCALE, "latent": latent, "dino": features,
                    "frame": [image.width, image.height], "codec": codec.repo, "teacher": teacher.repo})[1]
                lab.size(photo["id"], {"scale": SMALL_SCALE, "grid": [features.shape[0], features.shape[1]], "bytes": size})
                done += 1
            except PreparationStopped:
                raise
            except Exception as error:
                log(f"  {photo.get('name', photo['id'])}: left for the next run ({type(error).__name__}: {error})")
    finally:
        release(codec, teacher)
    log(f"{done} photos given the 512 px size in {(time.time() - began) / 60:.1f} minutes.")
    return {"sized": done}


def encoding_check(store, make, photos, log):
    """
    Before any captions are paid for, take one photo through the codec and DINOv2 at
    every size. Captioning is the long, costly part; if encoding is broken, this finds
    out in a minute or two instead of after it.
    """
    picture = None
    for photo in photos[:5]:
        try:
            picture = open_photo(store.original(photo["key"]))
            break
        except Exception:
            continue
    if picture is None:
        return                                       # nothing opened; the passes will report why
    began = time.time()
    codec, teacher = make.codec(), make.teacher()
    at = "starting"
    try:
        for scale, image in scaled_frames(picture).items():
            at = f"{image.width} x {image.height}"
            frame = to_tensor(image)
            latent, features = codec(frame), teacher(frame)
            expected = (image.height // 16, image.width // 16), (image.height // 32, image.width // 32)
            if (tuple(latent.shape[-2:]), tuple(features.shape[:2])) != expected:
                raise ValueError(f"unexpected shapes: latent {tuple(latent.shape)}, features {tuple(features.shape)}")
    except Exception as error:
        raise PreparationStopped(f"The encoding check failed on {photo['name']} at {at}, before any captions "
                                 f"were written. {type(error).__name__}: {error}") from error
    finally:
        release(codec, teacher)
    log(f"Encoding check passed on {photo['name']} at every size ({time.time() - began:.0f}s).")


def prepare_chunk(lab, store, make, photos, folder, log, progress, watch=None):
    """One chunk through the three passes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    failed = set()
    watch = watch or Watch()

    def give_up(photo, stage, error):
        failed.add(photo["id"])
        if isinstance(error, SourceChanged):
            log(f"  {photo['name']}: left queued for its updated caption and checks")
            return
        log(f"  {photo['name']}: failed while {stage} ({type(error).__name__}: {error})")
        try:
            lab.failed(photo["id"], f"{stage}: {error}")
        except Exception as report_error:
            log(f"  could not report the failure: {report_error}")
        watch.fail(stage, f"{type(error).__name__}: {error}")     # may stop the whole run

    # ---- fetch the originals once ----
    progress("fetching", 0)

    def fetch(photo):
        # Encoded from the photograph as it came where that was kept, not from the smaller copy made for
        # browsing and captioning: "full size" is then the photo's real size, up to 4K.
        (folder / f"{photo['id']}.bin").write_bytes(store.original(photo.get("source_key") or photo["key"]))

    # Several at once: a download is waiting, not work, and one at a time it kept the card idle.
    with ThreadPoolExecutor(max_workers=HANDS) as hands:
        fetched = [(photo, hands.submit(fetch, photo)) for photo in photos]
        for photo, fetching in fetched:
            try:
                fetching.result()
                watch.ok()
            except PreparationStopped:
                raise
            except Exception as error:
                give_up(photo, "downloading", error)
    todo = [photo for photo in photos if photo["id"] not in failed]

    def picture(photo):
        return open_photo((folder / f"{photo['id']}.bin").read_bytes())

    # ---- pass 1: captions (kept by the lab straight away, so they survive a restart) ----
    try:
        groups = lab.groups()
    except Exception as error:
        groups = []
        log(f"The list of groups could not be read ({error}); photos are left ungrouped.")
    # Only for a group the owner chose: a group the model guessed is not sure enough to state as fact.
    facts = {group["id"]: group.get("known") or "" for group in groups}
    for photo in todo:
        photo["known"] = facts.get(photo.get("group"), "")
    def owner_wrote(photo):
        """A caption the owner wrote that mentions nudity: it has not had the age check a described photo gets."""
        return bool(photo.get("check_age") and photo.get("caption")
                    and any(word in photo["caption"].lower() for word in EXPLICIT_WORDS))

    def to_write(photo):
        """No caption yet, or the owner has asked for this one to be written again."""
        return not photo.get("caption") or bool(photo.get("redo"))

    # When the captions were written on a card of their own, this machine loads no captioner at all.
    missing = [] if getattr(lab, "captioned", False) else [
        photo for photo in todo if to_write(photo) or (groups and not photo.get("group")) or owner_wrote(photo)]
    if missing:
        log(f"Pass 1 of 3: describing {len(missing)} photos...")
        captioner = make.captioner()
        for number, photo in enumerate(missing):
            if number % 5 == 0:
                progress("describing", number)
            try:
                image = picture(photo)
                if groups and not photo.get("group"):       # the owner's own choice is never changed
                    chosen = captioner.group(image, groups)
                    if chosen:
                        photo["group"] = chosen
                        lab.group(photo["id"], chosen)
                if not to_write(photo):
                    if owner_wrote(photo) and not captioner.all_adults(image):
                        failed.add(photo["id"])
                        log(f"  {photo['name']}: held back for an age check")
                        lab.failed(photo["id"], HELD_BACK)
                    continue
                described = captioner(image, known=photo["known"], hint=photo.get("hint") or "")
                photo["caption"] = described["caption"]
                photo["rev"] = lab.caption(photo["id"], photo["caption"], described) or photo.get("rev", 0)
                # A photo the owner has looked at and released is not asked about again.
                if not photo.get("age_ok") and any(word in photo["caption"].lower() for word in EXPLICIT_WORDS) \
                        and not captioner.all_adults(image):
                    failed.add(photo["id"])
                    log(f"  {photo['name']}: held back for an age check")
                    lab.failed(photo["id"], HELD_BACK)
                watch.ok()                           # a held-back photo is the check working, not a fault
            except PreparationStopped:
                raise
            except Exception as error:
                give_up(photo, "captioning", error)
        release(captioner)
    todo = [photo for photo in todo if photo["id"] not in failed]
    if not todo:                                    # nothing left: do not load the other models for no one
        for photo in photos:
            (folder / f"{photo['id']}.bin").unlink(missing_ok=True)
        return {"ready": 0, "failed": len(failed)}

    # ---- pass 2: text states ----
    log(f"Pass 2 of 3: reading {len(todo)} captions with the text encoder...")
    progress("reading captions", 0)
    encoder = make.text_encoder()
    text_repo = encoder.repo
    for photo in todo:
        try:
            torch.save(encoder(photo["caption"]), folder / f"{photo['id']}.text.pt")
            watch.ok()
        except PreparationStopped:
            raise
        except Exception as error:
            give_up(photo, "encoding the caption", error)
    release(encoder)
    todo = [photo for photo in todo if photo["id"] not in failed]

    # ---- pass 3: latents and features, then the finished file ----
    log(f"Pass 3 of 3: encoding {len(todo)} photos...")
    codec, teacher = make.codec(), make.teacher()
    totals = None
    ready = 0
    # The card is only needed for the codec and the teacher. Opening and shrinking a photo, and saving and uploading
    # what comes out, are done by other hands while it works: measured on 23 November, the card sat at 0 to 30% use
    # because each photo's opening and uploading was waited for, one at a time. The outcome is the same files.
    def opened(photo):
        frames = scaled_frames(picture(photo))
        return frames, {scale: to_tensor(image) for scale, image in frames.items()}, torch.load(folder / f"{photo['id']}.text.pt")

    def write(photo, text, frames, made, began):
        words = text_name(photo.get("rev"))
        size = store.save(photo["id"], words, {
            "format": FORMAT, "photo_id": photo["id"], "caption": photo["caption"], "text": text,
            "text_encoder": text_repo, "text_layer": TEXT_LAYER})[1]
        grids, whole = {}, None
        for scale, (latent, features) in made.items():
            image = frames[scale]
            size += store.save(photo["id"], f"s{scale}", {
                "format": FORMAT, "photo_id": photo["id"], "scale": scale,
                "latent": latent, "dino": features,
                "frame": [image.width, image.height],          # width, height in pixels
                "codec": codec.repo, "teacher": teacher.repo})[1]
            grids[str(scale)] = [features.shape[0], features.shape[1]]       # rows, columns of tokens
            whole = features                     # the smallest size comes last: the whole picture at a glance
        lab.done(photo["id"], {
            "caption_hash": hashlib.sha256(photo["caption"].encode()).hexdigest(),
            "format": FORMAT, "folder": store.folder(photo["id"]), "bytes": size,
            "frame": [frames[1].width, frames[1].height], "scales": grids,
            "text": words, "text_tokens": int(text.shape[0]),
            "seconds": round(time.time() - began, 2), "descriptor": describe(whole)})

    def settle(writes, wait=False):
        """Take in the writes that have finished (all of them when `wait`): a failed one is that photo's failure."""
        nonlocal ready, totals
        for entry in list(writes):
            photo, writing, native = entry
            if not wait and not writing.done():
                continue
            writes.remove(entry)
            try:
                writing.result()
            except Exception as error:
                give_up(photo, "encoding (saving)", error)
                continue
            watch.ok()
            ready += 1
            # Running sums per latent channel, for the mean and spread the trainer normalises by.
            values = native.float().flatten(1).double()
            part = {"count": values.shape[1], "sum": values.sum(1), "squares": (values ** 2).sum(1)}
            totals = part if totals is None else {name: totals[name] + part[name] for name in part}
            (folder / f"{photo['id']}.bin").unlink(missing_ok=True)     # free disk as we go

    with ThreadPoolExecutor(max_workers=HANDS) as openers, ThreadPoolExecutor(max_workers=HANDS) as writers:
        ahead, writes = {}, []
        try:
            for index, photo in enumerate(todo, 1):
                began = time.time()
                if index % 5 == 1:
                    progress("encoding", index - 1)
                for coming in todo[index - 1:index - 1 + AHEAD]:        # a few photos opened before the card wants them
                    if coming["id"] not in ahead:
                        ahead[coming["id"]] = openers.submit(opened, coming)
                at = "opening the photo"
                try:
                    frames, tensors, text = ahead.pop(photo["id"]).result()
                    made = {}
                    for scale, image in frames.items():
                        at = f"{image.width} x {image.height}"
                        made[scale] = (codec(tensors[scale]), teacher(tensors[scale]))
                except Exception as error:
                    give_up(photo, f"encoding ({at})", error)
                    continue
                while len(writes) >= HANDS * 2:                         # uploads behind: wait, do not pile them up
                    settle(writes)
                    if len(writes) >= HANDS * 2:
                        time.sleep(0.02)
                writes.append((photo, writers.submit(write, photo, text, frames, made, began), made[1][0]))
                settle(writes)
                if index % 10 == 0 or index == len(todo):
                    log(f"  {index} of {len(todo)} done ({time.time() - began:.1f}s for the last one)")
            settle(writes, wait=True)
        finally:
            for opening in ahead.values():
                opening.cancel()
    release(codec, teacher)
    for photo in photos:
        for leftover in (folder / f"{photo['id']}.bin", folder / f"{photo['id']}.text.pt"):
            leftover.unlink(missing_ok=True)

    if totals is not None:
        lab.statistics({"count": int(totals["count"]), "sum": totals["sum"].tolist(),
                        "squares": totals["squares"].tolist()})
    return {"ready": ready, "failed": len(failed)}


KEEP_LOADED_GB = 40              # a card with this much memory keeps the text encoder, codec and teacher loaded together


class RealModels:
    """
    The models, loaded when first asked for. On a card with room (every card the studio rents for this), the text
    encoder, the codec and the teacher stay loaded from one hundred photos to the next: together they were seen to
    need under 25 GB, and loading them afresh for every hundred was most of a minute and a half each time.
    """

    def __init__(self, device, keep=None):
        self.device, self.kept = device, {}
        if keep is None:
            keep = (device.type == "cuda" and torch.cuda.is_available()
                    and torch.cuda.get_device_properties(device).total_memory >= KEEP_LOADED_GB * 1024 ** 3)
        self.keep = keep

    def once(self, name, load):
        if not self.keep:
            return load()
        if name not in self.kept:
            self.kept[name] = load()
        return self.kept[name]

    def captioner(self):
        return Captioner(self.device)                # the largest of them, and only on a card with no captions step

    def text_encoder(self):
        def load():
            encoder = TextEncoder(self.device)
            if encoder.width != 2560:
                raise SystemExit(f"{TEXT_MODEL} has width {encoder.width}; ScotGen expects 2560.")
            return encoder
        return self.once("text", load)

    def codec(self):
        return self.once("codec", lambda: Codec(self.device))

    def teacher(self):
        return self.once("teacher", lambda: Teacher(self.device))


# ============================================================
# SELF-TEST (stand-ins for the lab, storage and all four models)
# ============================================================

def self_test():
    import tempfile
    from PIL import Image

    def photo_bytes(width, height, colour):
        out = io.BytesIO()
        Image.new("RGB", (width, height), colour).save(out, "JPEG")
        return out.getvalue()

    class FakeLab:
        def __init__(self):
            self.photos = [
                {"id": 1, "name": "wide.jpg", "key": "o/1", "caption": None},
                {"id": 2, "name": "tall.jpg", "key": "o/2", "caption": "Already captioned."},
                {"id": 3, "name": "broken.jpg", "key": "o/3", "caption": None},
                {"id": 4, "name": "missing.jpg", "key": "o/4", "caption": None},
                {"id": 5, "name": "huge.jpg", "key": "o/5", "caption": None, "group": "pets"},    # the owner's choice
                {"id": 6, "name": "doubtful.jpg", "key": "o/6", "caption": None},
                {"id": 7, "name": "adult.jpg", "key": "o/7", "caption": None},
            ]
            self.captions, self.finished, self.failures, self.totals = {}, {}, {}, None
            self.grouped, self.steps = {}, []
            self.details, self.revisions, self.reword, self.reworded = {}, {}, [], {}

        def waiting(self, limit):
            return [dict(photo) for photo in self.photos[:limit]]

        def caption(self, photo_id, caption, details=None):
            self.captions[photo_id] = caption
            self.details[photo_id] = details
            return self.revisions.get(photo_id, 0)

        def sizes(self, limit=100000):
            return list(getattr(self, "owed_sizes", []))

        def size(self, photo_id, details):
            self.sized = {**getattr(self, "sized", {}), photo_id: details}

        def corrections(self, limit=5000):
            return [dict(photo) for photo in self.reword]

        def words(self, photo_id, details):
            self.reworded[photo_id] = details

        def groups(self):
            return [{"id": "lifestyle", "name": "Everyday lifestyle", "known": "Guessed groups say nothing"},
                    {"id": "adult", "name": "Adult"},
                    {"id": "pets", "name": "Pets", "known": "Taken in Glasgow, Scotland"}]

        def group(self, photo_id, group):
            self.grouped[photo_id] = group

        def done(self, photo_id, details):
            self.finished[photo_id] = details

        def failed(self, photo_id, error):
            self.failures[photo_id] = error

        def progress(self, state):
            self.steps.append(state)

        def statistics(self, totals):
            self.totals = totals

    class FakeStore:
        originals = {"o/1": photo_bytes(700, 500, (200, 30, 30)), "o/2": photo_bytes(330, 650, (30, 200, 30)),
                     "o/3": b"not a picture", "o/5": photo_bytes(6000, 4100, (30, 30, 200)),
                     "o/6": photo_bytes(512, 512, (9, 9, 9)), "o/7": photo_bytes(512, 640, (9, 9, 9))}
        saved = {}

        def original(self, key):
            return self.originals[key]

        def folder(self, photo_id):
            return f"prepared/{photo_id}/"

        def save(self, photo_id, name, payload):
            self.saved.setdefault(photo_id, {})[name] = payload
            return f"prepared/{photo_id}/{name}.pt", 100

    loaded, checked = [], []

    class Models:
        def captioner(self):
            loaded.append("captioner")

            class Describe:
                def __call__(self, picture, known="", hint=""):
                    if picture.width == 512:
                        caption = "A full-body shot of a nude figure."
                    else:
                        caption = (f"A {picture.width} by {picture.height} photo." + (f" {known}." if known else "")
                                   + (f" {hint}." if hint else ""))
                    return {"caption": caption, "facts": None, "doubt": 40, "notes": ["Short"], "by": "stand-in"}

                def group(self, picture, groups):
                    # Answers as the real model might, in numbers, words or nonsense, to exercise the reading.
                    answer = ("2" if picture.width == 512 else "I think Everyday lifestyle." if picture.width == 700
                              else "banana")
                    return read_group(answer, groups)

                def all_adults(self, picture):
                    checked.append(picture.size)
                    return picture.height != 512           # the 512 x 512 photo is the doubtful one
            return Describe()

        def text_encoder(self):
            loaded.append("text")

            class Encoder:
                repo = "stand-in-text"

                def __call__(self, caption):
                    return torch.ones(len(caption.split()), 2560).half()
            return Encoder()

        def codec(self):
            loaded.append("codec")

            class Tiny:
                repo = "stand-in-codec"

                def __call__(self, frame):
                    pooled = torch.nn.functional.avg_pool2d(frame, 16)[0]       # [3, h, w]
                    return pooled.repeat(22, 1, 1)[:64].half()
            return Tiny()

        def teacher(self):
            loaded.append("teacher")

            class Tiny:
                repo = "stand-in-teacher"

                def __call__(self, frame):
                    return torch.zeros(frame.shape[-2] // 32, frame.shape[-1] // 32, 1024).half()
            return Tiny()

    lab, store = FakeLab(), FakeStore()
    with tempfile.TemporaryDirectory() as folder:
        result = prepare(lab, store, Models(), folder=folder)
        assert not list(Path(folder).iterdir()), "working files were left behind"

    assert (result["ready"], result["failed"]) == (4, 3), result
    # Only captions that mention nudity get the adult check; a "no" holds the photo back
    # with its caption kept, and it is never encoded or stored.
    assert checked == [(512, 512), (512, 640)], checked
    assert lab.failures[6] == HELD_BACK and "nude" in lab.captions[6] and 6 not in store.saved
    assert 7 in store.saved and store.saved[7]["s1"]["frame"] == [512, 640]
    assert loaded == ["codec", "teacher", "captioner", "text", "codec", "teacher"], loaded     # the check first
    # Photos with no group are sorted into one: by number, or by name when the model answers in
    # words. An unreadable answer leaves the photo ungrouped (photo 2, which already had its
    # caption and was still asked), and the owner's own choice is never replaced (photo 5).
    assert lab.grouped == {1: "lifestyle", 6: "adult", 7: "adult"}, lab.grouped
    assert "Adult (nudity" in group_question(lab.groups()) and "3. Pets\n" in group_question(lab.groups())
    # Frames are whole tokens, never enlarged, and capped at 4K. Each photo is also
    # stored at half and quarter size, down to a short side of 256 px.
    wide, tall, huge = store.saved[1], store.saved[2], store.saved[5]
    assert wide["s1"]["frame"] == [672, 480] and tuple(wide["s1"]["latent"].shape) == (64, 30, 42)
    assert tuple(wide["s1"]["dino"].shape) == (15, 21, 1024) and wide["s1"]["latent"].dtype == torch.float16
    assert sorted(wide) == ["s1", "text"]                               # 336 x 240 would be too small
    assert tall["s1"]["frame"] == [320, 640] and tuple(tall["s1"]["latent"].shape) == (64, 40, 20)
    assert huge["s1"]["frame"] == [4096, 2784] and tuple(huge["s1"]["dino"].shape) == (87, 128, 1024)
    assert huge["s2"]["frame"] == [2048, 1376] and tuple(huge["s2"]["latent"].shape) == (64, 86, 128)
    assert huge["s4"]["frame"] == [1024, 672] and tuple(huge["s4"]["dino"].shape) == (21, 32, 1024)
    assert sorted(store.saved[7]) == ["s1", "s2", "text"] and store.saved[7]["s2"]["frame"] == [256, 320]
    # An existing caption is kept; new ones are reported as soon as they are written.
    assert tall["text"]["caption"] == "Already captioned." and 2 not in lab.captions
    # What the owner says of a group reaches the caption, but only where the owner chose the group:
    # photo 1 was put in "lifestyle" by the model, so that group's fact is not stated.
    assert lab.captions[5].endswith("photo. Taken in Glasgow, Scotland.") and lab.grouped.get(1) == "lifestyle"
    assert lab.captions[1] == "A 700 by 500 photo." and tuple(wide["text"]["text"].shape) == (5, 2560)
    assert wide["s1"]["codec"] == "stand-in-codec" and wide["text"]["text_encoder"] == "stand-in-text"
    assert lab.finished[1] == {"caption_hash": hashlib.sha256(lab.captions[1].encode()).hexdigest(),
                               "format": 2, "folder": "prepared/1/", "bytes": 200, "frame": [672, 480],
                               "scales": {"1": [15, 21]}, "text": "text", "text_tokens": 5,
                               "seconds": lab.finished[1]["seconds"], "descriptor": lab.finished[1]["descriptor"]}
    assert lab.finished[5]["scales"] == {"1": [87, 128], "2": [43, 64], "4": [21, 32], "8": [10, 16]}
    # One bad file and one missing file fail on their own without stopping the rest.
    assert "captioning" in lab.failures[3] and "downloading" in lab.failures[4]
    # Channel statistics cover every finished latent.
    pixels = 30 * 42 + 40 * 20 + 256 * 174 + 40 * 32
    assert lab.totals["count"] == pixels and len(lab.totals["sum"]) == 64
    red = ((200 / 127.5 - 1) * 30 * 42 + (30 / 127.5 - 1) * (40 * 20 + 256 * 174)
           + (9 / 127.5 - 1) * 40 * 32)
    assert abs(lab.totals["sum"][0] - red) / abs(red) < 0.02, (lab.totals["sum"][0], red)
    stages = [step["stage"] for step in lab.steps]
    assert stages[0] == "fetching" and {"describing", "reading captions", "encoding"} <= set(stages)
    assert lab.steps[-1]["total"] == 7 and lab.steps[-1]["chunk"] == [1, 7]
    assert all(step["seconds_left"] >= 0 for step in lab.steps)
    # Each finished photo is described for set finding: 256 half-precision numbers, the same every time.
    import base64
    described = base64.b64decode(lab.finished[1]["descriptor"])
    assert len(described) == DESCRIPTION_SIZE * 2 and describe(torch.ones(3, 4, 1024)) == describe(torch.ones(6, 2, 1024))
    assert describe(torch.ones(3, 4, 1024)) != describe(torch.arange(1024.0).repeat(3, 4, 1))

    # The lab restarting (502 for a moment) is waited out; a real refusal is not retried.
    import urllib.error
    answers = [urllib.error.HTTPError("u", 502, "Bad Gateway", None, None), urllib.error.URLError("refused"), "ok"]
    waited = []

    def flaky():
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert patiently(flaky, sleep=waited.append) == "ok" and waited == [5, 15]
    refusals = [0]

    def refused():
        refusals[0] += 1
        raise urllib.error.HTTPError("u", 422, "No such group", None, None)

    try:
        patiently(refused, sleep=waited.append)
        raise AssertionError("a refusal must be raised")
    except urllib.error.HTTPError:
        assert refusals[0] == 1

    # Time left: guesses to begin with, then each pass's own measured pace.
    tick = [0.0]
    left = TimeLeft(300, clock=lambda: tick[0])
    assert left.at("fetching", 0, 0, 100) == 300 * 22.0 + 2 * 90 and left.measured() is None
    left.at("describing", 0, 0, 100)
    tick[0] = 40.0
    assert left.at("describing", 10, 0, 100) == 90 * 4.0 + 100 * 13.6 + 200 * 17.6 + 180     # 4 s a photo
    left.at("encoding", 0, 0, 100)
    tick[0] = 140.0
    assert left.at("encoding", 10, 0, 100) == 90 * 10.0 + 200 * 14.0 + 180 and left.measured() == 14.0
    assert left.at("encoding", 95, 200, 100) == 5 * 10.0                                       # last chunk

    # The same photos three at a time: the same outcome, each chunk finished before the next
    # starts, and progress counted across the whole run.
    lab, store.saved = FakeLab(), {}
    loaded.clear()
    checked.clear()
    with tempfile.TemporaryDirectory() as folder:
        result = prepare(lab, store, Models(), folder=folder, chunk=3, log=lambda *_: None)
    assert (result["ready"], result["failed"]) == (4, 3), result
    assert loaded == ["codec", "teacher"] + ["captioner", "text", "codec", "teacher"] * 3, loaded
    assert sorted(store.saved) == [1, 2, 5, 7] and sorted(lab.failures) == [3, 4, 6]
    assert [step["chunk"] for step in lab.steps if step["stage"] == "fetching"] == [[1, 3], [4, 6], [7, 7]]
    assert max(step["done"] for step in lab.steps) <= 7 and lab.steps[-1]["done"] == 6
    # When failure is the pattern, the run stops itself early instead of working through everything.
    class Broken(FakeLab):
        def __init__(self):
            super().__init__()
            self.photos = [{"id": 100 + i, "name": f"gone-{i}.jpg", "key": f"missing/{i}", "caption": None}
                           for i in range(40)]
    lab = Broken()
    try:
        with tempfile.TemporaryDirectory() as folder:
            prepare(lab, store, Models(), folder=folder, log=lambda *_: None)
        raise AssertionError("a run where every photo fails should have stopped itself")
    except PreparationStopped as stopped:
        assert "8 photos in a row failed while downloading" in str(stopped), stopped
        assert len(lab.failures) == 8, len(lab.failures)          # it did not grind through all 40
    # A released photo is not asked about again; and if encoding is broken, the run stops at the
    # check, before a single caption is written.
    lab = FakeLab()
    lab.photos = [{"id": 6, "name": "doubtful.jpg", "key": "o/6", "caption": None, "age_ok": True}]
    checked.clear()
    with tempfile.TemporaryDirectory() as folder:
        result = prepare(lab, store, Models(), folder=folder, log=lambda *_: None)
    assert result["ready"] == 1 and checked == [] and lab.failures == {}

    class BrokenCodec(Models):
        def codec(self):
            def fail(frame):
                raise RuntimeError("cuDNN error: CUDNN_STATUS_NOT_SUPPORTED")
            fail.repo = "broken"
            return fail
    lab = FakeLab()
    try:
        with tempfile.TemporaryDirectory() as folder:
            prepare(lab, store, BrokenCodec(), folder=folder, log=lambda *_: None)
        raise AssertionError("a broken codec should stop the run at the check")
    except PreparationStopped as stopped:
        assert "encoding check failed on wide.jpg at 672 x 480" in str(stopped) and "CUDNN" in str(stopped)
        assert lab.captions == {} and lab.failures == {}

    # Tiling: a frame inside one tile goes through whole; a failure at one tile size falls to
    # the next; the pieces add up to the same latent as encoding in one go.
    calls = []

    def encode(x):
        calls.append(tuple(x.shape[-2:]))
        if max(x.shape[-2:]) > 96:
            raise RuntimeError("too big for this stand-in")
        return torch.nn.functional.avg_pool2d(x, 16)
    small, large = torch.rand(1, 3, 64, 96), torch.rand(1, 3, 160, 240)
    assert torch.equal(encode_in_tiles(encode, small, (128, 96)), torch.nn.functional.avg_pool2d(small, 16))
    assert calls == [(64, 96)]
    calls.clear()
    pieces = encode_in_tiles(encode, large, (128, 96, 64))
    assert calls[0] == (128, 128) and all(max(size) <= 96 for size in calls[1:]) and len(calls) > 2
    assert (pieces - torch.nn.functional.avg_pool2d(large, 16)).abs().max() < 1e-5
    try:
        encode_in_tiles(lambda x: (_ for _ in ()).throw(RuntimeError("always")), large, (128, 96))
        raise AssertionError("should have raised")
    except RuntimeError as error:
        assert str(error) == "always"

    # The real storage class against a client that behaves like the real one: it closes the
    # file it is handed once the upload is done.
    class ClosingClient:
        def __init__(self):
            self.sent = {}

        def upload_fileobj(self, fileobj, bucket, key):
            self.sent[(bucket, key)] = fileobj.read()
            fileobj.close()

    os.environ.update(R2_BUCKET_DATA="data-bucket", R2_BUCKET_MEDIA="media-bucket")
    client = ClosingClient()
    real = Store(client)
    key, size = real.save(12, "s2", {"latent": torch.zeros(64, 4, 4).half()})
    assert key == "scotgen/data/prepared/v2/0000012/s2.pt" and size == len(client.sent[("data-bucket", key)]) > 0
    assert torch.load(io.BytesIO(client.sent[("data-bucket", key)]))["latent"].shape == (64, 4, 4)

    # ---- captions: the facts first, a caption that agrees with them, and its own check ----
    asked = []

    def scripted(answers):
        answers = list(answers)

        def ask(question, tokens):
            asked.append(question)
            return answers.pop(0)
        return ask

    good = ("A wide shot at eye level of a crashed silver car on a rural road. No people are visible. "
            + "The front is crushed, the windscreen is broken and both airbags are deployed. " * 6)
    facts = ('Sure: {"people": 0, "sexes": [], "nudity": "none", "sexual_act": false, '
             '"main_subject": "a crashed silver car", "setting": "rural road", "notable": ["deployed airbags"]}')
    made = write_caption(scripted([facts, good, '{"wrong": [], "missing": []}']))
    assert made == {"caption": good, "facts": made["facts"], "doubt": 0, "notes": [], "tries": 1, "checked": "passed"}, made
    assert made["facts"]["people"] == 0 and made["facts"]["notable"] == ["deployed airbags"]
    assert '"people": 0' in asked[1] and "must agree" in asked[1] and good in asked[2].replace("'", '"')
    # A doubtful caption is written again by itself, told what was wrong; the owner's hint reaches
    # both the facts and the caption.
    asked.clear()
    bad = good.replace("No people are visible", "Two drivers are likely standing beside it")
    made = write_caption(scripted([facts, bad, '{"wrong": ["two drivers"], "missing": []}', good,
                                   '{"wrong": [], "missing": []}']), hint='The car is "empty"')
    assert made["caption"] == good and made["notes"] == [] and made["tries"] == 2, made
    assert "it says two drivers, which is wrong" in asked[3] and "Hedges:" not in asked[3]
    assert "The car is 'empty'" in asked[0] and "The car is 'empty'" in asked[1]
    # Wording alone is not a factual fault; clear appearance/visibility qualifications need no rewrite.
    clean = '{"wrong": [], "missing": []}'
    hedged = good.replace("The front is crushed", "The front seems crushed", 1)
    made = write_caption(scripted([facts, hedged, clean]))
    assert made["caption"] == hedged and made["tries"] == 1 and doubts(hedged, made["facts"])[0] == 0
    assert "NO HEDGING, EVER" not in asked[-2] and "Natural qualifications are allowed" in asked[-2]
    # After two more tries it stops, keeps the least doubted attempt, and says so for the owner.
    made = write_caption(scripted([facts, bad, clean, bad, clean, hedged, clean]))
    assert made["tries"] == 3 and made["caption"] == hedged, made
    assert made["notes"] == [] and made["doubt"] == 0
    # Real contradictions still count, regardless of how confidently or tentatively they are phrased.
    score, notes = doubts(bad, made["facts"], {"wrong": ["two drivers"], "missing": []}, 2)
    assert score == 75 and "no people were counted" in notes[0] and all(not note.startswith("Hedges:") for note in notes), notes
    assert "says this is wrong: two drivers" in notes[-2] and notes[-1] == "Still doubted after 2 tries"
    # A nude close-up described as a clothed man of the wrong sex is caught by the facts alone.
    nude = tidy_facts({"people": 1, "sexes": ["woman"], "nudity": "full", "main_subject": "a vulva in close-up",
                       "notable": ["pubic hair"]})
    score, notes = doubts("A close-up of a man wearing pajamas on a bed. " * 12, nude)
    assert score == 100 and "only women were counted" in notes[0] and "does not say so" in notes[1], notes
    assert any("main subject" in note for note in notes) and notes[-1] == "Leaves out: pubic hair"
    # Unreadable facts are a doubt of their own, and "manuscript" is not a body part.
    made = write_caption(scripted(["I cannot say.", "No.", "A close-up of a manuscript on a desk. " * 12, clean]))
    assert made["facts"] is None and made["notes"] == ["The facts could not be counted first"], made
    assert made["tries"] == 1 and asked[-3].endswith("nothing else.")
    # Her own check finding a fault of fact is enough, by itself, for the caption to be written again: six boats
    # where two are visible. (It used to score 15, under the line of 30, so she found the mistake and kept it.)
    boats, two = good + "Six boats are moored beyond it.", good + "Two boats are moored beyond it."
    made = write_caption(scripted([facts, boats, '{"wrong": ["six boats: only two are visible"], "missing": []}', two, clean]))
    assert made["caption"] == two and made["tries"] == 2 and made["doubt"] == 0 and made["checked"] == "passed", made
    assert "it says six boats: only two are visible, which is wrong" in asked[-2]
    assert doubts(boats, made["facts"], {"wrong": ["six boats"], "missing": []})[0] >= DOUBTFUL
    # Something left out is a smaller matter: noted, not written again for.
    made = write_caption(scripted([facts, good, '{"wrong": [], "missing": ["a road sign"]}']))
    assert made["tries"] == 1 and made["doubt"] == 15 and made["checked"] == "faults" and "left out: a road sign" in made["notes"][0]
    # A check that cannot be read is asked for once more; if it still cannot, the caption is said to be UNCHECKED.
    # (It used to come back as a caption with no doubts and no notes: a failed check looked like a clean one.)
    made = write_caption(scripted([facts, good, "Looks fine to me!", clean]))
    assert made["checked"] == "passed" and made["doubt"] == 0 and asked[-1].endswith('{"wrong": [], "missing": []}')
    made = write_caption(scripted([facts, good, "Looks fine to me!", "Still fine."]))
    assert made["checked"] == "unavailable" and made["doubt"] == 20 and "has not been checked" in made["notes"][0], made
    made = write_caption(scripted([facts, good, '{"wrong": "nothing"}', '{"verdict": "ok"}']))
    assert made["checked"] == "unavailable"
    # The checker is told what the writer was told: a fact the owner states, and the house rules.
    write_caption(scripted([facts, good, clean]), known="Taken at Loch Ness", house="Name the season first.")
    heard = []
    write_caption(lambda question, tokens: (heard.append(question), [facts, good, clean][len(heard) - 1])[1], checker="- A kilt is not a skirt.")
    assert "A kilt is not a skirt." in heard[2] and "A kilt is not a skirt." not in heard[1]     # the check hears it, the writer does not
    assert "Taken at Loch Ness" in asked[-1] and "Name the season first." in asked[-1] and "Do not list as wrong" in asked[-1]
    # A caption cut off for want of room is not kept as if it were whole: it is written again, shorter.
    from scotgen.engine import Answer
    made = write_caption(scripted([facts, Answer(good[:200], "length"), clean, good, clean]))
    assert made["caption"] == good and made["tries"] == 2 and "stopped before it was finished" in asked[-2]
    made = write_caption(scripted([Answer(good[:200], "length")] * 3), way="quick")
    assert made["doubt"] >= DOUBTFUL and "cut off" in made["notes"][-1] and made["checked"] == "not asked for"
    assert made["tries"] == 3
    # Quick mode does not buy another caption simply because an appearance/visibility word occurs.
    natural = good + " Distant hills appear blue through haze; part of the verge is unclear in the shadow."
    made = write_caption(scripted([natural]), way="quick",
                         hint="The loch is frozen", house="Keep it literal.")
    assert made["caption"] == natural and made["tries"] == 1 and made["doubt"] < DOUBTFUL
    assert "The loch is frozen" in asked[-1] and "Keep it literal." in asked[-1]
    # Truncation still gets a bounded correction; unsupported guesses are never made confident by word removal.
    made = write_caption(scripted([Answer(good[:200], "length"), good]), way="quick")
    assert made["caption"] == good and made["tries"] == 2 and "Omit unsupported guesses" in asked[-1]
    invented = good + " The driver is probably a doctor waiting for a patient."
    made = write_caption(scripted([facts, invented, '{"wrong": ["the photograph does not establish the driver occupation or intent"], "missing": []}', good, clean]))
    assert made["caption"] == good and made["tries"] == 2
    made = write_caption(scripted([good]), way="quick")
    assert made["tries"] == 1 and made["checked"] == "not asked for"
    assert doubts("A man. " * 40, tidy_facts({"people": 1, "sexes": ["man"]}))[0] == 0
    assert text_name(0) == text_name(None) == "text" and text_name(3) == "text.r3"

    # A caption changed on a prepared photo: only its words are read again, under a new name,
    # and nothing is encoded. One to be written again is written with the owner's hint.
    lab, store.saved = FakeLab(), {}
    lab.photos = []
    lab.reword = [{"id": 2, "name": "tall.jpg", "key": "o/2", "caption": "The owner's own words.", "rev": 2},
                  {"id": 1, "name": "wide.jpg", "key": "o/1", "caption": "Old.", "rev": 1, "redo": True,
                   "hint": "It is a loch"},
                  {"id": 6, "name": "doubtful.jpg", "key": "o/6", "caption": "A nude figure.", "rev": 1,
                   "check_age": True},
                  {"id": 4, "name": "missing.jpg", "key": "o/4", "caption": "Old.", "rev": 1, "redo": True}]
    lab.revisions = {1: 2}
    loaded.clear()
    with tempfile.TemporaryDirectory() as folder:
        result = prepare(lab, store, Models(), folder=folder, log=lambda *_: None)
    assert result["reworded"] == 2 and result["ready"] == 0 and loaded == ["captioner", "text"], (result, loaded)
    assert sorted(store.saved[2]) == ["text.r2"] and store.saved[2]["text.r2"]["caption"] == "The owner's own words."
    assert lab.captions == {1: "A 700 by 500 photo. It is a loch."} and lab.details[1]["by"] == "stand-in"
    assert lab.reworded == {2: {"rev": 2, "text": "text.r2", "text_tokens": 4},
                            1: {"rev": 2, "text": "text.r2", "text_tokens": 9}}, lab.reworded
    assert lab.failures == {6: HELD_BACK}                 # an owner's explicit caption still gets the age check

    # A scattering of bad photos among good ones does not stop anything.
    steady = Watch()
    for number in range(200):
        steady.fail("captioning", "x") if number % 4 == 0 else steady.ok()
    assert (steady.good, steady.bad) == (150, 50)
    class ChangedLab(Lab):
        def call(self, method, path, body=None):
            raise urllib.error.HTTPError("https://example.invalid", 409, "caption changed", {}, None)
    try:
        ChangedLab().done(1, {})
        raise AssertionError("A changed source must not be reported as encoded")
    except SourceChanged:
        pass
    print("\nPREPARATION SELF-TEST PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=500, help="most photos to prepare in this run")
    parser.add_argument("--folder", default="/workspace/prep", help="working folder on this machine")
    parser.add_argument("--share", default=None, help='one of several cards: "2/3" is the second of three')
    parser.add_argument("--captioned", action="store_true",
                        help="captions were written on a card of their own: take only photos whose words are settled")
    parser.add_argument("--self-test", action="store_true", help="check the plumbing with stand-ins")
    args = parser.parse_args()
    if args.self_test:
        return self_test()

    lab, store = Lab(share=args.share), Store()
    lab.captioned = args.captioned
    if not lab.url or not lab.token:
        raise SystemExit("LAB_API_URL and LAB_API_TOKEN must be set.")
    if store.client is None or not store.media or not store.data:
        raise SystemExit("R2 is not configured on this machine (keys and both bucket names).")
    if not torch.cuda.is_available():
        raise SystemExit("Preparation needs a GPU.")
    print(f"Card: {torch.cuda.get_device_name(0)}")
    try:
        result = prepare(lab, store, RealModels(torch.device("cuda")), args.limit, args.folder)
    except PreparationStopped as stopped:
        # One clear line the lab can show. Photos already finished are kept; the rest wait.
        print(f"\nSTOPPED: {stopped}", flush=True)
        sys.exit(2)
    if result["ready"] == 0 and result["failed"] > 0 and not result.get("reworded"):
        sys.exit(1)


if __name__ == "__main__":
    main()
