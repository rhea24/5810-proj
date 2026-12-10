"""Class vocabulary of the expressive-marking detector."""
from typing import List, Sequence, Tuple

DYNAMIC_WORDS = ["p", "pp", "ppp", "pppp", "mp", "mf", "f", "ff", "fff", "ffff", "sfz", "sf", "fz", "fp", "sfp", "rf", "rfz", "sffz", "pf"]

CLASS_NAMES = [
    *[f"dyn_{w}" for w in DYNAMIC_WORDS], "dyn_other",
    "crescendoHairpin", "diminuendoHairpin",
    "accent", "staccato", "tenuto", "marcato", "staccatissimo",
    "fermata", "trill", "turn", "turnInverted", "mordent", "arpeggiato", "tremolo",
    "repeatDot", "segno", "coda", "tuplet3", "tuplet6", "tupletN", "tupletBracket", "ottavaBracket", "caesura",
    "slur", "tie",
    "pedalDown", "pedalUp", "upBow", "downBow",
]
CLASS_INDEX = {n: i for i, n in enumerate(CLASS_NAMES)}

LETTER_OF = {"dynamicP": "p", "dynamicM": "m", "dynamicF": "f", "dynamicS": "s", "dynamicZ": "z", "dynamicR": "r"}

DS2_TO_CLASS = {
    "dynamicCrescendoHairpin": "crescendoHairpin", "dynamicDiminuendoHairpin": "diminuendoHairpin",
    "articAccentAbove": "accent", "articAccentBelow": "accent",
    "articStaccatoAbove": "staccato", "articStaccatoBelow": "staccato",
    "articTenutoAbove": "tenuto", "articTenutoBelow": "tenuto",
    "articMarcatoAbove": "marcato", "articMarcatoBelow": "marcato",
    "articStaccatissimoAbove": "staccatissimo", "articStaccatissimoBelow": "staccatissimo",
    "fermataAbove": "fermata", "fermataBelow": "fermata",
    "ornamentTrill": "trill", "ornamentTurn": "turn", "ornamentTurnInverted": "turnInverted", "ornamentMordent": "mordent",
    "arpeggiato": "arpeggiato",
    "tremolo1": "tremolo", "tremolo2": "tremolo", "tremolo3": "tremolo", "tremolo4": "tremolo", "tremolo5": "tremolo",
    "repeatDot": "repeatDot", "segno": "segno", "coda": "coda",
    "tuplet3": "tuplet3", "tuplet6": "tuplet6",
    "tuplet1": "tupletN", "tuplet2": "tupletN", "tuplet4": "tupletN", "tuplet5": "tupletN", "tuplet7": "tupletN",
    "tuplet8": "tupletN", "tuplet9": "tupletN",
    "tupletBracket": "tupletBracket", "ottavaBracket": "ottavaBracket", "caesura": "caesura",
    "slur": "slur", "tie": "tie",
    "keyboardPedalPed": "pedalDown", "keyboardPedalUp": "pedalUp",
    "stringsUpBow": "upBow", "stringsDownBow": "downBow",
}


def dynamic_class(word: str) -> str:
    return f"dyn_{word}" if word in DYNAMIC_WORDS else "dyn_other"


def merge_dynamic_letters(letters: Sequence[Tuple[str, Sequence[float]]]) -> List[Tuple[str, List[float]]]:
    """Adjacent letters (letter, [x1, y1, x2, y2]) on one baseline form a word: (class_name, box)."""
    items = sorted(((l, list(b)) for l, b in letters), key=lambda t: (t[1][0], t[1][1]))
    used = [False] * len(items)
    words = []
    for i, (l, b) in enumerate(items):
        if used[i]:
            continue
        used[i] = True
        word, box = l, list(b)
        changed = True
        while changed:
            changed = False
            for j, (l2, b2) in enumerate(items):
                if used[j]:
                    continue
                h = max(box[3] - box[1], b2[3] - b2[1], 1.0)
                gap = b2[0] - box[2]
                vo = min(box[3], b2[3]) - max(box[1], b2[1])
                if -0.3 * h < gap < 0.9 * h and vo > 0.3 * h:
                    used[j] = True
                    word += l2
                    box = [min(box[0], b2[0]), min(box[1], b2[1]), max(box[2], b2[2]), max(box[3], b2[3])]
                    changed = True
        words.append((dynamic_class(word), box))
    return words
