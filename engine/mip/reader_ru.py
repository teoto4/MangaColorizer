"""Russian text mentions. An observed phrase is not a visible material or a speaker."""

from typing import NamedTuple
import re

from .reader_votes import canonical

WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
SCOPE_MARKER = re.compile(
    r"\b(?:не|нет|ни|без|если|вчера|завтра|иногда|словно|будто|мол|никогда|никак)\b|\?", re.I
)

# Whole words only. Deliberately omit ambiguous forms including плачу, писать, мочу and мочи.
FORMS = {
    ("urine", "action"): "писаю писаешь писает писаем писаете писают",
    ("tears", "action"): "плачешь плачет плачем плачете плачут рыдаю рыдаешь рыдает рыдают",
    ("tears", "past_action"): "плакал плакала плакали рыдал рыдала рыдали",
    ("urine", "noun"): "моча мочой",
    ("tears", "noun"): "слеза слезы слез слезами",
    ("water", "noun"): "вода воды воду водой",
    ("blood", "noun"): "кровь крови кровью",
    ("morning", "time"): "утро утром утра утру",
    ("night", "time"): "ночь ночью ночи",
}
LEXICON = {word: tag for tag, forms in FORMS.items() for word in forms.split()}


class Reading(NamedTuple):
    concept: str
    basis: str
    speech_act: str
    polarity: str
    scope: str
    span: tuple


def _read(text):
    """Conservative short clauses. A token alone never proves that an object is visible."""
    for sentence in re.finditer(r"([^.!?;…]+)([.!?;…]*)", text.lower().replace("ё", "е")):
        body, terminal = sentence.groups()
        words = list(WORD.finditer(body))
        seq = [w[0] for w in words]
        all_words = set(seq)
        if not all_words.intersection(LEXICON):
            continue
        # A question or a hypothetical frame can scope over more than one clause.
        question = "?" in terminal or bool(
            all_words & {"почему", "зачем", "разве", "неужели", "ли"}
        )
        question |= bool(re.search(r"\b(?:ты|вы|он|она|они|мы)\s*,?\s+что\b", body))
        quoted = bool(
            re.search('[«»„“”":]', body)
            or all_words
            & {
                "сказал",
                "сказала",
                "сказали",
                "говорит",
                "говорили",
                "слышал",
                "спросил",
                "писали",
                "слово",
                "написано",
            }
        )
        conditional = bool(all_words & {"если", "бы", "пусть", "чтобы", "когда", "будто", "словно"})
        hedge = bool(all_words & {"наверное", "возможно", "похоже", "кажется", "может", "думаю"})
        unclear = bool(
            re.search(r"[^а-я\s,!–—-]", body)
            or re.search(r"\b(?:не (?:только|тот|думаю|знаю|уверен|может)|вряд ли|или)\b", body)
        )
        for i, word in enumerate(seq):
            if word not in LEXICON:
                continue
            concept, basis = LEXICON[word]
            start = words[i].start()
            # Keep negation local. Contrastive corrections can supply a second noun.
            left = re.split(r",|\b(?:а|но|зато|или|и)\b", body[:start])[-1]
            right = re.split(r",|\b(?:а|но|зато|или|и)\b", body[words[i].end() :])[0]
            before, after = WORD.findall(left), WORD.findall(right)
            local = set(before + after)
            if basis == "noun" and local & {"льется", "течет", "текут", "капает", "капают"}:
                basis = "flow"
            negative = bool(
                set(before) & {"не", "нет", "ни", "без", "никакой", "никаких"}
                or after[:1] == ["нет"]
                or (basis == "flow" and after[:1] == ["не"])
            )
            polarity = "unknown" if unclear else "negative" if negative else "positive"
            # Keep introductory time words such as "вчера," but stop at an adversative.
            side = re.split(r"\b(?:а|но|зато)\b", body[:start])[-1]
            side += " " + re.split(r"\b(?:а|но|зато)\b", body[words[i].end() :])[0]
            context = set(WORD.findall(side))
            past = basis == "past_action" or bool(
                context & {"вчера", "позавчера", "тогда", "был", "была", "было", "были"}
            )
            future = bool(
                context & {"завтра", "послезавтра", "потом", "позже", "скоро", "будет", "будут"}
            )
            habitual = bool(
                context & {"иногда", "всегда", "часто", "обычно", "каждое", "каждую", "каждый"}
            )
            deictic = bool(set(before) & {"это", "тут", "вот", "здесь"})
            correction = bool(re.search(r"\bне\b[^,]+,\s*а\s*$", body[:start]))
            present = (
                basis == "action"
                or (
                    word in {"вода", "слезы", "слеза", "моча", "кровь"}
                    and (deictic or correction or basis == "flow")
                )
                or (word in {"утро", "ночь"} and bool(local & {"уже", "сейчас", "теперь"}))
            )
            scope = (
                "unknown"
                if past and future
                else "future"
                if future
                else "past"
                if past
                else "habitual"
                if habitual
                else "present"
                if present
                else "unspecified"
            )
            if quoted:
                act = "reported"
            elif conditional:
                act = "conditional"
            elif basis == "time" and local & {"доброе", "доброго", "доброй", "спокойной"}:
                act = "greeting"
            elif question:
                act = "question"
            elif hedge:
                act = "conjecture"
            elif present or negative or past or future:
                act = "statement"
            else:
                act = "mention"
            pos = sentence.start() + start
            yield Reading(concept, basis, act, polarity, scope, (pos, pos + len(word)))


# A small allowlist permits only an independent drawing check. Questions, wishes,
# metaphors, distant places, lists, quotations and missing punctuation never pass.
_LITERAL = re.compile(
    r"(?:(?:это|вот|здесь) (?:кровь|вода|слезы|моча)|"
    r"(?:кровь|вода|моча) течет|течет (?:кровь|вода|моча)|текут слезы|"
    r"(?:уже|сейчас) (?:ночь|утро)|(?:он|она) (?:плачет|рыдает|писает))[.!]"
)

# A short question about an ongoing action licenses a search for a *shape*
# only. This deliberately excludes mere labels, remote events and figurative
# or ambiguous verbs. The question stays a question even after an ink check.
_ACTION_QUESTION = re.compile(
    r"(?:(?:он|она)(?:,? что,?)? (?:плачет|рыдает|писает)|"
    r"(?:они)(?:,? что,?)? (?:плачут|рыдают|писают)|"
    r"ты(?:,? что,?)? (?:плачешь|рыдаешь|писаешь)|"
    r"(?:кровь|вода|моча) течет|течет (?:кровь|вода|моча)|текут слезы)\?[!]*"
)


def _spans(block):
    """The host regenerated the block and its links. Locate the exact contributing lines."""
    links = {j["right"]: j["rule"] for j in block["joins"]}
    cuts = {j["left"] for j in block["joins"] if j["rule"] == "line_end_hyphen"}
    text = block["text"]
    start = 0
    for key, line in zip(block["line_ids"], block["printed_lines"]):
        if start and key not in links and not re.fullmatch(r"[.!?]+", line):
            start += 1
        value = line[:-1] if key in cuts else line
        if not value or not text.startswith(value, start):
            raise ValueError("inconsistent text span")
        yield key, start, start + len(value)
        start += len(value)
    if start != len(text):
        raise ValueError("inconsistent text extent")


def _votes(proposal, printed):
    families, alternatives = set(), set()
    for evidence in proposal["evidence"]:
        family = evidence["source"].split(".")[0]
        if family in ("windows", "eslav"):
            observed = canonical(evidence["text"])
            if observed == printed:
                families.add(family)
            else:
                alternatives.add(observed)
    return families, alternatives


def _intersection(families):
    return sorted(set.intersection(*families)) if families else []


def mentions(group, block, proposals):
    text = block["text"]
    readings = list(_read(text))
    if not readings:
        return []
    spans = list(_spans(block))
    support, disagreement, conflicting = {}, False, False
    weak_step = False
    for key, a, b in spans:
        line = block["printed_lines"][block["line_ids"].index(key)]
        families, variants = _votes(proposals[key], line)
        weak_step |= any(
            v["source"].startswith("eslav.")
            and canonical(v["text"]) == line
            and (v["ctc_mean"] < 0.80 or v["ctc_min"] < 0.5)
            for v in proposals[key]["evidence"]
        )
        support[key] = families
        disagreement |= bool(variants)
        for variant in variants:
            if SCOPE_MARKER.findall(variant) != SCOPE_MARKER.findall(line):
                conflicting = True
            if line.endswith("-") and variant.endswith("-"):
                variant = variant[:-1]
            alt = list(_read(text[:a] + variant + text[b:]))
            if any(v.polarity != "unknown" for v in alt) and [v[:-1] for v in alt] != [
                v[:-1] for v in readings
            ]:
                conflicting = True
    full = _intersection(list(support.values()))
    signals = []
    for item in readings:
        ids = [key for key, a, b in spans if a < item.span[1] and item.span[0] < b]
        whole = _intersection([support[k] for k in ids])
        split = len(ids) > 1 and not whole and all(support[k] for k in ids)
        flags = list(group["flags"])
        if conflicting:
            flags.append("conflicting_reading")
        if any(not vote for vote in support.values()):
            flags.append("unsupported_line")
        if item.polarity != "positive":
            flags.append("polarity_" + item.polarity)
        if item.scope != "present":
            flags.append("scope_" + item.scope)
        if item.speech_act not in ("question", "statement"):
            flags.append(item.speech_act)
        # Rechecking the original ink of a disputed hyphenation is a different
        # operation from searching the drawing for a material. Neither changes RGB.
        joined = any(
            j["rule"] == "line_end_hyphen" and j["left"] in ids and j["right"] in ids
            for j in block["joins"]
        )
        if block["joins"] and not joined:
            flags.append("joined_context")
        inspect_letters = bool(not flags and joined)
        if split:
            flags.append("no_engine_read_whole_word")
        elif joined:
            flags.append("joined_token")
        if weak_step:
            flags.append("weak_ctc_step")
        if len(whole) != 2:
            flags.append("word_not_corroborated")
        if disagreement or len(full) != 2:
            flags.append("ocr_disagreement")
        phrase = text.lower().replace("ё", "е")
        action = len(readings) == 1 and bool(_ACTION_QUESTION.fullmatch(phrase))
        literal = len(readings) == 1 and bool(_LITERAL.fullmatch(phrase))
        high = group["ocr_confidence"] == "high"
        check_shape = action and high and not flags and item.speech_act == "question"
        if item.speech_act == "question":
            flags.append("question")
        if not literal:
            flags.append("outside_literal_phrases")
        if not high:
            flags.append("below_high")
        signals.append(
            dict(
                status="hypothesis",
                kind="time_of_day" if item.basis == "time" else "material",
                group=group["group"],
                line_ids=list(block["line_ids"]),
                trigger_lines=ids,
                text_rect=group["text_rect"],
                panel=group["panel"],
                panel_match=group["panel_match"],
                concept=item.concept,
                basis=item.basis,
                speech_act=item.speech_act,
                polarity=item.polarity,
                scope=item.scope,
                ocr_confidence=group["ocr_confidence"],
                full_line_support=full,
                trigger_support=whole,
                flags=flags,
                trigger_line_support={key: sorted(support[key]) for key in ids},
                reason=flags[0] if flags else None,
                strength="weak"
                if inspect_letters or check_shape
                else "withheld"
                if flags
                else "tentative",
                direct_form="action_question" if action else "literal" if literal else None,
                geometry_review=inspect_letters or check_shape,
                panel_query=not flags,
                speaker=None,
                region=None,
                visible_probability=None,
                allow_automatic_action=False,
            )
        )
    return signals


def objections(text):
    """A negative full-page reading can veto a query but never generate one."""
    if re.fullmatch(r"(?:ВОВСЕ |КОНЕЧНО )?НЕТ[.!]*", text):
        return {"*"}
    if len(text) > 256 or not re.search(r"\b(?:НЕ|НЕТ|НИ|БЕЗ|НИКАКОЙ|НИКАКИХ)\b", text):
        return set()
    return {m.concept for m in _read(text) if m.polarity == "negative"}


def reconcile(signals):
    # A reply elsewhere on this panel can retract an apparently positive assertion.
    for signal in signals:
        if not (signal["panel_query"] or signal["geometry_review"]):
            continue
        if any(
            t is not signal
            and t["panel"] == signal["panel"]
            and t["concept"] == signal["concept"]
            and t["polarity"] != "positive"
            for t in signals
        ):
            signal["flags"].append("conflicting_polarity")
            signal.update(
                panel_query=False,
                geometry_review=False,
                strength="withheld",
                reason="conflicting_polarity",
            )
