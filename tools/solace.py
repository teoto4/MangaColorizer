"""Private per-page reading decisions. No transport, model or device dependencies."""

POLICY = "story-tempo/3"
PREVIOUS_POLICY = "story-tempo/2"

INSTRUCTION = (
    "В конце заполни solace для текущего листа целиком. Это отдельные метаданные профиля чтения. "
    "Не упоминай их в описании, цветах или командах MOSS. Основная задача разбора сохраняется полностью. "
    "Сопоставь сюжет story и overview, действия кадров по порядку, соседние листы и previous_solace "
    "(раньше назначенные значения). Учитывай смену сцен, воспоминания, нарастание и затихание. "
    "Выбирай по смыслу текущего действия. Не переноси интенсивность события только из реплики или будущей сцены. "
    "speed — целое 0–20 по частоте и ритму действия, depth — базовый размах в процентах. "
    "Назначай независимо. Быстрые мелкие движения и медленные широкие движения различаются. "
    "Оцени глубину отдельно по видимой амплитуде с учётом соседних кадров. Для движения выбирай 10–100%. "
    "Малый размах обычно 10–30%, средний 31–65%, широкий 66–90%. Для самых широких движений "
    "используй 91–100%, вплоть до 100%, даже при низкой скорости. Не занижай глубину только из-за "
    "редких движений. Не назначай максимум ради статистики. При том же действии сохраняй прежний "
    "базовый размах. В previous_solace переданы базовые числа. Не добавляй к ним проценты от листа к листу. "
    "При непрерывном действии сохраняй плавность, резкую смену обоснуй. "
    "kind=service для обложки, титров и служебного листа, оба значения 0. Цветной сюжетный лист не обязательно обложка. "
    "kind=quiet для спокойной сцены, диалога или затишья в сюжете. Даже при неподвижности в рисунке "
    "оставь лёгкое фоновое движение. Выбери speed строго 2 либо 3 и depth 10–25%. "
    "kind=action для остальных сцен с движением. Если данных не хватает, kind=unknown и оба значения 0. "
    "В reason кратко объясни выбор обоих чисел по видимому действию на русском, без цитат и имён, до 180 символов."
)


def new_depth(depth):
    """Apply once to a new estimate, never to a stored profile or a user limit."""
    if depth <= 10:
        return 10 if depth else 0
    return min(100, depth + min(6, depth // 10))


def decision(value):
    """Treat the two axes as a unit. Reject malformed values rather than guessing units."""
    if type(value) is not dict or set(value) != {"kind", "speed", "depth", "reason"}:
        return None
    kind, speed, depth, reason = (value[k] for k in ("kind", "speed", "depth", "reason"))
    if (
        kind not in ("service", "quiet", "action")
        or type(speed) is not int
        or not 0 <= speed <= 20
        or type(depth) is not int
        or not 0 <= depth <= 100
        or not isinstance(reason, str)
        or not reason.strip()
        or len(reason) > 180
        or any(t in reason for t in ("\x00", "<|", "|>"))
    ):
        return None
    if kind == "service":
        speed = depth = 0
    elif kind == "quiet":
        speed = min(3, max(2, speed))
        depth = max(10, depth)
    elif not speed:
        return None
    return dict(kind=kind, speed=speed, depth=depth, reason=" ".join(reason.split()))


def previous(earlier):
    """Only numeric settings from prior readings of this book, never the private explanation."""
    recent = []
    for p in sorted(earlier, key=lambda x: x["number"], reverse=True)[:3]:
        v = decision(p.get("solace"))
        if v:
            recent.append(dict(number=p["number"], kind=v["kind"], speed=v["speed"], depth=v["depth"]))
    return recent[::-1]
