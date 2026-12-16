"""Deterministic natural-language request parser -> constraint delta.

Used by the stub LLM and as the live-LLM-failure fallback. The live LLM
proposes the same delta shape; the agent controller validates/applies it.
"""
import re

_NUM = r"(-?\d+(?:\.\d+)?)"


def _num(s):
    v = float(s)
    return int(v) if v.is_integer() else v


def parse_request(request, known_obstacle_ids=()):
    text = " " + (request or "").lower() + " "
    delta = {}

    m = re.search(r"\bcase\s*[-_]?\s*([a-z])(?![a-z])", text)
    if not m:
        m = re.search(r"\bcase_([a-z0-9]+)\b", text)
    if m:
        delta["use_case"] = m.group(1)

    # Preference -----------------------------------------------------
    if re.search(r"(greatest|maximum|max|more|higher|best|largest|widest)"
                 r"[^.]{0,30}clearance|clearance[^.]{0,20}"
                 r"(prefer|priority|priorit)|\bsafest\b", text):
        delta["preference"] = "clearance"
    elif re.search(r"\b(shortest|shorter|quickest)\b|minimum distance|"
                   r"least distance", text):
        delta["preference"] = "shortest"

    # Altitude -------------------------------------------------------
    m = (re.search(r"(?:altitude|ceiling|max(?:imum)?\s*(?:height|altitude)|"
                   r"max height)[^0-9-]{0,25}" + _NUM, text) or
         re.search(r"no higher than\s*" + _NUM, text) or
         re.search(r"(?:limit|cap|restrict)(?:\s+the)?\s*(?:altitude|height)"
                   r"[^0-9-]{0,25}" + _NUM, text))
    if m:
        delta["max_altitude"] = _num(m.group(1))

    # Max distance ---------------------------------------------------
    m = (re.search(r"(?:max(?:imum)?\s*distance|distance\s*(?:limit|cap)|"
                   r"travel[^0-9-]{0,20}(?:at most|within|no more than)|"
                   r"within)\s*(?:to\s*)?" + _NUM, text) or
         re.search(r"distance[^0-9-]{0,20}(?:to\s*)?" + _NUM +
                   r"\s*(?:m\b|metre|meter)", text))
    if m:
        delta["max_distance"] = _num(m.group(1))

    # Clearance ------------------------------------------------------
    m = (re.search(r"clearance[^0-9-]{0,20}" + _NUM, text) or
         re.search(_NUM + r"\s*(?:m\b|metres?|meters?)\s*"
                   r"(?:away|from obstacles|clearance)", text) or
         re.search(r"at least\s*" + _NUM +
                   r"\s*(?:m\b|metres?|meters?)\s*(?:away|from)", text))
    if m:
        delta["clearance"] = _num(m.group(1))

    # Obstacles ------------------------------------------------------
    known = list(known_obstacle_ids or [])
    low_ids = {i.lower(): i for i in known}
    if re.search(r"\bno obstacles\b|clear\s+(?:all\s+)?obstacles|"
                 r"remove\s+all\s+obstacles|without\s+(?:any\s+)?obstacles", text):
        delta["no_obstacles"] = True
    else:
        remove = []
        for oid in known:
            for mm in re.finditer(r"\b" + re.escape(oid.lower()) + r"\b", text):
                words = re.findall(r"[a-z]+", text[max(0, mm.start() - 40):mm.start()])
                tail = words[-3:]
                if any(w in tail for w in ("remove", "drop", "ignore",
                                           "exclude", "without")):
                    remove.append(oid)
        if remove:
            delta["remove_obstacle_ids"] = remove
        m = re.search(r"only(?:\s+(?:use|keep|with))?[^.]{0,40}", text)
        if m:
            only = [low_ids[i] for i in re.findall(r"[a-z0-9_-]+", m.group(0))
                    if i in low_ids]
            if only:
                delta["obstacle_ids"] = only

    # Start / goal ---------------------------------------------------
    for m in re.finditer(r"\b(start|goal|destination|target)(?:\s+point|\s+position)?"
                         r"\s*(?:at|to|:|=)?\s*\(?\s*" + _NUM +
                         r"\s*[, ]\s*" + _NUM + r"\s*[, ]\s*" + _NUM + r"\s*\)?", text):
        key = "start" if m.group(1) == "start" else "goal"
        delta[key] = [_num(m.group(2)), _num(m.group(3)), _num(m.group(4))]
    return delta
