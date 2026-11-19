"""Turn task language into a short, validated list of manipulation skills."""

from dataclasses import dataclass
import re


ALIASES = {
    "bowl": ("akita black bowl", "black bowl", "dark bowl", "bowl", "黑碗", "碗"),
    "plate": ("plate", "dish", "盘子", "盘"),
    "soup": ("alphabet soup can", "alphabet soup", "soup can", "soup tin", "字母汤罐", "汤罐"),
    "sauce": ("tomato sauce can", "tomato sauce", "sauce can", "番茄酱罐", "番茄酱"),
    "basket": ("basket", "篮子", "篮"),
    "ramekin": ("ramekin", "小烤碗"),
    "butter": ("butter", "黄油"),
    "cream_cheese": ("cream cheese box", "cream cheese", "奶油奶酪"),
    "chocolate": ("chocolate pudding", "chocolate", "巧克力布丁"),
    "milk": ("milk carton", "milk", "牛奶"),
    "ketchup": ("ketchup bottle", "ketchup", "番茄沙司瓶"),
    "mustard": ("mustard bottle", "mustard", "芥末"),
    "salad": ("salad dressing", "沙拉酱"),
    "orange_juice": ("orange juice", "橙汁"),
    "moka": ("moka pot", "摩卡壶"),
    "tray": ("wooden tray", "tray", "托盘"),
    "stove": ("stove", "burner", "炉灶"),
    "drawer": ("drawer", "抽屉"),
}
REFERENCE_ALIASES = {
    "left": ("leftmost", "left", "最左", "左边", "左侧"),
    "right": ("rightmost", "right", "最右", "右边", "右侧"),
    "front": ("frontmost", "front", "nearer", "前面", "最前"),
    "back": ("backmost", "back", "rear", "farther", "后面", "最后"),
    "center": ("center", "centre", "middle", "中央", "中间"),
    "top": ("uppermost", "upper", "top", "顶层", "上层", "最上"),
    "bottom": ("bottom", "lower", "lowest", "底层", "下层", "最下"),
}
OPERATIONS = {"place_in", "place_on", "stack", "push", "pull", "open", "close"}
MAX_SKILLS = 5
ACTION_VERBS = r"(?:put|place|drop|set|move|stack|transfer|deposit|push|pull|slide|drag|open|close|shut)"
OBJECT_MODIFIERS = re.compile(
    r"\b(?:please|the|a|an|both|each|all|two|first|and|or|of|from|at|in|on|table|located|sitting|"
    r"black|dark|red|green|white|blue|small|large|metal|wooden|that|is)\b|"
    r"把|将|请|两只|两个|一个|一只|从|的|位于|拿起|捡起|拾起|抓起|取出|桌面|桌上|和|与")
DESTINATION_TYPES = {"basket", "plate", "tray", "drawer", "stove"}
SPATIAL_RELATION = re.compile(
    r"\b(?:between|next to|beside|near|adjacent to|closest to|nearest to)\b|之间|旁边|附近"
)
DRAWER_GERUNDS = {"opening": "open", "closing": "close", "shutting": "shut"}


@dataclass(frozen=True)
class Reference:
    kind: str
    location: str = ""
    between: tuple = ()
    description: str = ""
    near: str = ""


@dataclass(frozen=True)
class Skill:
    operation: str
    source: Reference
    target: Reference = None
    direction: str = ""
    distance: float = .06


def normalize(instruction):
    value = re.sub(r"[_–-]+", " ", instruction.lower())
    return " ".join(value.split())


def prohibits_motion(instruction):
    return bool(re.search(r"\b(?:do not|don't|never|avoid|without)\b|不要|别把|禁止", normalize(instruction)))


def terms(text, aliases):
    candidates = []
    for name, words in aliases.items():
        for word in words:
            ending = r"(?:es|s)?\b" if word[-1:].isascii() else ""
            beginning = r"\b" if word[:1].isascii() else ""
            for match in re.finditer(beginning + re.escape(word) + ending, text):
                candidates.append((match.start(), match.end(), name))
    result = []
    for start, end, name in sorted(candidates, key=lambda item: (item[0], item[0] - item[1])):
        if not result or start >= result[-1][1]:
            result.append((start, end, name))
    return result


def location(text):
    matches = terms(text, REFERENCE_ALIASES)
    return matches[-1][2] if matches else ""


def reference_parts(text):
    relation = SPATIAL_RELATION.search(text)
    if relation is None:
        return text, "", ""
    left, right = text[:relation.start()], text[relation.end():]
    name = relation.group()
    # English "the bowl beside the plate" and Chinese "盘子旁边的碗" name
    # the referenced object and its landmark in opposite orders.
    return (left, name, right) if name.isascii() else (right, name, left)


def known_sources(text, hits):
    primary, _, _ = reference_parts(text)
    residual = list(primary)
    for start, end, _ in terms(primary, ALIASES) + terms(primary, REFERENCE_ALIASES):
        residual[start:end] = " " * (end - start)
    leftover = "".join(residual)
    leftover = re.sub(rf"\b(?:{ACTION_VERBS}|pick(?: up)?|take|grasp|carry|lift|up)\b", " ", leftover)
    leftover = OBJECT_MODIFIERS.sub(" ", leftover).strip(" .,、")
    return bool(hits) and not leftover


def references(text):
    primary, relation, landmark_text = reference_parts(text)
    hits = terms(primary, ALIASES)
    between = ()
    near = ""
    if relation:
        landmarks = tuple(name for _, _, name in terms(landmark_text, ALIASES))
        if len(hits) != 1:
            return []
        if relation in ("between", "之间") and len(landmarks) == 2:
            between = landmarks
        elif relation not in ("between", "之间") and len(landmarks) == 1:
            near = landmarks[0]
        else:
            return []
    result = []
    for index, (start, end, name) in enumerate(hits):
        if index:
            separator = re.search(r"\b(?:and|then)\b|[,、和与]", primary[hits[index - 1][1]:start])
            left = hits[index - 1][1] + (separator.end() if separator else 0)
        else:
            left = 0
        right = hits[index + 1][0] if index + 1 < len(hits) else len(primary)
        tail = re.split(r"\b(?:and|then)\b|[,、和与]", primary[end:right], maxsplit=1)[0]
        which = location(primary[left:start] + " " + tail)
        result.append(Reference(name, which, between, near=near))
    return result


def parse_clause(text):
    multiple_targets = re.search(r"\b(?:in|on|onto|into|inside)\b\s+[^,;]+?\band\b\s+"
                                 r"(?:the\s+)?[^,;]+?\b(?:in|on|onto|into|inside)\b", text)
    if multiple_targets:
        segment = multiple_targets.group()
        before, _, _ = segment.partition(" and ")
        if any(name in DESTINATION_TYPES for _, _, name in terms(before, ALIASES)):
            return []
    if re.search(r"\b(?:open|close|shut)\b|打开|关上|关闭", text) and ("drawer" in text or "抽屉" in text):
        drawer = next((ref for ref in references(text) if ref.kind == "drawer"), None)
        return [Skill("open" if re.search(r"\bopen\b|打开", text) else "close", drawer)] if drawer else []
    move = re.search(r"\b(push|pull|slide|drag)\b|推|拉", text)
    if move:
        operation = "pull" if move.group() in ("pull", "drag", "拉") else "push"
        parts = re.split(r"\b(?:towards?|until|to)\b|到|朝", text[move.end():], maxsplit=1)
        source = references(parts[0])
        target = references(parts[-1]) if len(parts) == 2 else []
        number = re.search(r"(\d+(?:\.\d+)?)\s*(cm|centimet(?:re|er)s?|厘米|米|met(?:re|er)s?|m\b)", text)
        distance = float(number[1]) / (100 if number[2].startswith(("c", "厘")) else 1) if number else .06
        direction = location(parts[-1]) or ("front" if operation == "pull" else "back")
        return [Skill(operation, source[0], target[-1] if target else None,
                      direction, min(.18, max(.025, distance)))] if source else []
    if not re.search(r"\b(?:pick|put|place|drop|set|move|stack|transfer|deposit)\b|放|叠|移", text):
        return []
    splits = list(re.finditer(r"\b(?:inside|into|onto|on top of|on|in|to)\b|放入|放到|放在|叠在", text))
    for split in reversed(splits):
        targets = references(text[split.end():])
        if not targets:
            continue
        source_text = text[:split.start()]
        source_text = re.sub(r"\s+(?:and\s+)?(?:put|place|set|drop)\s+(?:it|them)\s*$", "", source_text)
        sources = references(source_text)
        if not sources or len(targets) != 1:
            continue
        if re.search(r"\b(?:inside|into|onto)\b|放入|放到|放在", source_text):
            continue
        if re.search(r"\b(?:next to|left of|right of|in front of|behind|beside)\b", text[split.end():]):
            return []
        if not known_sources(source_text, sources):
            continue
        target = targets[0]
        if target.near or target.between:
            return []
        operation = "place_in" if split.group() in ("inside", "into", "in", "放入") else "place_on"
        if "stack" in text or "叠" in text or (operation == "place_on" and target.kind == "bowl"):
            operation = "stack"
        if operation == "place_on" and target.kind in ("basket", "tray"):
            operation = "place_in"
        if len(sources) == 1 and re.search(r"\b(?:both|two)\b|两只|两个", source_text):
            sources = [sources[0], sources[0]]
        return [Skill(operation, source, target) for source in sources]
    return []


def parse_instruction(instruction):
    text = normalize(instruction)
    if prohibits_motion(text):
        return []
    if text.startswith("after "):
        timed = re.fullmatch(r"after (opening|closing|shutting) ([^,;]+),\s*(.+)", text)
        if timed is None:
            return []
        text = f"{DRAWER_GERUNDS[timed[1]]} {timed[2]}; {timed[3]}"
    clauses = re.split(rf"\s*(?:;|；|。|(?:\band\s+)?\bthen\b|然后|接着|"
                       rf"再(?=打开|关上|关闭|放|叠|移|推|拉)|"
                       rf"\band\s+(?={ACTION_VERBS}\b(?!\s+(?:it|them)\b)))\s*", text)
    plan = []
    for clause in filter(None, clauses):
        skills = parse_clause(clause.strip(" ,.，"))
        if not skills:
            return []
        plan.extend(skills)
    return plan if 0 < len(plan) <= MAX_SKILLS else []
