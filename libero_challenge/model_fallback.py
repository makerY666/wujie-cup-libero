"""Bounded access to the official model proxy; never accept model actions."""

import json
import os

from .instructions import ALIASES, MAX_SKILLS, OPERATIONS, REFERENCE_ALIASES, Reference, Skill
from .jpeg import CAMERAS


def model_reference(value):
    if not isinstance(value, dict) or set(value) - {"kind", "location", "description"}:
        raise ValueError("Expected an object reference.")
    kind = value.get("kind")
    where = value.get("location", "")
    description = value.get("description", "")
    if (not isinstance(kind, str) or kind not in (*ALIASES, "generic")
            or not isinstance(where, str) or where not in (*REFERENCE_ALIASES, "")
            or not isinstance(description, str) or len(description) > 120
            or (kind == "generic" and not description.strip())):
        raise ValueError("Unsupported object reference.")
    return Reference(kind, where, description=description)


def model_plan(reply):
    if set(reply) != {"skills"} or not isinstance(reply["skills"], list) or not 0 < len(reply["skills"]) <= MAX_SKILLS:
        raise ValueError("Expected a nonempty bounded skill list.")
    result = []
    for value in reply["skills"]:
        if not isinstance(value, dict) or set(value) - {"operation", "source", "target", "direction", "distance_cm"}:
            raise ValueError("Unexpected skill keys.")
        operation = value.get("operation")
        if not isinstance(operation, str) or operation not in OPERATIONS:
            raise ValueError("Unsupported skill.")
        source = model_reference(value.get("source"))
        target = model_reference(value["target"]) if value.get("target") is not None else None
        direction = value.get("direction", "")
        distance = value.get("distance_cm", 6)
        if (not isinstance(direction, str) or direction not in ("", "front", "back", "left", "right")
                or type(distance) not in (float, int) or not 2.5 <= distance <= 18
                or (operation in ("place_in", "place_on", "stack") and target is None)
                or (operation in ("open", "close") and (source.kind != "drawer" or target is not None))):
            raise ValueError("Inconsistent skill parameters.")
        result.append(Skill(operation, source, target, direction, distance / 100))
    return result


def model_regions(reply):
    if set(reply) - set(CAMERAS):
        raise ValueError("Unexpected camera.")
    regions = {}
    for name, box in reply.items():
        if box is None:
            continue
        if (not isinstance(box, list) or len(box) != 4
                or any(type(value) not in (float, int) or not 0 <= value <= 127 for value in box)):
            raise ValueError("Invalid image region.")
        left, top, right, bottom = box
        if right - left < 2 or bottom - top < 2 or right - left > 100 or bottom - top > 110:
            raise ValueError("Implausible image region.")
        regions[name] = tuple(float(value) for value in box)
    return regions


class ModelFallback:
    def __init__(self, config):
        settings = config.get("agent", {})
        model = config.get("model", {})
        self.max_round = min(60, max(0, int(settings.get("model_calls_per_round", 60))))
        self.max_episode = min(12, max(0, int(settings.get("model_calls_per_task", 12))))
        self.round_calls = 0
        self.reset()
        self.client = None
        self.errors = ()
        self.available = False
        model_name = model.get("name") or os.environ.get("UESTC_MODEL_NAME", "")
        proxy = os.environ.get("EVALUATION_API_URL") and os.environ.get("EVALUATION_API_TOKEN")
        local_key = bool(os.environ.get("UESTC_MODEL_API_KEY"))
        if settings.get("model_fallback", True) and model_name and (proxy or local_key):
            try:
                from model_api import ModelClient, ModelResponseError
                self.client = ModelClient({**model, "name": model_name, "api_key": ""},
                                          max_output_tokens=700,
                                          timeout=min(20, max(1, int(settings.get("api_timeout", 20)))))
                self.errors = (ModelResponseError,)
                self.available = True
            except (ImportError, TypeError, ValueError):
                pass

    def reset(self):
        self.episode_calls = 0
        self.last_error = ""

    def query(self, prompt, observation, parse):
        if (not self.available or self.client is None or self.round_calls >= self.max_round
                or self.episode_calls >= self.max_episode):
            return None
        images = observation.get("images_jpeg_base64", {})
        if not isinstance(images, dict) or not all(isinstance(images.get(camera), str)
                                                   for camera in CAMERAS):
            return None
        self.round_calls += 1
        self.episode_calls += 1
        try:
            raw = self.client.chat(prompt, [images[camera] for camera in CAMERAS],
                                   json_mode=True, thinking=False)
            if not isinstance(raw, str) or len(raw) > 12_000:
                raise ValueError("Invalid reply size.")
            reply = json.loads(raw)
            if not isinstance(reply, dict):
                raise ValueError("Expected a JSON object.")
            return parse(reply)
        except self.errors + (TypeError, ValueError, KeyError, OverflowError, OSError, RecursionError) as error:
            self.last_error = type(error).__name__
            return None

    def plan(self, instruction, observation):
        return self.query(
            "Parse the user instruction for a Panda tabletop robot (external JPEG first, wrist JPEG second). "
            "Return only {\"skills\":[{\"operation\":\"place_in\",\"source\":{\"kind\":\"soup\"},"
            "\"target\":{\"kind\":\"basket\"}}]}. Never return coordinates or motor commands. "
            f"Allowed operations: {', '.join(sorted(OPERATIONS))}. Allowed object kinds: "
            f"{', '.join(ALIASES)}, or generic with a short visual description. "
            "A reference may specify location left/right/front/back/center/top/bottom. "
            "For push/pull optionally include direction and distance_cm (2.5–18). "
            "For open/close the source must be a drawer. If not understood return {\"skills\":[]}. "
            f"Instruction: {json.dumps(instruction, ensure_ascii=False)}", observation, model_plan)

    def locate(self, instruction, reference, observation):
        label = reference.description or ALIASES[reference.kind][0]
        return self.query(
            "Find the same visually identifiable object in two upright 128×128 JPEGs. "
            "Return only {\"agentview\":[x0,y0,x1,y1],\"robot0_eye_in_hand\":null}, with a tight box "
            "for the top/rim center (handle for a drawer) in visible views, or null if occluded or "
            "ambiguous. Origin top-left. Never return robot or world coordinates or actions. "
            f"Object: {json.dumps(label)}; qualifier: {json.dumps(reference.location)}; "
            f"instruction: {json.dumps(instruction, ensure_ascii=False)}.", observation, model_regions)
